"""
trading_engine — Main async trading loop and market-data orchestration.

Responsibilities
~~~~~~~~~~~~~~~~
* Fetch price bars, technical signals, news, and sentiment
  (``get_market_data``).
* Run the main ``trading_loop``: SL/TP checks, rule-based closes,
  trailing risk, AI decision, order submission, Telegram reporting.
* Run the fast ``watchdog_loop``: refreshes the ledger from the broker,
  evaluates executable close-price zones for both BUY and SELL lots,
  tightens profitable stops when momentum stays favorable, and fires
  immediate close orders when a stop is hit or the short-horizon tendency
  turns against a profit-zone lot while the main cycle may be waiting.

Dependencies: virtually every other ``src`` module (this is the
top-level orchestrator).
"""

import asyncio
import contextvars
import copy
import html
import os
import weakref
import requests
import pandas as pd
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

from src.mt5_broker import (
    DataFeed,
    StockBarsRequest,
    TimeFrame,
    TimeFrameUnit,
    get_oil_market_session_snapshot,
    get_trading_enums_module as mt5_get_trading_enums_module,
    get_trading_requests_module as mt5_get_trading_requests_module,
)


def _get_trading_requests_module():
    """Return the broker request compatibility namespace."""
    return mt5_get_trading_requests_module()


def _get_trading_enums_module():
    """Return the broker enum compatibility namespace."""
    return mt5_get_trading_enums_module()

from src import config_manager
from src.utilities import coerce_float, escape_telegram_html
from src.logger import logger, schedule_trade_report, format_profit_label, get_daily_pnl
from src.technical_analysis import (
    compute_technical_signals,
    build_market_rule_inputs,
    compute_higher_tf_context,
    MARKET_REGIME_RANGING,
    MARKET_REGIME_VOLATILE,
)
from src.sentiment_analyzer import (
    analyze_news_sentiment_async,
    parse_sentiment_score,
)
from src.decision_maker import (
    apply_sentiment_technical_guard,
    calculate_lot_profit_value,
    get_lot_qty,
    get_position_side,
    get_exit_order_side,
    calculate_realized_lot_profit_details,
    evaluate_exit_levels,
    apply_lot_risk_levels,
    get_unrealized_pnl_snapshot,
    normalize_risk_levels,
    build_cycle_decision_context,
    compact_technical_summary,
    compact_sentiment_summary,
    execute_scalp_strategy,
)
from src.llm_prompter import get_ai_decision
from src.mt5_trader import (
    BROKER_ENTRY_STOP_GAP,
    trading_client,
    data_client,
    cancel_lot_broker_protection,
    get_conservative_protective_base_price,
    get_default_entry_volume,
    get_lot_broker_volume,
    lot_has_broker_protection,
    prepare_broker_protective_prices,
    refresh_broker_state,
    safe_submit_order,
    split_open_orders_by_role,
    summarize_open_orders,
    sync_ledger_broker_protection,
    get_latest_market_price,
    get_order_fill_price,
    get_latest_quote_snapshot,
    get_open_orders_for_symbol,
    build_minimal_ledger_from_position,
    build_minimal_ledger_from_positions,
    get_lot_position_ticket,
    get_positions_pnl_snapshot,
    get_target_position,
    get_target_positions,
)
from src.telegram_interface import (
    send_telegram_error,
    format_lot_action_message,
    format_compact_lot_summary,
    format_reasoning_message,
    send_scalp_execution_alert,
    MY_ID,
)


# ------------------------------------------------------------------ #
#  Market-data cache (resiliency for transient insufficient-bar fetches)
# ------------------------------------------------------------------ #
# Cached values persist across cycles so temporary data outages (e.g. API
# hiccups or minute-level gaps) do not permanently block the trading loop.
_cached_one_minute_df = None
_cached_rule_inputs = None
_cached_tech = None
_runtime_states = weakref.WeakKeyDictionary()
_runtime_ledger_context = contextvars.ContextVar(
    "tradebot_runtime_ledger_context",
    default=None,
)
WATCHDOG_RULE_INPUT_TTL_SECONDS = 10
WATCHDOG_PROFIT_LOCK_THRESHOLD = 0.03
WATCHDOG_PROFIT_LOCK_DISTANCE = 0.03
WATCHDOG_REVERSAL_PROFIT_CLOSE_THRESHOLD = 0.08
WATCHDOG_PROFIT_EPSILON = 1e-6
FINNHUB_WTI_NEWS_SYMBOL = "USO"
FINNHUB_BRENT_NEWS_SYMBOL = "BNO"
RSS_SOURCE_FILE_NAME = "rsssource.txt"
NEWS_HEADLINE_LIMIT = 15
GENERIC_OIL_NEWS_SYMBOLS = {"OIL", "CRUDE", "CRUDEOIL"}
WTI_NEWS_SYMBOL_ALIASES = {"WTI", "USO", "USOUSD", "USOIL", "XTIUSD", "WTIUSD", "CL"}
BRENT_NEWS_SYMBOL_ALIASES = {"BRENT", "BNO", "UKOUSD", "UKOIL", "BCOUSD", "BRN"}
_logged_finnhub_symbol_mappings = set()


def _normalize_news_symbol_key(symbol):
    """Return a normalized lookup key for one news/broker symbol."""
    return re.sub(r"[^A-Z0-9]+", "", str(symbol or "").upper())


def _unique_news_symbols(values):
    """Return uppercase news tickers without duplicates while preserving order."""
    unique_values = []
    for value in values or []:
        normalized = str(value or "").strip().upper()
        if normalized and normalized not in unique_values:
            unique_values.append(normalized)
    return unique_values


def _get_finnhub_news_symbol_candidates(reference_time=None):
    """Return Finnhub company-news ticker candidates for the configured oil route."""
    # Prioritize the session-selected market first so Finnhub company-news
    # queries target an actual company ETF/ticker (USO for WTI, BNO for Brent)
    # instead of the logical strategy symbol (e.g. OIL). This is a
    # documentation/clarity-only comment; behaviour is unchanged.
    target_symbol = str(getattr(config_manager, "TARGET_SYMBOL", "") or "").strip().upper()
    normalized_target = _normalize_news_symbol_key(target_symbol)
    if not normalized_target:
        return []

    if normalized_target in WTI_NEWS_SYMBOL_ALIASES:
        return [FINNHUB_WTI_NEWS_SYMBOL, FINNHUB_BRENT_NEWS_SYMBOL]
    if normalized_target in BRENT_NEWS_SYMBOL_ALIASES:
        return [FINNHUB_BRENT_NEWS_SYMBOL, FINNHUB_WTI_NEWS_SYMBOL]
    if normalized_target not in GENERIC_OIL_NEWS_SYMBOLS:
        return [target_symbol]

    session_snapshot = get_oil_market_session_snapshot(reference_time)
    market_order = []
    for market_name in (
        session_snapshot.get("selected_market"),
        session_snapshot.get("preferred_market"),
        *(session_snapshot.get("active_markets") or []),
        "WTI",
        "BRENT",
    ):
        market_label = str(market_name or "").upper()
        if market_label and market_label not in market_order:
            market_order.append(market_label)

    candidates = []
    for market_name in market_order:
        if market_name == "WTI":
            candidates.append(FINNHUB_WTI_NEWS_SYMBOL)
        elif market_name == "BRENT":
            candidates.append(FINNHUB_BRENT_NEWS_SYMBOL)
    return _unique_news_symbols(candidates) or [FINNHUB_WTI_NEWS_SYMBOL, FINNHUB_BRENT_NEWS_SYMBOL]


def _fetch_finnhub_company_news(symbol, from_date, to_date, api_key):
    """Fetch one Finnhub company-news batch for *symbol*."""
    url = (
        f"https://finnhub.io/api/v1/company-news"
        f"?symbol={symbol}&from={from_date}&to={to_date}"
        f"&token={api_key}"
    )
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    payload = response.json()

    if isinstance(payload, dict):
        error_message = str(payload.get("error") or payload.get("message") or "").strip()
        if error_message:
            raise RuntimeError(f"Finnhub company-news error for {symbol}: {error_message}")
        if isinstance(payload.get("data"), list):
            payload = payload.get("data") or []
        else:
            raise RuntimeError(
                f"Finnhub company-news returned an unexpected payload type for {symbol}."
            )

    if not isinstance(payload, list):
        raise RuntimeError(
            f"Finnhub company-news returned {type(payload).__name__} instead of a list for {symbol}."
        )
    return payload


def _get_xml_local_name(tag_name):
    """Return one lowercase XML local tag name without namespace prefixes."""
    normalized_tag = str(tag_name or "")
    if "}" in normalized_tag:
        normalized_tag = normalized_tag.rsplit("}", 1)[-1]
    if ":" in normalized_tag:
        normalized_tag = normalized_tag.rsplit(":", 1)[-1]
    return normalized_tag.strip().lower()


def _strip_news_text(raw_text):
    """Collapse HTML-rich RSS text into plain whitespace-normalized text."""
    cleaned_text = html.unescape(str(raw_text or ""))
    cleaned_text = re.sub(r"<[^>]+>", " ", cleaned_text)
    return re.sub(r"\s+", " ", cleaned_text).strip()


def _parse_news_timestamp(raw_value):
    """Return a Unix timestamp for Finnhub/RSS/Atom date strings when possible."""
    if raw_value is None:
        return None
    if isinstance(raw_value, (int, float)):
        return int(raw_value)

    raw_text = str(raw_value or "").strip()
    if not raw_text:
        return None

    try:
        return int(float(raw_text))
    except Exception:
        pass

    parsed_datetime = None
    try:
        parsed_datetime = parsedate_to_datetime(raw_text)
    except Exception:
        parsed_datetime = None

    if parsed_datetime is None:
        try:
            parsed_datetime = datetime.fromisoformat(raw_text.replace("Z", "+00:00"))
        except Exception:
            parsed_datetime = None

    if parsed_datetime is None:
        return None

    if parsed_datetime.tzinfo is None:
        parsed_datetime = parsed_datetime.replace(tzinfo=timezone.utc)
    return int(parsed_datetime.timestamp())


def _get_feed_entry_text(entry, *candidate_names):
    """Return the first non-empty child text for one RSS/Atom entry."""
    normalized_names = {_get_xml_local_name(name) for name in candidate_names}
    for child in list(entry):
        if _get_xml_local_name(child.tag) not in normalized_names:
            continue
        child_text = "".join(child.itertext()).strip()
        if child_text:
            return child_text
    return ""


def _parse_rss_feed_items(feed_body, feed_url):
    """Parse one RSS/Atom response into Finnhub-shaped news item dicts."""
    try:
        root = ET.fromstring(feed_body)
    except ET.ParseError as exc:
        raise RuntimeError(f"RSS feed parse failed for {feed_url}: {exc}") from exc

    parsed_items = []
    for entry in root.iter():
        if _get_xml_local_name(entry.tag) not in {"item", "entry"}:
            continue

        headline = _strip_news_text(_get_feed_entry_text(entry, "title"))
        if not headline:
            continue

        summary = _strip_news_text(
            _get_feed_entry_text(entry, "description", "summary", "content", "encoded")
        )
        timestamp = _parse_news_timestamp(
            _get_feed_entry_text(entry, "pubDate", "published", "updated", "date")
        )
        parsed_items.append({
            "headline": headline,
            "summary": summary,
            "datetime": timestamp or 0,
        })

    return parsed_items


def _resolve_rss_source_path():
    """Return the rsssource.txt path from the runtime base dir or project root."""
    candidate_paths = []
    for base_path in (
        getattr(config_manager, "BASE_DIR", None),
        getattr(config_manager, "PROJECT_ROOT", None),
    ):
        if not base_path:
            continue
        candidate_path = os.path.join(str(base_path), RSS_SOURCE_FILE_NAME)
        if candidate_path not in candidate_paths:
            candidate_paths.append(candidate_path)

    for candidate_path in candidate_paths:
        if os.path.exists(candidate_path):
            return candidate_path

    raise RuntimeError(
        "RSS source file not found. Checked: " + ", ".join(candidate_paths or [RSS_SOURCE_FILE_NAME])
    )


def _load_rss_feed_urls():
    """Read the configured RSS feed URLs from rsssource.txt."""
    rss_source_path = _resolve_rss_source_path()
    feed_urls = []
    with open(rss_source_path, "r", encoding="utf-8") as rss_source_file:
        for line in rss_source_file:
            candidate_url = line.strip()
            if not candidate_url or candidate_url.startswith("#"):
                continue
            if candidate_url not in feed_urls:
                feed_urls.append(candidate_url)

    if not feed_urls:
        raise RuntimeError(f"No RSS feeds configured in {rss_source_path}")
    return feed_urls


def _fetch_recent_rss_news(limit=NEWS_HEADLINE_LIMIT):
    """Fetch, normalize, and sort the most recent headlines from RSS feeds."""
    news_items = []
    rss_errors = []

    for feed_url in _load_rss_feed_urls():
        try:
            response = requests.get(feed_url, timeout=10)
            response.raise_for_status()
            feed_body = getattr(response, "content", b"") or str(
                getattr(response, "text", "") or ""
            ).encode("utf-8")
            news_items.extend(_parse_rss_feed_items(feed_body, feed_url))
        except Exception as exc:
            logger.warning("RSS feed fetch failed for %s: %s", feed_url, exc)
            rss_errors.append(f"{feed_url}: {exc}")

    ordered_items = sorted(
        list(news_items or []),
        key=lambda item: int(item.get("datetime") or 0),
        reverse=True,
    )

    unique_items = []
    seen_items = set()
    for item in ordered_items:
        headline = str(item.get("headline") or "").strip()
        item_key = (headline.lower(), int(item.get("datetime") or 0))
        if not headline or item_key in seen_items:
            continue
        seen_items.add(item_key)
        unique_items.append(item)
        if len(unique_items) >= limit:
            return unique_items

    if unique_items:
        return unique_items
    if rss_errors:
        raise RuntimeError("RSS fallback failed: " + "; ".join(rss_errors[:3]))
    raise RuntimeError("RSS fallback returned no headlines.")


def _log_finnhub_symbol_mapping_once(logical_symbol, news_symbol):
    """Log the logical-to-news symbol mapping once per runtime."""
    mapping_key = f"{str(logical_symbol or '').upper()}->{str(news_symbol or '').upper()}"
    if mapping_key in _logged_finnhub_symbol_mappings:
        return
    _logged_finnhub_symbol_mappings.add(mapping_key)
    logger.info(
        "Finnhub company-news mapped logical symbol %s to ticker %s.",
        logical_symbol,
        news_symbol,
    )


def _get_runtime_state():
    """Return per-event-loop runtime state shared by the engine and watchdog."""
    loop = asyncio.get_running_loop()
    runtime_state = _runtime_states.get(loop)
    if runtime_state is None:
        runtime_state = {
            "ledger_lock": asyncio.Lock(),
            "broker_refresh_lock": asyncio.Lock(),
            "shared_ledger": [],
            "ledger_generation": 0,
            "last_price": 0.0,
            "last_atr_value": 0.0,
            "last_rule_inputs": None,
            "last_rule_inputs_at": None,
            # Preferred news source for the running process. When the
            # initial sentiment fetch chooses RSS as a fallback (for
            # example when Finnhub is unreachable during startup), we want
            # to continue using RSS for the remainder of this process so
            # transient connectivity changes do not flip sources mid-run.
            # Possible values: None (undecided), 'FINNHUB', 'RSS'
            "news_source": None,
            # Whether we've already emitted the informative sticky-RSS
            # log line for this runtime. The sticky message should appear
            # only once to avoid log spam during repeated cycles.
            "news_source_announced": False,
        }
        _runtime_states[loop] = runtime_state
    return runtime_state


def _clone_ledger(ledger):
    """Return a detached ledger copy safe for cross-task use."""
    return copy.deepcopy(list(ledger or []))


def _bind_runtime_ledger(ledger, generation):
    """Bind one task-local ledger snapshot to the current async context."""
    _runtime_ledger_context.set({
        "ledger": ledger,
        "generation": int(coerce_float(generation, 0)),
    })
    return ledger


def _get_bound_runtime_ledger_context():
    """Return the bound task-local ledger snapshot and its generation."""
    context = _runtime_ledger_context.get() or {}
    return context.get("ledger"), int(coerce_float(context.get("generation", 0), 0))


def _replace_ledger_contents(target_ledger, source_ledger):
    """Replace one local ledger list in place with *source_ledger*."""
    if not isinstance(target_ledger, list):
        return
    target_ledger.clear()
    target_ledger.extend(_clone_ledger(source_ledger))


def _select_tighter_stop_loss(side, current_sl, candidate_sl):
    """Return the tighter of two stop-loss values for the given side."""
    side = str(side or "BUY").upper()
    current_sl = coerce_float(current_sl, 0.0)
    candidate_sl = coerce_float(candidate_sl, 0.0)
    if candidate_sl <= 0:
        return current_sl
    if current_sl <= 0:
        return candidate_sl
    if side == "SELL":
        return min(current_sl, candidate_sl)
    return max(current_sl, candidate_sl)


def _merge_runtime_lot(current_lot, candidate_lot):
    """Merge a stale local lot onto the latest shared lot without loosening risk."""
    merged = copy.deepcopy(current_lot)
    side = str(candidate_lot.get("side", current_lot.get("side", "BUY"))).upper()

    for key, value in candidate_lot.items():
        if key in {"current_price", "current_price_source", "last_price_sync_at"}:
            continue
        if key == "sl":
            merged["sl"] = round(
                _select_tighter_stop_loss(side, current_lot.get("sl", 0.0), value),
                4,
            )
            continue
        if key == "peak_price":
            current_peak = coerce_float(current_lot.get("peak_price", 0.0), 0.0)
            candidate_peak = coerce_float(value, 0.0)
            candidates = [price for price in (current_peak, candidate_peak) if price > 0]
            if not candidates:
                merged["peak_price"] = 0.0
            elif side == "SELL":
                merged["peak_price"] = min(candidates)
            else:
                merged["peak_price"] = max(candidates)
            continue
        if key == "peak_profit":
            merged["peak_profit"] = max(
                coerce_float(current_lot.get("peak_profit", 0.0), 0.0),
                coerce_float(value, 0.0),
            )
            continue
        merged[key] = copy.deepcopy(value)

    return merged


def _merge_runtime_ledgers(current_shared_ledger, candidate_ledger):
    """Merge a stale task-local ledger onto the newest shared snapshot.

    When the watchdog and the main loop both touch the ledger between saves,
    prefer the newer shared structure and only merge overlapping lot updates so
    a stale task cannot resurrect removed lots or loosen a tighter stop.
    """
    current_by_id = {
        str(lot.get("id")): lot
        for lot in (current_shared_ledger or [])
        if isinstance(lot, dict) and lot.get("id") is not None
    }
    candidate_by_id = {
        str(lot.get("id")): lot
        for lot in (candidate_ledger or [])
        if isinstance(lot, dict) and lot.get("id") is not None
    }

    merged = []
    for lot_id, current_lot in current_by_id.items():
        candidate_lot = candidate_by_id.get(lot_id)
        if candidate_lot is None:
            merged.append(copy.deepcopy(current_lot))
            continue
        merged.append(_merge_runtime_lot(current_lot, candidate_lot))

    return merged


async def _refresh_shared_broker_state(symbol, current_price, force_broker_ledger=False):
    """Refresh broker state and update the shared in-process ledger in place."""
    runtime_state = _get_runtime_state()
    async with runtime_state["broker_refresh_lock"]:
        if not force_broker_ledger:
            position, refreshed_ledger, open_orders, broker_position_snapshot = await refresh_broker_state(
                symbol,
                current_price,
            )
            refreshed_ledger = _clone_ledger(refreshed_ledger or [])
            async with runtime_state["ledger_lock"]:
                runtime_state["shared_ledger"] = _clone_ledger(refreshed_ledger)
                runtime_state["ledger_generation"] += 1
                generation = runtime_state["ledger_generation"]
            return (
                position,
                _bind_runtime_ledger(refreshed_ledger, generation),
                list(open_orders or []),
                broker_position_snapshot,
            )

        # Force a broker-authoritative ledger: read positions + open orders
        # directly and build a minimal ledger that mirrors the broker's aggregate
        # position. This avoids costly per-lot reconstruction and keeps the
        # in-process ledger aligned with the broker for the current cycle.
        try:
            positions = await asyncio.to_thread(trading_client.get_all_positions)
        except Exception:
            positions = []
        target_positions = get_target_positions(positions or [], symbol)
        position = get_target_position(positions or [], symbol)

        try:
            open_orders = await asyncio.to_thread(get_open_orders_for_symbol, symbol)
        except Exception:
            open_orders = []

        if len(target_positions) > 1:
            refreshed_ledger = build_minimal_ledger_from_positions(target_positions, current_price)
        else:
            refreshed_ledger = build_minimal_ledger_from_position(position, current_price)
        broker_position_snapshot = get_positions_pnl_snapshot(target_positions, current_price)
        # Mark this snapshot as authoritative for the current cycle so callers
        # (e.g. PnL sanity checks) can skip noisy warnings — the broker is
        # the single source of truth when `force_broker_ledger=True`.
        if isinstance(broker_position_snapshot, dict):
            broker_position_snapshot["authoritative_cycle"] = True

        refreshed_ledger = _clone_ledger(refreshed_ledger or [])
        async with runtime_state["ledger_lock"]:
            runtime_state["shared_ledger"] = _clone_ledger(refreshed_ledger)
            runtime_state["ledger_generation"] += 1
            generation = runtime_state["ledger_generation"]
        return (
            position,
            _bind_runtime_ledger(refreshed_ledger, generation),
            list(open_orders or []),
            broker_position_snapshot,
        )


async def _save_shared_ledger(ledger=None):
    """Persist one task-local ledger back into the shared runtime ledger safely."""
    runtime_state = _get_runtime_state()
    bound_ledger, bound_generation = _get_bound_runtime_ledger_context()
    ledger_to_save = ledger if ledger is not None else bound_ledger
    if ledger_to_save is None:
        ledger_to_save = runtime_state["shared_ledger"]

    async with runtime_state["ledger_lock"]:
        current_generation = int(runtime_state.get("ledger_generation", 0))
        current_shared = _clone_ledger(runtime_state["shared_ledger"])
        candidate_snapshot = _clone_ledger(ledger_to_save)

        if ledger_to_save is bound_ledger and bound_generation != current_generation:
            next_shared = _merge_runtime_ledgers(current_shared, candidate_snapshot)
        else:
            next_shared = candidate_snapshot

        runtime_state["shared_ledger"] = _clone_ledger(next_shared)
        runtime_state["ledger_generation"] = current_generation + 1
        next_generation = runtime_state["ledger_generation"]
        await config_manager.save_ledger(runtime_state["shared_ledger"])

    if isinstance(ledger_to_save, list):
        _replace_ledger_contents(ledger_to_save, next_shared)
        _bind_runtime_ledger(ledger_to_save, next_generation)

    return _clone_ledger(next_shared)


def _clone_rule_inputs(rule_inputs):
    """Return a shallow copy of rule inputs safe for runtime-state caching."""
    if not isinstance(rule_inputs, dict):
        return None
    cloned = dict(rule_inputs)
    if isinstance(cloned.get("htf"), dict):
        cloned["htf"] = dict(cloned["htf"])
    return cloned


def _set_runtime_market_snapshot(price, atr_value, rule_inputs=None):
    """Store the latest market snapshot for watchdog fallback decisions."""
    runtime_state = _get_runtime_state()
    runtime_state["last_price"] = coerce_float(price, 0.0)
    runtime_state["last_atr_value"] = coerce_float(atr_value, 0.0)
    if isinstance(rule_inputs, dict):
        runtime_state["last_rule_inputs"] = _clone_rule_inputs(rule_inputs)
        runtime_state["last_rule_inputs_at"] = datetime.now(timezone.utc)


def _normalize_minute_bar_frame(one_minute_df):
    """Return a minute-bar frame normalized for technical analysis."""
    if one_minute_df is None:
        return None

    one_minute_df = one_minute_df.copy()
    try:
        if isinstance(one_minute_df.index, pd.MultiIndex):
            one_minute_df.index = one_minute_df.index.get_level_values(-1)
        one_minute_df = one_minute_df.sort_index()
        if not isinstance(one_minute_df.index, pd.DatetimeIndex):
            one_minute_df.index = pd.to_datetime(one_minute_df.index)
        if one_minute_df.index.tz is None:
            try:
                one_minute_df.index = one_minute_df.index.tz_localize('UTC')
            except Exception:
                pass

        full_index = pd.date_range(
            start=one_minute_df.index[0],
            end=one_minute_df.index[-1],
            freq='1min',
            tz=one_minute_df.index.tz,
        )
        one_minute_df = one_minute_df.reindex(full_index)

        for col in ('open', 'high', 'low', 'close'):
            if col in one_minute_df.columns:
                one_minute_df[col] = one_minute_df[col].ffill()
        if 'volume' in one_minute_df.columns:
            one_minute_df['volume'] = one_minute_df['volume'].fillna(0)
        if 'trade_count' in one_minute_df.columns:
            one_minute_df['trade_count'] = one_minute_df['trade_count'].fillna(0)
    except Exception:
        return one_minute_df

    return one_minute_df


def _classify_watchdog_market_tendency(rule_inputs):
    """Return the watchdog market tendency from technical rule inputs."""
    if not isinstance(rule_inputs, dict):
        return {
            "direction": "UNKNOWN",
            "bearish_signals": [],
            "bullish_signals": [],
            "reason": "Technical rule inputs unavailable.",
        }

    bearish_signals = []
    bullish_signals = []

    def _vote(label, bearish_condition, bullish_condition):
        if bearish_condition:
            bearish_signals.append(label)
        elif bullish_condition:
            bullish_signals.append(label)

    _vote("EMA", rule_inputs.get("ema_signal") == "BEARISH", rule_inputs.get("ema_signal") == "BULLISH")
    _vote("MACD", rule_inputs.get("macd_signal") == "BEARISH", rule_inputs.get("macd_signal") == "BULLISH")
    _vote(
        "MACD_HIST_SLOPE",
        coerce_float(rule_inputs.get("macd_hist_slope", 0.0), 0.0) < 0,
        coerce_float(rule_inputs.get("macd_hist_slope", 0.0), 0.0) > 0,
    )
    _vote("VWAP", rule_inputs.get("price_vs_vwap") == "BELOW", rule_inputs.get("price_vs_vwap") == "ABOVE")
    _vote("SMA50", rule_inputs.get("price_vs_sma50") == "BELOW", rule_inputs.get("price_vs_sma50") == "ABOVE")
    _vote("OBV", rule_inputs.get("obv_signal") == "BEARISH", rule_inputs.get("obv_signal") == "BULLISH")
    _vote(
        "PRICE_SLOPE",
        coerce_float(rule_inputs.get("price_slope", 0.0), 0.0) < 0,
        coerce_float(rule_inputs.get("price_slope", 0.0), 0.0) > 0,
    )
    _vote(
        "DMI",
        coerce_float(rule_inputs.get("di_minus", 0.0), 0.0) > coerce_float(rule_inputs.get("di_plus", 0.0), 0.0),
        coerce_float(rule_inputs.get("di_plus", 0.0), 0.0) > coerce_float(rule_inputs.get("di_minus", 0.0), 0.0),
    )

    htf = rule_inputs.get("htf") or {}
    _vote(
        "HTF",
        htf.get("ema_signal") == "BEARISH" and htf.get("macd_signal") == "BEARISH",
        htf.get("ema_signal") == "BULLISH" and htf.get("macd_signal") == "BULLISH",
    )

    direction = "NEUTRAL"
    if len(bearish_signals) >= 4 and len(bearish_signals) > len(bullish_signals):
        direction = "DOWN"
    elif len(bullish_signals) >= 4 and len(bullish_signals) > len(bearish_signals):
        direction = "UP"

    if direction == "DOWN":
        reason = f"Bearish tendency: {', '.join(bearish_signals[:5])}."
    elif direction == "UP":
        reason = f"Bullish tendency: {', '.join(bullish_signals[:5])}."
    else:
        reason = "Technical signals are mixed; market tendency is neutral."

    return {
        "direction": direction,
        "bearish_signals": bearish_signals,
        "bullish_signals": bullish_signals,
        "reason": reason,
    }


def _get_watchdog_close_price(lot, current_price, quote_snapshot=None):
    """Return the executable close-side price for one watchdog lot evaluation."""
    side = str(lot.get("side", "BUY")).upper()
    quote_snapshot = quote_snapshot or {}
    bid_price = coerce_float(quote_snapshot.get("bid_price", 0.0), 0.0)
    ask_price = coerce_float(quote_snapshot.get("ask_price", 0.0), 0.0)

    if side == "SELL" and ask_price > 0:
        return ask_price, "WATCHDOG_CLOSE_ASK"
    if side != "SELL" and bid_price > 0:
        return bid_price, "WATCHDOG_CLOSE_BID"

    fallback_price = coerce_float(current_price, 0.0)
    if fallback_price > 0:
        return fallback_price, "WATCHDOG_BROKER_MARK"
    return 0.0, "UNAVAILABLE"


def _watchdog_profit_meets_threshold(open_profit_value, threshold):
    """Return True when watchdog open profit clears *threshold* with tolerance."""
    return open_profit_value >= (coerce_float(threshold, 0.0) - WATCHDOG_PROFIT_EPSILON)


def _classify_watchdog_profit_zone(lot, close_price, profit_threshold=WATCHDOG_REVERSAL_PROFIT_CLOSE_THRESHOLD, broker_position_snapshot=None):
    """Classify a watchdog lot from the executable close-side price.

    Prefer the broker-attached or per-ticket PnL valuation when available so
    the watchdog uses the same authoritative method as the rest of the bot.
    """
    try:
        pnl_snap = get_unrealized_pnl_snapshot(lot, close_price, broker_position_snapshot)
        pnl_value = coerce_float(pnl_snap.get("pnl_value", None), None)
        if pnl_value is None:
            pnl_value = calculate_lot_profit_value(lot, close_price)
    except Exception:
        pnl_value = calculate_lot_profit_value(lot, close_price)

    if _watchdog_profit_meets_threshold(pnl_value, profit_threshold):
        return "PROFIT", pnl_value
    if pnl_value < 0:
        return "LOSS", pnl_value
    return "BREAKEVEN", pnl_value


def _ledger_has_watchdog_profit_candidate(ledger, current_price, quote_snapshot=None,
                                          profit_threshold=WATCHDOG_PROFIT_LOCK_THRESHOLD,
                                          broker_position_snapshot=None):
    """Return True when any lot already clears the watchdog profit threshold.

    Use the same per-lot PnL valuation the bot prefers so small rounding
    deltas do not make the watchdog behave inconsistently.
    """
    for lot in ledger or []:
        close_price, _ = _get_watchdog_close_price(lot, current_price, quote_snapshot=quote_snapshot)
        zone, _ = _classify_watchdog_profit_zone(
            lot,
            close_price,
            profit_threshold=profit_threshold,
            broker_position_snapshot=broker_position_snapshot,
        )
        if zone == "PROFIT":
            return True
    return False


def _get_watchdog_broker_profit_state(broker_position_snapshot):
    """Return the broker-derived profit state captured at watchdog-loop start."""
    snapshot = broker_position_snapshot or {}
    qty_abs = abs(coerce_float(snapshot.get("qty_abs", snapshot.get("qty", 0.0)), 0.0))
    total_profit = coerce_float(
        snapshot.get("derived_unrealized_pl", snapshot.get("unrealized_pl", 0.0)),
        0.0,
    )
    per_unit_profit = (total_profit / qty_abs) if qty_abs > 0 else 0.0
    return {
        "available": qty_abs > 0,
        "qty_abs": qty_abs,
        "total_profit": total_profit,
        "per_unit_profit": per_unit_profit,
        "source": (
            snapshot.get("derived_unrealized_pl_source")
            or snapshot.get("pnl_source")
            or "BROKER_POSITION"
        ),
        "supports_profit_lock": _watchdog_profit_meets_threshold(
            per_unit_profit,
            WATCHDOG_PROFIT_LOCK_THRESHOLD,
        ),
        "supports_reversal_close": _watchdog_profit_meets_threshold(
            per_unit_profit,
            WATCHDOG_REVERSAL_PROFIT_CLOSE_THRESHOLD,
        ),
    }


def _get_watchdog_profit_lock_stop_loss(lot, close_price, open_profit_value):
    """Return the watchdog-specific profit-lock stop for one profitable lot.

    The watchdog rule is explicit and separate from the main-cycle ATR-driven
    trailing logic: once a lot has at least $0.03 of executable open profit and
    the fast tendency still favors the position, the stop is tightened to lock
    the current executable profit minus $0.03.
    """
    if not _watchdog_profit_meets_threshold(open_profit_value, WATCHDOG_PROFIT_LOCK_THRESHOLD):
        return None

    side = str(lot.get("side", "BUY")).upper()
    candidate_sl = 0.0
    if side == "SELL":
        candidate_sl = coerce_float(close_price, 0.0) + WATCHDOG_PROFIT_LOCK_DISTANCE
    else:
        candidate_sl = coerce_float(close_price, 0.0) - WATCHDOG_PROFIT_LOCK_DISTANCE
    return round(candidate_sl, 4) if candidate_sl > 0 else None


async def _get_watchdog_rule_inputs(symbol, runtime_state):
    """Return a recent indicator snapshot for watchdog close decisions."""
    now = datetime.now(timezone.utc)
    cached_rule_inputs = runtime_state.get("last_rule_inputs") or _cached_rule_inputs
    cached_timestamp = runtime_state.get("last_rule_inputs_at")

    if (
        cached_rule_inputs is not None
        and isinstance(cached_timestamp, datetime)
        and (now - cached_timestamp).total_seconds() <= WATCHDOG_RULE_INPUT_TTL_SECONDS
    ):
        return _clone_rule_inputs(cached_rule_inputs)

    request = StockBarsRequest(
        symbol_or_symbols=[symbol],
        timeframe=TimeFrame.Minute,
        end=now,
        limit=config_manager.MARKET_DATA_BAR_LIMIT,
        feed=DataFeed.IEX,
    )

    try:
        minute_bars = await asyncio.to_thread(data_client.get_stock_bars, request)
    except Exception:
        return _clone_rule_inputs(cached_rule_inputs)

    if not (
        getattr(minute_bars, "data", None)
        and symbol in minute_bars.data
        and len(minute_bars.data[symbol]) > 0
    ):
        return _clone_rule_inputs(cached_rule_inputs)

    one_minute_df = _normalize_minute_bar_frame(minute_bars.df)
    rule_inputs = await asyncio.to_thread(build_market_rule_inputs, one_minute_df)
    if not rule_inputs:
        return _clone_rule_inputs(cached_rule_inputs)

    cached_htf = (cached_rule_inputs or {}).get("htf") if isinstance(cached_rule_inputs, dict) else None
    if cached_htf and not rule_inputs.get("htf"):
        rule_inputs["htf"] = dict(cached_htf)

    runtime_state["last_rule_inputs"] = _clone_rule_inputs(rule_inputs)
    runtime_state["last_rule_inputs_at"] = now
    return _clone_rule_inputs(rule_inputs)


def _classify_watchdog_sl_update(lot, next_sl):
    """Return True when *next_sl* tightens the lot's protective stop."""
    side = str(lot.get("side", "BUY")).upper()
    current_sl = coerce_float(lot.get("sl", 0.0), 0.0)
    tightened_sl = _select_tighter_stop_loss(side, current_sl, next_sl)
    return tightened_sl > 0 and not abs(tightened_sl - current_sl) <= 1e-9


def _evaluate_watchdog_positions(ledger, current_price, atr_value, rule_inputs=None,
                                 quote_snapshot=None, broker_position_snapshot=None):
    """Return watchdog stop updates and close candidates for a local ledger snapshot.

    Watchdog policy:
        - bullish/favorable trailing starts once the executable close-side price is
            at least $0.03 in profit for the lot, and the stop is tightened to lock
            the current executable profit minus $0.03;
        - reversal closes require at least $0.08 of executable profit before the
            watchdog will immediately exit a lot because the fast tendency flipped;
    - loss-zone and breakeven lots are left alone unless their existing stop is hit;
        - BUY lots in the favorable zone stay open only while the fast tendency is UP;
        - SELL lots in the favorable zone stay open only while the fast tendency is DOWN.
    """
    synced_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    tendency_snapshot = _classify_watchdog_market_tendency(rule_inputs)
    result = {
        "ledger_changed": False,
        "updated_lot_ids": [],
        "close_candidates": [],
        "close_candidate_ids": [],
        "action_logs": [],
        "market_tendency": tendency_snapshot,
    }
    close_candidates_by_id = {}

    for lot in ledger:
        close_price, close_price_source = _get_watchdog_close_price(
            lot,
            current_price,
            quote_snapshot=quote_snapshot,
        )
        lot["current_price"] = round(coerce_float(close_price, 0.0), 4)
        lot["current_price_source"] = close_price_source
        lot["last_price_sync_at"] = synced_at

        lot_id = str(lot.get("id", "unknown"))
        lot_side = str(lot.get("side", "BUY")).upper()
        try:
            pnl_snap = get_unrealized_pnl_snapshot(lot, close_price, broker_position_snapshot)
            open_profit_value = coerce_float(pnl_snap.get("pnl_value", None), None)
            if open_profit_value is None:
                open_profit_value = calculate_lot_profit_value(lot, close_price)
        except Exception:
            open_profit_value = calculate_lot_profit_value(lot, close_price)
        can_lock_profit = _watchdog_profit_meets_threshold(
            open_profit_value,
            WATCHDOG_PROFIT_LOCK_THRESHOLD,
        )
        can_close_on_reversal = _watchdog_profit_meets_threshold(
            open_profit_value,
            WATCHDOG_REVERSAL_PROFIT_CLOSE_THRESHOLD,
        )
        tendency_direction = tendency_snapshot.get("direction", "UNKNOWN")

        if can_close_on_reversal:
            if lot_side == "BUY" and tendency_direction == "DOWN":
                close_candidates_by_id[lot_id] = {
                    "lot_id": lot_id,
                    "reason_code": "trend_reversal_profit_exit",
                    "reason": (
                        f"BUY lot has ${open_profit_value:.2f} executable profit (>= ${WATCHDOG_REVERSAL_PROFIT_CLOSE_THRESHOLD:.2f}) and "
                        f"the watchdog tendency flipped bearish. {tendency_snapshot['reason']}"
                    ),
                    "reference_price": close_price,
                    "reference_price_source": close_price_source,
                }
            elif lot_side == "SELL" and tendency_direction == "UP":
                close_candidates_by_id[lot_id] = {
                    "lot_id": lot_id,
                    "reason_code": "trend_reversal_profit_exit",
                    "reason": (
                        f"SELL lot has ${open_profit_value:.2f} executable profit (>= ${WATCHDOG_REVERSAL_PROFIT_CLOSE_THRESHOLD:.2f}) and "
                        f"the watchdog tendency flipped bullish. {tendency_snapshot['reason']}"
                    ),
                    "reference_price": close_price,
                    "reference_price_source": close_price_source,
                }
        if can_lock_profit and not close_candidates_by_id.get(lot_id):
            if (
                (lot_side == "BUY" and tendency_direction == "UP")
                or (lot_side == "SELL" and tendency_direction == "DOWN")
            ):
                trailing_profit_sl = _get_watchdog_profit_lock_stop_loss(
                    lot,
                    close_price,
                    open_profit_value,
                )
                if trailing_profit_sl is not None and _classify_watchdog_sl_update(lot, trailing_profit_sl):
                    # Suggest a tightened stop-loss but DO NOT directly overwrite
                    # the lot's `sl` value here — only the main loop may apply
                    # official SL updates to the ledger/broker. Write the
                    # suggestion into `watchdog_suggested_sl` so the main loop
                    # can evaluate and apply it in a controlled manner.
                    suggested_sl = round(trailing_profit_sl, 4)
                    # Update the ledger SL so the suggestion is persisted locally
                    # but mark it as a watchdog-only suggestion to avoid an
                    # immediate broker protection sync. The main loop remains the
                    # authoritative actor for broker-side protective updates.
                    lot["sl"] = suggested_sl
                    result["updated_lot_ids"].append(lot_id)
                    result["ledger_changed"] = True
                    result["suggestions_only"] = True
                    result["action_logs"].append(
                        f"🔒 Watchdog suggests locking {lot_side} lot {lot.get('id', 'unknown')} SL -> ${suggested_sl:.2f} | "
                        f"ExitPx ${close_price:.2f} | Profit ${open_profit_value:.2f} | Trend {tendency_direction}"
                    )

                    # Consider TP alongside the SL suggestion. The watchdog is
                    # still allowed to update TP directly since TP changes are
                    # considered non-authoritative protection nudges that the
                    # main loop and protection sync will reconcile.
                    try:
                        entry_price = coerce_float(lot.get('entry', 0.0), 0.0)
                        current_px = coerce_float(close_price, 0.0)
                        favorable_move = (
                            (current_px - entry_price) if lot_side == "BUY"
                            else (entry_price - current_px)
                        )
                        atr_multiple = (favorable_move / atr_value) if (atr_value and atr_value > 0) else 0.0
                        trail_tp_candidate = None
                        trend_in_favor = (
                            (lot_side == "BUY" and tendency_direction == "UP")
                            or (lot_side == "SELL" and tendency_direction == "DOWN")
                        )
                        if trend_in_favor and atr_multiple >= 1.0 and current_px > 0:
                            buffer = (atr_value * 0.15) if atr_value and atr_value > 0 else (current_px * 0.0015)
                            if lot_side == "BUY":
                                candidate_tp = max(
                                    coerce_float(lot.get("tp", current_px), current_px),
                                    current_px + buffer,
                                )
                                # Ensure candidate TP is greater than price
                                if candidate_tp > current_px:
                                    trail_tp_candidate = candidate_tp
                            else:
                                candidate_tp = min(
                                    coerce_float(lot.get("tp", current_px), current_px),
                                    current_px - buffer,
                                )
                                # Ensure candidate TP is smaller than price
                                if candidate_tp < current_px and candidate_tp > 0:
                                    trail_tp_candidate = candidate_tp

                        if trail_tp_candidate is not None and not abs(coerce_float(lot.get('tp', 0.0), 0.0) - trail_tp_candidate) <= 1e-9:
                            lot['tp'] = round(trail_tp_candidate, 4)
                            result["ledger_changed"] = True
                            # If TP was adjusted as well, this is no longer a
                            # suggestion-only update; clear the flag so the
                            # watchdog loop will invoke broker protection sync.
                            result["suggestions_only"] = False
                            result["updated_lot_ids"].append(lot_id)
                            result["action_logs"].append(
                                f"🔼 Watchdog adjusted {lot_side} lot {lot.get('id', 'unknown')} TP -> ${lot['tp']:.2f} | ExitPx ${current_px:.2f}"
                            )
                    except Exception:
                        # Non-fatal: watchdog should not crash on TP heuristics.
                        pass

        sl_hit, _ = evaluate_exit_levels(lot, close_price)
        if sl_hit:
            close_candidates_by_id[lot_id] = {
                "lot_id": lot_id,
                "reason_code": "stop_loss_hit",
                "reason": f"Stop loss hit at ${close_price:.2f} ({close_price_source}).",
                "reference_price": close_price,
                "reference_price_source": close_price_source,
            }

    result["close_candidates"] = list(close_candidates_by_id.values())
    result["close_candidate_ids"] = [candidate["lot_id"] for candidate in result["close_candidates"]]
    return result


async def watchdog_loop(app):
    """Fast risk loop for stop updates and watchdog-triggered closes."""
    runtime_state = _get_runtime_state()
    symbol = config_manager.TARGET_SYMBOL

    while True:
        frequency_ms = max(int(coerce_float(
            config_manager.bot_state.get("watchdog_frequency_ms", 500),
            500,
        )), 100)
        try:
            _, ledger, _, broker_position_snapshot = await _refresh_shared_broker_state(
                symbol,
                runtime_state.get("last_price", 0.0),
                force_broker_ledger=True,
            )
            if not ledger:
                await asyncio.sleep(frequency_ms / 1000.0)
                continue

            clock = await asyncio.to_thread(trading_client.get_clock)
            if not getattr(clock, "is_open", False):
                await asyncio.sleep(frequency_ms / 1000.0)
                continue

            current_price = await get_latest_market_price(
                symbol,
                fallback_price=runtime_state.get("last_price", 0.0),
            )
            current_price = coerce_float(current_price, 0.0)
            if current_price <= 0:
                await asyncio.sleep(frequency_ms / 1000.0)
                continue

            quote_snapshot = await get_latest_quote_snapshot(symbol)
            broker_profit_state = _get_watchdog_broker_profit_state(
                broker_position_snapshot,
            )
            watchdog_rule_inputs = None
            if (
                broker_profit_state.get("supports_profit_lock", False)
                or _ledger_has_watchdog_profit_candidate(
                    ledger,
                    current_price,
                    quote_snapshot=quote_snapshot,
                    profit_threshold=WATCHDOG_PROFIT_LOCK_THRESHOLD,
                    broker_position_snapshot=broker_position_snapshot,
                )
            ):
                watchdog_rule_inputs = await _get_watchdog_rule_inputs(symbol, runtime_state)

            verbose_lines = []
            concise_reactions = []
            realized_close_count = 0

            evaluation = _evaluate_watchdog_positions(
                ledger,
                current_price,
                runtime_state.get("last_atr_value", 0.0),
                rule_inputs=watchdog_rule_inputs,
                quote_snapshot=quote_snapshot,
                broker_position_snapshot=broker_position_snapshot,
            )
            if evaluation["ledger_changed"]:
                await _save_shared_ledger(ledger)
                # When the watchdog only produced SL suggestions we do not
                # immediately synchronise protections to the broker; the
                # main loop is responsible for applying SL updates. Only
                # perform protection sync when there are real protective
                # adjustments (e.g., TP changes) or mixed updates.
                if not evaluation.get("suggestions_only", False):
                    broker_protection_result = await sync_ledger_broker_protection(
                        ledger,
                        current_price,
                    )
                    verbose_lines.extend(evaluation.get("action_logs", []))
                    verbose_lines.extend(broker_protection_result.get("action_logs", []))
                    concise_reactions.extend(broker_protection_result.get("action_logs", []))
                    if broker_protection_result.get("ledger_changed"):
                        await _save_shared_ledger(ledger)
                else:
                    # Persist the watchdog action logs (suggestions) but skip
                    # immediate broker sync.
                    verbose_lines.extend(evaluation.get("action_logs", []))

            for close_candidate in evaluation.get("close_candidates", []):
                lot_id = close_candidate["lot_id"]
                lot = next((entry for entry in ledger if str(entry.get("id")) == lot_id), None)
                if lot is None:
                    continue

                cancel_result = await cancel_lot_broker_protection(lot)
                if cancel_result.get("ledger_changed"):
                    await _save_shared_ledger(ledger)
                if cancel_result.get("cancel_pending"):
                    verbose_lines.append(
                        f"⏳ Watchdog close deferred for lot {lot_id}; waiting for broker protection to clear."
                    )
                    continue
                if cancel_result.get("error"):
                    verbose_lines.append(
                        f"⚠️ Watchdog close deferred for lot {lot_id}: {cancel_result['error']}"
                    )
                    continue

                reference_price = coerce_float(
                    close_candidate.get("reference_price", current_price),
                    current_price,
                )
                order = await safe_submit_order(
                    app,
                    _get_trading_requests_module().MarketOrderRequest(
                        symbol=symbol,
                        qty=get_lot_broker_volume(lot),
                        side=get_exit_order_side(lot),
                        time_in_force=_get_trading_enums_module().TimeInForce.GTC,
                        position_id=get_lot_position_ticket(lot),
                    ),
                    symbol,
                    reference_price,
                    context="Watchdog SL Close",
                )
                if not order:
                    verbose_lines.append(
                        f"⚠️ Watchdog close rejected for lot {lot_id}; waiting for the next cycle."
                    )
                    continue

                fill_price = await get_order_fill_price(order, fallback_price=reference_price)
                if fill_price <= 0:
                    verbose_lines.append(
                        f"🛑 Watchdog close submitted for lot {lot_id} | awaiting broker fill confirmation."
                    )
                    continue

                realized_details = _get_realized_close_details(lot, fill_price)
                if lot in ledger:
                    ledger.remove(lot)
                await _save_shared_ledger(ledger)

                if realized_details is None:
                    verbose_lines.append(
                        f"🛑 Watchdog closed lot {lot_id} @ ${fill_price:.2f}."
                    )
                    continue

                fee_note = ""
                if realized_details.get("estimated_exit_fees", 0) > 0:
                    fee_note = f" | est. fees ${realized_details['estimated_exit_fees']:.2f}"

                verbose_lines.append(format_lot_action_message(
                    lot,
                    action_label="CLOSE",
                    pnl_value=realized_details["net_profit_value"],
                    pnl_pct=realized_details["net_profit_pct"],
                    fill_price=fill_price,
                    realized=True,
                    note=f"Watchdog exit | {close_candidate['reason']}{fee_note}",
                ))
                concise_reactions.append(
                    f"✅ Watchdog closed lot {lot_id} | P&L {realized_details['net_profit_value']:+.2f} ({realized_details['net_profit_pct']:+.2f}%)"
                )
                realized_close_count += 1

            if getattr(app, "bot", None):
                try:
                    verbose = bool(config_manager.bot_state.get("verbose", True))
                    if not (verbose and realized_close_count > 0):
                        await asyncio.sleep(frequency_ms / 1000.0)
                        continue

                    tendency_dir = "UNKNOWN"
                    tendency_reason = ""
                    if evaluation and isinstance(evaluation.get("market_tendency"), dict):
                        tendency_dir = evaluation["market_tendency"].get("direction", "UNKNOWN")
                        tendency_reason = evaluation["market_tendency"].get("reason", "")

                    header = (
                        f"⏱ Watchdog Update | Tendency: {tendency_dir} | "
                        f"Updated: {len(evaluation.get('updated_lot_ids', []))} | "
                        f"CloseCandidates: {len(evaluation.get('close_candidate_ids', []))} | "
                        f"Closed: {realized_close_count}"
                    )

                    lines = [header]
                    if tendency_reason:
                        lines.append(tendency_reason)
                    lines.extend(verbose_lines)
                    message = "\n".join(lines[:12])

                    await app.bot.send_message(
                        chat_id=MY_ID,
                        text=message,
                    )
                except Exception:
                    logger.warning("Watchdog Telegram update failed.")

            await asyncio.sleep(frequency_ms / 1000.0)
        except Exception as e:
            await send_telegram_error(app, "Watchdog Loop", str(e))
            await asyncio.sleep(1)


def _get_realized_close_details(lot, fill_price):
    """Return realized close metrics only when a broker-confirmed fill exists."""
    fill_price = coerce_float(fill_price, 0.0)
    if fill_price <= 0:
        return None
    return calculate_realized_lot_profit_details(lot, fill_price)


def _apply_pnl_sanity_guard(decision_context, action_logs, report_reasons):
    """Legacy PnL sanity guard.

    The explicit PnL sanity-checking mechanism was removed (tradebot-0046).
    This compatibility helper remains but will not trigger while
    `validate_position_pnl_alignment` marks checks as not-performed.
    """
    pnl_sanity = (decision_context or {}).get("pnl_sanity") or {}
    if not pnl_sanity.get("checked") or pnl_sanity.get("is_valid", True):
        return False

    warning = pnl_sanity.get("message") or (
        "PnL sanity check failed; trusting broker aggregate position P&L while the ledger is reconciled."
    )
    if warning not in report_reasons:
        report_reasons.append(warning)

    decorated_warning = f"⚠️ {warning}"
    if decorated_warning not in action_logs:
        logger.warning(warning)
        action_logs.append(decorated_warning)
    return False


def _classify_open_orders(open_orders, ledger):
    """Return blocking/protective order buckets plus the blocking summary."""
    blocking_orders, protective_orders = split_open_orders_by_role(open_orders, ledger)
    return {
        "blocking_orders": blocking_orders,
        "protective_orders": protective_orders,
        "has_blocking_orders": len(blocking_orders) > 0,
        "blocking_summary": summarize_open_orders(blocking_orders),
    }


async def _submit_new_entry_order(app, new_trade_action, ledger, lot_mark_price,
                                  overall_reason, entry_rule_snapshot,
                                  submitted_close_count, max_positions,
                                  fast_path_trade=False, entry_sl=0.0,
                                  entry_tp=0.0, atr_value=0.0,
                                  roll_date_active=False):
    """Submit one new BUY or SELL entry when the current book can support it."""
    entry_volume = get_default_entry_volume(config_manager.TARGET_SYMBOL)
    quote_snapshot = await get_latest_quote_snapshot(config_manager.TARGET_SYMBOL)
    broker_base_price = get_conservative_protective_base_price(
        new_trade_action,
        lot_mark_price,
        quote_snapshot=quote_snapshot,
    )
    if broker_base_price <= 0:
        broker_base_price = lot_mark_price

    normalized_entry_sl, normalized_entry_tp = normalize_risk_levels(
        entry_sl,
        entry_tp,
        broker_base_price,
        atr_value,
        new_trade_action,
        roll_date_active,
    )
    broker_prices = prepare_broker_protective_prices(
        new_trade_action,
        broker_base_price,
        normalized_entry_sl,
        normalized_entry_tp,
        minimum_stop_gap=BROKER_ENTRY_STOP_GAP,
    )
    normalized_entry_sl = broker_prices["sl"]
    normalized_entry_tp = broker_prices["tp"]
    result = {
        "submitted_buy_count": 0,
        "submitted_short_count": 0,
        "action_logs": [],
        "report_reasons": [],
        "submission_blocked": False,
        "order": None,
        "normalized_entry_sl": normalized_entry_sl,
        "normalized_entry_tp": normalized_entry_tp,
    }
    if new_trade_action not in {"BUY", "SELL"}:
        return result

    if submitted_close_count > 0:
        result["action_logs"].append(
            f"⏭ {new_trade_action} skipped: a close was already submitted this cycle; wait for the next bar before re-entry."
        )
        return result

    if len(ledger) >= max_positions:
        return result

    current_side = get_position_side(ledger)
    if new_trade_action == "BUY":
        if current_side not in {None, "BUY"}:
            result["action_logs"].append(
                "⏭ BUY skipped: close opposite-side lots first."
            )
            return result

        entry_context = "Scalp Entry" if fast_path_trade else "New Entry"
        order = await safe_submit_order(
            app,
            _get_trading_requests_module().MarketOrderRequest(
                symbol=config_manager.TARGET_SYMBOL,
                qty=entry_volume,
                side=_get_trading_enums_module().OrderSide.BUY,
                time_in_force=_get_trading_enums_module().TimeInForce.GTC,
                order_class=_get_trading_enums_module().OrderClass.BRACKET,
                take_profit=_get_trading_requests_module().TakeProfitRequest(limit_price=normalized_entry_tp),
                stop_loss=_get_trading_requests_module().StopLossRequest(stop_price=normalized_entry_sl),
            ),
            config_manager.TARGET_SYMBOL,
            lot_mark_price,
            context=entry_context,
        )
        if order:
            result["submitted_buy_count"] = 1
            result["order"] = order
            if fast_path_trade:
                result["action_logs"].append("⚡ SCALP LONG BRACKET ORDER SUBMITTED")
                result["report_reasons"].append(
                    f"SCALP BUY entry submitted | {overall_reason}"
                )
            else:
                result["action_logs"].append("✅ NEW LONG BRACKET ORDER SUBMITTED")
                result["report_reasons"].append(
                    f"BUY entry submitted | {overall_reason}"
                )
        else:
            result["action_logs"].append(
                "⚠️ New BUY order rejected; broker state reloaded from MetaTrader5."
            )
            result["submission_blocked"] = True
        return result

    if not entry_rule_snapshot.get("short_entries_available", False):
        short_reason = entry_rule_snapshot.get(
            "short_entries_status_reason",
            "short entries are unavailable.",
        )
        result["action_logs"].append(f"⏭ SELL skipped: {short_reason}")
        return result

    if current_side not in {None, "SELL"}:
        result["action_logs"].append(
            "⏭ SELL skipped: close opposite-side lots first."
        )
        return result

    entry_context = "Scalp Short Entry" if fast_path_trade else "New Short Entry"
    order = await safe_submit_order(
        app,
        _get_trading_requests_module().MarketOrderRequest(
            symbol=config_manager.TARGET_SYMBOL,
            qty=entry_volume,
            side=_get_trading_enums_module().OrderSide.SELL,
            time_in_force=_get_trading_enums_module().TimeInForce.GTC,
            order_class=_get_trading_enums_module().OrderClass.BRACKET,
            take_profit=_get_trading_requests_module().TakeProfitRequest(limit_price=normalized_entry_tp),
            stop_loss=_get_trading_requests_module().StopLossRequest(stop_price=normalized_entry_sl),
        ),
        config_manager.TARGET_SYMBOL,
        lot_mark_price,
        context=entry_context,
    )
    if order:
        result["submitted_short_count"] = 1
        result["order"] = order
        if fast_path_trade:
            result["action_logs"].append("⚡ SCALP SHORT BRACKET ORDER SUBMITTED")
            result["report_reasons"].append(
                f"SCALP SELL entry submitted | {overall_reason}"
            )
        else:
            result["action_logs"].append("✅ NEW SHORT BRACKET ORDER SUBMITTED")
            result["report_reasons"].append(
                f"SELL entry submitted | {overall_reason}"
            )
    else:
        result["action_logs"].append(
            "⚠️ New SELL order rejected; broker state reloaded from MetaTrader5."
        )
        result["submission_blocked"] = True
    return result

# ------------------------------------------------------------------ #
#  Market data fetching
# ------------------------------------------------------------------ #

async def _fetch_technical_market_data(app):
    """Fetch 1-minute and 15-minute technical data concurrently.

    The two broker data requests are independent, so they are fired at the same
    time. Once the bars arrive, the CPU-bound indicator formatting work is also
    offloaded with ``asyncio.to_thread`` to keep the event loop responsive.
    """
    global _cached_one_minute_df, _cached_rule_inputs, _cached_tech
    # Fetch 1-minute and HTF bars concurrently and compute indicators.
    # Heavy CPU-bound TA work is offloaded to threads and successful
    # results are cached so transient data gaps do not stall the loop.
    TARGET_SYMBOL = config_manager.TARGET_SYMBOL
    price, tech, rule_inputs = None, None, None

    now = datetime.now(timezone.utc)
    one_minute_request = StockBarsRequest(
        symbol_or_symbols=[TARGET_SYMBOL],
        timeframe=TimeFrame.Minute,
        end=now,
        limit=config_manager.MARKET_DATA_BAR_LIMIT,
        feed=DataFeed.IEX,
    )
    higher_timeframe_request = StockBarsRequest(
        symbol_or_symbols=[TARGET_SYMBOL],
        timeframe=TimeFrame(15, TimeFrameUnit.Minute),
        end=now,
        limit=100,
        feed=DataFeed.IEX,
    )

    one_minute_bars, higher_timeframe_bars = await asyncio.gather(
        asyncio.to_thread(data_client.get_stock_bars, one_minute_request),
        asyncio.to_thread(data_client.get_stock_bars, higher_timeframe_request),
        return_exceptions=True,
    )

    if isinstance(one_minute_bars, Exception):
        await send_telegram_error(app, "MetaTrader5 API (Data Fetch)", str(one_minute_bars))
    elif (one_minute_bars.data and TARGET_SYMBOL in one_minute_bars.data
            and len(one_minute_bars.data[TARGET_SYMBOL]) > 0):
        one_minute_df = _normalize_minute_bar_frame(one_minute_bars.df)

        price = coerce_float(one_minute_df.iloc[-1]['close'], 0.0)
        tech, rule_inputs = await asyncio.gather(
            asyncio.to_thread(compute_technical_signals, one_minute_df),
            asyncio.to_thread(build_market_rule_inputs, one_minute_df),
        )
        # Cache the successful minute-frame DataFrame and the computed
        # rule_inputs/tech summary for use when transient data gaps occur.
        try:
            _cached_one_minute_df = one_minute_df.copy()
            _cached_rule_inputs = _clone_rule_inputs(rule_inputs)
            _cached_tech = tech
        except Exception:
            # Non-fatal: caching failure should not interrupt the cycle.
            pass

    if isinstance(higher_timeframe_bars, Exception):
        logger.warning(f"Higher timeframe data fetch failed: {higher_timeframe_bars}")
    elif (rule_inputs and higher_timeframe_bars.data
            and TARGET_SYMBOL in higher_timeframe_bars.data
            and len(higher_timeframe_bars.data[TARGET_SYMBOL]) > 0):
        higher_timeframe_context = await asyncio.to_thread(
            compute_higher_tf_context,
            higher_timeframe_bars.df,
        )
        if higher_timeframe_context:
            rule_inputs["htf"] = higher_timeframe_context

    # ------------------------------------------------------------------
    #  Resilient fallback when the broker returns too few minute bars
    # ------------------------------------------------------------------
    # Two scenarios happen in the wild and were observed in logs:
    #  - one_minute_bars exists but is too short for TA (e.g. 10/50)
    #  - no bars are returned at all (0/50)
    # In both cases we should avoid returning ``None`` rule_inputs as that
    # effectively stalls the deterministic logic. Prefer cached inputs when
    # available, otherwise build a conservative, best-effort fallback using
    # the latest market price so the bot can continue to operate.
    if rule_inputs is None:
        try:
            if _cached_rule_inputs is not None:
                logger.warning("Insufficient minute bars; using cached rule inputs from prior cycle.")
                rule_inputs = _cached_rule_inputs
                tech = tech or _cached_tech or "Technical signals currently unavailable (using cached inputs)."
                price = price or rule_inputs.get("price", 0.0)
            else:
                # No cached inputs available — fall back to a minimal, safe
                # rule_inputs structure keyed off the latest market price.
                try:
                    latest_price = await get_latest_market_price(TARGET_SYMBOL, coerce_float(price, 0.0))
                except Exception:
                    latest_price = coerce_float(price, 0.0)
                price = coerce_float(price or latest_price, 0.0)
                rule_inputs = {
                    "price": round(price, 4),
                    "prev_close": round(price, 4),
                    "price_slope": 0.0,
                    "rsi": 50.0,
                    "rsi_state": "NEUTRAL",
                    "rsi_prev": 50.0,
                    "rsi_divergence_flag": False,
                    "ema9": round(price, 4),
                    "ema21": round(price, 4),
                    "ema_gap": 0.0,
                    "ema_signal": "NEUTRAL",
                    "macd": 0.0,
                    "macd_signal_line": 0.0,
                    "macd_hist": 0.0,
                    "macd_hist_slope": 0.0,
                    "macd_signal": "NEUTRAL",
                    "atr": 0.0,
                    "atr_avg": 0.0,
                    "sma50": 0.0,
                    "adx": 0.0,
                    "adx_prev": 0.0,
                    "adx_slope": 0.0,
                    "di_plus": 0.0,
                    "di_minus": 0.0,
                    "stoch_k": 50.0,
                    "stoch_d": 50.0,
                    "bollinger_lower": round(price, 4),
                    "bollinger_mid": round(price, 4),
                    "bollinger_upper": round(price, 4),
                    "bb_width": 0.0,
                    "bb_width_avg": 0.0,
                    "bb_width_slope": 0.0,
                    "bb_width_ratio": 1.0,
                    "vwap": None,
                    "price_vs_vwap": "UNKNOWN",
                    "volume": 0.0,
                    "volume_avg": 0.0,
                    "volume_ratio": 1.0,
                    "obv_slope": 0.0,
                    "obv_signal": "NEUTRAL",
                    "market_regime": MARKET_REGIME_RANGING,
                    "market_regime_reason": "Insufficient bars and no cache; hold because the fallback snapshot is rangebound by definition",
                    "ranging_filter_active": True,
                    "price_touches_lower_band": False,
                }
                logger.warning("Insufficient minute bars and no cached TA; using best-effort fallback rule inputs.")
                # Cache the fallback so subsequent cycles can reuse it until
                # a full set of bars is recovered.
                _cached_rule_inputs = rule_inputs
                _cached_tech = tech or "Technical signals currently unavailable."
        except Exception:
            # Ensure we never raise here — the trading loop must stay alive.
            logger.warning("Fallback rule-input build failed; continuing with minimal defaults.")
            rule_inputs = rule_inputs or {"price": coerce_float(price, 0.0)}

    return price, tech, rule_inputs


async def _fetch_sentiment_market_data(app):
    """Fetch headlines and sentiment independently from technical analysis.

    News retrieval runs in parallel with broker market-data work. After the
    headlines arrive, the local Plutus sentiment stage evaluates the full
    oil-news batch and returns a compact summary plus a structured detail
    block for the main prompt. Generic oil strategy symbols are mapped to
    Finnhub company-news tickers so the request does not query the endpoint
    with the non-company symbol ``OIL``. If Finnhub is unavailable, the
    bot falls back to the RSS feeds listed in ``rsssource.txt`` and keeps
    the downstream sentiment prompt input shape unchanged.
    """
    TARGET_SYMBOL = config_manager.TARGET_SYMBOL
    FINNHUB_KEY = config_manager.FINNHUB_KEY

    news_raw, news_txt = [], ""
    news_sentiment = "Plutus Sentiment: No news to analyze."
    news_llm_sentiment = "Plutus Detail: No news to analyze."
    sentiment_snapshot = {
        "score": 0, "bias": "NEUTRAL", "macro_shock": False,
        "roll_date_active": False, "provider": "PLUTUS",
        "provider_bias": "NEUTRAL", "provider_confidence": 0,
        "bullish_pct": 0, "bearish_pct": 0, "neutral_pct": 100,
        "llm_bias": "NEUTRAL", "llm_confidence": 0,
        "finbert_bias": "NEUTRAL", "oil_bias_notes": [],
    }

    # Decide and persist the runtime news source preference. The first
    # successful source (Finnhub or RSS fallback) sets the runtime choice so
    # transient connectivity changes do not flip sources mid-run. The runtime
    # state is stored per-event-loop via _get_runtime_state().
    runtime_state = _get_runtime_state()
    preferred_source = runtime_state.get("news_source")

    # If a previous cycle decided to use RSS for this runtime, always use
    # RSS and avoid attempting Finnhub.
    if preferred_source == "RSS":
        try:
            news_raw = await asyncio.to_thread(_fetch_recent_rss_news, NEWS_HEADLINE_LIMIT)
            # Log the sticky RSS selection only once per runtime to avoid
            # repeated informational lines across cycles.
            if not runtime_state.get("news_source_announced"):
                logger.info(
                    "Using RSS headlines (sticky preference). headlines=%s",
                    len(news_raw),
                )
                runtime_state["news_source_announced"] = True
        except Exception as rss_error:
            await send_telegram_error(
                app,
                "RSS fetch error",
                f"RSS fetch failed after sticky RSS selection: {rss_error}",
            )
            return news_txt, news_raw, news_sentiment, news_llm_sentiment, sentiment_snapshot

    # If a previous cycle decided Finnhub should be used, or if we have no
    # preference yet, attempt Finnhub first (when configured). If the very
    # first attempt fails and we fall back to RSS, mark RSS as the runtime
    # preference so subsequent cycles stay on RSS.
    else:
        finnhub_attempted = False
        news_symbol_used = None
        try:
            if not FINNHUB_KEY:
                raise RuntimeError("FINNHUB_API_KEY is not configured.")

            from_date = (datetime.now() - timedelta(days=5)).strftime('%Y-%m-%d')
            to_date = datetime.now().strftime('%Y-%m-%d')
            for news_symbol in _get_finnhub_news_symbol_candidates():
                finnhub_attempted = True
                candidate_news = await asyncio.to_thread(
                    _fetch_finnhub_company_news,
                    news_symbol,
                    from_date,
                    to_date,
                    FINNHUB_KEY,
                )
                candidate_news = list(candidate_news or [])[:15]
                if not candidate_news:
                    continue
                news_symbol_used = news_symbol
                news_raw = candidate_news
                break

            if news_symbol_used and news_symbol_used != str(TARGET_SYMBOL or "").strip().upper():
                _log_finnhub_symbol_mapping_once(TARGET_SYMBOL, news_symbol_used)

            # If Finnhub succeeded and we had no previous preference, mark
            # runtime to prefer Finnhub going forward. If a preference was
            # already set to FINNHUB, keep it.
            if news_raw and runtime_state.get("news_source") is None:
                runtime_state["news_source"] = "FINNHUB"

        except Exception as finnhub_error:
            logger.warning("Finnhub news fetch failed; attempting RSS fallback: %s", finnhub_error)
            # If this was the initial attempt (no prior preference), and
            # Finnhub failed, mark RSS as the sticky runtime preference so
            # we do not later flip to Finnhub mid-run.
            if runtime_state.get("news_source") is None:
                runtime_state["news_source"] = "RSS"
            try:
                news_raw = await asyncio.to_thread(_fetch_recent_rss_news, NEWS_HEADLINE_LIMIT)
                # Emit the single sticky RSS info line (or skip if already
                # announced) to indicate we've fallen back and will remain on
                # RSS for this process.
                if not runtime_state.get("news_source_announced"):
                    logger.info(
                        "Using RSS headlines (sticky preference). headlines=%s",
                        len(news_raw),
                    )
                    runtime_state["news_source_announced"] = True
            except Exception as rss_error:
                await send_telegram_error(
                    app,
                    "Finnhub API / RSS fallback",
                    f"Finnhub error: {finnhub_error}; RSS fallback error: {rss_error}",
                )
                return news_txt, news_raw, news_sentiment, news_llm_sentiment, sentiment_snapshot

    headlines = []
    for item in news_raw:
        headline = item.get('headline', '').strip()
        if not headline:
            continue
        headlines.append(headline)
        raw_timestamp = item.get('datetime')
        if raw_timestamp:
            try:
                dt_str = datetime.fromtimestamp(raw_timestamp).strftime('%Y-%m-%d %H:%M')
            except Exception:
                dt_str = str(raw_timestamp)
        else:
            dt_str = 'UNKNOWN'
        news_txt += f"[{dt_str}] - {headline}\n"

    news_sentiment, news_llm_sentiment = await analyze_news_sentiment_async(
        headlines,
        news_items=news_raw,
    )
    sentiment_snapshot = parse_sentiment_score(
        news_sentiment, news_llm_sentiment, news_raw,
    )

    return news_txt, news_raw, news_sentiment, news_llm_sentiment, sentiment_snapshot


def _build_scalp_advisory(is_open, ledger, decision_context, quote_snapshot=None):
    """Return a deterministic scalp advisory that the LLM can consume."""
    decision_context = decision_context or {}
    rule_inputs = decision_context.get("rule_inputs") or {}
    market_regime = str(rule_inputs.get("market_regime", "NORMAL")).upper()
    if market_regime != MARKET_REGIME_VOLATILE:
        return None

    if not is_open:
        managed_positions = {
            lot["id"]: {
                "action": "HOLD",
                "sl": coerce_float(lot.get("sl", 0.0), 0.0),
                "tp": coerce_float(lot.get("tp", 0.0), 0.0),
                "expectation": "",
            }
            for lot in ledger or []
        }
        return {
            "new_trade_decision": "HOLD",
            "new_trade_sl": 0.0,
            "new_trade_tp": 0.0,
            "manage_open_positions": managed_positions,
            "reason": "Volatile scalp advisory is armed, but the market is closed.",
            "detailed_reasoning": (
                "The 1-minute regime is VOLATILE, but the exchange is closed. "
                "The LLM still receives this scalp advisory as context and should keep the cycle in HOLD mode."
            ),
            "execution_mode": "SCALP_ADVISORY",
            "llm_bypassed": False,
            "scalp_quote_spread": 0.0,
            "scalp_spread_threshold": 0.0,
        }

    scalp_payload = execute_scalp_strategy(
        rule_inputs,
        decision_context.get("entry_rule_snapshot") or {},
        ledger,
        decision_context.get("lot_management_snapshots") or {},
        quote_snapshot=quote_snapshot,
        signal_score_state=decision_context.get("signal_score_state"),
    )
    scalp_payload = dict(scalp_payload or {})
    scalp_payload["execution_mode"] = "SCALP_ADVISORY"
    scalp_payload["llm_bypassed"] = False
    return scalp_payload


async def route_trade_decision(app, lot_mark_price, tech, news_txt, news_raw,
                               news_sentiment, news_llm_sentiment, is_open,
                               ledger, decision_context):
    """Route every cycle through the LLM, adding scalp context when volatile."""
    decision_context = dict(decision_context or {})
    rule_inputs = decision_context.get("rule_inputs") or {}
    market_regime = str(rule_inputs.get("market_regime", "NORMAL")).upper()

    if market_regime == MARKET_REGIME_VOLATILE:
        quote_snapshot = None
        if is_open:
            quote_snapshot = await get_latest_quote_snapshot(config_manager.TARGET_SYMBOL)
        decision_context["scalp_advisory"] = _build_scalp_advisory(
            is_open,
            ledger,
            decision_context,
            quote_snapshot=quote_snapshot,
        )

    return await get_ai_decision(
        app, lot_mark_price, tech, news_txt, news_raw,
        news_sentiment, news_llm_sentiment,
        is_open, ledger, decision_context,
    )


async def _notify_scalp_execution(app, order, fallback_price, ai_payload, atr_value):
    """Send the concise side-aware scalp alert after the order is accepted."""
    fill_price = await get_order_fill_price(order, fallback_price=fallback_price)
    await send_scalp_execution_alert(
        app,
        side=ai_payload.get("new_trade_decision", "BUY"),
        fill_price=fill_price if fill_price > 0 else fallback_price,
        sl=ai_payload.get("new_trade_sl", 0.0),
        tp=ai_payload.get("new_trade_tp", 0.0),
        atr_value=atr_value,
        spread=ai_payload.get("scalp_quote_spread", 0.0),
        regime_reason=ai_payload.get("reason", ""),
    )

async def get_market_data(app):
    """Fetch technicals plus sentiment for every cycle, including volatile ones."""
    price, tech, rule_inputs = await _fetch_technical_market_data(app)

    news_txt, news_raw, news_sentiment, news_llm_sentiment, sentiment_snapshot = await _fetch_sentiment_market_data(app)
    # Apply the shared sentiment-vs-VWAP guard once both technical and news
    # context exist so summaries and decision logic see the same effective view.
    sentiment_snapshot = apply_sentiment_technical_guard(sentiment_snapshot, rule_inputs)

    return (
        price, tech, rule_inputs, news_txt, news_raw,
        news_sentiment, news_llm_sentiment, sentiment_snapshot,
    )

# ------------------------------------------------------------------ #
#  Main trading loop
# ------------------------------------------------------------------ #

async def trading_loop(app):
    """Core async loop: gather data → decide → execute → report."""
    TARGET_SYMBOL = config_manager.TARGET_SYMBOL
    bot_state = config_manager.bot_state

    # Main loop sequence (high level):
    # 1) Check pause state; 2) fetch market data and sentiment;
    # 3) refresh broker/ledger snapshot; 4) run deterministic rules;
    # 5) call LLM / scalp router; 6) submit orders and sync protections;
    # 7) persist ledger and send Telegram summary.

    state_msg = "PAUSED" if bot_state.get("is_paused") else "ACTIVE"
    await app.bot.send_message(
        chat_id=MY_ID,
        text=(
            f"⚙️ <b>Trading Hub Online</b>\n"
            f"Status: {escape_telegram_html(state_msg)}\n"
            f"Engine: {escape_telegram_html(bot_state['llm_engine'].upper())}"
        ),
        parse_mode='HTML',
    )

    while True:
        try:
            # Headless UI close detection: when running in headless mode the
            # chat window runs in a separate thread and exposes a
            # `_closed` threading.Event. If the admin closes the local UI we
            # should terminate the trading loop so the process exits fully
            # instead of continuing to run headless background tasks.
            try:
                chat_window = getattr(app, "_chat_window", None)
                closed_event = getattr(chat_window, "_closed", None)
                if closed_event is not None and closed_event.is_set():
                    try:
                        if getattr(app, "bot", None):
                            await app.bot.send_message(
                                chat_id=MY_ID,
                                text="Headless chat window closed; shutting down trading engine.",
                            )
                    except Exception:
                        pass
                    return
            except Exception:
                # Non-fatal: failure to inspect the chat window should not
                # stop normal trading behaviour.
                pass

            if bot_state.get("is_paused", False):
                await asyncio.sleep(5)
                continue

            clock = await asyncio.to_thread(trading_client.get_clock)
            is_open = clock.is_open

            (price, tech, rule_inputs, news_txt, news_raw,
             news_sentiment, news_llm_sentiment,
             sentiment_snapshot) = await get_market_data(app)

            if not price or not rule_inputs:
                await asyncio.sleep(bot_state["research_frequency"])
                continue

            atr_value = coerce_float(rule_inputs.get("atr", 0.0), 0.0)
            roll_date_active = sentiment_snapshot.get("roll_date_active", False)
            _set_runtime_market_snapshot(price, atr_value, rule_inputs=rule_inputs)

            _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                TARGET_SYMBOL, price, force_broker_ledger=True,
            )
            lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, price)
            # Fetch latest bid/ask quote so SL/TP normalization can use executable
            # close-side prices (bid for BUY exits, ask for SELL exits) when
            # available. This ensures stop calculations consult the actual
            # close-side price rather than an undifferentiated mid/close.
            quote_snapshot = await get_latest_quote_snapshot(TARGET_SYMBOL)
            order_state = _classify_open_orders(open_orders, ledger)
            has_open_orders = order_state["has_blocking_orders"]
            open_orders_summary = order_state["blocking_summary"]
            initial_lot_levels = {
                lot['id']: {
                    'sl': round(coerce_float(lot.get('sl', 0.0), 0.0), 4),
                    'tp': round(coerce_float(lot.get('tp', 0.0), 0.0), 4),
                }
                for lot in ledger
            }
            closed_lot_ids = set()
            action_logs = []
            report_reasons = []
            cycle_realized_profit = 0.0
            executed_close_count = 0
            executed_buy_count = 0
            executed_short_count = 0
            has_management_actions = False
            ledger_risk_updated = False
            submission_blocked = False
            pnl_sanity_blocked = False
            submitted_close_count = 0
            submitted_buy_count = 0
            submitted_short_count = 0

            # -- Normalise risk levels on every lot --
            def _resolve_reference_price_for_lot(lot_side, market_mark, quote):
                """Return executable reference price for SL/TP math.

                For BUY lots the executable close-side (sell) price is the bid;
                for SELL lots the executable close-side (buy) price is the ask.
                Fall back to the provided market mark when no quote is available.
                """
                market_mark = coerce_float(market_mark, 0.0)
                quote = quote or {}
                bid = coerce_float(quote.get('bid_price', 0.0), 0.0)
                ask = coerce_float(quote.get('ask_price', 0.0), 0.0)
                side_up = str(lot_side).upper()
                if side_up == 'BUY' and bid > 0:
                    return bid
                if side_up == 'SELL' and ask > 0:
                    return ask
                return market_mark if market_mark > 0 else 0.0

            for lot in ledger:
                side = lot.get('side', 'BUY')
                reference_price = _resolve_reference_price_for_lot(side, lot_mark_price, quote_snapshot) or float(lot.get('entry', 0.0))
                normalized_sl, normalized_tp = normalize_risk_levels(
                    lot.get('sl', 0.0), lot.get('tp', 0.0),
                    reference_price, atr_value, side, roll_date_active,
                )
                if normalized_sl != lot.get('sl') or normalized_tp != lot.get('tp'):
                    lot['sl'], lot['tp'] = normalized_sl, normalized_tp
                    ledger_risk_updated = True

            decision_context = await build_cycle_decision_context(
                ledger, lot_mark_price, rule_inputs, sentiment_snapshot, broker_position_snapshot,
            )
            pnl_sanity_blocked = _apply_pnl_sanity_guard(
                decision_context, action_logs, report_reasons,
            )
            if decision_context.get("peak_state_changed"):
                ledger_risk_updated = True

            if ledger_risk_updated:
                await _save_shared_ledger()

            if not has_open_orders and ledger:
                broker_protection_result = await sync_ledger_broker_protection(
                    ledger,
                    lot_mark_price,
                )
                if broker_protection_result["action_logs"]:
                    action_logs.extend(broker_protection_result["action_logs"])
                if broker_protection_result["ledger_changed"]:
                    await _save_shared_ledger()
                if broker_protection_result["broker_changed"]:
                    _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                        TARGET_SYMBOL,
                        lot_mark_price,
                    )
                    lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                order_state = _classify_open_orders(open_orders, ledger)
                has_open_orders = order_state["has_blocking_orders"]
                open_orders_summary = order_state["blocking_summary"]

            # -- Pending-order guard --
            if has_open_orders:
                action_logs.append(
                    f"⏳ Pending order on {TARGET_SYMBOL}; skipping new submissions "
                    f"until it settles. {open_orders_summary}".strip()
                )

            elif is_open and bot_state["is_trading"] and not pnl_sanity_blocked:
                # --- SL / TP execution ---
                for lot in ledger:
                    if lot_has_broker_protection(lot):
                        continue
                    sl_hit, tp_hit = evaluate_exit_levels(lot, lot_mark_price)
                    if sl_hit or tp_hit:
                        order = await safe_submit_order(
                            app,
                            _get_trading_requests_module().MarketOrderRequest(
                                symbol=TARGET_SYMBOL,
                                qty=get_lot_broker_volume(lot),
                                side=get_exit_order_side(lot),
                                time_in_force=_get_trading_enums_module().TimeInForce.GTC,
                                position_id=get_lot_position_ticket(lot),
                            ),
                            TARGET_SYMBOL, lot_mark_price,
                            context="SL/TP Execution",
                        )
                        if order:
                            event = "🛑 SL" if sl_hit else "🎯 TP"
                            fill_price = await get_order_fill_price(order)
                            submitted_close_count += 1
                            closed_lot_ids.add(lot['id'])
                            realized_details = _get_realized_close_details(lot, fill_price)
                            if realized_details is None:
                                action_logs.append(
                                    f"{event} CLOSE lot {lot['id']} submitted | awaiting broker fill confirmation."
                                )
                                report_reasons.append(
                                    f"{event} close {lot['id']} submitted | awaiting broker fill confirmation."
                                )
                            else:
                                realized_profit = realized_details["net_profit_value"]
                                realized_profit_pct = realized_details["net_profit_pct"]
                                cycle_realized_profit += realized_profit
                                fee_note = ""
                                if realized_details["estimated_exit_fees"] > 0:
                                    fee_note = f" | est. fees ${realized_details['estimated_exit_fees']:.2f}"
                                action_logs.append(format_lot_action_message(
                                    lot,
                                    action_label="CLOSE",
                                    pnl_value=realized_profit,
                                    pnl_pct=realized_profit_pct,
                                    fill_price=fill_price,
                                    realized=True,
                                    note=f"{event} close submitted{fee_note}",
                                ))
                                report_reasons.append(
                                    f"{event} close {lot['id']} @ ${fill_price:.2f} "
                                    f"{format_profit_label(realized_profit)}{fee_note}"
                                )
                        else:
                            action_logs.append(
                                f"⚠️ Close rejected for lot {lot['id']}; "
                                "broker state reloaded from MetaTrader5."
                            )
                            submission_blocked = True
                            break

                if submitted_close_count > 0 or submission_blocked:
                    _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                        TARGET_SYMBOL, lot_mark_price,
                    )
                    lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                    order_state = _classify_open_orders(open_orders, ledger)
                    has_open_orders = order_state["has_blocking_orders"]
                    open_orders_summary = order_state["blocking_summary"]
                    decision_context = await build_cycle_decision_context(
                        ledger, lot_mark_price, rule_inputs, sentiment_snapshot, broker_position_snapshot,
                    )
                    pnl_sanity_blocked = _apply_pnl_sanity_guard(
                        decision_context, action_logs, report_reasons,
                    )
                    if decision_context.get("peak_state_changed"):
                        await _save_shared_ledger()
                    log_text = "\n".join(action_logs)
                    await app.bot.send_message(chat_id=MY_ID, text=log_text)
                    action_logs.clear()

                # --- Rule-based closes ---
                if not has_open_orders and not submission_blocked and not pnl_sanity_blocked:
                    decision_context = await build_cycle_decision_context(
                        ledger, lot_mark_price, rule_inputs, sentiment_snapshot, broker_position_snapshot,
                    )
                    pnl_sanity_blocked = _apply_pnl_sanity_guard(
                        decision_context, action_logs, report_reasons,
                    )
                    if decision_context.get("peak_state_changed"):
                        await _save_shared_ledger()

                    for lot in ledger:
                        lot_snapshot = decision_context["lot_management_snapshots"].get(
                            lot['id'], {},
                        )
                        if lot_snapshot.get("recommended_action") == "CLOSE":
                            cancel_result = await cancel_lot_broker_protection(lot)
                            if cancel_result["ledger_changed"]:
                                await _save_shared_ledger()
                            if cancel_result.get("cancel_pending"):
                                action_logs.append(
                                    f"⏳ {lot['id']} close deferred: waiting for broker protection to clear."
                                )
                                continue
                            if cancel_result.get("error"):
                                action_logs.append(
                                    f"⚠️ Broker protection cancel failed for lot {lot['id']}: {cancel_result['error']}"
                                )
                                continue
                            reason = lot_snapshot.get("recommended_reason", "Rule-based close")
                            is_profit_lock = lot_snapshot.get("pnl", 0.0) > 0 and (
                                "profit" in reason.lower()
                                or "gain" in reason.lower()
                                or "hard reversal" in reason.lower()
                            )
                            context_label = "Profit Lock" if is_profit_lock else "Rule Close"
                            order = await safe_submit_order(
                                app,
                                _get_trading_requests_module().MarketOrderRequest(
                                    symbol=TARGET_SYMBOL,
                                    qty=get_lot_broker_volume(lot),
                                    side=get_exit_order_side(lot),
                                    time_in_force=_get_trading_enums_module().TimeInForce.GTC,
                                    position_id=get_lot_position_ticket(lot),
                                ),
                                TARGET_SYMBOL, lot_mark_price,
                                context=context_label,
                            )
                            if order:
                                fill_price = await get_order_fill_price(order)
                                submitted_close_count += 1
                                closed_lot_ids.add(lot['id'])
                                realized_details = _get_realized_close_details(lot, fill_price)
                                if realized_details is None:
                                    action_logs.append(
                                        f"{context_label} CLOSE lot {lot['id']} submitted | awaiting broker fill confirmation."
                                    )
                                    report_reasons.append(
                                        f"{context_label} close {lot['id']} submitted | awaiting broker fill confirmation."
                                    )
                                else:
                                    realized_profit = realized_details["net_profit_value"]
                                    realized_profit_pct = realized_details["net_profit_pct"]
                                    cycle_realized_profit += realized_profit
                                    log_icon = "💰" if is_profit_lock else "⚠️"
                                    fee_note = ""
                                    if realized_details["estimated_exit_fees"] > 0:
                                        fee_note = f" | est. fees ${realized_details['estimated_exit_fees']:.2f}"
                                    action_logs.append(format_lot_action_message(
                                        lot,
                                        action_label="CLOSE",
                                        pnl_value=realized_profit,
                                        pnl_pct=realized_profit_pct,
                                        fill_price=fill_price,
                                        realized=True,
                                        note=f"{log_icon} {context_label} | {reason}{fee_note}",
                                    ))
                                    report_reasons.append(
                                        f"{context_label} close {lot['id']} @ ${fill_price:.2f} "
                                        f"{format_profit_label(realized_profit)}{fee_note} | {reason}"
                                    )
                            else:
                                action_logs.append(
                                    f"⚠️ Rule close rejected for lot {lot['id']}; "
                                    "broker state reloaded from MetaTrader5."
                                )
                                submission_blocked = True
                                break

                    if submitted_close_count > 0 or submission_blocked:
                        _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                            TARGET_SYMBOL, lot_mark_price,
                        )
                        lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                        order_state = _classify_open_orders(open_orders, ledger)
                        has_open_orders = order_state["has_blocking_orders"]
                        open_orders_summary = order_state["blocking_summary"]
                        decision_context = await build_cycle_decision_context(
                            ledger, lot_mark_price, rule_inputs, sentiment_snapshot, broker_position_snapshot,
                        )
                        pnl_sanity_blocked = _apply_pnl_sanity_guard(
                            decision_context, action_logs, report_reasons,
                        )
                        if decision_context.get("peak_state_changed"):
                            await _save_shared_ledger()
                        log_text = "\n".join(action_logs)
                        await app.bot.send_message(chat_id=MY_ID, text=log_text)
                        action_logs.clear()

                # --- Trailing risk ---
                if not has_open_orders and not submission_blocked and not pnl_sanity_blocked:
                    trailing_risk_updated = False
                    decision_context = await build_cycle_decision_context(
                        ledger, lot_mark_price, rule_inputs, sentiment_snapshot, broker_position_snapshot,
                    )
                    pnl_sanity_blocked = _apply_pnl_sanity_guard(
                        decision_context, action_logs, report_reasons,
                    )
                    for lot in ledger:
                        lot_snapshot = decision_context["lot_management_snapshots"].get(
                            lot['id'], {},
                        )
                        if (lot_snapshot.get("recommended_action") == "HOLD"
                                and lot_snapshot.get("trail_sl") is not None):
                            new_sl, new_tp = normalize_risk_levels(
                                lot_snapshot.get('trail_sl', lot['sl']),
                                (lot_snapshot.get('trail_tp', lot['tp'])
                                 if lot_snapshot.get('trail_tp') is not None
                                 else lot['tp']),
                                lot_mark_price, atr_value,
                                lot.get('side', 'BUY'), roll_date_active,
                            )
                            if new_sl != lot['sl'] or new_tp != lot['tp']:
                                lot['sl'], lot['tp'] = new_sl, new_tp
                                ledger_risk_updated = True
                                trailing_risk_updated = True
                                has_management_actions = True
                                action_logs.append(
                                    f"🔒 Trailing Risk Lot {lot['id']} -> "
                                    f"SL: ${new_sl:.2f} | TP: ${new_tp:.2f}"
                                )

                    if trailing_risk_updated:
                        await _save_shared_ledger()
                        broker_protection_result = await sync_ledger_broker_protection(
                            ledger,
                            lot_mark_price,
                        )
                        if broker_protection_result["action_logs"]:
                            action_logs.extend(broker_protection_result["action_logs"])
                        if broker_protection_result["ledger_changed"]:
                            await _save_shared_ledger()
                        if broker_protection_result["broker_changed"]:
                            _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                                TARGET_SYMBOL,
                                lot_mark_price,
                            )
                            lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                            order_state = _classify_open_orders(open_orders, ledger)
                            has_open_orders = order_state["has_blocking_orders"]
                            open_orders_summary = order_state["blocking_summary"]

            # -- Refresh context once more before AI call --
            if not has_open_orders and not submission_blocked and not pnl_sanity_blocked:
                decision_context = await build_cycle_decision_context(
                    ledger, lot_mark_price, rule_inputs, sentiment_snapshot, broker_position_snapshot,
                )
                pnl_sanity_blocked = _apply_pnl_sanity_guard(
                    decision_context, action_logs, report_reasons,
                )
                if decision_context.get("peak_state_changed"):
                    await _save_shared_ledger()

            # -- Trade decision (LLM or fast-path scalp router) --
            if has_open_orders:
                ai_payload = {
                    "new_trade_decision": "HOLD",
                    "manage_open_positions": {},
                    "reason": (
                        f"Pending broker order exists for {TARGET_SYMBOL}; "
                        "wait for fill/cancel before any new entry, exit, or reversal."
                    ),
                    "detailed_reasoning": (
                        f"Pending broker order exists for {TARGET_SYMBOL}, so this cycle cannot submit "
                        "another entry, exit, or reversal. The bot is holding until the broker state "
                        "settles and fresh position data arrives."
                    ),
                }
            elif pnl_sanity_blocked:
                pnl_warning = (
                    (decision_context.get("pnl_sanity") or {}).get("message")
                    or "PnL sanity check failed; order submissions are blocked until the ledger and broker realign."
                )
                ai_payload = {
                    "new_trade_decision": "HOLD",
                    "manage_open_positions": {},
                    "reason": pnl_warning,
                    "detailed_reasoning": pnl_warning,
                }
            elif submission_blocked:
                ai_payload = {
                    "new_trade_decision": "HOLD",
                    "manage_open_positions": {},
                    "reason": (
                        "A broker submission was rejected or resync is still in progress; "
                        "wait for the next cycle before any new action."
                    ),
                    "detailed_reasoning": (
                        "A broker submission was rejected or the local state was just resynchronised, "
                        "so this cycle cannot safely place another entry or exit."
                    ),
                }
            else:
                ai_payload = await route_trade_decision(
                    app,
                    lot_mark_price,
                    tech,
                    news_txt,
                    news_raw,
                    news_sentiment,
                    news_llm_sentiment,
                    is_open,
                    ledger,
                    decision_context,
                )

            overall_reason = ai_payload.get('reason', 'N/A')
            overall_detailed_reasoning = ai_payload.get('detailed_reasoning', overall_reason)
            new_trade_action = ai_payload.get('new_trade_decision', 'HOLD').upper()
            managed_lots = ai_payload.get('manage_open_positions', {})
            fast_path_trade = str(ai_payload.get('execution_mode', '')).upper().startswith('SCALP')
            entry_result = {
                "normalized_entry_sl": ai_payload.get('new_trade_sl', 0.0),
                "normalized_entry_tp": ai_payload.get('new_trade_tp', 0.0),
            }

            # -- Execute AI-managed lot actions + new entries --
            if (not has_open_orders and not submission_blocked and not pnl_sanity_blocked
                    and is_open and bot_state["is_trading"]):
                ai_risk_updated = False
                for lot_id, action_data in managed_lots.items():
                    lot = next((l for l in ledger if l['id'] == lot_id), None)
                    if lot:
                        has_management_actions = True
                        act = action_data.get('action', 'HOLD').upper()
                        if act == "CLOSE":
                            cancel_result = await cancel_lot_broker_protection(lot)
                            if cancel_result["ledger_changed"]:
                                await _save_shared_ledger()
                            if cancel_result.get("cancel_pending"):
                                action_logs.append(
                                    f"⏳ AI close deferred for {lot_id}: waiting for broker protection to clear."
                                )
                                continue
                            if cancel_result.get("error"):
                                action_logs.append(
                                    f"⚠️ Broker protection cancel failed for lot {lot_id}: {cancel_result['error']}"
                                )
                                continue
                            order = await safe_submit_order(
                                app,
                                _get_trading_requests_module().MarketOrderRequest(
                                    symbol=TARGET_SYMBOL,
                                    qty=get_lot_broker_volume(lot),
                                    side=get_exit_order_side(lot),
                                    time_in_force=_get_trading_enums_module().TimeInForce.GTC,
                                    position_id=get_lot_position_ticket(lot),
                                ),
                                TARGET_SYMBOL, lot_mark_price,
                                context="AI Close",
                            )
                            if order:
                                fill_price = await get_order_fill_price(order)
                                submitted_close_count += 1
                                closed_lot_ids.add(lot_id)
                                realized_details = _get_realized_close_details(lot, fill_price)
                                if realized_details is None:
                                    action_logs.append(
                                        f"AI CLOSE lot {lot_id} submitted | awaiting broker fill confirmation."
                                    )
                                    report_reasons.append(
                                        f"AI close {lot_id} submitted | awaiting broker fill confirmation."
                                    )
                                else:
                                    realized_profit = realized_details["net_profit_value"]
                                    realized_profit_pct = realized_details["net_profit_pct"]
                                    cycle_realized_profit += realized_profit
                                    fee_note = ""
                                    if realized_details["estimated_exit_fees"] > 0:
                                        fee_note = f" | est. fees ${realized_details['estimated_exit_fees']:.2f}"
                                    action_logs.append(format_lot_action_message(
                                        lot,
                                        action_label="CLOSE",
                                        pnl_value=realized_profit,
                                        pnl_pct=realized_profit_pct,
                                        fill_price=fill_price,
                                        realized=True,
                                        note=f"AI close submitted{fee_note}",
                                    ))
                                    report_reasons.append(
                                        f"AI close {lot_id} @ ${fill_price:.2f} "
                                        f"{format_profit_label(realized_profit)}{fee_note} | "
                                        f"{overall_reason}"
                                    )
                            else:
                                action_logs.append(
                                    f"⚠️ AI close rejected for {lot_id}; "
                                    "broker state reloaded from MetaTrader5."
                                )
                                submission_blocked = True
                                break
                        else:
                            ref_price = _resolve_reference_price_for_lot(lot.get('side', 'BUY'), lot_mark_price, quote_snapshot)
                            new_sl, new_tp = apply_lot_risk_levels(
                                lot,
                                action_data.get('sl', lot['sl']),
                                action_data.get('tp', lot['tp']),
                                ref_price, atr_value,
                                roll_date_active,
                            )
                            if new_sl != lot['sl'] or new_tp != lot['tp']:
                                lot['sl'], lot['tp'] = new_sl, new_tp
                                ai_risk_updated = True
                                ledger_risk_updated = True
                                action_logs.append(
                                    f"🔄 Risk Adjusted Lot {lot_id} -> "
                                    f"SL: ${new_sl:.2f} | TP: ${new_tp:.2f}"
                                )

                if ai_risk_updated:
                    await _save_shared_ledger()

                if submitted_close_count > 0 or submission_blocked:
                    _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                        TARGET_SYMBOL, lot_mark_price,
                    )
                    lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                    order_state = _classify_open_orders(open_orders, ledger)
                    has_open_orders = order_state["has_blocking_orders"]
                    open_orders_summary = order_state["blocking_summary"]
                elif ai_risk_updated:
                    broker_protection_result = await sync_ledger_broker_protection(
                        ledger,
                        lot_mark_price,
                    )
                    if broker_protection_result["action_logs"]:
                        action_logs.extend(broker_protection_result["action_logs"])
                    if broker_protection_result["ledger_changed"]:
                        await _save_shared_ledger()
                    if broker_protection_result["broker_changed"]:
                        _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                            TARGET_SYMBOL,
                            lot_mark_price,
                        )
                        lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                        order_state = _classify_open_orders(open_orders, ledger)
                        has_open_orders = order_state["has_blocking_orders"]
                        open_orders_summary = order_state["blocking_summary"]

                # -- New entry (BUY / SELL) --
                if (not has_open_orders and not submission_blocked and not pnl_sanity_blocked
                        and new_trade_action in {"BUY", "SELL"}):
                    entry_result = await _submit_new_entry_order(
                        app,
                        new_trade_action,
                        ledger,
                        lot_mark_price,
                        overall_reason,
                        decision_context.get("entry_rule_snapshot", {}),
                        submitted_close_count,
                        bot_state["max_positions"],
                        fast_path_trade=fast_path_trade,
                        entry_sl=ai_payload.get('new_trade_sl', 0.0),
                        entry_tp=ai_payload.get('new_trade_tp', 0.0),
                        atr_value=atr_value,
                        roll_date_active=roll_date_active,
                    )
                    submitted_buy_count += entry_result["submitted_buy_count"]
                    submitted_short_count += entry_result["submitted_short_count"]
                    action_logs.extend(entry_result["action_logs"])
                    report_reasons.extend(entry_result["report_reasons"])
                    submission_blocked = submission_blocked or entry_result["submission_blocked"]

                    if fast_path_trade and (submitted_buy_count > 0 or submitted_short_count > 0):
                        asyncio.create_task(
                            _notify_scalp_execution(
                                app,
                                entry_result["order"],
                                lot_mark_price,
                                ai_payload,
                                atr_value,
                            )
                        )

                if (submitted_buy_count > 0 or submitted_short_count > 0
                        or submission_blocked):
                    _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                        TARGET_SYMBOL, lot_mark_price,
                    )
                    lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                    order_state = _classify_open_orders(open_orders, ledger)
                    has_open_orders = order_state["has_blocking_orders"]
                    open_orders_summary = order_state["blocking_summary"]

                    entry_risk_updated = False
                    if (not submission_blocked and not pnl_sanity_blocked
                            and (submitted_buy_count > 0 or submitted_short_count > 0)):
                        for lot in ledger:
                            lot_side = str(lot.get('side', 'BUY')).upper()
                            if lot_side != new_trade_action:
                                continue
                            if (coerce_float(lot.get('sl', 0.0), 0.0) > 0
                                    and coerce_float(lot.get('tp', 0.0), 0.0) > 0):
                                continue

                            ref_price = _resolve_reference_price_for_lot(lot.get('side', 'BUY'), lot_mark_price, quote_snapshot)
                            entry_sl, entry_tp = apply_lot_risk_levels(
                                lot,
                                entry_result.get('normalized_entry_sl', ai_payload.get('new_trade_sl', 0.0)),
                                entry_result.get('normalized_entry_tp', ai_payload.get('new_trade_tp', 0.0)),
                                ref_price, atr_value, roll_date_active,
                            )
                            lot['sl'], lot['tp'] = entry_sl, entry_tp
                            ledger_risk_updated = True
                            entry_risk_updated = True
                            has_management_actions = True
                            action_logs.append(
                                f"🛡 Entry Risk Applied Lot {lot['id']} -> "
                                f"SL: ${entry_sl:.2f} | TP: ${entry_tp:.2f}"
                            )

                    if entry_risk_updated:
                        await _save_shared_ledger()
                        broker_protection_result = await sync_ledger_broker_protection(
                            ledger,
                            lot_mark_price,
                        )
                        if broker_protection_result["action_logs"]:
                            action_logs.extend(broker_protection_result["action_logs"])
                        if broker_protection_result["ledger_changed"]:
                            await _save_shared_ledger()
                        if broker_protection_result["broker_changed"]:
                            _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                                TARGET_SYMBOL,
                                lot_mark_price,
                            )
                            lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                            order_state = _classify_open_orders(open_orders, ledger)
                            has_open_orders = order_state["has_blocking_orders"]
                            open_orders_summary = order_state["blocking_summary"]

                # Apply any watchdog-suggested SL updates here. The watchdog
                # only writes `watchdog_suggested_sl`; the main loop is the
                # authoritative writer for the lot's `sl` value and for
                # prompting broker-side protective updates.
                watchdog_applied = False
                for lot in ledger:
                    suggested = lot.pop("watchdog_suggested_sl", None)
                    if suggested is None:
                        continue
                    # Compute normalized/ratted SL/TP using the deterministic
                    # risk normalization helper so we preserve ratchet rules.
                    ref_price = _resolve_reference_price_for_lot(lot.get('side', 'BUY'), lot_mark_price, quote_snapshot)
                    new_sl, new_tp = apply_lot_risk_levels(
                        lot,
                        suggested,
                        lot.get('tp', 0.0),
                        ref_price,
                        atr_value,
                        roll_date_active,
                    )
                    if new_sl != coerce_float(lot.get('sl', 0.0), 0.0) or new_tp != coerce_float(lot.get('tp', 0.0), 0.0):
                        lot['sl'], lot['tp'] = new_sl, new_tp
                        watchdog_applied = True
                        ledger_risk_updated = True
                        action_logs.append(
                            f"🛠 Watchdog suggestion applied Lot {lot.get('id', 'unknown')} -> SL: ${new_sl:.2f} | TP: ${new_tp:.2f}"
                        )

                if watchdog_applied:
                    await _save_shared_ledger()
                    broker_protection_result = await sync_ledger_broker_protection(
                        ledger,
                        lot_mark_price,
                    )
                    if broker_protection_result["action_logs"]:
                        action_logs.extend(broker_protection_result["action_logs"])
                    if broker_protection_result["ledger_changed"]:
                        await _save_shared_ledger()
                    if broker_protection_result["broker_changed"]:
                        _, ledger, open_orders, broker_position_snapshot = await _refresh_shared_broker_state(
                            TARGET_SYMBOL,
                            lot_mark_price,
                        )
                        lot_mark_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                        order_state = _classify_open_orders(open_orders, ledger)
                        has_open_orders = order_state["has_blocking_orders"]
                        open_orders_summary = order_state["blocking_summary"]

                await _save_shared_ledger()

                # -- Telegram summary --
                # Reporting policy:
                # - When `verbose` is True: always send the periodic update.
                # - When `verbose` is False: send update ONLY when the number
                #   of open lots changes since the last report for this
                #   runtime loop. The runtime state stores `last_report_pos_count`.
                runtime_state = _get_runtime_state()
                pos_count = len(ledger)
                last_report_pos = runtime_state.get("last_report_pos_count")

                should_send = False
                if bot_state.get("verbose"):
                    should_send = True
                else:
                    # If this is the first observed cycle, initialize the
                    # baseline without sending a message. Subsequent changes
                    # will trigger updates.
                    if last_report_pos is None:
                        runtime_state["last_report_pos_count"] = pos_count
                        should_send = False
                    elif pos_count != int(last_report_pos):
                        should_send = True

                if should_send:
                    try:
                        acc = await asyncio.to_thread(trading_client.get_account)
                        equity_str = f"${float(acc.equity):.2f}"
                    except Exception:
                        equity_str = "N/A"

                    # Compute today's realized P&L from the CSV report so the
                    # admin receives a compact daily summary alongside equity.
                    try:
                        daily_pnl_value = await get_daily_pnl()
                        daily_pnl_label = format_profit_label(daily_pnl_value)
                    except Exception:
                        daily_pnl_value = 0.0
                        daily_pnl_label = format_profit_label(0.0)

                    latest_summary_price = await get_latest_market_price(TARGET_SYMBOL, lot_mark_price)
                    lot_status_lines = []
                    for lot in ledger:
                        if lot['id'] in closed_lot_ids or lot['id'] not in initial_lot_levels:
                            continue
                        current_sl = round(coerce_float(lot.get('sl', 0.0), 0.0), 4)
                        current_tp = round(coerce_float(lot.get('tp', 0.0), 0.0), 4)
                        previous_levels = initial_lot_levels.get(lot['id'], {})
                        action_label = (
                            "UPDATE"
                            if current_sl != previous_levels.get('sl', current_sl)
                            or current_tp != previous_levels.get('tp', current_tp)
                            else "HOLD"
                        )
                        lot_pnl_snapshot = get_unrealized_pnl_snapshot(
                            lot, latest_summary_price, broker_position_snapshot,
                        )
                        # Pull the AI-provided expectation string for this lot
                        managed_entry = managed_lots.get(lot.get('id')) or managed_lots.get(str(lot.get('id')))
                        rec_action = (managed_entry.get('action') if isinstance(managed_entry, dict) else None)
                        expectation_text = None
                        if rec_action and str(rec_action).upper() == 'HOLD':
                            expectation_text = (managed_entry.get('expectation') if isinstance(managed_entry, dict) else None)

                        lot_status_lines.append(format_lot_action_message(
                            lot,
                            action_label=action_label,
                            pnl_value=lot_pnl_snapshot.get('pnl_value'),
                            pnl_pct=lot_pnl_snapshot.get('pnl_pct'),
                            market_price=lot_pnl_snapshot.get('market_price', latest_summary_price),
                            sl=lot.get('sl', 0.0),
                            tp=lot.get('tp', 0.0),
                            price_label="Broker Px",
                            pnl_label="Per-LOT Unrealized P&L",
                            note=(
                                f"EntryFill: ${coerce_float(lot_pnl_snapshot.get('entry_price', 0.0), 0.0):.2f}"
                            ),
                            expectation=expectation_text,
                        ))

                    actions_str = (
                        "\n".join(action_logs) if action_logs
                        else "No trades executed."
                    )
                    lot_status_str = (
                        "\n".join(lot_status_lines)
                        if lot_status_lines else "No open lots evaluated."
                    )
                    safe_actions = escape_telegram_html(actions_str)
                    safe_lot_status = escape_telegram_html(lot_status_str)
                    safe_tech = escape_telegram_html(
                        compact_technical_summary(rule_inputs=rule_inputs),
                    )
                    safe_sentiment = escape_telegram_html(
                        compact_sentiment_summary(
                            news_sentiment, news_llm_sentiment,
                            sentiment_snapshot=sentiment_snapshot,
                        ),
                    )
                    safe_open_orders = escape_telegram_html(
                        open_orders_summary if open_orders_summary else 'None',
                    )
                    safe_equity = escape_telegram_html(equity_str)
                    reasoning_block = format_reasoning_message(
                        overall_reason,
                        overall_detailed_reasoning,
                    )

                    pos_count = len(ledger)

                    # Deduplicate and present action logs compactly (short one-line entries)
                    unique_actions = list(dict.fromkeys(action_logs)) if action_logs else []
                    actions_block = ""
                    if unique_actions:
                        # Keep only the first line of each action and truncate for brevity.
                        safe_actions_lines = []
                        for a in unique_actions:
                            one_line = str(a).splitlines()[0].strip()
                            if len(one_line) > 120:
                                one_line = one_line[:117] + "..."
                            safe_actions_lines.append(escape_telegram_html(f"• {one_line}"))
                        actions_block = f"📣 <b>Actions</b>:\n" + "\n".join(safe_actions_lines) + "\n\n"

                    # Suppress repeated SL/TP in lot-eval when the same lot appears in actions
                    # and convert each lot evaluation to a compact single-line summary.
                    deduped_lot_lines = []
                    for idx, line in enumerate((lot_status_lines or [])):
                        # Use the compact lot summary for status reports so multiple
                        # lots remain readable in the Telegram update.
                        lot = ledger[idx] if idx < len(ledger) else None
                        if lot:
                            # The lot_pnl_snapshot used originally was assembled in the
                            # loop above; attempt to reuse that snapshot by recomputing
                            # a minimal snapshot here via get_unrealized_pnl_snapshot
                            try:
                                lot_pnl_snapshot = get_unrealized_pnl_snapshot(
                                    lot,
                                    latest_summary_price,
                                    broker_position_snapshot,
                                )
                                short_line = format_compact_lot_summary(lot, lot_pnl_snapshot)
                            except Exception:
                                short_line = str(line).splitlines()[0]
                        else:
                            short_line = str(line).splitlines()[0]
                        # If the lot id appears in actions, don't duplicate SL/TP details
                        m = re.search(r"Lot\s+([^\s]+)", line)
                        if m and any(str(m.group(1)) in a for a in unique_actions):
                            # already reported via Actions; keep the compact line only
                            pass
                        deduped_lot_lines.append(short_line)

                    safe_deduped_lot_status = "\n".join(escape_telegram_html(l) for l in deduped_lot_lines) if deduped_lot_lines else "No open lots evaluated."

                    # Build compact Telegram HTML message with monospace blocks for lists
                    safe_daily_pnl = escape_telegram_html(daily_pnl_label)
                    msg = (
                        f"📊 <b>Update</b> | Price: ${latest_summary_price:.2f}\n"
                        f"💰 <b>Equity:</b> {safe_equity} | <b>Daily:</b> {safe_daily_pnl} | <b>Pos:</b> {pos_count}/{bot_state['max_positions']}\n"
                        f"📌 <b>Open Orders:</b> {safe_open_orders}\n\n"
                        f"{actions_block}"
                        f"📍 <b>Lot Eval</b>:\n{safe_deduped_lot_status}\n\n"
                        f"🧠 <b>Math:</b> {safe_tech}\n"
                        f"📰 <b>Sentiment:</b> {safe_sentiment}\n\n"
                        f"{reasoning_block}"
                    )
                    await app.bot.send_message(
                        chat_id=MY_ID, text=msg, parse_mode='HTML',
                    )
                    # Record the last reported position count after sending
                    try:
                        runtime_state["last_report_pos_count"] = pos_count
                    except Exception:
                        pass

                elif not is_open and bot_state["verbose"] and not should_send:
                    # If verbose is True but a full update was not sent above
                    # (e.g. no ledger lines to display), allow a lightweight
                    # research message. When verbose is False this branch is
                    # skipped because `should_send` covers the change-only rule.
                    await app.bot.send_message(
                        chat_id=MY_ID,
                        text=(
                            f"🌙 <b>Research</b>\n"
                            f"{format_reasoning_message(overall_reason, overall_detailed_reasoning)}"
                        ),
                        parse_mode='HTML',
                    )

            # -- Report logging --
            if pnl_sanity_blocked:
                report_decision = "PNL SAFETY HOLD"
            elif fast_path_trade and submitted_buy_count > 0:
                report_decision = "SCALP BUY SUBMIT"
            elif fast_path_trade and submitted_short_count > 0:
                report_decision = "SCALP SELL SUBMIT"
            elif submitted_close_count > 0 and submitted_buy_count > 0:
                report_decision = f"CLOSE SUBMIT ({submitted_close_count}) & BUY SUBMIT"
            elif submitted_close_count > 0 and submitted_short_count > 0:
                report_decision = f"CLOSE SUBMIT ({submitted_close_count}) & SHORT SUBMIT"
            elif submitted_close_count > 0:
                report_decision = f"CLOSE SUBMIT ({submitted_close_count})"
            elif submitted_short_count > 0 and submitted_buy_count > 0:
                report_decision = "BUY SUBMIT & SHORT SUBMIT"
            elif submitted_buy_count > 0:
                report_decision = "BUY SUBMIT"
            elif submitted_short_count > 0:
                report_decision = "SHORT SUBMIT"
            elif has_management_actions:
                report_decision = "MANAGE/HOLD"
            else:
                report_decision = "HOLD"

            report_reason = (
                " | ".join(report_reasons) if report_reasons else overall_detailed_reasoning
            )
            schedule_trade_report(
                report_decision, price, report_reason,
                "OPEN" if is_open else "CLOSED", cycle_realized_profit,
            )

            await asyncio.sleep(
                bot_state["frequency"] if is_open
                else bot_state["research_frequency"]
            )
        except Exception as e:
            await send_telegram_error(app, "Main Loop", str(e))
            await asyncio.sleep(60)
