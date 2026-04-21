"""
decision_maker — Core trading rules, lot management, and signal scorecard.

Responsibilities
~~~~~~~~~~~~~~~~
* Lot-level calculations: profit, qty, exit-level checks.
* Peak-profit tracking and force-close logic.
* Signal scorecard (aggregate bullish/bearish vote count).
* Entry-filter snapshot (hard blocks, soft warnings, vote thresholds).
* Deterministic enforcement of scorecard-driven entries/exits.
* History-stats extraction from trade-report text.
* Compact summary formatting for Telegram messages.
* ATR-based risk-level computation (SL/TP defaults, normalisation).
* ``build_cycle_decision_context`` — gathers everything the LLM prompt
  and the deterministic trading loop need each cycle.

Dependencies: ``config_manager``, ``utilities``, ``logger``.
"""

import re
import json
import math
import asyncio
from datetime import datetime

from src.mt5_broker import OrderSide

from src import config_manager
from src.config_manager import (
    ADX_MICRO_TREND_THRESHOLD,
    ADX_CONFIRMED_TREND_THRESHOLD,
    ADX_ENTRY_THRESHOLD,
    ENTRY_VOTE_THRESHOLD,
    OVERTRADE_SAME_DIR_LIMIT,
    MIN_OPPOSING_LOSS_PCT_TO_CLOSE,
    MIN_PROFIT_PCT_TO_TAKE,
    MIN_NET_PROFIT_BUFFER_PCT,
    MIN_NET_PROFIT_BUFFER_PER_SHARE,
    SEC_FEE_RATE,
    FINRA_TAF_PER_SHARE,
    FINRA_TAF_MAX,
)
from src.utilities import coerce_float
from src.logger import logger, get_daily_history
from src.technical_analysis import (
    classify_rsi_state,
    classify_stochastic_state,
    MARKET_REGIME_NORMAL,
    MARKET_REGIME_RANGING,
    MARKET_REGIME_VOLATILE,
)


CATASTROPHIC_LOSS_CLOSE_PCT = 1.25
WEIGHTED_SIGNAL_EDGE = 1.0
STRONG_SIGNAL_EDGE = 2.0
REVERSAL_SETUP_CONFIRMATIONS = 3
PNL_SANITY_ABS_TOLERANCE = 0.02
PNL_SANITY_PER_SHARE_TOLERANCE = 0.0001
SCALP_RSI_ENTRY_THRESHOLD = 30.0
SCALP_RSI_SELL_ENTRY_THRESHOLD = 70.0
SCALP_TP_ATR_MULTIPLIER = 1.5
SCALP_SL_ATR_MULTIPLIER = 1.0
SCALP_MAX_SPREAD_PCT = 0.12
SCALP_MAX_SPREAD_ATR_FRACTION = 0.35


class PnlSanityCheckError(RuntimeError):
    """Raised when lot-level unrealized P&L diverges from the broker position P&L."""


def short_entries_enabled_by_config():
    """Return True when configuration allows opening new short positions."""
    # If the runtime flag is explicitly present in `bot_state`, use it as the
    # authoritative toggle. Otherwise fall back to static module-level feature
    # flags for backward compatibility/testing.
    if "enable_shorts" in config_manager.bot_state:
        return bool(config_manager.bot_state.get("enable_shorts", False))
    # Fall back to the single static feature flag `ENABLE_SHORTS` when the
    # runtime `bot_state['enable_shorts']` key is not present (backwards
    # compatibility for tests and older deployments).
    return bool(getattr(config_manager, "ENABLE_SHORTS", False))


def get_short_entry_status(entry_rule_snapshot=None, check_broker=False):
    """Return current short-entry availability and the authoritative reason."""
    if isinstance(entry_rule_snapshot, dict) and "short_entries_available" in entry_rule_snapshot:
        reason = str(
            entry_rule_snapshot.get(
                "short_entries_status_reason",
                "Short-entry status unavailable.",
            )
        ).strip() or "Short-entry status unavailable."
        return {
            "config_enabled": bool(entry_rule_snapshot.get("short_entries_config_enabled", False)),
            "broker_shortable": entry_rule_snapshot.get("short_entries_broker_shortable"),
            "available": bool(entry_rule_snapshot.get("short_entries_available", False)),
            "reason": reason,
        }

    config_enabled = short_entries_enabled_by_config()
    if not config_enabled:
        return {
            "config_enabled": False,
            "broker_shortable": None,
            "available": False,
            "reason": "Short entries are disabled by configuration.",
        }

    if not check_broker:
        return {
            "config_enabled": True,
            "broker_shortable": None,
            "available": True,
            "reason": "Short entries are enabled by configuration.",
        }

    try:
        from src import mt5_trader as broker_trader

        broker_shortable = bool(broker_trader.is_shortable_symbol())
    except Exception:
        return {
            "config_enabled": True,
            "broker_shortable": False,
            "available": False,
            "reason": "Broker shortability check failed for new short entries.",
        }

    if broker_shortable:
        reason = "Broker confirms the symbol is borrowable for new short entries."
    else:
        reason = "Broker reports the symbol is not borrowable for new short entries."
    return {
        "config_enabled": True,
        "broker_shortable": broker_shortable,
        "available": broker_shortable,
        "reason": reason,
    }


def _get_directional_filters(rule_inputs):
    """Return shared range and HTF gates for directional entries."""
    market_regime = str(rule_inputs.get("market_regime", MARKET_REGIME_NORMAL)).upper()
    adx_value = coerce_float(rule_inputs.get("adx", 0.0), 0.0)
    range_filter_active = (
        bool(rule_inputs.get("ranging_filter_active", False))
        or market_regime == MARKET_REGIME_RANGING
        or adx_value < ADX_CONFIRMED_TREND_THRESHOLD
    )
    range_filter_reason = str(rule_inputs.get("market_regime_reason", "")).strip()
    if not range_filter_reason and range_filter_active:
        range_filter_reason = (
            f"ADX {adx_value:.1f} is below {ADX_CONFIRMED_TREND_THRESHOLD:.0f}; "
            "treat the market as choppy/ranging and suppress fresh directional entries."
        )

    htf = rule_inputs.get("htf") or {}
    htf_ema_signal = str(htf.get("ema_signal", "NEUTRAL")).upper()
    htf_macd_signal = str(htf.get("macd_signal", "NEUTRAL")).upper()
    buy_htf_aligned = htf_ema_signal == "BULLISH"
    sell_htf_aligned = htf_ema_signal == "BEARISH"
    buy_signal_reason = (
        range_filter_reason
        if range_filter_active
        else f"15-minute EMA is {htf_ema_signal}; BUY entries require BULLISH HTF EMA alignment."
    )
    sell_signal_reason = (
        range_filter_reason
        if range_filter_active
        else f"15-minute EMA is {htf_ema_signal}; SELL entries require BEARISH HTF EMA alignment."
    )

    return {
        "market_regime": market_regime,
        "range_filter_active": range_filter_active,
        "range_filter_reason": range_filter_reason,
        "htf_ema_signal": htf_ema_signal,
        "htf_macd_signal": htf_macd_signal,
        "buy_htf_aligned": buy_htf_aligned,
        "sell_htf_aligned": sell_htf_aligned,
        "buy_signal_allowed": (not range_filter_active) and buy_htf_aligned,
        "sell_signal_allowed": (not range_filter_active) and sell_htf_aligned,
        "buy_signal_reason": buy_signal_reason,
        "sell_signal_reason": sell_signal_reason,
    }


def _normalize_sentiment_direction(raw_value, default="NEUTRAL"):
    """Return one normalized sentiment direction label."""
    normalized_value = str(raw_value or default).upper().strip()
    if "BULLISH" in normalized_value or normalized_value == "BUY":
        return "BULLISH"
    if "BEARISH" in normalized_value or normalized_value == "SELL":
        return "BEARISH"
    return "NEUTRAL"


def apply_sentiment_technical_guard(sentiment_snapshot, rule_inputs=None):
    """Return a sentiment snapshot copy with VWAP-conflict guard fields.

    Raw sentiment parsing stays technical-agnostic. Once the decision layer has
    the current price-vs-VWAP context, it annotates the snapshot with a shared
    guard so contradictory sentiment cannot force a fresh counter-VWAP entry.
    """
    guarded_snapshot = dict(sentiment_snapshot or {})
    rule_inputs = normalize_directional_level_flags(rule_inputs or {})

    raw_score = int(coerce_float(guarded_snapshot.get("score", 0), 0.0))
    raw_bias = _normalize_sentiment_direction(
        guarded_snapshot.get(
            "bias",
            guarded_snapshot.get(
                "provider_bias",
                guarded_snapshot.get("llm_bias", "NEUTRAL"),
            ),
        )
    )
    provider_bias = _normalize_sentiment_direction(
        guarded_snapshot.get("provider_bias", guarded_snapshot.get("llm_bias", raw_bias))
    )
    provider_confidence = int(
        coerce_float(
            guarded_snapshot.get(
                "provider_confidence",
                guarded_snapshot.get("llm_confidence", 0),
            ),
            0.0,
        )
    )
    llm_bias = _normalize_sentiment_direction(
        guarded_snapshot.get("llm_bias", guarded_snapshot.get("provider_bias", raw_bias))
    )
    llm_confidence = int(coerce_float(guarded_snapshot.get("llm_confidence", provider_confidence), 0.0))
    price_vs_vwap = str(rule_inputs.get("price_vs_vwap", "UNKNOWN")).upper().strip()

    technical_trend_conflict = False
    technical_trend_conflict_side = None
    technical_trend_conflict_reason = ""
    if raw_bias == "BEARISH" and price_vs_vwap == "ABOVE":
        technical_trend_conflict = True
        technical_trend_conflict_side = "SELL"
        technical_trend_conflict_reason = (
            "Technical contradiction: bearish sentiment conflicts with price trading above VWAP; "
            "suppress fresh SELL bias and hold."
        )
    elif raw_bias == "BULLISH" and price_vs_vwap == "BELOW":
        technical_trend_conflict = True
        technical_trend_conflict_side = "BUY"
        technical_trend_conflict_reason = (
            "Technical contradiction: bullish sentiment conflicts with price trading below VWAP; "
            "suppress fresh BUY bias and hold."
        )

    guarded_snapshot["technical_trend_conflict"] = technical_trend_conflict
    guarded_snapshot["technical_trend_conflict_side"] = technical_trend_conflict_side
    guarded_snapshot["technical_trend_conflict_reason"] = technical_trend_conflict_reason
    guarded_snapshot["effective_score"] = 0 if technical_trend_conflict else raw_score
    guarded_snapshot["effective_bias"] = "NEUTRAL" if technical_trend_conflict else raw_bias
    guarded_snapshot["effective_provider_bias"] = "NEUTRAL" if technical_trend_conflict else provider_bias
    guarded_snapshot["effective_provider_confidence"] = 0 if technical_trend_conflict else provider_confidence
    guarded_snapshot["effective_llm_bias"] = "NEUTRAL" if technical_trend_conflict else llm_bias
    guarded_snapshot["effective_llm_confidence"] = 0 if technical_trend_conflict else llm_confidence
    return guarded_snapshot

# ------------------------------------------------------------------ #
#  Lot-level helpers
# ------------------------------------------------------------------ #

def get_lot_qty(lot):
    """Return the lot's integer quantity (minimum 1)."""
    return max(int(coerce_float(lot.get("qty", 1), 1)), 1)


def get_ledger_net_qty(ledger):
    """Signed net quantity across all lots (positive = long)."""
    total = 0
    for lot in ledger:
        multiplier = 1 if str(lot.get("side", "BUY")).upper() == "BUY" else -1
        total += multiplier * get_lot_qty(lot)
    return total


def get_position_side(ledger):
    """Return ``'BUY'``, ``'SELL'``, ``'MIXED'``, or ``None``."""
    if not ledger:
        return None
    sides = {str(lot.get("side", "BUY")).upper() for lot in ledger}
    if len(sides) == 1:
        return next(iter(sides))
    return "MIXED"


def get_exit_order_side(lot):
    """Return the broker order side needed to close *lot*."""
    return OrderSide.SELL if str(lot.get("side", "BUY")).upper() == "BUY" else OrderSide.BUY


def get_lot_entry_price(lot, fallback_price=0.0):
    """Return the lot's exact recorded entry fill when available.

    Broker positions are aggregate by ticker, so per-lot P&L must use the
    ledger's saved execution fill for that specific lot instead of the broker's
    symbol-level average entry price.
    """
    entry_price = coerce_float(
        lot.get("entry_fill_price", lot.get("entry", fallback_price)),
        fallback_price,
    )
    return entry_price if entry_price > 0 else fallback_price


def calculate_lot_profit(lot, exit_price):
    """Per-share unrealised P&L for *lot* at *exit_price*."""
    entry_price = get_lot_entry_price(lot, exit_price)
    if str(lot.get("side", "BUY")).upper() == "SELL":
        return entry_price - exit_price
    return exit_price - entry_price


def calculate_lot_profit_value(lot, exit_price):
    """Total dollar P&L (per-share P&L × qty)."""
    return calculate_lot_profit(lot, exit_price) * get_lot_qty(lot)


def calculate_lot_profit_pct(lot, exit_price):
    """Return percent P&L versus the lot's entry price."""
    entry_price = get_lot_entry_price(lot, exit_price)
    if entry_price <= 0:
        return 0.0
    return (calculate_lot_profit(lot, exit_price) / entry_price) * 100.0


def estimate_exit_regulatory_fees(lot, exit_price):
    """Estimate sell-side regulatory fees for a completed exit."""
    exit_price = coerce_float(exit_price, 0.0)
    qty = get_lot_qty(lot)
    if exit_price <= 0 or qty <= 0:
        return 0.0

    if str(lot.get("side", "BUY")).upper() != "BUY":
        return 0.0

    sale_notional = exit_price * qty
    sec_fee = sale_notional * SEC_FEE_RATE
    finra_taf = min(qty * FINRA_TAF_PER_SHARE, FINRA_TAF_MAX)
    return sec_fee + finra_taf


def estimate_profit_buffer_value(lot, reference_price):
    """Return the extra cushion needed above fees before a profit close."""
    reference_price = coerce_float(reference_price, 0.0)
    qty = get_lot_qty(lot)
    if reference_price <= 0 or qty <= 0:
        return 0.0

    pct_buffer = reference_price * qty * (MIN_NET_PROFIT_BUFFER_PCT / 100.0)
    fixed_buffer = qty * MIN_NET_PROFIT_BUFFER_PER_SHARE
    return max(pct_buffer, fixed_buffer)


def get_required_profit_buffer_value(lot, reference_price):
    """Return the total profit cushion required before discretionary closes."""
    return estimate_exit_regulatory_fees(lot, reference_price) + estimate_profit_buffer_value(lot, reference_price)


def calculate_realized_lot_profit_details(lot, exit_price):
    """Return gross/net realized P&L using the actual execution fill.

    Slippage is already embedded in the broker-reported *exit_price*, so the
    only extra deduction here is the estimated sell-side regulatory cost.
    """
    exit_price = coerce_float(exit_price, 0.0)
    qty = get_lot_qty(lot)
    entry_price = get_lot_entry_price(lot, exit_price)
    gross_profit_value = calculate_lot_profit_value(lot, exit_price)
    estimated_exit_fees = estimate_exit_regulatory_fees(lot, exit_price)
    net_profit_value = gross_profit_value - estimated_exit_fees
    entry_notional = max(entry_price * qty, 0.0)
    gross_profit_pct = (gross_profit_value / entry_notional) * 100.0 if entry_notional > 0 else 0.0
    net_profit_pct = (net_profit_value / entry_notional) * 100.0 if entry_notional > 0 else 0.0

    return {
        "entry_price": entry_price,
        "exit_price": exit_price,
        "qty": qty,
        "gross_profit_value": gross_profit_value,
        "gross_profit_pct": gross_profit_pct,
        "estimated_exit_fees": estimated_exit_fees,
        "net_profit_value": net_profit_value,
        "net_profit_pct": net_profit_pct,
    }


def get_unrealized_pnl_valuation_price(current_price, broker_position_snapshot=None):
    """Return the mark price used for lot P&L and broker reconciliation.

    When a broker position snapshot is available, prefer the broker position
    mark so the sum of lot P&Ls is compared against the same price basis that
    produced the broker aggregate ``unrealized_pl``.
    """
    market_price = coerce_float(current_price, 0.0)
    if broker_position_snapshot:
        broker_price = coerce_float(
            broker_position_snapshot.get("current_price", market_price),
            market_price,
        )
        if broker_price > 0:
            return broker_price
    return market_price


def get_broker_snapshot_signed_qty(broker_position_snapshot):
    """Return the signed quantity from a broker position snapshot."""
    if not broker_position_snapshot:
        return 0

    signed_qty = int(coerce_float(broker_position_snapshot.get("signed_qty", 0), 0))
    if signed_qty != 0:
        return signed_qty

    raw_qty = int(coerce_float(broker_position_snapshot.get("qty", 0), 0))
    side = str(broker_position_snapshot.get("side", "BUY")).upper()
    if raw_qty > 0 and side == "SELL":
        return -abs(raw_qty)
    return raw_qty


def validate_position_pnl_alignment(ledger, current_price, broker_position_snapshot=None,
                                    *, raise_on_mismatch=False, log_on_mismatch=False):
    """Reconcile the summed lot unrealized P&L against the broker position P&L.

    NOTE: tradebot-0046 removed the previous PnL sanity-check blocking/noisy
    mechanism. The broker-reported unrealized P&L (and per-ticket PnL when
    available) is now authoritative for reporting and decision-making. This
    function still returns reconciliation details for visibility but it no
    longer raises or emits warnings on small mismatches; callers should
    prefer broker-provided P&L values.
    """
    ledger = list(ledger or [])
    valuation_price = get_unrealized_pnl_valuation_price(
        current_price,
        broker_position_snapshot,
    )
    broker_qty = get_broker_snapshot_signed_qty(broker_position_snapshot)
    ledger_qty = get_ledger_net_qty(ledger)
    lot_unrealized_pl = sum(
        calculate_lot_profit_value(lot, valuation_price)
        for lot in ledger
    )
    broker_unrealized_pl = coerce_float(
        (broker_position_snapshot or {}).get(
            "derived_unrealized_pl",
            (broker_position_snapshot or {}).get("unrealized_pl", 0.0),
        ),
        0.0,
    )
    broker_unrealized_pl_source = (
        (broker_position_snapshot or {}).get("derived_unrealized_pl_source")
        or (broker_position_snapshot or {}).get("pnl_source", "BROKER_POSITION")
    )
    tolerance = max(
        PNL_SANITY_ABS_TOLERANCE,
        abs(broker_qty) * PNL_SANITY_PER_SHARE_TOLERANCE,
    )
    difference = lot_unrealized_pl - broker_unrealized_pl
    abs_difference = abs(difference)

    # Intentionally skip the previous blocking/noisy sanity-check behavior.
    # Return reconciliation details but mark the check as not performed so
    # callers will not treat mismatches as actionable blocks.
    result = {
        "checked": False,
        "is_valid": True,
        "valuation_price": valuation_price,
        "valuation_price_source": (
            (broker_position_snapshot or {}).get("current_price_source", "BROKER_DATA_MARK")
            if broker_position_snapshot else "BROKER_DATA_MARK"
        ),
        "ledger_qty": ledger_qty,
        "broker_qty": broker_qty,
        "qty_matches": ledger_qty == broker_qty,
        "lot_unrealized_pl": lot_unrealized_pl,
        "broker_unrealized_pl": broker_unrealized_pl,
        "broker_unrealized_pl_source": broker_unrealized_pl_source,
        "difference": difference,
        "abs_difference": abs_difference,
        "tolerance": tolerance,
        "message": None,
    }

    return result


def get_unrealized_pnl_snapshot(lot, current_price, broker_position_snapshot=None):
    """Return the preferred open-position P&L snapshot for *lot*.

    The broker Position object is aggregate by symbol, so it is only used here
    as a source of the current broker market price. When the ledger refresh has
    already attached a broker-provided per-lot ``broker_unrealized_pl`` value,
    prefer that authoritative profit directly because it already reflects the
    broker's side-aware valuation. Fall back to lot math only when no direct
    broker P&L is available.
    """
    market_price = get_unrealized_pnl_valuation_price(
        current_price,
        broker_position_snapshot,
    )
    market_price_source = (
        (broker_position_snapshot or {}).get("current_price_source", "BROKER_DATA_MARK")
        if broker_position_snapshot else "BROKER_DATA_MARK"
    )

    ticket = lot.get("broker_position_ticket") if isinstance(lot, dict) else None
    pos_snap = None
    if broker_position_snapshot and isinstance(broker_position_snapshot, dict):
        positions_map = broker_position_snapshot.get("positions_by_ticket") or {}
        if ticket is not None:
            # Keys may be stored as strings; try both
            pos_snap = positions_map.get(ticket) or positions_map.get(str(ticket))

    if isinstance(lot, dict) and "broker_unrealized_pl" in lot:
        if pos_snap:
            pos_market_price = coerce_float(pos_snap.get("current_price", market_price), market_price)
            if pos_market_price > 0:
                market_price = pos_market_price
                market_price_source = pos_snap.get("current_price_source", market_price_source)
        if market_price <= 0:
            synced_market_price = coerce_float(lot.get("current_price", 0.0), 0.0)
            if synced_market_price > 0:
                market_price = synced_market_price
                market_price_source = str(lot.get("current_price_source", "LEDGER_PRICE_SYNC"))

        entry_price = get_lot_entry_price(lot, market_price)
        lot_qty = get_lot_qty(lot)
        pnl_value = coerce_float(lot.get("broker_unrealized_pl", 0.0), 0.0)
        pnl_pct = (pnl_value / (entry_price * lot_qty) * 100.0) if entry_price > 0 and lot_qty > 0 else 0.0
        return {
            "entry_price": entry_price,
            "pnl_value": pnl_value,
            "pnl_pct": pnl_pct,
            "market_price": market_price,
            "market_price_source": market_price_source,
            "source": str(lot.get("broker_unrealized_pl_source", "LOT_BROKER_UNREALIZED_PL")),
        }

    # Prefer a lot-specific per-ticket broker snapshot when available. The
    # broker refresh path may now attach a `positions_by_ticket` map to the
    # returned snapshot; use that authoritative PnL when present and a
    # matching `broker_position_ticket` is found on the lot.
    if pos_snap:
        # Compute per-lot PnL by allocating the per-position broker profit
        # pro-rata by lot quantity. This keeps legacy multi-lot ledgers that
        # still map to one broker ticket from duplicating the ticket's P&L.
        pos_qty = (
            abs(int(coerce_float(pos_snap.get("qty", 0), 0)))
            or abs(int(coerce_float(pos_snap.get("qty_abs", 0), 0)))
            or 1
        )
        total_pos_pl = coerce_float(
            pos_snap.get("derived_unrealized_pl", pos_snap.get("unrealized_pl", 0.0)),
            0.0,
        )
        per_share = total_pos_pl / max(pos_qty, 1)
        lot_qty = get_lot_qty(lot)
        entry_price = get_lot_entry_price(lot, market_price)
        pnl_value = per_share * lot_qty
        pnl_pct = (pnl_value / (entry_price * lot_qty) * 100.0) if entry_price > 0 and lot_qty > 0 else 0.0
        return {
            "entry_price": entry_price,
            "pnl_value": pnl_value,
            "pnl_pct": pnl_pct,
            "market_price": coerce_float(pos_snap.get("current_price", market_price), market_price),
            "market_price_source": pos_snap.get("current_price_source", market_price_source),
            "source": "BROKER_POSITION_TICKET",
        }

    if market_price <= 0:
        synced_market_price = coerce_float(lot.get("current_price", 0.0), 0.0)
        if synced_market_price > 0:
            market_price = synced_market_price
            market_price_source = str(lot.get("current_price_source", "LEDGER_PRICE_SYNC"))
    entry_price = get_lot_entry_price(lot, market_price)
    return {
        "entry_price": entry_price,
        "pnl_value": calculate_lot_profit_value(lot, market_price),
        "pnl_pct": calculate_lot_profit_pct(lot, market_price),
        "market_price": market_price,
        "market_price_source": market_price_source,
        "source": (
            "LOT_ENTRY_FILL"
            if coerce_float(lot.get("entry_fill_price", 0.0), 0.0) > 0
            else "LOT_LEDGER_ENTRY"
        ),
    }


def classify_lot_pnl_zone(pnl_value):
    """Classify a lot as ``PROFIT``, ``LOSS``, or ``BREAKEVEN``."""
    if pnl_value > 0:
        return "PROFIT"
    if pnl_value < 0:
        return "LOSS"
    return "BREAKEVEN"


def get_profit_lock_stop_loss(lot, current_price, atr_value):
    """Return a stop that sits past entry once the lot is profitable.

    This deterministic floor guarantees that any profitable lot kept open has
    a breakeven-plus buffer instead of giving all gains back to the market.

    Behavior notes:
    - The returned stop is always above the lot's recorded entry price
      (i.e. a breakeven-plus stop) while the lot remains profitable.
    - As the lot's unrealised profit increases, the profit-lock stop will
      increase accordingly (it scales with a fraction of the open gain and
      is bounded by ATR-derived guards).
    - Strict ratchet: once a lot's stop has been raised into profitable
      territory, the stop will never be loosened by later profit-lock
      calculations; subsequent calculations will respect the existing
      (higher) stop and only allow further tightening.
    """
    entry_price = get_lot_entry_price(lot, current_price)
    side = str(lot.get("side", "BUY")).upper()
    current_profit = calculate_lot_profit(lot, current_price)
    if entry_price <= 0 or current_price <= 0 or current_profit <= 0:
        return None

    # Lock in part of the open gain, but never place the stop beyond the mark.
    tiny_margin = current_price * 0.0005
    if current_profit > 0:
        tiny_margin = min(tiny_margin, current_profit * 0.9)
    minimum_locked_profit = max(current_profit * 0.25, tiny_margin)
    minimum_locked_profit = min(minimum_locked_profit, current_profit * 0.75)
    if atr_value > 0:
        minimum_locked_profit = min(max(minimum_locked_profit, atr_value * 0.05), current_profit * 0.75)

    existing_sl = coerce_float(lot.get("sl", 0.0), 0.0)
    if side == "SELL":
        locked_sl = entry_price - minimum_locked_profit
        if existing_sl > 0:
            # Strict ratchet: once a profitable stop moves in our favor, never loosen it.
            locked_sl = min(locked_sl, existing_sl)
        return round(max(locked_sl, current_price + tiny_margin), 4)

    locked_sl = entry_price + minimum_locked_profit
    if existing_sl > 0:
        # Strict ratchet: once a profitable stop moves in our favor, never loosen it.
        locked_sl = max(locked_sl, existing_sl)
    return round(min(locked_sl, current_price - tiny_margin), 4)


def apply_lot_risk_levels(lot, sl_value, tp_value, reference_price, atr_value,
                          roll_date_active=False):
    """Assign per-lot SL/TP while enforcing the profit-zone ratchet.

    The bot still mirrors SL/TP in the local ledger per lot because the broker's
    live position object is aggregate by symbol, but those prices are now also
    synchronized to broker-side protection whenever broker-side protection
    is available.
    """
    # Notes:
    # - If the lot is already profitable and a stop exists, this helper will
    #   enforce a strict ratchet so the new SL is never lower than the current
    #   SL for a long position (and never higher for a short). This ensures
    #   profitable lots cannot have their protective stops loosened by later
    #   risk-normalisation logic.
    # - When a lot first enters profit territory and has no existing stop,
    #   a profit-lock stop can be applied via trailing logic elsewhere; that
    #   trail will then be preserved and further tightened by this function.
    side = str(lot.get("side", "BUY")).upper()
    new_sl, new_tp = normalize_risk_levels(
        sl_value,
        tp_value,
        reference_price,
        atr_value,
        side,
        roll_date_active,
    )
    existing_sl = coerce_float(lot.get("sl", 0.0), 0.0)
    current_profit = calculate_lot_profit_value(lot, reference_price)
    if current_profit > 0 and existing_sl > 0:
        if side == "SELL":
            # Strict ratchet: once a profitable short stop has moved lower, never lift it.
            new_sl = min(new_sl, existing_sl)
        else:
            # Strict ratchet: once a profitable long stop has moved higher, never lower it.
            new_sl = max(new_sl, existing_sl)
    return round(new_sl, 4), round(new_tp, 4)


def get_catastrophic_loss_close_reason(lot, pnl_pct, atr_multiple, rule_inputs,
                                       signal_score_state, reversal_against_position,
                                       scorecard_reversal):
    """Return a reason string when a losing lot truly merits a forced exit.

    The new default is to hold underwater lots. We only allow a loss-taking
    exit when the scorecard, trend strength, and adverse ATR move all agree
    that the trade is suffering a genuine regime failure.
    """
    side = str(lot.get("side", "BUY")).upper()
    overall = signal_score_state.get("overall", "HOLD/NEUTRAL")
    adx_value = coerce_float(rule_inputs.get("adx", 0.0), 0.0)
    adverse_atr_multiple = abs(min(atr_multiple, 0.0))
    loss_pct = abs(pnl_pct)

    if not reversal_against_position:
        return None
    if not scorecard_reversal:
        return None
    if adx_value < ADX_CONFIRMED_TREND_THRESHOLD:
        return None
    if adverse_atr_multiple < 1.0:
        return None
    if loss_pct < max(MIN_OPPOSING_LOSS_PCT_TO_CLOSE * 2.5, CATASTROPHIC_LOSS_CLOSE_PCT):
        return None

    return (
        f"Catastrophic loss exit: {side} lot is down {pnl_pct:+.2f}% with "
        f"{overall}, confirmed reversal, and {adverse_atr_multiple:.2f} ATR adverse follow-through."
    )


def build_weighted_confluence_snapshot(rule_inputs, sentiment_snapshot):
    """Build a weighted majority snapshot used for tie-breaks and entry bias.

    The prior logic counted too many lagging trend signals equally and forced
    perfect-looking confluence before the bot could open a new lot. This helper
    reduces passivity by combining a weighted majority with an explicit
    contrarian reversal override: strong bullish sentiment plus 3 of 3 major
    reversal signals can authorize a BUY even while slower trend indicators are
    still catching up.
    """
    # Clarifying note: weights are intentionally asymmetric and favour
    # momentum/institutional indicators (EMA, MACD, VWAP) slightly higher than
    # pure oscillators so the final bias does not flip-flop between conflicting
    # short-term signals. Reversal overrides are explicit and require both a
    # strong sentiment signal and 3-of-3 major alignment to avoid noisy
    # weight-based flips.
    rule_inputs = normalize_directional_level_flags(rule_inputs)
    sentiment_snapshot = apply_sentiment_technical_guard(sentiment_snapshot, rule_inputs)
    rsi_state = str(rule_inputs.get("rsi_state") or classify_rsi_state(rule_inputs.get("rsi", 50.0))).upper()
    stochastic_state = str(
        rule_inputs.get("stochastic_state")
        or classify_stochastic_state(rule_inputs.get("stoch_k", 50.0))
    ).upper()
    sentiment_score = int(sentiment_snapshot.get("effective_score", sentiment_snapshot.get("score", 0)))
    macro_shock = bool(sentiment_snapshot.get("macro_shock", False))
    llm_bias = _normalize_sentiment_direction(
        sentiment_snapshot.get("effective_llm_bias", sentiment_snapshot.get("llm_bias", "NEUTRAL"))
    )
    llm_confidence = int(
        coerce_float(
            sentiment_snapshot.get(
                "effective_llm_confidence",
                sentiment_snapshot.get("llm_confidence", 0),
            ),
            0.0,
        )
    )
    technical_trend_conflict = bool(sentiment_snapshot.get("technical_trend_conflict", False))
    technical_trend_conflict_side = str(sentiment_snapshot.get("technical_trend_conflict_side") or "").upper().strip()
    technical_trend_conflict_reason = str(sentiment_snapshot.get("technical_trend_conflict_reason") or "").strip()

    # Ensure divergence flags are boolean to avoid None values when keys
    # are absent from *rule_inputs* (tests and some callers may omit them).
    bullish_divergence = bool(rule_inputs.get("rsi_divergence_flag", False)) and (
        rule_inputs.get("rsi_divergence_direction") == "BULLISH"
    )
    bearish_divergence = bool(rule_inputs.get("rsi_divergence_flag", False)) and (
        rule_inputs.get("rsi_divergence_direction") == "BEARISH"
    )

    strong_bullish_sentiment = (
        sentiment_score >= 2
        or (sentiment_score >= 1 and macro_shock)
        or (llm_bias == "BULLISH" and llm_confidence >= 80)
    )
    strong_bearish_sentiment = (
        sentiment_score <= -2
        or (sentiment_score <= -1 and macro_shock)
        or (llm_bias == "BEARISH" and llm_confidence >= 80)
    )

    oscillator_buy_alignment = rsi_state == "OVERSOLD" or stochastic_state == "OVERSOLD" or bullish_divergence
    oscillator_sell_alignment = rsi_state == "OVERBOUGHT" or stochastic_state == "OVERBOUGHT" or bearish_divergence
    price_acceptance_buy_alignment = (
        rule_inputs.get("price_vs_vwap") == "ABOVE"
        or rule_inputs.get("price_vs_sma50") == "ABOVE"
    )
    price_acceptance_sell_alignment = (
        rule_inputs.get("price_vs_vwap") == "BELOW"
        or rule_inputs.get("price_vs_sma50") == "BELOW"
    )
    momentum_buy_alignment = (
        rule_inputs.get("macd_signal") == "BULLISH"
        or rule_inputs.get("macd_cross_flipped", False)
        or (
            coerce_float(rule_inputs.get("macd_hist", 0.0), 0.0) > 0
            and coerce_float(rule_inputs.get("macd_hist_slope", 0.0), 0.0) > 0
        )
        or (
            rule_inputs.get("ema_signal") == "BULLISH"
            and rule_inputs.get("ema_cross_flipped", False)
        )
    )
    momentum_sell_alignment = (
        rule_inputs.get("macd_signal") == "BEARISH"
        or rule_inputs.get("macd_cross_flipped", False)
        or (
            coerce_float(rule_inputs.get("macd_hist", 0.0), 0.0) < 0
            and coerce_float(rule_inputs.get("macd_hist_slope", 0.0), 0.0) < 0
        )
        or (
            rule_inputs.get("ema_signal") == "BEARISH"
            and rule_inputs.get("ema_cross_flipped", False)
        )
    )

    major_buy_alignment_count = sum([
        oscillator_buy_alignment,
        price_acceptance_buy_alignment,
        momentum_buy_alignment,
    ])
    major_sell_alignment_count = sum([
        oscillator_sell_alignment,
        price_acceptance_sell_alignment,
        momentum_sell_alignment,
    ])

    directional_filters = _get_directional_filters(rule_inputs)

    reversal_buy_setup = strong_bullish_sentiment and major_buy_alignment_count >= REVERSAL_SETUP_CONFIRMATIONS
    reversal_sell_setup = strong_bearish_sentiment and major_sell_alignment_count >= REVERSAL_SETUP_CONFIRMATIONS
    reversal_buy_setup = reversal_buy_setup and directional_filters["buy_signal_allowed"]
    reversal_sell_setup = reversal_sell_setup and directional_filters["sell_signal_allowed"]

    buy_weight = 0.0
    sell_weight = 0.0

    if rsi_state == "OVERSOLD":
        buy_weight += 1.25
    elif rsi_state == "OVERBOUGHT":
        sell_weight += 1.25
    elif rsi_state == "BULLISH":
        buy_weight += 0.5
    elif rsi_state == "BEARISH":
        sell_weight += 0.5

    if stochastic_state == "OVERSOLD":
        buy_weight += 0.75
    elif stochastic_state == "OVERBOUGHT":
        sell_weight += 0.75

    if bullish_divergence:
        buy_weight += 1.0
    elif bearish_divergence:
        sell_weight += 1.0

    if rule_inputs.get("ema_signal") == "BULLISH":
        buy_weight += 1.5
    elif rule_inputs.get("ema_signal") == "BEARISH":
        sell_weight += 1.5

    if rule_inputs.get("macd_signal") == "BULLISH":
        buy_weight += 1.5
    elif rule_inputs.get("macd_signal") == "BEARISH":
        sell_weight += 1.5

    macd_hist_slope = coerce_float(rule_inputs.get("macd_hist_slope", 0.0), 0.0)
    if macd_hist_slope > 0:
        buy_weight += 0.5
    elif macd_hist_slope < 0:
        sell_weight += 0.5

    adx_value = coerce_float(rule_inputs.get("adx", 0.0), 0.0)
    di_plus = coerce_float(rule_inputs.get("di_plus", 0.0), 0.0)
    di_minus = coerce_float(rule_inputs.get("di_minus", 0.0), 0.0)
    if adx_value >= ADX_CONFIRMED_TREND_THRESHOLD:
        if di_plus > di_minus:
            buy_weight += 1.25
        elif di_minus > di_plus:
            sell_weight += 1.25
    elif adx_value >= ADX_MICRO_TREND_THRESHOLD:
        if di_plus > di_minus:
            buy_weight += 0.5
        elif di_minus > di_plus:
            sell_weight += 0.5

    if rule_inputs.get("price_vs_sma50") == "ABOVE":
        buy_weight += 0.75
    elif rule_inputs.get("price_vs_sma50") == "BELOW":
        sell_weight += 0.75

    if rule_inputs.get("price_vs_vwap") == "ABOVE":
        buy_weight += 1.0
    elif rule_inputs.get("price_vs_vwap") == "BELOW":
        sell_weight += 1.0

    if rule_inputs.get("obv_signal") == "BULLISH":
        buy_weight += 0.5
    elif rule_inputs.get("obv_signal") == "BEARISH":
        sell_weight += 0.5

    htf = rule_inputs.get("htf") or {}
    if htf.get("ema_signal") == "BULLISH" and htf.get("macd_signal") == "BULLISH":
        buy_weight += 1.0
    elif htf.get("ema_signal") == "BEARISH" and htf.get("macd_signal") == "BEARISH":
        sell_weight += 1.0

    if sentiment_score > 0:
        buy_weight += min(sentiment_score, 2)
    elif sentiment_score < 0:
        sell_weight += min(abs(sentiment_score), 2)

    if macro_shock and sentiment_score > 0:
        buy_weight += 0.75
    elif macro_shock and sentiment_score < 0:
        sell_weight += 0.75

    if strong_bullish_sentiment:
        buy_weight += 0.5
    if strong_bearish_sentiment:
        sell_weight += 0.5

    if reversal_buy_setup:
        buy_weight += 1.0
    if reversal_sell_setup:
        sell_weight += 1.0

    if reversal_buy_setup and buy_weight + 0.25 >= sell_weight:
        weighted_bias = "BUY"
    elif reversal_sell_setup and sell_weight + 0.25 >= buy_weight:
        weighted_bias = "SELL"
    elif directional_filters["buy_signal_allowed"] and buy_weight >= sell_weight + WEIGHTED_SIGNAL_EDGE:
        weighted_bias = "BUY"
    elif directional_filters["sell_signal_allowed"] and sell_weight >= buy_weight + WEIGHTED_SIGNAL_EDGE:
        weighted_bias = "SELL"
    else:
        weighted_bias = "HOLD/NEUTRAL"

    if technical_trend_conflict and weighted_bias == technical_trend_conflict_side:
        weighted_bias = "HOLD/NEUTRAL"

    return {
        "buy_weight": round(buy_weight, 2),
        "sell_weight": round(sell_weight, 2),
        "weighted_bias": weighted_bias,
        "strong_bullish_sentiment": strong_bullish_sentiment,
        "strong_bearish_sentiment": strong_bearish_sentiment,
        "major_buy_alignment_count": major_buy_alignment_count,
        "major_sell_alignment_count": major_sell_alignment_count,
        "reversal_buy_setup": reversal_buy_setup,
        "reversal_sell_setup": reversal_sell_setup,
        "technical_trend_conflict": technical_trend_conflict,
        "technical_trend_conflict_side": technical_trend_conflict_side,
        "technical_trend_conflict_reason": technical_trend_conflict_reason,
        **directional_filters,
        "decision_hierarchy": (
            "1) range/HTF blocks 2) hard blocks 3) reversal override 4) weighted confluence 5) scorecard trend tie-break"
        ),
    }


def evaluate_exit_levels(lot, current_price):
    """Return ``(sl_hit, tp_hit)`` booleans for *lot*."""
    side = str(lot.get("side", "BUY")).upper()
    sl = coerce_float(lot.get("sl", 0.0), 0.0)
    tp = coerce_float(lot.get("tp", 0.0), 0.0)
    if side == "SELL":
        return sl > 0 and current_price >= sl, tp > 0 and current_price <= tp
    return sl > 0 and current_price <= sl, tp > 0 and current_price >= tp


# ------------------------------------------------------------------ #
#  Lot hold-time helper
# ------------------------------------------------------------------ #

def _lot_held_seconds(lot):
    """Return how many seconds this lot has been held, based on its 'time' field."""
    lot_time_str = lot.get("time")
    if not lot_time_str:
        return 9999  # unknown → assume old enough
    try:
        lot_time = datetime.strptime(str(lot_time_str), '%Y-%m-%d %H:%M:%S')
        return max(0, int((datetime.now() - lot_time).total_seconds()))
    except Exception:
        return 9999


# ------------------------------------------------------------------ #
#  Peak-profit snapshot
# ------------------------------------------------------------------ #

def compute_peak_profit_snapshot(lot, current_price, atr_value):
    """Track peak P&L and return a snapshot dict (mutates *lot* in place)."""
    entry_price = get_lot_entry_price(lot, current_price)
    if entry_price <= 0:
        entry_price = current_price

    pnl = calculate_lot_profit(lot, current_price)
    pnl_pct = (pnl / entry_price) * 100 if entry_price > 0 else 0.0
    side = str(lot.get("side", "BUY")).upper()
    favorable_move = (current_price - entry_price) if side == "BUY" else (entry_price - current_price)
    atr_multiple = favorable_move / atr_value if atr_value and atr_value > 0 else 0.0

    # Previous peak values (defaults to current values when missing)
    prev_peak_price = coerce_float(lot.get("peak_price", entry_price), entry_price)
    prev_peak_profit = coerce_float(lot.get("peak_profit", pnl), pnl)

    # Compute the new peak price and corresponding peak profit (per-side)
    if side == "BUY":
        new_peak_price = max(prev_peak_price, current_price)
    else:
        new_peak_price = min(prev_peak_price, current_price)

    # Peak profit is the best-ever pnl observed at the recorded peak price
    peak_profit_at_price = calculate_lot_profit(lot, new_peak_price)
    new_peak_profit = max(prev_peak_profit, peak_profit_at_price)

    # Drawdown and pullback from the peak (positive numbers)
    profit_pullback = new_peak_profit - pnl
    if side == "BUY":
        drawdown_from_peak = max(0.0, new_peak_price - current_price)
    else:
        drawdown_from_peak = max(0.0, current_price - new_peak_price)

    # Persist peak tracking back to the lot
    lot["peak_price"] = new_peak_price
    lot["peak_profit"] = new_peak_profit

    return {
        "entry_price": entry_price,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "atr_multiple": atr_multiple,
        "peak_price": new_peak_price,
        "peak_profit": new_peak_profit,
        "profit_pullback": profit_pullback,
        "drawdown_from_peak": drawdown_from_peak,
    }


# ------------------------------------------------------------------ #
#  Force-close detection
# ------------------------------------------------------------------ #

def should_force_profit_close(lot, current_price, rule_inputs, signal_scorecard):
    """Determine if a lot should be force-closed for profit protection.

    Returns ``(should_close: bool, snapshot: dict)``.
    """
    atr_value = coerce_float(rule_inputs.get("atr", 0.0), 0.0)
    snapshot = compute_peak_profit_snapshot(lot, current_price, atr_value)
    side = str(lot.get("side", "BUY")).upper()
    held_seconds = _lot_held_seconds(lot)
    drawdown_threshold = atr_value * 0.35 if atr_value > 0 else current_price * 0.004
    profit_pullback_threshold = max(atr_value * 0.2, current_price * 0.002) if current_price > 0 else 0.0
    weakening_against_position = sum([
        (side == "BUY" and rule_inputs.get("macd_hist_slope", 0.0) <= 0)
        or (side == "SELL" and rule_inputs.get("macd_hist_slope", 0.0) >= 0),
        rule_inputs.get("rsi_divergence_flag", False),
        rule_inputs.get("adx_slope", 0.0) < -0.5,
    ]) >= 2
    # Normalize the provided scorecard (string or dict) and detect reversals.
    if isinstance(signal_scorecard, dict):
        overall_score = str(signal_scorecard.get("overall", "")).upper()
    else:
        overall_score = str(signal_scorecard or "").upper()

    hard_reversal = (
        (side == "BUY" and "STRONG SELL" in overall_score)
        or (side == "SELL" and "STRONG BUY" in overall_score)
    )
    # Soft/scorecard reversal (SELL vs BUY) — matches either SELL or STRONG SELL,
    # but hard_reversal takes precedence when the 'STRONG' token is present.
    scorecard_reversal = (
        (side == "BUY" and "SELL" in overall_score)
        or (side == "SELL" and "BUY" in overall_score)
    )

    peak_profit_hit = (
        snapshot["pnl"] > 0
        and snapshot["pnl_pct"] >= MIN_PROFIT_PCT_TO_TAKE
        and snapshot["atr_multiple"] >= 0.4
        and snapshot["profit_pullback"] >= profit_pullback_threshold
        and snapshot["drawdown_from_peak"] >= drawdown_threshold
        and weakening_against_position
    )

    # Soft/scorecard reversal path (priority after hard reversal): when the
    # scorecard flips against the lot while the lot is profitable and the
    # indicators are weakening, close to preserve capital.
    if snapshot["pnl"] > 0 and snapshot["pnl_pct"] >= MIN_PROFIT_PCT_TO_TAKE and scorecard_reversal and weakening_against_position:
        reason = f"Scorecard reversal while profitable ({snapshot['pnl_pct']:+.2f}%, held {held_seconds}s)."
        snapshot["force_close_reason"] = reason
        return True, snapshot

    # Diminishing-profit path: if the recorded peak profit has eroded by
    # 40% or more, prefer to close even if momentum signals are not strongly
    # weakening — this prevents giving back a large fraction of a prior win.
    if snapshot.get("peak_profit", 0.0) > 0:
        try:
            if snapshot.get("profit_pullback", 0.0) >= (0.4 * float(snapshot.get("peak_profit", 0.0))):
                reason = (
                    f"Profit eroding: peak pullback ${snapshot.get('profit_pullback',0.0):.2f} "
                    f"(≥40% of peak ${snapshot.get('peak_profit',0.0):.2f}); closing."
                )
                snapshot["force_close_reason"] = reason
                return True, snapshot
        except Exception:
            pass

    reason = None
    # Hard reversal close: profitable lot facing hard reversal
    if snapshot["pnl"] > 0 and snapshot["pnl_pct"] >= 0.15 and hard_reversal:
        reason = f"Hard reversal while profitable ({snapshot['pnl_pct']:+.2f}%, held {held_seconds}s)."
    elif peak_profit_hit:
        reason = (
            f"Profit peak detected ({snapshot['pnl_pct']:+.2f}%, pullback ${snapshot['profit_pullback']:.2f}, "
            f"drawdown ${snapshot['drawdown_from_peak']:.2f}); locking gains."
        )

    snapshot["force_close_reason"] = reason
    return reason is not None, snapshot


# ------------------------------------------------------------------ #
#  History-stats extraction
# ------------------------------------------------------------------ #

def get_history_stats(history_text):
    """Parse executed trade-history text and return action counts only."""
    stats = {
        "buy_actions": 0,
        "sell_actions": 0,
        "close_actions": 0,
    }
    if not history_text or history_text in {"No history today.", "No executed trades today."}:
        return stats

    for line in history_text.splitlines():
        upper_line = line.upper()
        if "BUY SUBMIT" in upper_line:
            stats["buy_actions"] += 1
        if ("SELL" in upper_line or "SHORT" in upper_line) and "HOLD" not in upper_line and "CLOSE" not in upper_line:
            stats["sell_actions"] += 1
        if "CLOSE SUBMIT" in upper_line:
            stats["close_actions"] += 1
    return stats


# ------------------------------------------------------------------ #
#  Signal scorecard
# ------------------------------------------------------------------ #

def normalize_directional_level_flags(rule_inputs):
    """Return a copy of *rule_inputs* with numeric level flags corrected."""
    normalized = dict(rule_inputs or {})
    price = coerce_float(normalized.get("price", 0.0), 0.0)
    vwap = coerce_float(normalized.get("vwap", 0.0), 0.0)
    sma50 = coerce_float(normalized.get("sma50", 0.0), 0.0)

    if price > 0 and vwap > 0:
        normalized["price_vs_vwap"] = "ABOVE" if price > vwap else "BELOW"
    if price > 0 and sma50 > 0:
        normalized["price_vs_sma50"] = "ABOVE" if price > sma50 else "BELOW"
    return normalized

def build_signal_score_state(rule_inputs=None, sentiment_snapshot=None, tech_summary=None):
    """Aggregate bullish / bearish / neutral votes into a scorecard dict.

    Can be called either with pre-computed *rule_inputs* + *sentiment_snapshot*,
    or with a raw *tech_summary* string (fallback path).
    """
    if rule_inputs and sentiment_snapshot:
        rule_inputs = normalize_directional_level_flags(rule_inputs)
        sentiment_snapshot = apply_sentiment_technical_guard(sentiment_snapshot, rule_inputs)
        bullish_signals = []
        bearish_signals = []
        neutral_signals = []
        tie_breaker = None
        confluence_snapshot = build_weighted_confluence_snapshot(rule_inputs, sentiment_snapshot)

        rsi_val = coerce_float(rule_inputs.get("rsi", 50.0), 50.0)
        rsi_state = str(rule_inputs.get("rsi_state") or classify_rsi_state(rsi_val)).upper()
        if rsi_state == "OVERSOLD":
            bullish_signals.append("RSI oversold")
        elif rsi_state == "OVERBOUGHT":
            bearish_signals.append("RSI overbought")
        elif rsi_state == "BULLISH":
            bullish_signals.append("RSI bullish regime")
        elif rsi_state == "BEARISH":
            bearish_signals.append("RSI bearish regime")
        else:
            neutral_signals.append("RSI neutral")

        ema_signal = rule_inputs.get("ema_signal", "NEUTRAL")
        if ema_signal == "BULLISH":
            bullish_signals.append("EMA bullish cross")
        elif ema_signal == "BEARISH":
            bearish_signals.append("EMA bearish cross")

        macd_signal = rule_inputs.get("macd_signal", "NEUTRAL")
        macd_mom = str(rule_inputs.get("macd_momentum_state", "STEADY")).lower()
        if macd_signal == "BULLISH":
            bullish_signals.append(f"MACD bullish ({macd_mom})")
        elif macd_signal == "BEARISH":
            bearish_signals.append(f"MACD bearish ({macd_mom})")

        adx_val = coerce_float(rule_inputs.get("adx", 0.0), 0.0)
        adx_slope = coerce_float(rule_inputs.get("adx_slope", 0.0), 0.0)
        di_plus = coerce_float(rule_inputs.get("di_plus", 0.0), 0.0)
        di_minus = coerce_float(rule_inputs.get("di_minus", 0.0), 0.0)
        trend_state = rule_inputs.get("trend_regime", "NO_TREND")
        if adx_val >= ADX_CONFIRMED_TREND_THRESHOLD:
            if di_plus > di_minus:
                bullish_signals.append("ADX confirmed uptrend")
            elif di_minus > di_plus:
                bearish_signals.append("ADX confirmed downtrend")
        elif adx_val >= ADX_MICRO_TREND_THRESHOLD:
            if di_plus >= di_minus:
                bullish_signals.append("ADX emerging bullish trend")
            else:
                bearish_signals.append("ADX emerging bearish trend")
        else:
            neutral_signals.append("ADX no trend (rangebound)")

        if rule_inputs.get("price_vs_sma50") == "ABOVE":
            bullish_signals.append("Price above SMA50")
        elif rule_inputs.get("price_vs_sma50") == "BELOW":
            bearish_signals.append("Price below SMA50")

        stoch_k = coerce_float(rule_inputs.get("stoch_k", 50.0), 50.0)
        stochastic_state = str(
            rule_inputs.get("stochastic_state")
            or classify_stochastic_state(stoch_k)
        ).upper()
        if stochastic_state == "OVERSOLD":
            bullish_signals.append("Stochastic oversold")
        elif stochastic_state == "OVERBOUGHT":
            bearish_signals.append("Stochastic overbought")
        else:
            neutral_signals.append("Stochastic neutral")

        if rule_inputs.get("rsi_divergence_flag"):
            if rule_inputs.get("rsi_divergence_direction") == "BULLISH":
                bullish_signals.append("RSI bullish divergence")
            elif rule_inputs.get("rsi_divergence_direction") == "BEARISH":
                bearish_signals.append("RSI bearish divergence")

        # VWAP — institutional reference
        price_vs_vwap = rule_inputs.get("price_vs_vwap", "UNKNOWN")
        if price_vs_vwap == "ABOVE":
            bullish_signals.append("Price above VWAP")
        elif price_vs_vwap == "BELOW":
            bearish_signals.append("Price below VWAP")

        # OBV — volume confirmation
        obv_signal = rule_inputs.get("obv_signal", "NEUTRAL")
        if obv_signal == "BULLISH":
            bullish_signals.append("OBV rising (volume bullish)")
        elif obv_signal == "BEARISH":
            bearish_signals.append("OBV falling (volume bearish)")

        # Higher timeframe alignment
        htf = rule_inputs.get("htf")
        htf_ema = "NEUTRAL"
        htf_macd = "NEUTRAL"
        if htf:
            htf_ema = htf.get("ema_signal", "NEUTRAL")
            htf_macd = htf.get("macd_signal", "NEUTRAL")
            if htf_ema == "BULLISH" and htf_macd == "BULLISH":
                bullish_signals.append("15-min trend bullish")
            elif htf_ema == "BEARISH" and htf_macd == "BEARISH":
                bearish_signals.append("15-min trend bearish")
            else:
                neutral_signals.append("15-min trend mixed")
        else:
            neutral_signals.append("15-min trend unavailable")

        if confluence_snapshot.get("range_filter_active"):
            neutral_signals.append("Ranging filter active")

        sentiment_score = int(sentiment_snapshot.get("effective_score", sentiment_snapshot.get("score", 0)))
        technical_trend_conflict = bool(sentiment_snapshot.get("technical_trend_conflict", False))
        technical_trend_conflict_side = str(sentiment_snapshot.get("technical_trend_conflict_side") or "").upper().strip()
        technical_trend_conflict_reason = str(sentiment_snapshot.get("technical_trend_conflict_reason") or "").strip()
        if technical_trend_conflict:
            neutral_signals.append("Sentiment gated by VWAP conflict")
        elif sentiment_score > 0:
            bullish_signals.append(f"Sentiment +{sentiment_score}")
        elif sentiment_score < 0:
            bearish_signals.append(f"Sentiment {sentiment_score}")
        else:
            neutral_signals.append("Sentiment neutral")

        if sentiment_snapshot.get("macro_shock") and not technical_trend_conflict:
            if sentiment_score > 0:
                bullish_signals.append("Macro shock bullish")
            elif sentiment_score < 0:
                bearish_signals.append("Macro shock bearish")

        bull_count = len(bullish_signals)
        bear_count = len(bearish_signals)
        total = bull_count + bear_count + len(neutral_signals)

        bull_weight = confluence_snapshot["buy_weight"]
        bear_weight = confluence_snapshot["sell_weight"]
        if confluence_snapshot["reversal_buy_setup"] and bull_weight + 0.25 >= bear_weight:
            tentative_overall = "BUY"
            tie_breaker = (
                f"Bullish reversal override: strong bullish sentiment plus "
                f"{confluence_snapshot['major_buy_alignment_count']}/3 major long-entry signals."
            )
        elif confluence_snapshot["reversal_sell_setup"] and bear_weight + 0.25 >= bull_weight:
            tentative_overall = "SELL"
            tie_breaker = (
                f"Bearish reversal override: strong bearish sentiment plus "
                f"{confluence_snapshot['major_sell_alignment_count']}/3 major short signals."
            )
        elif bull_weight >= 6.0 and bull_weight >= bear_weight + STRONG_SIGNAL_EDGE:
            tentative_overall = "STRONG BUY"
        elif bull_weight >= 4.0 and bull_weight >= bear_weight + WEIGHTED_SIGNAL_EDGE:
            tentative_overall = "BUY"
        elif bear_weight >= 6.0 and bear_weight >= bull_weight + STRONG_SIGNAL_EDGE:
            tentative_overall = "STRONG SELL"
        elif bear_weight >= 4.0 and bear_weight >= bull_weight + WEIGHTED_SIGNAL_EDGE:
            tentative_overall = "SELL"
        elif (
            abs(bull_weight - bear_weight) < WEIGHTED_SIGNAL_EDGE
            and adx_val >= ADX_CONFIRMED_TREND_THRESHOLD
            and di_plus > di_minus
            and ema_signal == "BULLISH"
            and macd_signal != "BEARISH"
            and rule_inputs.get("price_vs_sma50") == "ABOVE"
            and confluence_snapshot.get("buy_signal_allowed", False)
        ):
            tentative_overall = "BUY"
            tie_breaker = "Confirmed uptrend broke an even signal split in favor of BUY."
        elif (
            bull_count == bear_count
            and adx_val >= ADX_CONFIRMED_TREND_THRESHOLD
            and di_minus > di_plus
            and ema_signal == "BEARISH"
            and macd_signal != "BULLISH"
            and rule_inputs.get("price_vs_sma50") == "BELOW"
            and confluence_snapshot.get("sell_signal_allowed", False)
        ):
            tentative_overall = "SELL"
            tie_breaker = "Confirmed downtrend broke an even signal split in favor of SELL."
        else:
            tentative_overall = "HOLD/NEUTRAL"

        overall = tentative_overall
        if confluence_snapshot.get("range_filter_active"):
            overall = "HOLD/NEUTRAL"
            tie_breaker = confluence_snapshot.get("range_filter_reason") or tie_breaker
        elif technical_trend_conflict and tentative_overall in {technical_trend_conflict_side, f"STRONG {technical_trend_conflict_side}"}:
            overall = "HOLD/NEUTRAL"
            tie_breaker = technical_trend_conflict_reason or tie_breaker
        elif tentative_overall in {"BUY", "STRONG BUY"} and not confluence_snapshot.get("buy_signal_allowed", False):
            overall = "HOLD/NEUTRAL"
            tie_breaker = confluence_snapshot.get("buy_signal_reason") or tie_breaker
        elif tentative_overall in {"SELL", "STRONG SELL"} and not confluence_snapshot.get("sell_signal_allowed", False):
            overall = "HOLD/NEUTRAL"
            tie_breaker = confluence_snapshot.get("sell_signal_reason") or tie_breaker

        return {
            "overall": overall,
            "trend_state": trend_state,
            "bullish_signals": bullish_signals,
            "bearish_signals": bearish_signals,
            "neutral_signals": neutral_signals,
            "bull_count": bull_count,
            "bear_count": bear_count,
            "total": total,
            "adx": adx_val,
            "tie_breaker": tie_breaker,
            **confluence_snapshot,
        }

    # --- Fallback: parse from tech_summary string ---
    if not tech_summary or tech_summary == "Technical signals currently unavailable.":
        return {
            "overall": "UNAVAILABLE",
            "trend_state": "NO_DATA",
            "bullish_signals": [],
            "bearish_signals": [],
            "neutral_signals": ["No technical data"],
            "bull_count": 0,
            "bear_count": 0,
            "total": 0,
            "adx": 0.0,
        }

    rsi_match = re.search(r'RSI \(14\): ([0-9.]+)', tech_summary)
    adx_match = re.search(r'ADX \(Trend Strength\): ([0-9.]+)', tech_summary)
    rsi_val = float(rsi_match.group(1)) if rsi_match else 50.0
    adx_val = float(adx_match.group(1)) if adx_match else 0.0

    bullish_signals = []
    bearish_signals = []
    neutral_signals = []

    # Use the canonical RSI regime labels from technical_analysis.classify_rsi_state
    # so the fallback parsing stays consistent with the core TA thresholds.
    rsi_state = classify_rsi_state(rsi_val).upper()
    if rsi_state == "OVERSOLD":
        bullish_signals.append("RSI oversold")
    elif rsi_state == "OVERBOUGHT":
        bearish_signals.append("RSI overbought")
    elif rsi_state == "BULLISH":
        bullish_signals.append("RSI bullish regime")
    elif rsi_state == "BEARISH":
        bearish_signals.append("RSI bearish regime")
    else:
        neutral_signals.append("RSI neutral")

    if "Bullish (EMA9 > EMA21)" in tech_summary:
        bullish_signals.append("EMA bullish cross")
    elif "Bearish (EMA9 < EMA21)" in tech_summary:
        bearish_signals.append("EMA bearish cross")

    bull_count = len(bullish_signals)
    bear_count = len(bearish_signals)
    total = bull_count + bear_count + len(neutral_signals)
    overall = "HOLD/NEUTRAL"
    if bull_count > bear_count:
        overall = "BUY"
    elif bear_count > bull_count:
        overall = "SELL"

    return {
        "overall": overall,
        "trend_state": "NO_TREND" if adx_val < ADX_MICRO_TREND_THRESHOLD else "EMERGING" if adx_val < ADX_CONFIRMED_TREND_THRESHOLD else "TRENDING",
        "bullish_signals": bullish_signals,
        "bearish_signals": bearish_signals,
        "neutral_signals": neutral_signals,
        "bull_count": bull_count,
        "bear_count": bear_count,
        "total": total,
        "adx": adx_val,
        "tie_breaker": None,
    }


def compute_signal_scorecard(tech_summary=None, rule_inputs=None, sentiment_snapshot=None):
    """Return a human-readable multi-line scorecard string for the LLM prompt."""
    score_state = build_signal_score_state(
        rule_inputs=rule_inputs, sentiment_snapshot=sentiment_snapshot,
        tech_summary=tech_summary,
    )
    if score_state["overall"] == "UNAVAILABLE":
        return "SIGNAL SCORECARD: Unavailable (no technical data)"

    tie_break_line = ""
    if score_state.get("tie_breaker"):
        tie_break_line = f"TIE BREAKER: {score_state['tie_breaker']}\n"

    return (
        f"=== SIGNAL SCORECARD ===\n"
        f"OVERALL SIGNAL: {score_state['overall']}\n"
        f"MARKET REGIME: {score_state['trend_state']} (ADX={score_state['adx']:.1f})\n"
        f"WEIGHTED CONFLUENCE: BUY={score_state.get('buy_weight', 0.0):.2f} | SELL={score_state.get('sell_weight', 0.0):.2f} | BIAS={score_state.get('weighted_bias', 'N/A')}\n"
        f"REVERSAL SETUPS: buy={score_state.get('reversal_buy_setup', False)} ({score_state.get('major_buy_alignment_count', 0)}/3) | sell={score_state.get('reversal_sell_setup', False)} ({score_state.get('major_sell_alignment_count', 0)}/3)\n"
        f"{tie_break_line}"
        f"BULLISH SIGNALS ({score_state['bull_count']}): {', '.join(score_state['bullish_signals']) if score_state['bullish_signals'] else 'None'}\n"
        f"BEARISH SIGNALS ({score_state['bear_count']}): {', '.join(score_state['bearish_signals']) if score_state['bearish_signals'] else 'None'}\n"
        f"NEUTRAL SIGNALS ({len(score_state['neutral_signals'])}): {', '.join(score_state['neutral_signals']) if score_state['neutral_signals'] else 'None'}\n"
        f"SIGNAL ALIGNMENT: {score_state['bull_count']} bullish vs {score_state['bear_count']} bearish out of {score_state['total']} signals"
    )


# ------------------------------------------------------------------ #
#  Lot-management snapshot
# ------------------------------------------------------------------ #

def evaluate_lot_management_snapshot(lot, current_price, rule_inputs, signal_score_state,
                                     broker_position_snapshot=None):
    """Return a dict with recommended action + diagnostics for *lot*."""
    side = str(lot.get("side", "BUY")).upper()
    open_pnl_snapshot = get_unrealized_pnl_snapshot(
        lot, current_price, broker_position_snapshot,
    )
    current_price = coerce_float(open_pnl_snapshot.get("market_price", current_price), current_price)
    current_price = coerce_float(current_price, 0.0)
    if current_price <= 0:
        entry_price = get_lot_entry_price(lot, 0.0)
        return {
            "side": side,
            "qty": get_lot_qty(lot),
            "entry_price": entry_price,
            "market_price": current_price,
            "pnl": 0.0,
            "pnl_pct": 0.0,
            "pnl_value": 0.0,
            "pnl_source": open_pnl_snapshot.get("source", "UNAVAILABLE"),
            "estimated_exit_fees": 0.0,
            "required_profit_buffer": 0.0,
            "estimated_net_pnl_value": 0.0,
            "estimated_net_pnl_pct": 0.0,
            "net_profit_buffer_cleared": False,
            "zone": "UNKNOWN",
            "profit_zone": False,
            "loss_zone": False,
            "atr_multiple": 0.0,
            "peak_price": coerce_float(lot.get("peak_price", entry_price), entry_price),
            "peak_profit": coerce_float(lot.get("peak_profit", 0.0), 0.0),
            "profit_pullback": 0.0,
            "drawdown_from_peak": 0.0,
            "trend_in_favor": False,
            "reversal_against_position": False,
            "weakening_against_position": False,
            "scorecard_reversal": False,
            "catastrophic_loss_close_allowed": False,
            "catastrophic_loss_reason": None,
            "profit_lock_sl": None,
            "held_seconds": _lot_held_seconds(lot),
            "recommended_action": "HOLD",
            "recommended_reason": "Market price unavailable — preserve the lot and wait for fresh data.",
            "trail_sl": None,
            "trail_tp": None,
        }
    atr_value = coerce_float(rule_inputs.get("atr", 0.0), 0.0)
    peak_close, peak_snapshot = should_force_profit_close(
        lot, current_price, rule_inputs, signal_score_state.get("overall", ""),
    )
    pnl_value = coerce_float(open_pnl_snapshot.get("pnl_value", 0.0), 0.0)
    pnl_pct = coerce_float(open_pnl_snapshot.get("pnl_pct", 0.0), 0.0)
    pnl = pnl_value
    pnl_source = open_pnl_snapshot.get("source", "MANUAL_FALLBACK")
    atr_multiple = peak_snapshot["atr_multiple"]
    zone = classify_lot_pnl_zone(pnl_value)
    profit_zone = zone == "PROFIT"
    loss_zone = zone == "LOSS"
    estimated_exit_fees = estimate_exit_regulatory_fees(lot, current_price)
    required_profit_buffer = get_required_profit_buffer_value(lot, current_price)
    estimated_net_pnl_value = pnl_value - estimated_exit_fees
    entry_price = coerce_float(open_pnl_snapshot.get("entry_price", peak_snapshot["entry_price"]), peak_snapshot["entry_price"])
    entry_notional = max(entry_price * get_lot_qty(lot), 0.0)
    estimated_net_pnl_pct = (estimated_net_pnl_value / entry_notional) * 100.0 if entry_notional > 0 else 0.0
    # Enforce an explicit gross-profit vs fees safety check: discretionary
    # profit-taking is blocked unless the gross profit exceeds the estimated
    # regulatory fees by at least `FEE_MULTIPLIER` (1.1x by default). This
    # prevents closing tiny winners where fees/slippage would consume gains.
    FEE_MULTIPLIER = 1.1
    fee_ratio_satisfied = True if estimated_exit_fees <= 0 else (pnl_value >= (estimated_exit_fees * FEE_MULTIPLIER))

    net_profit_buffer_cleared = (
        pnl_value >= required_profit_buffer
        and estimated_net_pnl_value > 0
        and fee_ratio_satisfied
    )

    pass
    adx = coerce_float(rule_inputs.get("adx", 0.0), 0.0)
    di_plus = coerce_float(rule_inputs.get("di_plus", 0.0), 0.0)
    di_minus = coerce_float(rule_inputs.get("di_minus", 0.0), 0.0)
    ema_signal = rule_inputs.get("ema_signal", "NEUTRAL")
    macd_signal = rule_inputs.get("macd_signal", "NEUTRAL")

    trend_in_favor = (
        adx >= ADX_ENTRY_THRESHOLD and (
            (side == "BUY" and di_plus >= di_minus and (ema_signal == "BULLISH" or macd_signal == "BULLISH"))
            or (side == "SELL" and di_minus >= di_plus and (ema_signal == "BEARISH" or macd_signal == "BEARISH"))
        )
    )
    reversal_against_position = (
        adx > 25 and (
            (side == "BUY" and ema_signal == "BEARISH" and macd_signal == "BEARISH")
            or (side == "SELL" and ema_signal == "BULLISH" and macd_signal == "BULLISH")
        )
    )
    weakening_against_position = sum([
        (side == "BUY" and rule_inputs.get("macd_hist_slope", 0.0) <= 0)
        or (side == "SELL" and rule_inputs.get("macd_hist_slope", 0.0) >= 0),
        rule_inputs.get("rsi_divergence_flag", False),
        rule_inputs.get("adx_slope", 0.0) < -0.5,
    ]) >= 2
    scorecard_reversal = (
        (side == "BUY" and signal_score_state.get("overall") == "STRONG SELL")
        or (side == "SELL" and signal_score_state.get("overall") == "STRONG BUY")
    )
    scorecard_opposing = (
        (side == "BUY" and signal_score_state.get("overall") in {"SELL", "STRONG SELL"})
        or (side == "SELL" and signal_score_state.get("overall") in {"BUY", "STRONG BUY"})
    )
    held_seconds = _lot_held_seconds(lot)
    catastrophic_loss_reason = get_catastrophic_loss_close_reason(
        lot, pnl_pct, atr_multiple, rule_inputs,
        signal_score_state, reversal_against_position, scorecard_reversal,
    )
    catastrophic_loss_close_allowed = catastrophic_loss_reason is not None
    profit_lock_sl = get_profit_lock_stop_loss(lot, current_price, atr_value)

    # --- PROFIT-PRIORITY LOT MANAGEMENT ---
    recommended_action = "HOLD"
    reason = "Trend intact or signals mixed."
    if peak_close and net_profit_buffer_cleared:
        recommended_action = "CLOSE"
        reason = peak_snapshot["force_close_reason"]
    elif peak_close:
        reason = (
            f"{peak_snapshot['force_close_reason']} Gross profit does not yet clear the required "
            f"net buffer (${required_profit_buffer:.2f})."
        )
    elif profit_zone and pnl_pct >= MIN_PROFIT_PCT_TO_TAKE:
        if not net_profit_buffer_cleared:
            reason = (
                f"Gross profit ({pnl_pct:+.2f}%) does not yet clear the required net buffer "
                f"(${required_profit_buffer:.2f} incl. est. fees) — keep holding."
            )
        elif trend_in_favor and not weakening_against_position and not scorecard_opposing:
            reason = f"Profitable ({pnl_pct:+.2f}%) and trend remains strong — holding with profit lock."
        else:
            recommended_action = "CLOSE"
            reason = f"Profit-taking: {pnl_pct:+.2f}% — momentum not strongly in favor, locking gains."
    elif profit_zone and pnl_pct >= 0.25 and (scorecard_reversal or scorecard_opposing):
        if net_profit_buffer_cleared:
            recommended_action = "CLOSE"
            reason = f"Profitable lot ({pnl_pct:+.2f}%) facing {signal_score_state.get('overall')} — closing to protect gains."
        else:
            reason = (
                f"Profitable lot ({pnl_pct:+.2f}%) is facing {signal_score_state.get('overall')}, "
                f"but the net buffer (${required_profit_buffer:.2f}) is not cleared yet."
            )
    elif profit_zone and pnl_pct >= 0.25 and weakening_against_position:
        if net_profit_buffer_cleared:
            recommended_action = "CLOSE"
            reason = f"Profit-taking: {pnl_pct:+.2f}% with weakening momentum — securing profit."
        else:
            reason = (
                f"Weakening momentum detected, but gross profit ({pnl_pct:+.2f}%) is still below the "
                f"required net buffer (${required_profit_buffer:.2f})."
            )
    elif loss_zone and catastrophic_loss_close_allowed:
        recommended_action = "CLOSE"
        reason = catastrophic_loss_reason
    elif loss_zone:
        reason = (
            f"Loss zone ({pnl_pct:+.2f}%) — deterministic HOLD. "
            "Do not realise a loss unless catastrophic conditions are confirmed."
        )
    elif profit_zone and not net_profit_buffer_cleared:
        reason = (
            f"Gross profit is positive but below the required net buffer (${required_profit_buffer:.2f}) — keep holding."
        )

    # --- TP sanity guard (post-decision): if the AI/snapshot recommends CLOSE
    #     but the lot's configured TP would realise a non-positive net profit
    #     (or would not clear the required net buffer), override to HOLD.
    tp_price = coerce_float(lot.get("tp", 0.0), 0.0)
    # Fast deterministic check: if the configured TP sits at or below the
    # recorded entry price, it would realise a loss — block CLOSEs quickly.
    entry_price_for_tp_check = coerce_float(open_pnl_snapshot.get("entry_price", entry_price), entry_price)
    if tp_price > 0 and recommended_action == "CLOSE" and not peak_close:
        if tp_price <= entry_price_for_tp_check:
            recommended_action = "HOLD"
            reason = (
                f"TP at ${tp_price:.4f} is at/below entry ${entry_price_for_tp_check:.4f}; blocking loss-taking TP."
            )
        else:
            try:
                implied = calculate_realized_lot_profit_details(lot, tp_price)
                implied_net_profit = coerce_float(implied.get("net_profit_value", 0.0), 0.0)
            except Exception:
                implied_net_profit = None

            if implied_net_profit is not None:
                if implied_net_profit <= 0:
                    recommended_action = "HOLD"
                    reason = (
                        f"TP at ${tp_price:.4f} would not clear fees/net profit (est ${implied_net_profit:.2f}); holding instead."
                    )
                elif implied_net_profit < required_profit_buffer:
                    recommended_action = "HOLD"
                    reason = (
                        f"TP at ${tp_price:.4f} yields net ${implied_net_profit:.2f} which is below required buffer ${required_profit_buffer:.2f}; holding."
                    )

    trail_sl = None
    trail_tp = None
    if recommended_action == "HOLD" and profit_zone and profit_lock_sl is not None:
        trail_sl = profit_lock_sl
        if trend_in_favor and atr_multiple >= 1.0 and current_price > 0:
            buffer = atr_value * 0.15 if atr_value > 0 else current_price * 0.0015
            if side == "BUY":
                trail_tp = max(coerce_float(lot.get("tp", current_price), current_price), current_price + buffer)
            else:
                trail_tp = min(coerce_float(lot.get("tp", current_price), current_price), current_price - buffer)
        if not net_profit_buffer_cleared:
            reason = (
                f"Hold winner with profit-lock stop beyond entry ({pnl_pct:+.2f}%). "
                f"Gross profit still needs to clear the required net buffer (${required_profit_buffer:.2f})."
            )
        else:
            reason = f"Hold winner with profit-lock stop beyond entry ({pnl_pct:+.2f}%)."

    return {
        "side": side,
        "qty": get_lot_qty(lot),
        "entry_price": entry_price,
        "market_price": current_price,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "pnl_value": pnl_value,
        "pnl_source": pnl_source,
        "estimated_exit_fees": estimated_exit_fees,
        "required_profit_buffer": required_profit_buffer,
        "estimated_net_pnl_value": estimated_net_pnl_value,
        "estimated_net_pnl_pct": estimated_net_pnl_pct,
        "net_profit_buffer_cleared": net_profit_buffer_cleared,
        "zone": zone,
        "profit_zone": profit_zone,
        "loss_zone": loss_zone,
        "atr_multiple": atr_multiple,
        "peak_price": peak_snapshot["peak_price"],
        "peak_profit": peak_snapshot["peak_profit"],
        "profit_pullback": peak_snapshot["profit_pullback"],
        "drawdown_from_peak": peak_snapshot["drawdown_from_peak"],
        "trend_in_favor": trend_in_favor,
        "reversal_against_position": reversal_against_position,
        "weakening_against_position": weakening_against_position,
        "scorecard_reversal": scorecard_reversal,
        "catastrophic_loss_close_allowed": catastrophic_loss_close_allowed,
        "catastrophic_loss_reason": catastrophic_loss_reason,
        "profit_lock_sl": profit_lock_sl,
        "held_seconds": held_seconds,
        "recommended_action": recommended_action,
        "recommended_reason": reason,
        "trail_sl": round(trail_sl, 4) if trail_sl is not None else None,
        "trail_tp": round(trail_tp, 4) if trail_tp is not None else None,
    }


# ------------------------------------------------------------------ #
#  Entry-filter snapshot
# ------------------------------------------------------------------ #

def build_entry_rule_snapshot(rule_inputs, sentiment_snapshot, market_direction,
                              history_stats, signal_score_state, at_or_over_capacity,
                              short_entry_status=None):
    """Build a dict describing which entry gates are satisfied / blocked."""
    market_direction = market_direction or "FLAT"
    rule_inputs = normalize_directional_level_flags(rule_inputs)
    sentiment_snapshot = apply_sentiment_technical_guard(sentiment_snapshot, rule_inputs)
    sentiment_score = int(sentiment_snapshot.get("effective_score", sentiment_snapshot.get("score", 0)))
    adx_value = coerce_float(rule_inputs.get("adx", 0.0), 0.0)
    rsi_value = coerce_float(rule_inputs.get("rsi", 50.0), 50.0)
    short_entry_status = dict(short_entry_status or get_short_entry_status())
    short_entries_available = bool(short_entry_status.get("available", False))
    short_entries_status_reason = str(
        short_entry_status.get("reason", "Short-entry status unavailable.")
    ).strip() or "Short-entry status unavailable."
    directional_filters = _get_directional_filters(rule_inputs)
    technical_trend_conflict = bool(sentiment_snapshot.get("technical_trend_conflict", False))
    technical_trend_conflict_side = str(sentiment_snapshot.get("technical_trend_conflict_side") or "").upper().strip()
    technical_trend_conflict_reason = str(sentiment_snapshot.get("technical_trend_conflict_reason") or "").strip()

    # Fresh directional entries now require confirmed 1-minute ADX strength and
    # same-side 15-minute EMA alignment. HTF no longer lowers the ADX bar.
    htf_confirms_buy = directional_filters["buy_htf_aligned"]
    htf_confirms_sell = directional_filters["sell_htf_aligned"]
    effective_adx_threshold = ADX_CONFIRMED_TREND_THRESHOLD
    trend_entry_ready = (
        adx_value >= effective_adx_threshold
        and not directional_filters["range_filter_active"]
    )

    confluence_snapshot = {
        "buy_weight": signal_score_state.get("buy_weight", 0.0),
        "sell_weight": signal_score_state.get("sell_weight", 0.0),
        "weighted_bias": signal_score_state.get("weighted_bias", "HOLD/NEUTRAL"),
        "strong_bullish_sentiment": signal_score_state.get("strong_bullish_sentiment", False),
        "strong_bearish_sentiment": signal_score_state.get("strong_bearish_sentiment", False),
        "major_buy_alignment_count": signal_score_state.get("major_buy_alignment_count", 0),
        "major_sell_alignment_count": signal_score_state.get("major_sell_alignment_count", 0),
        "reversal_buy_setup": signal_score_state.get("reversal_buy_setup", False),
        "reversal_sell_setup": signal_score_state.get("reversal_sell_setup", False),
        "decision_hierarchy": signal_score_state.get("decision_hierarchy", ""),
    }
    buy_votes = confluence_snapshot["major_buy_alignment_count"]
    sell_votes = confluence_snapshot["major_sell_alignment_count"]

    score_overall = signal_score_state.get("overall", "HOLD/NEUTRAL")
    signal_tie = signal_score_state.get("bull_count", 0) == signal_score_state.get("bear_count", 0)
    news_contradiction = sentiment_snapshot.get("macro_shock", False) and not confluence_snapshot["reversal_buy_setup"] and (
        (score_overall in {"BUY", "STRONG BUY"} and sentiment_score < 0)
        or (score_overall in {"SELL", "STRONG SELL"} and sentiment_score > 0)
    )
    recent_trade_block = False
    recent_entry_hard_block = False
    recent_close_reentry_block = False
    overtrade_buy_block = history_stats.get("buy_actions", 0) >= OVERTRADE_SAME_DIR_LIMIT and score_overall != "STRONG BUY"
    overtrade_sell_block = history_stats.get("sell_actions", 0) >= OVERTRADE_SAME_DIR_LIMIT and score_overall != "STRONG SELL"

    # --- HARD BLOCKS: physical impossibility only ---
    buy_hard_block_reasons = []
    if at_or_over_capacity:
        buy_hard_block_reasons.append("at/over max position capacity")
    buy_hard_blocked = len(buy_hard_block_reasons) > 0
    sell_hard_block_reasons = []
    if at_or_over_capacity:
        sell_hard_block_reasons.append("at/over max position capacity")
    if not short_entries_available:
        sell_hard_block_reasons.append(short_entries_status_reason)
    sell_hard_blocked = len(sell_hard_block_reasons) > 0

    # --- SOFT GATES: advisory signals ---
    buy_warnings = []
    if directional_filters["range_filter_active"]:
        buy_warnings.append(directional_filters["range_filter_reason"])
    elif not trend_entry_ready and not confluence_snapshot["reversal_buy_setup"]:
        buy_warnings.append(f"ADX low ({adx_value:.1f} < {effective_adx_threshold:.0f})")
    if not htf_confirms_buy:
        buy_warnings.append(directional_filters["buy_signal_reason"])
    if buy_votes < REVERSAL_SETUP_CONFIRMATIONS:
        buy_warnings.append(f"Only {buy_votes}/3 major bullish confirmations (want {REVERSAL_SETUP_CONFIRMATIONS}+)")
    if market_direction not in {"FLAT", "BUY"}:
        buy_warnings.append(f"Book direction is {market_direction}")
    if news_contradiction:
        buy_warnings.append("Macro shock contradicts technical direction")
    if technical_trend_conflict and technical_trend_conflict_side == "BUY":
        buy_warnings.append(technical_trend_conflict_reason)
    if (confluence_snapshot["weighted_bias"] != "BUY"
            and score_overall not in {"BUY", "STRONG BUY"}
            and not confluence_snapshot["reversal_buy_setup"]):
        buy_warnings.append(
            f"Weighted confluence is {confluence_snapshot['weighted_bias']} "
            f"(BUY={confluence_snapshot['buy_weight']:.2f} vs SELL={confluence_snapshot['sell_weight']:.2f})"
        )
    if overtrade_buy_block:
        buy_warnings.append(f"{history_stats.get('buy_actions', 0)}+ BUYs today (limit {OVERTRADE_SAME_DIR_LIMIT})")

    sell_warnings = []
    if directional_filters["range_filter_active"]:
        sell_warnings.append(directional_filters["range_filter_reason"])
    elif not trend_entry_ready and not confluence_snapshot["reversal_sell_setup"]:
        sell_warnings.append(f"ADX low ({adx_value:.1f} < {effective_adx_threshold:.0f})")
    if not htf_confirms_sell:
        sell_warnings.append(directional_filters["sell_signal_reason"])
    if sell_votes < REVERSAL_SETUP_CONFIRMATIONS:
        sell_warnings.append(f"Only {sell_votes}/3 major bearish confirmations (want {REVERSAL_SETUP_CONFIRMATIONS}+)")
    if market_direction not in {"FLAT", "SELL"}:
        sell_warnings.append(f"Book direction is {market_direction}")
    if news_contradiction:
        sell_warnings.append("Macro shock contradicts technical direction")
    if technical_trend_conflict and technical_trend_conflict_side == "SELL":
        sell_warnings.append(technical_trend_conflict_reason)
    if (confluence_snapshot["weighted_bias"] != "SELL"
            and score_overall not in {"SELL", "STRONG SELL"}
            and not confluence_snapshot["reversal_sell_setup"]):
        sell_warnings.append(
            f"Weighted confluence is {confluence_snapshot['weighted_bias']} "
            f"(BUY={confluence_snapshot['buy_weight']:.2f} vs SELL={confluence_snapshot['sell_weight']:.2f})"
        )
    if overtrade_sell_block:
        sell_warnings.append(f"{history_stats.get('sell_actions', 0)}+ SELLs today (limit {OVERTRADE_SAME_DIR_LIMIT})")

    weighted_buy_ready = (
        trend_entry_ready
        and directional_filters["buy_signal_allowed"]
        and not (technical_trend_conflict and technical_trend_conflict_side == "BUY")
        and (
            score_overall in {"BUY", "STRONG BUY"}
            or confluence_snapshot["weighted_bias"] == "BUY"
            or confluence_snapshot["reversal_buy_setup"]
        )
    )
    weighted_sell_ready = (
        trend_entry_ready
        and directional_filters["sell_signal_allowed"]
        and not (technical_trend_conflict and technical_trend_conflict_side == "SELL")
        and (
            score_overall in {"SELL", "STRONG SELL"}
            or confluence_snapshot["weighted_bias"] == "SELL"
            or confluence_snapshot["reversal_sell_setup"]
        )
    )
    buy_ready = not buy_hard_blocked and weighted_buy_ready
    sell_ready = not sell_hard_blocked and weighted_sell_ready

    return {
        "buy_votes": buy_votes,
        "sell_votes": sell_votes,
        "buy_ready": buy_ready,
        "sell_ready": sell_ready,
        "weighted_buy_ready": weighted_buy_ready,
        "weighted_sell_ready": weighted_sell_ready,
        "buy_hard_blocked": buy_hard_blocked,
        "buy_hard_block_reasons": buy_hard_block_reasons,
        "sell_hard_blocked": sell_hard_blocked,
        "sell_hard_block_reasons": sell_hard_block_reasons,
        "buy_warnings": buy_warnings,
        "sell_warnings": sell_warnings,
        "trend_entry_ready": trend_entry_ready,
        "effective_adx_threshold": effective_adx_threshold,
        "htf_confirms_buy": htf_confirms_buy,
        "htf_confirms_sell": htf_confirms_sell,
        "range_filter_active": directional_filters["range_filter_active"],
        "range_filter_reason": directional_filters["range_filter_reason"],
        "buy_signal_allowed": directional_filters["buy_signal_allowed"],
        "sell_signal_allowed": directional_filters["sell_signal_allowed"],
        "buy_signal_reason": directional_filters["buy_signal_reason"],
        "sell_signal_reason": directional_filters["sell_signal_reason"],
        "technical_trend_conflict": technical_trend_conflict,
        "technical_trend_conflict_side": technical_trend_conflict_side,
        "technical_trend_conflict_reason": technical_trend_conflict_reason,
        "short_entries_config_enabled": bool(short_entry_status.get("config_enabled", False)),
        "short_entries_broker_shortable": short_entry_status.get("broker_shortable"),
        "short_entries_available": short_entries_available,
        "short_entries_status_reason": short_entries_status_reason,
        "signal_tie": signal_tie,
        "news_contradiction": news_contradiction,
        "recent_trade_block": recent_trade_block,
        "recent_entry_hard_block": recent_entry_hard_block,
        "recent_close_reentry_block": recent_close_reentry_block,
        "overtrade_buy_block": overtrade_buy_block,
        "overtrade_sell_block": overtrade_sell_block,
        "market_direction": market_direction,
        "at_or_over_capacity": at_or_over_capacity,
        **confluence_snapshot,
    }


# ------------------------------------------------------------------ #
#  Deterministic AI-decision enforcement
# ------------------------------------------------------------------ #

def enforce_ai_trade_decision(ai_payload, entry_rule_snapshot, ledger=None,
                               signal_score_state=None, lot_management_snapshots=None):
    """Deterministically enforce authoritative entry and lot-management rules."""
    payload = dict(ai_payload or {})
    decision = str(payload.get("new_trade_decision", "HOLD")).upper().strip()
    original_reason = str(payload.get("reason", "")).strip()
    original_detailed_reasoning = str(payload.get("detailed_reasoning", original_reason)).strip()
    lower_reason = original_reason.lower()
    if re.search(r'<[^>]+>', original_reason):
        original_reason = ""
        lower_reason = ""
    if re.search(r'<[^>]+>', original_detailed_reasoning):
        original_detailed_reasoning = ""
    if "buy_hard_blocked is true" in lower_reason and not entry_rule_snapshot.get("buy_hard_blocked", False):
        original_reason = ""
        original_detailed_reasoning = ""
        lower_reason = ""
    if "buy_hard_blocked is false" in lower_reason and entry_rule_snapshot.get("buy_hard_blocked", False):
        original_reason = ""
        original_detailed_reasoning = ""
        lower_reason = ""
    reason_notes = []
    overall = signal_score_state.get("overall", "HOLD/NEUTRAL") if signal_score_state else "HOLD/NEUTRAL"
    managed = dict(payload.get("manage_open_positions", {}))
    loss_zone_open_lots = []
    short_entry_status = get_short_entry_status(entry_rule_snapshot, check_broker=True)

    # SELL handling: respect the authoritative short-entry gate before
    # permitting a fresh short recommendation to survive enforcement.
    if decision == "SELL":
        if not short_entry_status.get("available", False):
            payload["new_trade_decision"] = "HOLD"
            decision = "HOLD"
            reason_notes.append(
                f"SELL→HOLD: {short_entry_status.get('reason', 'Short entries are unavailable.')}"
            )

    # LOT SNAPSHOTS ARE AUTHORITATIVE
    if signal_score_state and ledger:
        rejected_ai_closes = []
        rejected_loss_closes = []
        forced_sl_ratcheted_lots = []
        for lot in ledger:
            lot_id = lot["id"]
            if lot_id not in managed:
                continue
            snapshot = (lot_management_snapshots or {}).get(lot_id, {})
            managed_action = str(managed.get(lot_id, {}).get("action", "HOLD")).upper()
            # Allow the AI to close legacy/manual lots even when the
            # authoritative per-lot snapshot does not explicitly recommend
            # a CLOSE. Historically some manually-created or legacy lots
            # (ids starting with "manual_") represented external state or
            # migrations where human/AI intent should take precedence.
            # Preserve existing deterministic protections for non-manual
            # lots: they still cannot be closed by AI unless the snapshot
            # also requests CLOSE.
            if managed_action == "CLOSE" and snapshot.get("recommended_action") != "CLOSE":
                lot_id_str = str(lot_id or "")
                if lot_id_str.startswith("manual_"):
                    # Honor AI's explicit CLOSE for manual/legacy lots.
                    # Leave `managed[lot_id]` as provided by the AI.
                    pass
                else:
                    managed[lot_id] = {
                        "action": "HOLD",
                        "sl": managed.get(lot_id, {}).get("sl", lot.get("sl", 0.0)),
                        "tp": managed.get(lot_id, {}).get("tp", lot.get("tp", 0.0)),
                        "expectation": managed.get(lot_id, {}).get("expectation", ""),
                    }
                    rejected_ai_closes.append(lot_id)
                    managed_action = "HOLD"

            # Loss-zone lots are held by default. Only catastrophic snapshots may close them.
            if snapshot.get("loss_zone") and managed_action == "CLOSE" and not snapshot.get("catastrophic_loss_close_allowed", False):
                managed[lot_id] = {
                    "action": "HOLD",
                    "sl": managed.get(lot_id, {}).get("sl", lot.get("sl", 0.0)),
                    "tp": managed.get(lot_id, {}).get("tp", lot.get("tp", 0.0)),
                    "expectation": managed.get(lot_id, {}).get("expectation", ""),
                }
                rejected_loss_closes.append(lot_id)
                managed_action = "HOLD"

            # Strict SL ratchet: once a winner's stop is raised, AI can tighten it
            # further but it is never allowed to move that stop backward.
            profit_lock_sl = coerce_float(snapshot.get("profit_lock_sl", 0.0), 0.0)
            if profit_lock_sl > 0 and managed_action in {"HOLD", "UPDATE"}:
                existing_target_sl = coerce_float(
                    managed.get(lot_id, {}).get("sl", lot.get("sl", 0.0)),
                    lot.get("sl", 0.0),
                )
                existing_sl = coerce_float(lot.get("sl", 0.0), 0.0)
                floor_sl = profit_lock_sl if profit_lock_sl > 0 else existing_sl
                if str(lot.get("side", "BUY")).upper() == "SELL":
                    baseline_sl = existing_target_sl if existing_target_sl > 0 else floor_sl
                    adjusted_sl = min(baseline_sl, floor_sl) if floor_sl > 0 else baseline_sl
                else:
                    adjusted_sl = max(existing_target_sl, floor_sl) if floor_sl > 0 else existing_target_sl
                if round(adjusted_sl, 4) != round(existing_target_sl, 4):
                    managed[lot_id]["sl"] = round(adjusted_sl, 4)
                    managed[lot_id]["action"] = "UPDATE"
                    forced_sl_ratcheted_lots.append(lot_id)

            if managed.get(lot_id, {}).get("action") == "UPDATE":
                current_sl = round(coerce_float(lot.get("sl", 0.0), 0.0), 4)
                current_tp = round(coerce_float(lot.get("tp", 0.0), 0.0), 4)
                target_sl = round(coerce_float(managed[lot_id].get("sl", current_sl), current_sl), 4)
                target_tp = round(coerce_float(managed[lot_id].get("tp", current_tp), current_tp), 4)
                if target_sl == current_sl and target_tp == current_tp:
                    managed[lot_id]["action"] = "HOLD"
            if snapshot.get("loss_zone"):
                loss_zone_open_lots.append(lot_id)
        if rejected_ai_closes:
            payload["manage_open_positions"] = managed
            reason_notes.append(
                "AI CLOSE→HOLD: ignored non-authoritative close requests for "
                + ", ".join(rejected_ai_closes) + "."
            )
        if rejected_loss_closes:
            payload["manage_open_positions"] = managed
            reason_notes.append(
                "AI CLOSE→HOLD: loss-zone safeguard blocked closes for "
                + ", ".join(rejected_loss_closes) + "."
            )
        if forced_sl_ratcheted_lots:
            payload["manage_open_positions"] = managed
            reason_notes.append(
                "Strict SL ratchet enforced for "
                + ", ".join(forced_sl_ratcheted_lots) + "."
            )

    authoritative_buy_bias = (
        overall in {"BUY", "STRONG BUY"}
        or entry_rule_snapshot.get("weighted_buy_ready", False)
        or entry_rule_snapshot.get("reversal_buy_setup", False)
    )
    buy_layering_blocked = bool(loss_zone_open_lots)
    # Per tradebot-0009: allow opening fresh entries when the SIGNAL SCORECARD
    # is STRONG BUY even if existing lots are currently in the loss zone.
    # Hard entry locks (buy_hard_blocked) still apply and will be enforced
    # further down in the authoritative_buy_bias branch.
    buy_blocked_by_loss_zone = False
    # Allow exceptions to the loss-zone buy-block when either the overall
    # SIGNAL SCORECARD is STRONG BUY (existing behaviour) OR the scalp
    # execution flow explicitly signals a BUY (e.g. SCALP_FAST_PATH or
    # SCALP_LLM_ASSISTED). Only block BUY when the bot is also at/over
    # capacity — otherwise allow fresh entries despite existing loss-zone lots
    # as requested in tradebot-0034.
    scalp_override = str(payload.get("execution_mode", "")).upper().startswith("SCALP")
    if (
        buy_layering_blocked
        and not (overall == "STRONG BUY" or scalp_override)
        and (authoritative_buy_bias or payload.get("new_trade_decision") == "BUY")
        and entry_rule_snapshot.get("at_or_over_capacity", False)
    ):
        payload["new_trade_decision"] = "HOLD"
        reason_notes.append(
            "BUY→HOLD: open loss-zone lots present ("
            + ", ".join(loss_zone_open_lots)
            + "); capacity exhausted — do not add fresh longs while existing entries are underwater."
        )
        buy_blocked_by_loss_zone = True
    if authoritative_buy_bias and not buy_blocked_by_loss_zone:
        if entry_rule_snapshot.get("buy_hard_blocked", False):
            # Optionally allow STRONG BUY to override hard buy locks if the
            # repository config explicitly enables this behaviour.
            if getattr(config_manager, "ALLOW_STRONG_BUY_OVERRIDE_HARD_BLOCKS", False) and overall == "STRONG BUY":
                if payload.get("new_trade_decision") != "BUY":
                    payload["new_trade_decision"] = "BUY"
                    reason_notes.append(
                        "FORCED BUY: STRONG BUY override of hard entry lock active."
                    )
            else:
                payload["new_trade_decision"] = "HOLD"
                block_reasons = entry_rule_snapshot.get("buy_hard_block_reasons", [])
                if block_reasons:
                    reason_notes.append(f"BUY blocked: {'; '.join(block_reasons)}.")
                else:
                    reason_notes.append("BUY blocked: hard entry lockout active.")
        else:
            if payload.get("new_trade_decision") != "BUY":
                payload["new_trade_decision"] = "BUY"
                if entry_rule_snapshot.get("reversal_buy_setup", False):
                    reason_notes.append(
                        "FORCED BUY: bullish reversal override approved by strong sentiment and major signal majority."
                    )
                else:
                    reason_notes.append(f"FORCED BUY: scorecard/weighted confluence={overall} and capacity is available.")
            warnings = entry_rule_snapshot.get("buy_warnings", [])
            if warnings:
                reason_notes.append(f"Advisory warnings acknowledged: {'; '.join(warnings)}")
    elif payload.get("new_trade_decision") == "BUY":
        payload["new_trade_decision"] = "HOLD"
        reason_notes.append(f"BUY→HOLD: scorecard={overall}.")

    # ------------------------------------------------------------------ #
    #  Symmetric SELL handling for shortable symbols (tradebot-0009 follow-up)
    # ------------------------------------------------------------------ #
    # Do not allow the SELL-handling path to overwrite a previously-forced BUY
    # (e.g. reversal/strong-buy overrides). If a BUY has already been set by
    # the authoritative buy branch above, preserve it.
    if payload.get("new_trade_decision") != "BUY":
        authoritative_sell_bias = (
            overall in {"SELL", "STRONG SELL"}
            or entry_rule_snapshot.get("weighted_sell_ready", False)
            or entry_rule_snapshot.get("reversal_sell_setup", False)
        )
        sell_layering_blocked = bool(loss_zone_open_lots)
        # Symmetric behaviour to BUY: only block fresh shorts when loss-zone
        # lots exist and the bot is at/over capacity. Allow fresh shorts when
        # capacity is available (unless STRONG SELL or scalp override applies).
        if (
            sell_layering_blocked
            and overall != "STRONG SELL"
            and (authoritative_sell_bias or payload.get("new_trade_decision") == "SELL")
            and entry_rule_snapshot.get("at_or_over_capacity", False)
        ):
            payload["new_trade_decision"] = "HOLD"
            reason_notes.append(
                "SELL→HOLD: open loss-zone lots present ("
                + ", ".join(loss_zone_open_lots)
                + "); capacity exhausted — do not add fresh shorts while existing entries are underwater."
            )
        elif authoritative_sell_bias:
            if entry_rule_snapshot.get("sell_hard_blocked", False):
                payload["new_trade_decision"] = "HOLD"
                block_reasons = entry_rule_snapshot.get("sell_hard_block_reasons", [])
                if block_reasons:
                    reason_notes.append(f"SELL blocked: {'; '.join(block_reasons)}.")
                else:
                    reason_notes.append("SELL blocked: hard entry lockout active.")
            else:
                if short_entry_status.get("available", False):
                    if payload.get("new_trade_decision") != "SELL":
                        payload["new_trade_decision"] = "SELL"
                        reason_notes.append(
                            f"FORCED SELL: scorecard/weighted confluence={overall} and shorting is available."
                        )
                else:
                    payload["new_trade_decision"] = "HOLD"
                    reason_notes.append(
                        f"SELL→HOLD: {short_entry_status.get('reason', 'Short entries are unavailable.')}"
                    )

    # DETERMINISTIC LOT CLOSURE
    if signal_score_state and ledger:
        forced_any = False
        for lot in ledger:
            lot_id = lot["id"]
            snapshot = (lot_management_snapshots or {}).get(lot_id, {})
            if snapshot.get("recommended_action") != "CLOSE":
                continue
            if lot_id not in managed or managed[lot_id].get("action") != "CLOSE":
                managed[lot_id] = {
                    "action": "CLOSE",
                    "sl": lot.get("sl", 0),
                    "tp": lot.get("tp", 0),
                    "expectation": managed.get(lot_id, {}).get("expectation", ""),
                }
                forced_any = True
        if forced_any:
            payload["manage_open_positions"] = managed
            reason_notes.append("FORCED CLOSE: authoritative lot snapshots require an exit.")

    if reason_notes:
        payload["reason"] = " | ".join(part for part in [original_reason, *reason_notes] if part)
        payload["detailed_reasoning"] = " ".join(
            part for part in [original_detailed_reasoning or original_reason, *reason_notes] if part
        )
    else:
        payload["reason"] = original_reason or "No explanation provided by AI."
        payload["detailed_reasoning"] = original_detailed_reasoning or payload["reason"]

    return payload


# ------------------------------------------------------------------ #
#  Compact summary formatting
# ------------------------------------------------------------------ #

def compact_technical_summary(tech_summary=None, rule_inputs=None):
    """One-line technical summary for Telegram messages."""
    if rule_inputs:
        vwap_str = f"VWAP {rule_inputs.get('price_vs_vwap', 'N/A')}" if rule_inputs.get('vwap') else ""
        obv_str = f"OBV {rule_inputs.get('obv_signal', 'N/A')}"
        base = (
            f"RSI {rule_inputs['rsi']:.2f} {rule_inputs['rsi_state']} | "
            f"MACD {rule_inputs['macd_signal']} {rule_inputs['macd_momentum_state']} | "
            f"ADX {rule_inputs['adx']:.2f} slope {rule_inputs['adx_slope']:+.4f} | "
            f"ATR ${rule_inputs['atr']:.4f}"
        )
        extras = [s for s in [vwap_str, obv_str] if s]
        if extras:
            base += " | " + " | ".join(extras)
        return base

    if not tech_summary or tech_summary == "Technical signals currently unavailable.":
        return "Math unavailable"

    rsi_match = re.search(r'RSI \(14\): ([0-9.]+) \(([^)]+)\)', tech_summary)
    macd_match = re.search(r'MACD: (Bullish|Bearish)[^\n]*\(([^)]+)\)', tech_summary)
    adx_match = re.search(r'ADX \(Trend Strength\): ([0-9.]+) \(([^)]+)\)', tech_summary)
    atr_match = re.search(r'Volatility \(ATR 14\): \$([0-9.]+)', tech_summary)

    parts = []
    if rsi_match:
        parts.append(f"RSI {rsi_match.group(1)} {rsi_match.group(2)}")
    if macd_match:
        parts.append(f"MACD {macd_match.group(1)} {macd_match.group(2)}")
    if adx_match:
        parts.append(f"ADX {adx_match.group(1)} {adx_match.group(2)}")
    if atr_match:
        parts.append(f"ATR ${atr_match.group(1)}")
    return " | ".join(parts[:4]) if parts else "Math available"


def compact_sentiment_summary(news_sentiment, news_llm_sentiment, sentiment_snapshot=None):
    """One-line sentiment summary for Telegram messages."""
    # Keep the cycle summary short, but surface the provider label plus the
    # directional confidence percentage so the admin sees the modeled bias.
    if sentiment_snapshot is not None:
        provider_label = str(sentiment_snapshot.get('provider', 'PLUTUS')).upper()
        provider_bias = str(
            sentiment_snapshot.get('provider_bias', sentiment_snapshot.get('finbert_bias', 'UNKNOWN'))
        ).upper()
        provider_confidence = int(coerce_float(
            sentiment_snapshot.get('provider_confidence', sentiment_snapshot.get('llm_confidence', 0)),
            0,
        ))
        effective_score = int(coerce_float(
            sentiment_snapshot.get('effective_score', sentiment_snapshot.get('score', 0)),
            sentiment_snapshot.get('score', 0),
        ))
        effective_bias = _normalize_sentiment_direction(
            sentiment_snapshot.get('effective_bias', sentiment_snapshot.get('bias', 'NEUTRAL'))
        )
        summary = (
            f"Sent {sentiment_snapshot.get('score', 0)} {sentiment_snapshot.get('bias', 'NEUTRAL')} | "
            f"{provider_label} {provider_bias} {provider_confidence}%"
        )
        summary = (
            f"Sent {effective_score} {effective_bias} | "
            f"{provider_label} {provider_bias} {provider_confidence}%"
        )
        if sentiment_snapshot.get('technical_trend_conflict'):
            conflict_side = str(sentiment_snapshot.get('technical_trend_conflict_side') or '').upper().strip()
            if conflict_side:
                summary += f" | VWAP guard {conflict_side}"
            else:
                summary += " | VWAP guard"
        return summary

    provider_bias = "Unknown"
    provider_confidence = 0
    bias_match = re.search(r'Bias:\s*([A-Za-z]+)', str(news_sentiment or ''), re.IGNORECASE)
    if bias_match:
        provider_bias = bias_match.group(1)
    confidence_match = re.search(
        r'Confidence:\s*([0-9]{1,3})',
        f"{news_sentiment or ''}\n{news_llm_sentiment or ''}",
        re.IGNORECASE,
    )
    if confidence_match:
        provider_confidence = int(coerce_float(confidence_match.group(1), 0))

    if provider_confidence > 0:
        return f"PLUTUS {provider_bias} {provider_confidence}%"
    return f"PLUTUS {provider_bias}"


def format_lot_management_snapshots(lot_snapshots):
    """JSON-formatted snapshots for the LLM prompt."""
    if not lot_snapshots:
        return "{}"
    return json.dumps(lot_snapshots, indent=2)


# ------------------------------------------------------------------ #
#  ATR-based risk levels
# ------------------------------------------------------------------ #

def extract_atr_value(tech_summary):
    """Pull the ATR value out of a human-readable tech-summary string."""
    if not tech_summary:
        return None
    match = re.search(r'Volatility \(ATR 14\): \$([0-9]+(?:\.[0-9]+)?)', tech_summary)
    if not match:
        return None
    try:
        return float(match.group(1))
    except Exception:
        return None


def get_adjusted_risk_buffers(reference_price, atr_value, roll_date_active=False):
    """Return ``(risk_buffer, reward_buffer)`` based on ATR."""
    if reference_price <= 0:
        return 0.0, 0.0
    risk_buffer = (atr_value * 2.0) if atr_value and atr_value > 0 else reference_price * 0.008
    reward_buffer = risk_buffer * 1.5
    if roll_date_active:
        risk_buffer *= 0.8
        reward_buffer *= 0.8
    return risk_buffer, reward_buffer


def get_default_risk_levels(reference_price, atr_value, side="BUY", roll_date_active=False):
    """Return ``(default_sl, default_tp)`` for a new entry."""
    if reference_price <= 0:
        return 0.0, 0.0
    risk_buffer, reward_buffer = get_adjusted_risk_buffers(reference_price, atr_value, roll_date_active)
    side = str(side).upper()
    if side == "SELL":
        return reference_price + risk_buffer, reference_price - reward_buffer
    return reference_price - risk_buffer, reference_price + reward_buffer


def normalize_risk_levels(sl_value, tp_value, reference_price, atr_value,
                          side="BUY", roll_date_active=False):
    """Validate and correct SL/TP values, falling back to ATR-based defaults."""
    side = str(side).upper()
    default_sl, default_tp = get_default_risk_levels(reference_price, atr_value, side, roll_date_active)

    sl = coerce_float(sl_value, 0.0)
    tp = coerce_float(tp_value, 0.0)

    if side == "SELL":
        if sl <= 0 or sl <= reference_price:
            sl = default_sl
        if tp <= 0 or tp >= reference_price:
            tp = default_tp
        if tp >= sl:
            sl, tp = default_sl, default_tp
    else:
        if sl <= 0 or sl >= reference_price:
            sl = default_sl
        if tp <= 0 or tp <= reference_price:
            tp = default_tp
        if tp <= sl:
            sl, tp = default_sl, default_tp

    return round(sl, 4), round(tp, 4)


def get_scalp_risk_levels(reference_price, atr_value, side="BUY"):
    """Return ultra-tight ATR-driven scalp risk levels."""
    reference_price = coerce_float(reference_price, 0.0)
    atr_value = coerce_float(atr_value, 0.0)
    if reference_price <= 0:
        return 0.0, 0.0

    risk_buffer = atr_value * SCALP_SL_ATR_MULTIPLIER if atr_value > 0 else reference_price * 0.003
    reward_buffer = atr_value * SCALP_TP_ATR_MULTIPLIER if atr_value > 0 else reference_price * 0.0045
    side = str(side).upper()
    if side == "SELL":
        return round(reference_price + risk_buffer, 4), round(reference_price - reward_buffer, 4)
    return round(reference_price - risk_buffer, 4), round(reference_price + reward_buffer, 4)


def get_scalp_spread_threshold(reference_price, atr_value):
    """Return the maximum spread tolerated for a viable scalp entry."""
    reference_price = coerce_float(reference_price, 0.0)
    atr_value = coerce_float(atr_value, 0.0)
    if reference_price <= 0:
        return 0.0

    pct_cap = reference_price * (SCALP_MAX_SPREAD_PCT / 100.0)
    atr_cap = atr_value * SCALP_MAX_SPREAD_ATR_FRACTION if atr_value > 0 else pct_cap
    threshold = min(cap for cap in [pct_cap, atr_cap] if cap > 0)
    return round(threshold, 4)


def evaluate_scalp_spread_guard(quote_snapshot, reference_price, atr_value):
    """Return whether the current bid/ask spread is tight enough to scalp."""
    spread_threshold = get_scalp_spread_threshold(reference_price, atr_value)
    if not quote_snapshot:
        return False, "Live quote unavailable for scalp spread validation.", 0.0, spread_threshold

    bid_price = coerce_float(quote_snapshot.get("bid_price", 0.0), 0.0)
    ask_price = coerce_float(quote_snapshot.get("ask_price", 0.0), 0.0)
    spread = coerce_float(quote_snapshot.get("spread", max(ask_price - bid_price, 0.0)), 0.0)
    if bid_price <= 0 or ask_price <= 0 or spread <= 0:
        return False, "Live quote missing a usable bid/ask spread.", spread, spread_threshold
    if spread_threshold <= 0:
        return False, "Scalp spread threshold unavailable because price/ATR is invalid.", spread, spread_threshold
    if spread > spread_threshold:
        return False, f"Spread ${spread:.4f} exceeds scalp threshold ${spread_threshold:.4f}.", spread, spread_threshold
    return True, f"Spread ${spread:.4f} is within scalp threshold ${spread_threshold:.4f}.", spread, spread_threshold


def _build_default_hold_actions(ledger):
    """Return HOLD instructions for every currently open lot."""
    managed_positions = {}
    for lot in ledger or []:
        managed_positions[lot["id"]] = {
            "action": "HOLD",
            "sl": coerce_float(lot.get("sl", 0.0), 0.0),
            "tp": coerce_float(lot.get("tp", 0.0), 0.0),
        }
    return managed_positions


def execute_scalp_strategy(rule_inputs, entry_rule_snapshot, ledger=None,
                           lot_management_snapshots=None, quote_snapshot=None,
                           signal_score_state=None):
    """Return a deterministic fast-path payload for side-aware volatile scalps."""
    rule_inputs = normalize_directional_level_flags(rule_inputs or {})
    entry_rule_snapshot = dict(entry_rule_snapshot or {})
    lot_management_snapshots = lot_management_snapshots or {}
    managed_positions = _build_default_hold_actions(ledger)
    overall = str((signal_score_state or {}).get("overall", "")).upper().strip()

    def hold_payload(reason, detailed_reasoning=None, *, spread=0.0, spread_threshold=0.0):
        detailed = detailed_reasoning or reason
        return {
            "new_trade_decision": "HOLD",
            "new_trade_sl": 0.0,
            "new_trade_tp": 0.0,
            "manage_open_positions": managed_positions,
            "reason": reason,
            "detailed_reasoning": detailed,
            "execution_mode": "SCALP_FAST_PATH",
            "llm_bypassed": True,
            "scalp_quote_spread": round(spread, 4),
            "scalp_spread_threshold": round(spread_threshold, 4),
        }

    def side_is_ready(side):
        side = str(side or "BUY").upper()
        ready_key = f"{side.lower()}_ready"
        weighted_key = f"weighted_{side.lower()}_ready"
        reversal_key = f"reversal_{side.lower()}_setup"
        if any(key in entry_rule_snapshot for key in (ready_key, weighted_key, reversal_key)):
            return bool(
                entry_rule_snapshot.get(ready_key, False)
                or entry_rule_snapshot.get(weighted_key, False)
                or entry_rule_snapshot.get(reversal_key, False)
            )
        if overall:
            return overall in {side, f"STRONG {side}"}
        return True

    def trade_payload(side, band_label, band_price, spread, spread_threshold):
        scalp_sl, scalp_tp = get_scalp_risk_levels(price, atr_value, side=side)
        return {
            "new_trade_decision": side,
            "new_trade_sl": scalp_sl,
            "new_trade_tp": scalp_tp,
            "manage_open_positions": managed_positions,
            "reason": (
                f"SCALP {side}: {market_regime} regime, RSI {rsi_value:.2f}, {band_label}-band touch, spread ${spread:.4f}."
            ),
            "detailed_reasoning": (
                f"LLM bypassed because the 1-minute regime flipped to {market_regime}: {rule_inputs.get('market_regime_reason', 'volatility spike detected')}. "
                f"The side-aware scalp trigger fired with RSI={rsi_value:.2f}, price=${price:.2f}, {band_label} band=${band_price:.2f}, and spread ${spread:.4f} inside the ${spread_threshold:.4f} threshold. "
                f"The deterministic entry filter already approves a {side}, so the scalp stays aligned with the weighted confluence instead of fighting it. "
                f"Using ultra-tight scalp risk levels with SL=${scalp_sl:.4f} ({SCALP_SL_ATR_MULTIPLIER:.1f}x ATR) and TP=${scalp_tp:.4f} ({SCALP_TP_ATR_MULTIPLIER:.1f}x ATR)."
            ),
            "execution_mode": "SCALP_FAST_PATH",
            "llm_bypassed": True,
            "scalp_quote_spread": round(spread, 4),
            "scalp_spread_threshold": round(spread_threshold, 4),
        }

    market_regime = str(rule_inputs.get("market_regime", MARKET_REGIME_NORMAL)).upper()
    if market_regime != MARKET_REGIME_VOLATILE:
        return hold_payload(
            f"Scalping fast-path inactive: market regime is {market_regime}.",
            f"Scalping fast-path only activates in {MARKET_REGIME_VOLATILE} conditions. Current regime is {market_regime}.",
        )

    loss_zone_open_lots = [
        lot_id for lot_id, snapshot in lot_management_snapshots.items()
        if snapshot.get("loss_zone")
    ]

    price = coerce_float(rule_inputs.get("price", 0.0), 0.0)
    atr_value = coerce_float(rule_inputs.get("atr", 0.0), 0.0)
    rsi_value = coerce_float(rule_inputs.get("rsi", 50.0), 50.0)
    lower_band = coerce_float(rule_inputs.get("bollinger_lower", 0.0), 0.0)
    upper_band = coerce_float(rule_inputs.get("bollinger_upper", 0.0), 0.0)
    band_touch_buffer = max(atr_value * 0.1, price * 0.0005) if price > 0 else 0.0
    touches_lower_band = bool(rule_inputs.get("price_touches_lower_band", False)) or (
        lower_band > 0 and price <= (lower_band + band_touch_buffer)
    )
    touches_upper_band = bool(rule_inputs.get("price_touches_upper_band", False)) or (
        upper_band > 0 and price >= (upper_band - band_touch_buffer)
    )

    spread_ok, spread_reason, spread, spread_threshold = evaluate_scalp_spread_guard(
        quote_snapshot,
        price,
        atr_value,
    )
    if not spread_ok:
        return hold_payload(
            f"Scalp setup aborted: {spread_reason}",
            f"The fast-path detected {market_regime} conditions but rejected the scalp because {spread_reason}",
            spread=spread,
            spread_threshold=spread_threshold,
        )

    if price <= 0 or atr_value <= 0:
        return hold_payload(
            "Scalp setup aborted: price or ATR is unavailable.",
            "The fast-path requires a live price and 1-minute ATR to compute the scalp stop and target. One of those inputs is invalid, so the bot holds.",
            spread=spread,
            spread_threshold=spread_threshold,
        )

    buy_setup_armed = rsi_value <= SCALP_RSI_ENTRY_THRESHOLD and touches_lower_band
    sell_setup_armed = rsi_value >= SCALP_RSI_SELL_ENTRY_THRESHOLD and touches_upper_band

    if buy_setup_armed and not side_is_ready("BUY"):
        return hold_payload(
            "Scalp BUY filtered out: broader entry confirmation is missing.",
            "The market is volatile and the lower-band oversold trigger appeared, but the authoritative entry snapshot still does not approve a new BUY. "
            "The scalp advisory must stay aligned with the deterministic scorecard instead of fighting it.",
            spread=spread,
            spread_threshold=spread_threshold,
        )
    if sell_setup_armed and not side_is_ready("SELL"):
        return hold_payload(
            "Scalp SELL filtered out: broader entry confirmation is missing.",
            "The market is volatile and the upper-band overbought trigger appeared, but the authoritative entry snapshot still does not approve a new SELL. "
            "The scalp advisory must stay aligned with the deterministic scorecard instead of fighting it.",
            spread=spread,
            spread_threshold=spread_threshold,
        )

    chosen_side = None
    chosen_band_label = ""
    chosen_band_price = 0.0
    if buy_setup_armed:
        chosen_side = "BUY"
        chosen_band_label = "lower"
        chosen_band_price = lower_band
    elif sell_setup_armed:
        chosen_side = "SELL"
        chosen_band_label = "upper"
        chosen_band_price = upper_band
    else:
        return hold_payload(
            "Scalp setup not armed: no side-aware band trigger.",
            f"The fast-path only enters when volatility is elevated and price reaches an extreme with confirmation: BUY requires RSI <= {SCALP_RSI_ENTRY_THRESHOLD:.0f} plus a lower-band touch, "
            f"SELL requires RSI >= {SCALP_RSI_SELL_ENTRY_THRESHOLD:.0f} plus an upper-band touch. Current RSI={rsi_value:.2f}, price=${price:.2f}, lower band=${lower_band:.2f}, upper band=${upper_band:.2f}.",
            spread=spread,
            spread_threshold=spread_threshold,
        )

    if chosen_side == "BUY" and entry_rule_snapshot.get("buy_hard_blocked", False):
        block_reasons = "; ".join(entry_rule_snapshot.get("buy_hard_block_reasons", [])) or "hard entry lockout active"
        return hold_payload(
            f"Scalp BUY blocked: {block_reasons}.",
            f"The market is volatile and a long scalp is armed, but the deterministic entry guard is active. Block reason: {block_reasons}.",
            spread=spread,
            spread_threshold=spread_threshold,
        )

    if chosen_side == "SELL":
        short_reason = str(
            entry_rule_snapshot.get(
                "short_entries_status_reason",
                "Short entries are unavailable.",
            )
        ).strip() or "Short entries are unavailable."
        if entry_rule_snapshot.get("sell_hard_blocked", False):
            block_reasons = "; ".join(entry_rule_snapshot.get("sell_hard_block_reasons", [])) or short_reason
            return hold_payload(
                f"Scalp SELL blocked: {block_reasons}.",
                f"The market is volatile and a short scalp is armed, but the deterministic sell guard is active. Block reason: {block_reasons}.",
                spread=spread,
                spread_threshold=spread_threshold,
            )
        if "short_entries_available" in entry_rule_snapshot and not entry_rule_snapshot.get("short_entries_available", False):
            return hold_payload(
                f"Scalp SELL blocked: {short_reason}",
                f"The volatility trigger reached a short setup, but fresh SELL entries are unavailable this cycle. {short_reason}",
                spread=spread,
                spread_threshold=spread_threshold,
            )

    strong_side_signal = f"STRONG {chosen_side}"
    if loss_zone_open_lots and overall != strong_side_signal:
        return hold_payload(
            f"Scalp {chosen_side} blocked: an existing lot is still underwater.",
            f"Volatility alone is not enough to add a fresh {chosen_side} while open lots remain in the loss zone. "
            f"Only {strong_side_signal} may override this safeguard for same-side scalp entries. Holding lots: "
            + ", ".join(loss_zone_open_lots)
            + ".",
            spread=spread,
            spread_threshold=spread_threshold,
        )

    return trade_payload(
        chosen_side,
        chosen_band_label,
        chosen_band_price,
        spread,
        spread_threshold,
    )


# ------------------------------------------------------------------ #
#  Cycle decision context builder
# ------------------------------------------------------------------ #

async def build_cycle_decision_context(ledger, price, rule_inputs, sentiment_snapshot,
                                       broker_position_snapshot=None):
    """Gather history, scorecard, entry-filter, and lot snapshots for one cycle."""
    history = await get_daily_history()
    history_stats = get_history_stats(history)
    sentiment_snapshot = apply_sentiment_technical_guard(sentiment_snapshot, rule_inputs)
    signal_score_state = build_signal_score_state(rule_inputs=rule_inputs, sentiment_snapshot=sentiment_snapshot)
    signal_scorecard = compute_signal_scorecard(rule_inputs=rule_inputs, sentiment_snapshot=sentiment_snapshot)
    market_direction = get_position_side(ledger) or "FLAT"
    at_or_over_capacity = len(ledger) >= config_manager.bot_state['max_positions']
    short_entry_status = await asyncio.to_thread(get_short_entry_status, None, True)
    entry_rule_snapshot = build_entry_rule_snapshot(
        rule_inputs, sentiment_snapshot, market_direction,
        history_stats, signal_score_state, at_or_over_capacity,
        short_entry_status=short_entry_status,
    )
    pnl_sanity = validate_position_pnl_alignment(
        ledger,
        price,
        broker_position_snapshot,
        log_on_mismatch=False,
    )

    lot_management_snapshots = {}
    peak_state_changed = False
    for lot in ledger:
        previous_peak_price = lot.get("peak_price")
        previous_peak_profit = lot.get("peak_profit")
        lot_snapshot = evaluate_lot_management_snapshot(
            lot, price, rule_inputs, signal_score_state, broker_position_snapshot,
        )
        lot_management_snapshots[lot['id']] = lot_snapshot
        if lot.get("peak_price") != previous_peak_price or lot.get("peak_profit") != previous_peak_profit:
            peak_state_changed = True

    return {
        "history": history,
        "history_stats": history_stats,
        "rule_inputs": rule_inputs,
        "sentiment_snapshot": sentiment_snapshot,
        "signal_score_state": signal_score_state,
        "signal_scorecard": signal_scorecard,
        "entry_rule_snapshot": entry_rule_snapshot,
        "lot_management_snapshots": lot_management_snapshots,
        "broker_position_snapshot": broker_position_snapshot,
        "pnl_sanity": pnl_sanity,
        "peak_state_changed": peak_state_changed,
    }
