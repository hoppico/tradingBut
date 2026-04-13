"""
alpaca_trader — Alpaca SDK wrappers for order execution and position sync.

Responsibilities
~~~~~~~~~~~~~~~~
* Initialise the ``TradingClient`` and ``StockHistoricalDataClient``.
* Submit and validate orders (``safe_submit_order``).
* Synchronise the local lot-ledger with the broker's position state.
* Refresh broker state (positions + open orders) in one call.
* Expose helpers: ``is_shortable_symbol``, open-order queries, etc.

Dependencies: ``config_manager``, ``utilities``, ``decision_maker``,
              ``llm_prompter`` (for ``extract_json_object``),
              ``logger``.
Uses a **lazy import** for ``telegram_interface.send_telegram_error``
inside ``safe_submit_order`` to avoid a circular dependency.
"""

import os
import json
import uuid
import asyncio
from datetime import datetime, timedelta, timezone

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from src import config_manager
from src.utilities import coerce_float
from src.decision_maker import (
    get_lot_qty,
    get_ledger_net_qty,
    get_position_side,
)
from src.llm_prompter import extract_json_object
from src.logger import logger

# ------------------------------------------------------------------ #
#  API clients (initialised at import time from env vars)
# ------------------------------------------------------------------ #

trading_client = TradingClient(
    os.getenv('ALPACA_API_KEY'),
    os.getenv('ALPACA_SECRET_KEY'),
    paper=True,
)

data_client = StockHistoricalDataClient(
    os.getenv('ALPACA_API_KEY'),
    os.getenv('ALPACA_SECRET_KEY'),
)

ORDER_FILL_LOOKUP_ATTEMPTS = 6
ORDER_FILL_LOOKUP_INTERVAL_SECONDS = 0.5
ENTRY_FILL_HINT_TTL_SECONDS = 300
PRICE_SYNC_ERROR_PREFIX = "[PRICE_SYNC_ERROR]"
_pending_entry_fill_hints = []

# Alpaca exposes positions at the symbol level, not as independently managed
# lots. Because the bot needs a separate SL/TP and trailing ratchet for each
# ledger lot, those controls are maintained in the local ledger and enforced by
# explicit market-close logic instead of relying on static broker brackets.
USE_INTERNAL_LOT_RISK_ORDERS = True

# ------------------------------------------------------------------ #
#  Short-entry availability check
# ------------------------------------------------------------------ #

def is_shortable_symbol():
    """Return True if the target symbol can open a new short on Alpaca.

    Alpaca supports short selling in general, but new short entries still
    require both account-level shorting permission and a borrowable symbol.
    Some assets expose ``easy_to_borrow`` explicitly; when that flag is
    present and false, treat the symbol as unavailable for new shorts.
    """
    try:
        account = trading_client.get_account()
        asset = trading_client.get_asset(config_manager.TARGET_SYMBOL)
        shorting_enabled = getattr(account, "shorting_enabled", None)
        if shorting_enabled is None:
            shorting_enabled = coerce_float(getattr(account, "multiplier", 0.0), 0.0) > 1.0
        asset_shortable = bool(getattr(asset, "shortable", False))
        easy_to_borrow = getattr(asset, "easy_to_borrow", None)
        borrowable_for_new_short = bool(easy_to_borrow) if easy_to_borrow is not None else True
        return bool(shorting_enabled) and asset_shortable and borrowable_for_new_short
    except Exception as e:
        logger.warning(f"Short availability check failed: {e}")
        return False

# ------------------------------------------------------------------ #
#  Open-order helpers
# ------------------------------------------------------------------ #

def get_open_orders_for_symbol(symbol):
    """Return a list of open orders for *symbol*."""
    try:
        # Preferred path: build a request object if the installed SDK supports it
        try:
            order_filter = GetOrdersRequest(
                status=QueryOrderStatus.OPEN, symbols=[symbol],
            )
            orders = trading_client.get_orders(filter=order_filter)
        except TypeError:
            # SDK may use a different signature: try passing kwargs directly
            try:
                orders = trading_client.get_orders(status=QueryOrderStatus.OPEN, symbols=[symbol])
            except TypeError:
                # Last-resort fallback: fetch all orders and filter locally
                getter = getattr(trading_client, 'get_all_orders', None) or getattr(trading_client, 'get_orders', None)
                if callable(getter):
                    orders = getter()
                else:
                    orders = []

        # Normalize possible response shapes
        if orders is None:
            return []
        if isinstance(orders, dict):
            # Some clients return a mapping of symbol->orders
            return list(orders.get(symbol, []) or [])
        try:
            return list(orders or [])
        except Exception:
            return [orders]
    except Exception as e:
        logger.warning(f"Open order lookup failed: {e}")
        return []


def summarize_open_orders(orders):
    """One-line summary of up to 3 open orders for Telegram display."""
    if not orders:
        return ""
    parts = []
    for order in orders[:3]:
        side = str(getattr(order, 'side', 'unknown')).upper()
        order_type = str(getattr(order, 'type', 'unknown')).upper()
        status = str(getattr(order, 'status', 'unknown')).upper()
        qty = getattr(order, 'qty', None) or getattr(order, 'notional', None) or '?'
        parts.append(f"{side} {qty} {order_type} ({status})")
    return " | ".join(parts)

# ------------------------------------------------------------------ #
#  Position helpers
# ------------------------------------------------------------------ #

def get_position_qty(position):
    """Return the integer quantity for a broker Position object."""
    if position is None:
        return 0
    return int(coerce_float(getattr(position, "qty", 0), 0))


def get_position_entry_price(position, fallback_price=0.0):
    """Return the average entry price for a broker Position, or *fallback_price*."""
    if position is None:
        return fallback_price
    avg_entry_price = coerce_float(
        getattr(position, "avg_entry_price", fallback_price), fallback_price,
    )
    return avg_entry_price if avg_entry_price > 0 else fallback_price


def get_broker_position_side(position):
    """Return ``BUY``/``SELL`` for a broker position, even if qty is absolute."""
    if position is None:
        return "BUY"

    raw_side = str(_get_object_value(position, "side", "")).upper()
    if raw_side in {"SHORT", "SELL"}:
        return "SELL"
    if raw_side in {"LONG", "BUY"}:
        return "BUY"
    return "SELL" if get_position_qty(position) < 0 else "BUY"


def get_position_current_price(position, fallback_price=0.0):
    """Return the broker-consistent mark price for a position.

    When Alpaca omits ``current_price`` on the position object, derive a price
    that is still mathematically consistent with Alpaca's aggregate
    ``unrealized_pl`` instead of falling back to a bar close that may not
    reconcile with the broker's position P&L.
    """
    if position is None:
        return fallback_price, "UNAVAILABLE"

    direct_price = coerce_float(_get_object_value(position, "current_price", 0.0), 0.0)
    if direct_price > 0:
        return direct_price, "ALPACA_POSITION_CURRENT_PRICE"

    entry_price = get_position_entry_price(position, fallback_price)
    abs_qty = abs(get_position_qty(position))
    unrealized_pl = coerce_float(_get_object_value(position, "unrealized_pl", 0.0), 0.0)
    if entry_price > 0 and abs_qty > 0:
        per_share_pnl = unrealized_pl / abs_qty
        if get_broker_position_side(position) == "SELL":
            derived_price = entry_price - per_share_pnl
        else:
            derived_price = entry_price + per_share_pnl
        if derived_price > 0:
            return derived_price, "DERIVED_FROM_ALPACA_UNREALIZED_PL"

    fallback_price = coerce_float(fallback_price, 0.0)
    if fallback_price > 0:
        return fallback_price, "FALLBACK_MARKET_PRICE"
    return 0.0, "UNAVAILABLE"


def get_position_pnl_snapshot(position, fallback_price=0.0):
    """Return Alpaca's aggregate unrealized P&L snapshot for an open position.

    Alpaca already signs ``unrealized_pl`` and ``unrealized_plpc`` correctly for
    both long and short positions, but this object is still aggregate at the
    symbol level. It is useful for account-level diagnostics, not per-lot P&L.
    """
    if position is None:
        return None

    qty = get_position_qty(position)
    if qty == 0:
        return None

    side = get_broker_position_side(position)
    signed_qty = abs(qty) if side == "BUY" else -abs(qty)
    current_price, current_price_source = get_position_current_price(position, fallback_price)
    unrealized_pl = coerce_float(_get_object_value(position, "unrealized_pl", 0.0), 0.0)
    unrealized_plpc = coerce_float(_get_object_value(position, "unrealized_plpc", 0.0), 0.0)

    return {
        "symbol": _get_object_value(position, "symbol", config_manager.TARGET_SYMBOL),
        "qty": qty,
        "qty_abs": abs(qty),
        "signed_qty": signed_qty,
        "side": side,
        "entry_price": get_position_entry_price(position, current_price),
        "current_price": current_price,
        "current_price_source": current_price_source,
        "unrealized_pl": unrealized_pl,
        "unrealized_plpc": unrealized_plpc,
        "unrealized_pl_pct": unrealized_plpc * 100.0,
        "pnl_source": "ALPACA_POSITION",
    }


def get_target_position(positions, symbol):
    """Find the Position object for *symbol* in a list of positions."""
    return next(
        (p for p in positions if getattr(p, "symbol", None) == symbol),
        None,
    )


def _get_object_value(obj, field_name, fallback=None):
    """Return *field_name* from an SDK object or plain dict."""
    if isinstance(obj, dict):
        return obj.get(field_name, fallback)
    return getattr(obj, field_name, fallback)


def _extract_filled_avg_price(order, fallback=0.0):
    """Best-effort extraction of Alpaca's average fill price from an order."""
    return coerce_float(_get_object_value(order, "filled_avg_price", fallback), fallback)


def get_position_cost_basis(position, fallback_price=0.0):
    """Return the broker position cost basis, falling back to avg-entry math."""
    if position is None:
        return 0.0

    cost_basis = coerce_float(_get_object_value(position, "cost_basis", 0.0), 0.0)
    if cost_basis > 0:
        return cost_basis
    return abs(get_position_qty(position)) * get_position_entry_price(position, fallback_price)


def _prune_entry_fill_hints(now=None):
    """Drop stale entry-fill hints before they can taint new synthetic lots."""
    now = now or datetime.now(timezone.utc)
    fresh_hints = []
    for hint in _pending_entry_fill_hints:
        created_at = hint.get("created_at")
        if isinstance(created_at, datetime) and (now - created_at).total_seconds() <= ENTRY_FILL_HINT_TTL_SECONDS:
            fresh_hints.append(hint)
    _pending_entry_fill_hints[:] = fresh_hints


def _queue_entry_fill_hint(side, price, order_id=None):
    """Store an entry-order hint so ledger sync can resolve the exact fill later."""
    price = coerce_float(price, 0.0)
    if price <= 0 and not order_id:
        return
    _prune_entry_fill_hints()
    _pending_entry_fill_hints.append({
        "side": str(side).upper(),
        "price": price,
        "order_id": order_id,
        "created_at": datetime.now(timezone.utc),
    })


def _consume_entry_fill_hint_record(side):
    """Return the oldest matching entry-fill hint record, if one is waiting."""
    _prune_entry_fill_hints()
    normalized_side = str(side).upper()
    for index, hint in enumerate(list(_pending_entry_fill_hints)):
        if hint.get("side") != normalized_side:
            continue
        price = coerce_float(hint.get("price", 0.0), 0.0)
        if price <= 0:
            order_id = hint.get("order_id")
            order_lookup = getattr(trading_client, "get_order_by_id", None)
            if order_id and callable(order_lookup):
                try:
                    refreshed_order = order_lookup(order_id)
                    refreshed_fill_price = _extract_filled_avg_price(refreshed_order, 0.0)
                    if refreshed_fill_price > 0:
                        hint["price"] = refreshed_fill_price
                except Exception as e:
                    logger.error(f"{PRICE_SYNC_ERROR_PREFIX} Deferred entry fill lookup failed for {order_id}: {e}")
        return _pending_entry_fill_hints.pop(index)
    return None


def _consume_entry_fill_hint(side):
    """Return the oldest matching entry-fill hint, if one is waiting."""
    matched_hint = _consume_entry_fill_hint_record(side)
    if not matched_hint:
        return None
    return coerce_float(matched_hint.get("price", 0.0), 0.0)


def build_internal_lot(side, qty, entry_price, *, entry_order_id=None,
                       sl=0.0, tp=0.0, lot_id=None, created_at=None,
                       entry_price_source="ORDER_FILL"):
    """Build one internal ledger lot from a specific execution fill.

    Alpaca aggregates the live position by symbol, so the bot stores one lot
    record per entry fill locally. Each record carries its own entry fill, SL,
    and TP so the trading loop can manage risk independently per lot.
    """
    normalized_entry_price = coerce_float(entry_price, 0.0)
    normalized_qty = max(int(coerce_float(qty, 1)), 1)
    timestamp = created_at or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    return {
        "id": lot_id or f"manual_{str(uuid.uuid4())[:6]}",
        "side": str(side).upper(),
        "qty": normalized_qty,
        "entry": normalized_entry_price,
        "entry_fill_price": normalized_entry_price,
        "entry_order_id": entry_order_id,
        "entry_price_source": entry_price_source,
        "sl": coerce_float(sl, 0.0),
        "tp": coerce_float(tp, 0.0),
        "peak_price": normalized_entry_price,
        "peak_profit": 0.0,
        "time": timestamp,
    }


def _get_lot_sort_key(lot):
    """Sort lots by creation time so legacy average-entry snapshots stay ordered."""
    return str(lot.get("time", "")), str(lot.get("id", ""))


def _get_ledger_cost_basis(ledger):
    """Return the summed ledger cost basis using stored lot fills."""
    total_cost = 0.0
    for lot in ledger:
        total_cost += coerce_float(
            lot.get("entry_fill_price", lot.get("entry", 0.0)),
            0.0,
        ) * get_lot_qty(lot)
    return total_cost


def _get_entry_price_source(lot):
    """Return the normalized entry-price provenance for *lot*."""
    source = str(lot.get("entry_price_source", "")).upper().strip()
    if source:
        return source
    if lot.get("entry_order_id"):
        return "ORDER_FILL"
    if str(lot.get("id", "")).startswith("manual_"):
        return "LEGACY_POSITION_AVG"
    return "LEGACY_UNKNOWN"


def _sync_lot_market_snapshot(lot, market_price, price_source, synced_at=None):
    """Persist the latest authoritative market price on one ledger lot."""
    market_price = coerce_float(market_price, 0.0)
    if market_price > 0:
        lot["current_price"] = round(market_price, 6)
        lot["current_price_source"] = str(price_source or "ALPACA_POSITION_CURRENT_PRICE")
        lot["last_price_sync_at"] = synced_at or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    else:
        lot.setdefault("current_price", 0.0)
        lot.setdefault("current_price_source", "UNAVAILABLE")
        lot.setdefault("last_price_sync_at", None)
    return lot


def _rebuild_fallback_lot_entries_from_average_snapshots(ledger, broker_cost_basis):
    """Repair legacy/manual lots whose saved entry was a running broker average.

    Before exact fill hints were persisted reliably, some synthetic lots were
    created using Alpaca's aggregate ``avg_entry_price`` at the moment the
    position size increased. Those snapshots are enough to reconstruct the
    actual per-lot fills in order, which brings the ledger back in line with
    Alpaca's current cost basis.
    """
    if not ledger or broker_cost_basis <= 0:
        return False

    running_cost = 0.0
    running_qty = 0
    adjusted_indexes = []
    sorted_lots = sorted(enumerate(ledger), key=lambda pair: _get_lot_sort_key(pair[1]))

    for index, lot in sorted_lots:
        qty = get_lot_qty(lot)
        if qty <= 0:
            return False

        source = _get_entry_price_source(lot)
        if source in {"POSITION_AVG_FALLBACK", "LEGACY_POSITION_AVG"}:
            snapshot_avg = coerce_float(
                lot.get("entry_fill_price", lot.get("entry", 0.0)),
                0.0,
            )
            cumulative_qty = running_qty + qty
            inferred_total_cost = snapshot_avg * cumulative_qty
            inferred_lot_cost = inferred_total_cost - running_cost
            inferred_fill_price = inferred_lot_cost / qty if qty > 0 else 0.0
            if inferred_fill_price <= 0:
                return False
            lot["entry_fill_price"] = round(inferred_fill_price, 6)
            lot["entry"] = round(inferred_fill_price, 6)
            lot["entry_price_source"] = "POSITION_AVG_RECONSTRUCTED"
            adjusted_indexes.append(index)
            running_cost = inferred_total_cost
        else:
            fill_price = coerce_float(
                lot.get("entry_fill_price", lot.get("entry", 0.0)),
                0.0,
            )
            if fill_price <= 0:
                return False
            running_cost += fill_price * qty
        running_qty += qty

    if not adjusted_indexes:
        return False

    remaining_delta = broker_cost_basis - running_cost
    if abs(remaining_delta) > 0.02:
        last_adjusted_lot = ledger[adjusted_indexes[-1]]
        last_qty = get_lot_qty(last_adjusted_lot)
        corrected_fill = coerce_float(
            last_adjusted_lot.get("entry_fill_price", last_adjusted_lot.get("entry", 0.0)),
            0.0,
        ) + (remaining_delta / max(last_qty, 1))
        if corrected_fill <= 0:
            return False
        last_adjusted_lot["entry_fill_price"] = round(corrected_fill, 6)
        last_adjusted_lot["entry"] = round(corrected_fill, 6)
        running_cost = broker_cost_basis

    return abs(running_cost - broker_cost_basis) <= 0.02


async def get_latest_market_price(symbol, fallback_price=0.0):
    """Fetch the latest available close/mark price for *symbol* from Alpaca.

    The bot is single-symbol, so one fresh Alpaca price fetch is enough to
    value every open lot in the current cycle.
    """
    try:
        now = datetime.now()
        req = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=TimeFrame.Minute,
            end=now,
            limit=1,
            feed=DataFeed.IEX,
        )
        bars = await asyncio.to_thread(data_client.get_stock_bars, req)
        bars_df = getattr(bars, "df", None)
        if bars_df is not None and not bars_df.empty:
            return coerce_float(bars_df.iloc[-1]["close"], fallback_price)
    except Exception as e:
        logger.error(f"{PRICE_SYNC_ERROR_PREFIX} Latest price lookup failed for {symbol}: {e}")
    return fallback_price


async def get_latest_quote_snapshot(symbol):
    """Fetch the latest bid/ask quote snapshot for *symbol* from Alpaca."""
    try:
        request = StockLatestQuoteRequest(
            symbol_or_symbols=symbol,
            feed=DataFeed.IEX,
        )
        quote_response = await asyncio.to_thread(
            data_client.get_stock_latest_quote,
            request,
        )

        quote = None
        if isinstance(quote_response, dict):
            quote = quote_response.get(symbol)
            if quote is None and len(quote_response) == 1:
                quote = next(iter(quote_response.values()), None)
        elif hasattr(quote_response, "bid_price") or hasattr(quote_response, "ask_price"):
            quote = quote_response
        else:
            quote = _get_object_value(quote_response, symbol)

        if quote is None:
            return None

        bid_price = coerce_float(_get_object_value(quote, "bid_price", 0.0), 0.0)
        ask_price = coerce_float(_get_object_value(quote, "ask_price", 0.0), 0.0)
        bid_size = int(coerce_float(_get_object_value(quote, "bid_size", 0), 0))
        ask_size = int(coerce_float(_get_object_value(quote, "ask_size", 0), 0))
        spread = max(ask_price - bid_price, 0.0) if bid_price > 0 and ask_price > 0 else 0.0
        mid_price = ((bid_price + ask_price) / 2.0) if bid_price > 0 and ask_price > 0 else 0.0
        spread_pct = (spread / mid_price) * 100.0 if mid_price > 0 else 0.0
        timestamp = _get_object_value(quote, "timestamp")

        return {
            "symbol": symbol,
            "bid_price": round(bid_price, 4),
            "ask_price": round(ask_price, 4),
            "bid_size": bid_size,
            "ask_size": ask_size,
            "mid_price": round(mid_price, 4),
            "spread": round(spread, 4),
            "spread_pct": round(spread_pct, 4),
            "timestamp": timestamp.isoformat() if hasattr(timestamp, "isoformat") else str(timestamp or ""),
            "source": "ALPACA_LATEST_QUOTE",
        }
    except Exception as e:
        logger.error(f"{PRICE_SYNC_ERROR_PREFIX} Latest quote lookup failed for {symbol}: {e}")
        return None


async def get_order_fill_price(order, fallback_price=None):
    """Fetch Alpaca's filled-average price for *order* when available.

    Market orders are not always filled by the time ``submit_order`` returns.
    We therefore check both the immediate response and repeated
    ``get_order_by_id`` lookups before using any optional fallback.
    """
    fill_price = _extract_filled_avg_price(order, 0.0)
    if fill_price > 0:
        return fill_price

    order_id = _get_object_value(order, "id")
    order_lookup = getattr(trading_client, "get_order_by_id", None)
    if order_id and callable(order_lookup):
        for attempt in range(ORDER_FILL_LOOKUP_ATTEMPTS):
            try:
                refreshed_order = await asyncio.to_thread(order_lookup, order_id)
                refreshed_fill_price = _extract_filled_avg_price(refreshed_order, 0.0)
                if refreshed_fill_price > 0:
                    return refreshed_fill_price

                order_status = str(_get_object_value(refreshed_order, "status", "")).lower()
                if order_status in {"rejected", "failed", "canceled", "cancelled"}:
                    break
                if attempt + 1 < ORDER_FILL_LOOKUP_ATTEMPTS:
                    await asyncio.sleep(ORDER_FILL_LOOKUP_INTERVAL_SECONDS)
            except Exception as e:
                logger.error(f"{PRICE_SYNC_ERROR_PREFIX} Order fill lookup failed for {order_id}: {e}")
                break

    fallback_price = coerce_float(fallback_price, 0.0)
    if fallback_price > 0:
        logger.warning(
            f"Falling back to non-broker fill price for order {order_id or 'unknown'}: ${fallback_price:.4f}"
        )
        return fallback_price
    return 0.0

# ------------------------------------------------------------------ #
#  Ledger ↔ broker reconciliation
# ------------------------------------------------------------------ #

def sync_ledger_with_alpaca_position(position, current_price):
    """Reconcile the local ledger with the broker's position for the target symbol."""
    _prune_entry_fill_hints()
    ledger = config_manager.load_ledger()
    ledger_qty = get_ledger_net_qty(ledger)
    alpaca_qty = get_position_qty(position)
    broker_market_price, broker_market_price_source = get_position_current_price(position, current_price)
    sync_timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    reference_entry_price = get_position_entry_price(position, broker_market_price or current_price)
    broker_cost_basis = get_position_cost_basis(position, reference_entry_price)

    if alpaca_qty == 0:
        if ledger:
            config_manager._save_ledger_sync([])
        return []

    alpaca_side = "BUY" if alpaca_qty > 0 else "SELL"
    alpaca_abs_qty = abs(alpaca_qty)
    ledger_side = get_position_side(ledger)
    ledger_abs_qty = abs(ledger_qty)

    if ledger_side not in {None, alpaca_side}:
        ledger = []
        ledger_abs_qty = 0

    normalized_ledger = []
    for lot in ledger:
        normalized_lot = dict(lot)
        normalized_lot["side"] = alpaca_side
        normalized_lot["qty"] = get_lot_qty(normalized_lot)
        normalized_lot["entry_price_source"] = _get_entry_price_source(normalized_lot)
        entry_fill_price = coerce_float(
            normalized_lot.get("entry_fill_price", normalized_lot.get("entry", 0.0)),
            0.0,
        )
        entry_order_id = normalized_lot.get("entry_order_id")
        if entry_order_id and normalized_lot["entry_price_source"] != "ORDER_FILL":
            try:
                refreshed_order = trading_client.get_order_by_id(entry_order_id)
                refreshed_fill_price = _extract_filled_avg_price(refreshed_order, 0.0)
                if refreshed_fill_price > 0:
                    entry_fill_price = refreshed_fill_price
                    normalized_lot["entry_price_source"] = "ORDER_FILL"
            except Exception as e:
                logger.error(f"{PRICE_SYNC_ERROR_PREFIX} Entry order fill refresh failed for {entry_order_id}: {e}")
        if entry_fill_price <= 0:
            fill_hint = _consume_entry_fill_hint_record(alpaca_side)
            if fill_hint:
                entry_fill_price = coerce_float(fill_hint.get("price", 0.0), 0.0)
                normalized_lot["entry_order_id"] = fill_hint.get("order_id")
                if entry_fill_price > 0:
                    normalized_lot["entry_price_source"] = "ORDER_FILL"
        if entry_fill_price <= 0:
            entry_fill_price = reference_entry_price
            normalized_lot["entry_price_source"] = "POSITION_AVG_FALLBACK"
        normalized_lot["entry_fill_price"] = entry_fill_price
        if coerce_float(normalized_lot.get("entry", 0.0), 0.0) <= 0:
            normalized_lot["entry"] = entry_fill_price
        normalized_lot.setdefault("entry_order_id", None)
        _sync_lot_market_snapshot(
            normalized_lot,
            broker_market_price,
            broker_market_price_source,
            synced_at=sync_timestamp,
        )
        normalized_ledger.append(normalized_lot)
    ledger = normalized_ledger

    if ledger_abs_qty > alpaca_abs_qty:
        logger.warning(
            f"Broker quantity ({alpaca_abs_qty}) is below local ledger quantity "
            f"({ledger_abs_qty}); trimming local lots because lot-level broker "
            "reconciliation is unavailable."
        )
        ledger = ledger[-alpaca_abs_qty:] if alpaca_abs_qty > 0 else []
    elif ledger_abs_qty < alpaca_abs_qty:
        for _ in range(alpaca_abs_qty - ledger_abs_qty):
            fill_hint = _consume_entry_fill_hint_record(alpaca_side) or {}
            entry_price = coerce_float(fill_hint.get("price", reference_entry_price), reference_entry_price)
            new_lot = build_internal_lot(
                alpaca_side,
                1,
                entry_price,
                entry_order_id=fill_hint.get("order_id"),
                entry_price_source=(
                    "ORDER_FILL"
                    if coerce_float(fill_hint.get("price", 0.0), 0.0) > 0
                    else "POSITION_AVG_FALLBACK"
                ),
            )
            _sync_lot_market_snapshot(
                new_lot,
                broker_market_price,
                broker_market_price_source,
                synced_at=sync_timestamp,
            )
            ledger.append(new_lot)

    if ledger:
        ledger_cost_basis = _get_ledger_cost_basis(ledger)
        if abs(ledger_cost_basis - broker_cost_basis) > 0.02:
            rebuilt = _rebuild_fallback_lot_entries_from_average_snapshots(
                ledger,
                broker_cost_basis,
            )
            if rebuilt:
                logger.warning(
                    "Rebuilt legacy/manual lot entry fills from broker average-entry snapshots "
                    "to realign the ledger cost basis with Alpaca."
                )

    for lot in ledger:
        _sync_lot_market_snapshot(
            lot,
            broker_market_price,
            broker_market_price_source,
            synced_at=sync_timestamp,
        )

    config_manager._save_ledger_sync(ledger)
    return ledger

# ------------------------------------------------------------------ #
#  Broker state refresh
# ------------------------------------------------------------------ #

async def refresh_broker_state(symbol, current_price):
    """Fetch positions + open orders and reconcile the ledger in one shot."""
    positions, open_orders = await asyncio.gather(
        asyncio.to_thread(trading_client.get_all_positions),
        asyncio.to_thread(get_open_orders_for_symbol, symbol),
    )
    position = get_target_position(positions or [], symbol)
    ledger = await asyncio.to_thread(
        sync_ledger_with_alpaca_position, position, current_price,
    )
    position_pnl_snapshot = get_position_pnl_snapshot(position, current_price)
    return position, ledger, list(open_orders or []), position_pnl_snapshot

# ------------------------------------------------------------------ #
#  Safe order submission
# ------------------------------------------------------------------ #

async def safe_submit_order(app, order_request, symbol, price=None,
                            context="Order Submit"):
    """Submit *order_request* with full error handling and broker resync."""
    # Lazy import to break circular dependency with telegram_interface
    from src.telegram_interface import send_telegram_error

    try:
        order = await asyncio.to_thread(trading_client.submit_order, order_request)
        status = None
        try:
            status = getattr(order, "status", None) or (
                order.get("status") if isinstance(order, dict) else None
            )
        except Exception:
            status = None

        if status and str(status).lower() in {
            "rejected", "failed", "canceled", "cancelled",
        }:
            reason = (
                getattr(order, "reject_reason", None)
                or (order.get("reject_reason") if isinstance(order, dict) else None)
                or str(order)
            )
            logger.error(f"SOURCE: {context} | Order rejected: {reason}")
            await send_telegram_error(app, context, f"Order rejected: {reason}")
            try:
                await refresh_broker_state(symbol, price or 0.0)
            except Exception as sync_err:
                logger.error(
                    f"SOURCE: {context} | Broker resync failed after rejection: {sync_err}"
                )
            return None

        request_side = str(getattr(order_request, "side", "")).upper()
        if request_side == "BUY" and "ENTRY" in str(context).upper():
            entry_fill_price = await get_order_fill_price(order, fallback_price=None)
            if entry_fill_price > 0:
                _queue_entry_fill_hint(
                    request_side,
                    entry_fill_price,
                    order_id=_get_object_value(order, "id"),
                )

        return order
    except Exception as e:
        raw_error = str(e)
        extracted_error = extract_json_object(raw_error) or raw_error
        detailed_error = extracted_error

        try:
            error_payload = (
                json.loads(extracted_error)
                if isinstance(extracted_error, str) and extracted_error.strip().startswith("{")
                else None
            )
        except Exception:
            error_payload = None

        if isinstance(error_payload, dict) and error_payload.get("code") == 40310000:
            reject_reason = error_payload.get("reject_reason", "unknown reject reason")
            existing_order_id = error_payload.get("existing_order_id", "unknown")
            detailed_error = (
                f"{extracted_error} | action=hold_and_resync"
                f" | avoid=submitting_opposite_side_orders_while_conflicting_order_is_open"
                f" | existing_order_id={existing_order_id}"
                f" | reject_reason={reject_reason}"
            )

        logger.error(f"SOURCE: {context} | {detailed_error}")
        await send_telegram_error(app, context, detailed_error)

        try:
            if price is None:
                try:
                    now = datetime.now()
                    req = StockBarsRequest(
                        symbol_or_symbols=[symbol],
                        timeframe=TimeFrame.Minute,
                        end=now,
                        limit=1,
                        feed=DataFeed.IEX,
                    )
                    bars = await asyncio.to_thread(data_client.get_stock_bars, req)
                    if (bars.data and symbol in bars.data
                            and len(bars.data[symbol]) > 0):
                        price = bars.df.iloc[-1]["close"]
                except Exception as price_err:
                    logger.error(
                        f"{PRICE_SYNC_ERROR_PREFIX} Recovery price lookup failed for {symbol}: {price_err}"
                    )
                    price = 0.0

            _, _, open_orders, _ = await refresh_broker_state(symbol, price or 0.0)
            if open_orders:
                logger.warning(
                    f"SOURCE: {context} | Open orders after failure on {symbol}: "
                    f"{summarize_open_orders(open_orders)}"
                )
        except Exception as sync_err:
            logger.error(
                f"SOURCE: {context} | Broker resync failed after exception: {sync_err}"
            )

        return None
