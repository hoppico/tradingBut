"""
mt5_trader — MetaTrader5 trading facade for order execution and position sync.

Responsibilities
~~~~~~~~~~~~~~~~
* Initialise the broker/data adapters.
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
from types import SimpleNamespace
from decimal import Decimal, ROUND_HALF_UP
from datetime import datetime, timedelta, timezone
from numbers import Number

from src import config_manager
from src.utilities import coerce_float
from src.decision_maker import (
    get_lot_qty,
    get_ledger_net_qty,
    get_position_side,
)
from src.llm_prompter import extract_json_object
from src.logger import logger
from src.mt5_broker import (
    DataFeed,
    StockBarsRequest,
    StockLatestQuoteRequest,
    TimeFrame,
    data_client,
    get_default_entry_volume,
    get_trading_enums_module,
    get_trading_requests_module,
    trading_client,
)



def _get_trading_requests_module():
    """Return the broker request compatibility namespace."""
    return get_trading_requests_module()


def _get_trading_enums_module():
    """Return the broker enum compatibility namespace."""
    return get_trading_enums_module()

# ------------------------------------------------------------------ #
#  API clients (initialised at import time via the MT5 adapter)
# ------------------------------------------------------------------ #

ORDER_FILL_LOOKUP_ATTEMPTS = 6
ORDER_FILL_LOOKUP_INTERVAL_SECONDS = 0.5
ENTRY_FILL_HINT_TTL_SECONDS = 300
PRICE_SYNC_ERROR_PREFIX = "[PRICE_SYNC_ERROR]"
_pending_entry_fill_hints = []
PROTECTIVE_ORDER_CLIENT_PREFIX = "risk"
BROKER_MIN_STOP_GAP = 0.01
BROKER_ENTRY_STOP_GAP = 0.02
BROKER_UNREALIZED_PL_ROUNDING_TOLERANCE = 0.05
PROTECTIVE_CANCEL_SETTLE_ATTEMPTS = 6
PROTECTIVE_CANCEL_SETTLE_INTERVAL_SECONDS = 0.25
PROTECTIVE_ORDER_METADATA_ID_FIELDS = (
    "risk_order_group_id",
    "risk_client_order_id",
    "tp_order_id",
    "sl_order_id",
)


def _extract_position_ticket(value):
    """Return an MT5 position ticket from a synthetic id or raw ticket value."""
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    if ":" in text:
        _, text = text.split(":", 1)

    try:
        return int(float(text))
    except Exception:
        return None

# ------------------------------------------------------------------ #
#  Short-entry availability check
# ------------------------------------------------------------------ #

def is_shortable_symbol():
    """Return True if the active oil symbol can open a new broker-side short.

    The broker may support short selling in general, but new short entries still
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
            trading_requests = _get_trading_requests_module()
            trading_enums = _get_trading_enums_module()
            order_filter = trading_requests.GetOrdersRequest(
                status=trading_enums.QueryOrderStatus.OPEN,
                symbols=[symbol],
            )
            orders = trading_client.get_orders(filter=order_filter)
        except TypeError:
            # SDK may use a different signature: try passing kwargs directly
            try:
                orders = trading_client.get_orders(
                    status=_get_trading_enums_module().QueryOrderStatus.OPEN,
                    symbols=[symbol],
                )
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


def _normalize_order_text(value):
    """Return enum-like values as a normalized uppercase string."""
    text = str(value or "").strip().upper()
    if "." in text:
        text = text.split(".")[-1]
    return text


def normalize_stock_order_price(price):
    """Round order prices to the broker's supported sub-penny increments."""
    price = coerce_float(price, 0.0)
    if price <= 0:
        return 0.0

    quantum = Decimal("0.0001") if price < 1 else Decimal("0.01")
    normalized = Decimal(str(price)).quantize(quantum, rounding=ROUND_HALF_UP)
    return float(normalized)


def _normalize_order_identifier(value):
    """Return broker order ids/client ids as plain strings for persistence."""
    if value is None:
        return None
    return str(value)


def _normalize_protective_metadata(metadata):
    """Return protection metadata with ids normalized for JSON persistence."""
    normalized = dict(metadata or {})
    for field_name in PROTECTIVE_ORDER_METADATA_ID_FIELDS:
        if field_name in normalized:
            normalized[field_name] = _normalize_order_identifier(
                normalized.get(field_name)
            )
    return normalized


def get_conservative_protective_base_price(side, fallback_price=0.0,
                                           quote_snapshot=None):
    """Return a conservative live base for advanced-order stop validation.

    Broker validation may reject protective legs that sit too close to the book.
    For long entries/protection we bias toward the lowest live reference
    (usually bid), and for short protection toward the highest reference
    (usually ask), so locally-normalized stops remain valid when the book is
    moving.
    """
    side = _normalize_order_text(side) or "BUY"
    fallback_price = coerce_float(fallback_price, 0.0)
    quote_snapshot = quote_snapshot or {}

    bid_price = coerce_float(quote_snapshot.get("bid_price", 0.0), 0.0)
    ask_price = coerce_float(quote_snapshot.get("ask_price", 0.0), 0.0)
    mid_price = coerce_float(quote_snapshot.get("mid_price", 0.0), 0.0)

    if side == "SELL":
        candidates = [price for price in (ask_price, mid_price, fallback_price) if price > 0]
        return max(candidates) if candidates else 0.0

    candidates = [price for price in (bid_price, mid_price, fallback_price) if price > 0]
    return min(candidates) if candidates else 0.0


def prepare_broker_protective_prices(side, market_price, sl_price, tp_price,
                                     *, minimum_stop_gap=BROKER_MIN_STOP_GAP):
    """Return broker-safe SL/TP prices for one lot's protective exits.

    The broker requires protective legs to sit at least one minimum gap away
    from the current market/base price. This helper keeps the
    local ledger and the broker-side SL/TP legs aligned to the same prices.
    """
    side = _normalize_order_text(side) or "BUY"
    market_price = normalize_stock_order_price(market_price)
    sl_price = normalize_stock_order_price(sl_price)
    tp_price = normalize_stock_order_price(tp_price)

    if market_price <= 0 or sl_price <= 0 or tp_price <= 0:
        return {"sl": sl_price, "tp": tp_price}

    gap = max(
        coerce_float(minimum_stop_gap, BROKER_MIN_STOP_GAP),
        BROKER_MIN_STOP_GAP,
    )
    if side == "SELL":
        max_allowed_tp = normalize_stock_order_price(market_price - gap)
        if tp_price > max_allowed_tp:
            tp_price = max_allowed_tp
        stop_floor = max(market_price, tp_price)
        min_allowed_sl = normalize_stock_order_price(stop_floor + gap)
        if sl_price < min_allowed_sl:
            sl_price = min_allowed_sl
        if tp_price >= sl_price:
            tp_price = normalize_stock_order_price(sl_price - gap)
    else:
        min_allowed_tp = normalize_stock_order_price(market_price + gap)
        if tp_price < min_allowed_tp:
            tp_price = min_allowed_tp
        stop_ceiling = min(market_price, tp_price)
        max_allowed_sl = normalize_stock_order_price(stop_ceiling - gap)
        if sl_price > max_allowed_sl:
            sl_price = max_allowed_sl
        if tp_price <= sl_price:
            tp_price = normalize_stock_order_price(sl_price + gap)

    return {
        "sl": max(sl_price, 0.0),
        "tp": max(tp_price, 0.0),
    }


def _get_order_class(order):
    """Return the broker order_class field as a normalized string."""
    return _normalize_order_text(_get_object_value(order, "order_class", ""))


def _get_order_type(order):
    """Return the broker order type as a normalized string."""
    return _normalize_order_text(
        _get_object_value(order, "type", _get_object_value(order, "order_type", "")),
    )


def _get_order_side(order):
    """Return the broker order side as a normalized string."""
    return _normalize_order_text(_get_object_value(order, "side", ""))


def _prices_match(current_price, desired_price):
    """Return True when the broker price already matches the desired price."""
    current_price = normalize_stock_order_price(current_price)
    desired_price = normalize_stock_order_price(desired_price)
    if current_price <= 0 or desired_price <= 0:
        return current_price == desired_price
    epsilon = 0.00005 if max(current_price, desired_price) < 1 else 0.005
    return abs(current_price - desired_price) <= epsilon


def get_lot_position_ticket(lot):
    """Return the broker position ticket associated with one ledger lot."""
    if not isinstance(lot, dict):
        return None

    for field_name in (
        "broker_position_ticket",
        "entry_order_id",
        "risk_order_group_id",
        "tp_order_id",
        "sl_order_id",
    ):
        ticket = _extract_position_ticket(lot.get(field_name))
        if ticket is not None:
            return ticket
    return None


def get_lot_broker_volume(lot):
    """Return the broker volume that should be used for MT5 order requests."""
    if not isinstance(lot, dict):
        return 0.0

    explicit_broker_volume = coerce_float(lot.get("broker_volume", 0.0), 0.0)
    if explicit_broker_volume > 0:
        return explicit_broker_volume

    fallback_qty = coerce_float(lot.get("qty", 0.0), 0.0)
    return fallback_qty if fallback_qty > 0 else 1.0


def _sync_lot_protective_prices(lot, stop_price=None, limit_price=None):
    """Persist broker-authoritative SL/TP values onto one ledger lot."""
    changed = False

    normalized_stop = coerce_float(stop_price, 0.0)
    if normalized_stop > 0 and not _prices_match(lot.get("sl", 0.0), normalized_stop):
        lot["sl"] = normalized_stop
        changed = True

    normalized_limit = coerce_float(limit_price, 0.0)
    if normalized_limit > 0 and not _prices_match(lot.get("tp", 0.0), normalized_limit):
        lot["tp"] = normalized_limit
        changed = True

    return changed


def _build_position_protection_metadata(position):
    """Return synthetic protection metadata for one MT5-backed position."""
    ticket = _extract_position_ticket(_get_object_value(position, "ticket"))
    if ticket is None:
        return {
            "risk_order_group_id": None,
            "risk_order_class": None,
            "risk_client_order_id": None,
            "tp_order_id": None,
            "sl_order_id": None,
        }

    stop_price = _coerce_broker_numeric(_get_object_value(position, "sl", 0.0), 0.0)
    limit_price = _coerce_broker_numeric(_get_object_value(position, "tp", 0.0), 0.0)
    if stop_price <= 0 and limit_price <= 0:
        return {
            "risk_order_group_id": None,
            "risk_order_class": None,
            "risk_client_order_id": None,
            "tp_order_id": None,
            "sl_order_id": None,
        }

    return {
        "risk_order_group_id": f"risk:{ticket}",
        "risk_order_class": "OCO",
        "risk_client_order_id": str(_get_object_value(position, "comment", "") or ""),
        "tp_order_id": f"tp:{ticket}" if limit_price > 0 else None,
        "sl_order_id": f"sl:{ticket}" if stop_price > 0 else None,
    }


def _extract_protective_order_metadata(order, lot_side):
    """Extract parent/leg IDs and live prices from a bracket/OCO order."""
    if order is None:
        return None

    order_class = _get_order_class(order)
    if order_class not in {"BRACKET", "OCO"}:
        return None

    lot_side = _normalize_order_text(lot_side) or "BUY"
    exit_side = "BUY" if lot_side == "SELL" else "SELL"
    legs = list(_get_object_value(order, "legs", []) or [])
    candidates = list(legs)
    if order_class == "OCO":
        candidates.insert(0, order)

    tp_leg = None
    sl_leg = None
    for candidate in candidates:
        candidate_side = _get_order_side(candidate)
        if candidate_side and candidate_side != exit_side:
            continue
        order_type = _get_order_type(candidate)
        if order_type == "LIMIT" and tp_leg is None:
            tp_leg = candidate
        elif order_type in {"STOP", "STOP_LIMIT", "TRAILING_STOP"} and sl_leg is None:
            sl_leg = candidate

    if order_class == "OCO" and tp_leg is None and _get_order_type(order) == "LIMIT":
        tp_leg = order

    if tp_leg is None and sl_leg is None:
        return None

    return {
        "risk_order_group_id": _normalize_order_identifier(
            _get_object_value(order, "id")
        ),
        "risk_order_class": order_class,
        "risk_client_order_id": _normalize_order_identifier(
            _get_object_value(order, "client_order_id")
        ),
        "tp_order_id": _normalize_order_identifier(
            _get_object_value(tp_leg, "id")
        ),
        "sl_order_id": _normalize_order_identifier(
            _get_object_value(sl_leg, "id")
        ),
        "tp_price": coerce_float(_get_object_value(tp_leg, "limit_price", 0.0), 0.0),
        "sl_price": coerce_float(_get_object_value(sl_leg, "stop_price", 0.0), 0.0),
    }


def _apply_lot_protection_metadata(lot, metadata):
    """Persist broker protective-order metadata onto one ledger lot."""
    normalized_metadata = _normalize_protective_metadata(metadata)
    changed = False
    for field_name in (
        "risk_order_group_id",
        "risk_order_class",
        "risk_client_order_id",
        "tp_order_id",
        "sl_order_id",
    ):
        new_value = normalized_metadata.get(field_name)
        if lot.get(field_name) != new_value:
            lot[field_name] = new_value
            changed = True
    return changed


def _clear_lot_protection_metadata(lot):
    """Remove broker protective-order metadata from one ledger lot."""
    changed = False
    for field_name in (
        "risk_order_group_id",
        "risk_order_class",
        "risk_client_order_id",
        "tp_order_id",
        "sl_order_id",
    ):
        if lot.get(field_name) is not None:
            lot[field_name] = None
            changed = True
    return changed


def lot_has_broker_protection(lot):
    """Return True when a lot is currently linked to broker protective legs."""
    order_class = _normalize_order_text(lot.get("risk_order_class", ""))
    if order_class not in {"BRACKET", "OCO"}:
        return False
    return bool(lot.get("tp_order_id") or lot.get("sl_order_id") or lot.get("risk_order_group_id"))


def split_open_orders_by_role(open_orders, ledger):
    """Split open orders into blocking submissions vs non-blocking protection.

    Protective bracket/OCO legs are expected to remain open while the lot is
    held and therefore must not freeze the trading loop. Simple/manual entry or
    close orders remain blocking.
    """
    protective_ids = set()
    lot_sides = set()
    for lot in ledger or []:
        lot_sides.add(_normalize_order_text(lot.get("side", "BUY")) or "BUY")
        for field_name in ("risk_order_group_id", "tp_order_id", "sl_order_id"):
            order_id = lot.get(field_name)
            if order_id:
                protective_ids.add(str(order_id))

    blocking_orders = []
    protective_orders = []
    for order in open_orders or []:
        order_id = str(_get_object_value(order, "id", "") or "")
        client_order_id = str(_get_object_value(order, "client_order_id", "") or "")
        order_class = _get_order_class(order)
        order_side = _get_order_side(order)
        is_exit_leg = any(
            (lot_side == "BUY" and order_side == "SELL")
            or (lot_side == "SELL" and order_side == "BUY")
            for lot_side in lot_sides
        )

        if order_id in protective_ids:
            protective_orders.append(order)
        elif client_order_id.startswith(f"{PROTECTIVE_ORDER_CLIENT_PREFIX}_"):
            protective_orders.append(order)
        elif order_class == "OCO":
            protective_orders.append(order)
        elif order_class == "BRACKET" and is_exit_leg:
            protective_orders.append(order)
        else:
            blocking_orders.append(order)

    return blocking_orders, protective_orders


async def _get_nested_order_by_id(order_id):
    """Fetch one broker order with its advanced-order legs when possible."""
    if not order_id:
        return None

    order_lookup = getattr(trading_client, "get_order_by_id", None)
    if not callable(order_lookup):
        return None

    get_order_by_id_request = getattr(_get_trading_requests_module(), "GetOrderByIdRequest", None)
    if get_order_by_id_request is None:
        return await asyncio.to_thread(order_lookup, order_id)

    nested_filter = get_order_by_id_request(nested=True)
    try:
        return await asyncio.to_thread(order_lookup, order_id, filter=nested_filter)
    except TypeError:
        try:
            return await asyncio.to_thread(order_lookup, order_id, nested_filter)
        except TypeError:
            return await asyncio.to_thread(order_lookup, order_id)
    except Exception:
        return None


async def _replace_order_prices(order_id, *, limit_price=None, stop_price=None):
    """Replace one broker order leg in place."""
    if not order_id:
        return None
    order_request = _get_trading_requests_module().ReplaceOrderRequest(
        limit_price=limit_price if coerce_float(limit_price, 0.0) > 0 else None,
        stop_price=stop_price if coerce_float(stop_price, 0.0) > 0 else None,
    )
    return await asyncio.to_thread(
        trading_client.replace_order_by_id,
        order_id,
        order_request,
    )


def _extract_broker_error_payload(raw_error):
    """Return ``(payload, rendered_error)`` from a broker exception string."""
    extracted_error = extract_json_object(str(raw_error)) or str(raw_error)
    if isinstance(extracted_error, dict):
        return extracted_error, json.dumps(extracted_error, default=str)

    if isinstance(extracted_error, str):
        stripped_error = extracted_error.strip()
        if stripped_error.startswith("{"):
            try:
                return json.loads(stripped_error), stripped_error
            except Exception:
                pass

    return None, extracted_error


def _is_broker_no_change_error(rendered_error):
    """Return True when the broker reports a non-actionable "No changes" response.

    Some broker SDKs return JSON error payloads with a numeric code (10025)
    or a message containing "No changes" when a replace/update request is
    attempted but the broker detected there was nothing to change. Treat
    these as informational rather than actionable failures.
    """
    if not rendered_error:
        return False

    # If we already have a dict, inspect it directly.
    payload = None
    if isinstance(rendered_error, dict):
        payload = rendered_error
    else:
        try:
            text = str(rendered_error).strip()
            if text.startswith("{"):
                payload = json.loads(text)
        except Exception:
            payload = None

    if isinstance(payload, dict):
        code = payload.get("code")
        message = str(payload.get("message", "")).lower()
        if code == 10025 or "no change" in message or "no changes" in message:
            return True

    # Fall back to string-matching heuristics.
    try:
        text = str(rendered_error).lower()
        if "no changes" in text or "no change" in text:
            return True
        if '"code"' in text and '10025' in text:
            return True
    except Exception:
        pass

    return False


async def _load_related_protective_metadata(error_payload, lot_side):
    """Hydrate existing OCO/bracket metadata from broker-related order ids."""
    if not isinstance(error_payload, dict):
        return None

    related_order_ids = error_payload.get("related_orders") or []
    existing_order_id = error_payload.get("existing_order_id")
    if existing_order_id:
        related_order_ids = list(related_order_ids) + [existing_order_id]

    seen_order_ids = set()
    for order_id in related_order_ids:
        normalized_order_id = _normalize_order_identifier(order_id)
        if not normalized_order_id or normalized_order_id in seen_order_ids:
            continue
        seen_order_ids.add(normalized_order_id)
        related_order = await _get_nested_order_by_id(normalized_order_id)
        metadata = _extract_protective_order_metadata(related_order, lot_side)
        if metadata:
            return metadata

    return None


async def sync_lot_broker_protection(lot, market_price):
    """Ensure one lot has broker-side TP/SL protection matching the ledger."""
    result = {
        "lot_id": lot.get("id"),
        "ledger_changed": False,
        "broker_changed": False,
        "status": "noop",
        "error": None,
        "sl": 0.0,
        "tp": 0.0,
    }
    if get_lot_qty(lot) <= 0:
        return result

    lot_side = _normalize_order_text(lot.get("side", "BUY")) or "BUY"
    desired_prices = prepare_broker_protective_prices(
        lot_side,
        market_price,
        lot.get("sl", 0.0),
        lot.get("tp", 0.0),
    )
    desired_sl = desired_prices["sl"]
    desired_tp = desired_prices["tp"]
    result["sl"] = desired_sl
    result["tp"] = desired_tp
    if desired_sl <= 0 or desired_tp <= 0:
        return result

    if not _prices_match(lot.get("sl", 0.0), desired_sl) or not _prices_match(lot.get("tp", 0.0), desired_tp):
        lot["sl"] = desired_sl
        lot["tp"] = desired_tp
        result["ledger_changed"] = True

    metadata = None
    group_class = _normalize_order_text(lot.get("risk_order_class", ""))
    if group_class == "OCO" and lot.get("risk_order_group_id"):
        metadata = _extract_protective_order_metadata(
            await _get_nested_order_by_id(lot.get("risk_order_group_id")),
            lot_side,
        )

    if metadata is None and lot.get("entry_order_id"):
        entry_order = await _get_nested_order_by_id(lot.get("entry_order_id"))
        bracket_metadata = _extract_protective_order_metadata(entry_order, lot_side)
        if bracket_metadata and bracket_metadata.get("risk_order_class") == "BRACKET":
            metadata = bracket_metadata

    if metadata:
        if _apply_lot_protection_metadata(lot, metadata):
            result["ledger_changed"] = True

        try:
            current_sl = coerce_float(metadata.get("sl_price", 0.0), 0.0)
            current_tp = coerce_float(metadata.get("tp_price", 0.0), 0.0)
            refreshed_metadata = metadata
            if metadata.get("risk_order_class") == "BRACKET":
                replaced = False
                if lot.get("sl_order_id") and not _prices_match(current_sl, desired_sl):
                    await _replace_order_prices(lot.get("sl_order_id"), stop_price=desired_sl)
                    replaced = True
                if lot.get("tp_order_id") and not _prices_match(current_tp, desired_tp):
                    await _replace_order_prices(lot.get("tp_order_id"), limit_price=desired_tp)
                    replaced = True
                if replaced:
                    refreshed_metadata = _extract_protective_order_metadata(
                        await _get_nested_order_by_id(lot.get("entry_order_id")),
                        lot_side,
                    ) or metadata
                    result["broker_changed"] = True
                    result["status"] = "updated"
            else:
                replaced = False
                if lot.get("sl_order_id") and not _prices_match(current_sl, desired_sl):
                    await _replace_order_prices(lot.get("sl_order_id"), stop_price=desired_sl)
                    replaced = True
                replacement_parent_id = lot.get("risk_order_group_id")
                if lot.get("tp_order_id") and not _prices_match(current_tp, desired_tp):
                    replaced_order = await _replace_order_prices(
                        lot.get("tp_order_id"),
                        limit_price=desired_tp,
                    )
                    replacement_parent_id = _get_object_value(
                        replaced_order,
                        "id",
                        replacement_parent_id,
                    )
                    replaced = True
                if replaced:
                    refreshed_metadata = _extract_protective_order_metadata(
                        await _get_nested_order_by_id(replacement_parent_id),
                        lot_side,
                    ) or metadata
                    result["broker_changed"] = True
                    result["status"] = "updated"

            if _apply_lot_protection_metadata(lot, refreshed_metadata):
                result["ledger_changed"] = True
            actual_sl = coerce_float(refreshed_metadata.get("sl_price", current_sl), current_sl)
            actual_tp = coerce_float(refreshed_metadata.get("tp_price", current_tp), current_tp)
            if _sync_lot_protective_prices(lot, actual_sl, actual_tp):
                result["ledger_changed"] = True
            result["sl"] = coerce_float(lot.get("sl", actual_sl), actual_sl)
            result["tp"] = coerce_float(lot.get("tp", actual_tp), actual_tp)
            if result["status"] == "noop":
                result["status"] = "linked"
            return result
        except Exception as e:
            # Try to handle common broker validation/errors gracefully.
            error_payload, rendered = _extract_broker_error_payload(e)
            # If the broker rejected due to an invalid TP/SL threshold (422), attempt
            # a single adjustment using any provided base_price and retry.
            if isinstance(error_payload, dict) and error_payload.get("code") == 42210000:
                base_price = coerce_float(error_payload.get("base_price", market_price or 0.0), 0.0)
                if base_price > 0:
                    adj = prepare_broker_protective_prices(
                        lot_side,
                        base_price,
                        lot.get("sl", 0.0),
                        lot.get("tp", 0.0),
                    )
                    adj_sl = adj["sl"]
                    adj_tp = adj["tp"]
                    try:
                        if lot.get("sl_order_id") and not _prices_match(current_sl, adj_sl):
                            await _replace_order_prices(lot.get("sl_order_id"), stop_price=adj_sl)
                        replacement_parent_id = lot.get("risk_order_group_id")
                        if lot.get("tp_order_id") and not _prices_match(current_tp, adj_tp):
                            replaced_order = await _replace_order_prices(
                                lot.get("tp_order_id"), limit_price=adj_tp
                            )
                            replacement_parent_id = _get_object_value(
                                replaced_order, "id", replacement_parent_id
                            )
                        refreshed_metadata = _extract_protective_order_metadata(
                            await _get_nested_order_by_id(replacement_parent_id), lot_side
                        ) or metadata
                        if _apply_lot_protection_metadata(lot, refreshed_metadata):
                            result["ledger_changed"] = True
                        result["broker_changed"] = True
                        result["status"] = "updated"
                        return result
                    except Exception:
                        # Fall through to generic error handling below
                        pass

            # If the broker reports insufficient available qty (403), try to link
            # the lot directly to the related order ids when nested metadata
            # cannot be fetched.
            if isinstance(error_payload, dict) and error_payload.get("code") == 40310000:
                related = error_payload.get("related_orders") or []
                if related:
                    implicit_meta = {
                        "risk_order_class": "OCO",
                        "risk_client_order_id": None,
                        "risk_order_group_id": None,
                        "tp_order_id": None,
                        "sl_order_id": None,
                    }
                    try:
                        if len(related) >= 1:
                            implicit_meta["tp_order_id"] = _normalize_order_identifier(related[0])
                        if len(related) >= 2:
                            implicit_meta["sl_order_id"] = _normalize_order_identifier(related[1])
                        # apply minimal metadata so the lot is considered linked
                        if _apply_lot_protection_metadata(lot, implicit_meta):
                            result["ledger_changed"] = True
                        result["status"] = "linked"
                        return result
                    except Exception:
                        pass

            # Generic fallback: surface the rendered error to caller.
            # Treat broker 'No changes' (code 10025 / message) as informational.
            if _is_broker_no_change_error(rendered):
                logger.info(
                    "Broker reported no-change for lot %s: %s",
                    lot.get("id"),
                    rendered,
                )
                return result

            result["error"] = rendered
            return result

    trading_requests = _get_trading_requests_module()
    trading_enums = _get_trading_enums_module()
    exit_side = trading_enums.OrderSide.BUY if lot_side == "SELL" else trading_enums.OrderSide.SELL
    client_order_id = (
        f"{PROTECTIVE_ORDER_CLIENT_PREFIX}_{lot.get('id', 'lot')}_{uuid.uuid4().hex[:8]}"
    )
    order_request = trading_requests.LimitOrderRequest(
        symbol=config_manager.TARGET_SYMBOL,
        qty=get_lot_broker_volume(lot),
        side=exit_side,
        time_in_force=trading_enums.TimeInForce.GTC,
        order_class=trading_enums.OrderClass.OCO,
        client_order_id=client_order_id,
        limit_price=desired_tp,
        take_profit=trading_requests.TakeProfitRequest(limit_price=desired_tp),
        stop_loss=trading_requests.StopLossRequest(stop_price=desired_sl),
    )

    try:
        order = await asyncio.to_thread(trading_client.submit_order, order_request)
    except Exception as e:
        error_payload, rendered_error = _extract_broker_error_payload(e)
        # Try to hydrate linked metadata from any related orders the broker returns
        linked_metadata = await _load_related_protective_metadata(
            error_payload,
            lot_side,
        )
        if linked_metadata:
            if _apply_lot_protection_metadata(lot, linked_metadata):
                result["ledger_changed"] = True
            result["status"] = "linked"
            return result

        # If the broker complains about TP/SL thresholds, try a single-price adjustment
        if isinstance(error_payload, dict) and error_payload.get("code") == 42210000:
            base_price = coerce_float(error_payload.get("base_price", market_price or 0.0), 0.0)
            if base_price > 0:
                adjusted = prepare_broker_protective_prices(
                    lot_side,
                    base_price,
                    lot.get("sl", 0.0),
                    lot.get("tp", 0.0),
                )
                adj_sl = adjusted["sl"]
                adj_tp = adjusted["tp"]
                stop_loss = getattr(order_request, "stop_loss", None)
                take_profit = getattr(order_request, "take_profit", None)
                if stop_loss is not None and take_profit is not None:
                    try:
                        setattr(stop_loss, "stop_price", adj_sl)
                        setattr(take_profit, "limit_price", adj_tp)
                        order = await asyncio.to_thread(trading_client.submit_order, order_request)
                    except Exception as e2:
                        error_payload2, rendered2 = _extract_broker_error_payload(e2)
                        linked2 = await _load_related_protective_metadata(error_payload2, lot_side)
                        if linked2:
                            if _apply_lot_protection_metadata(lot, linked2):
                                result["ledger_changed"] = True
                            result["status"] = "linked"
                            return result

                        if _is_broker_no_change_error(rendered2):
                            logger.info(
                                "Broker reported no-change while retrying for lot %s: %s",
                                lot.get("id"),
                                rendered2,
                            )
                            return result

                        result["error"] = rendered2
                        return result

        # If the broker reports insufficient available qty, attempt minimal linking
        if isinstance(error_payload, dict) and error_payload.get("code") == 40310000:
            related_ids = error_payload.get("related_orders") or []
            if related_ids:
                implicit_meta = {
                    "risk_order_class": "OCO",
                    "risk_client_order_id": None,
                    "risk_order_group_id": None,
                    "tp_order_id": None,
                    "sl_order_id": None,
                }
                try:
                    if len(related_ids) >= 1:
                        implicit_meta["tp_order_id"] = _normalize_order_identifier(related_ids[0])
                    if len(related_ids) >= 2:
                        implicit_meta["sl_order_id"] = _normalize_order_identifier(related_ids[1])
                    if _apply_lot_protection_metadata(lot, implicit_meta):
                        result["ledger_changed"] = True
                    result["status"] = "linked"
                    return result
                except Exception:
                    pass

        # If the broker returned a 'No changes' response, treat it as
        # informational and don't surface as an error to the caller.
        if _is_broker_no_change_error(rendered_error):
            logger.info(
                "Broker reported no-change on submit for lot %s: %s",
                lot.get("id"),
                rendered_error,
            )
            return result

        result["error"] = rendered_error
        return result

    order_status = _normalize_order_text(_get_object_value(order, "status", ""))
    if order_status in {"REJECTED", "FAILED", "CANCELED", "CANCELLED"}:
        result["error"] = (
            _get_object_value(order, "reject_reason", None)
            or str(order)
        )
        return result

    refreshed_group = await _get_nested_order_by_id(_get_object_value(order, "id"))
    metadata = _extract_protective_order_metadata(refreshed_group or order, lot_side) or {
        "risk_order_group_id": _normalize_order_identifier(
            _get_object_value(order, "id")
        ),
        "risk_order_class": "OCO",
        "risk_client_order_id": client_order_id,
        "tp_order_id": _normalize_order_identifier(
            _get_object_value(order, "id")
        ),
        "sl_order_id": None,
        "tp_price": desired_tp,
        "sl_price": desired_sl,
    }
    if not metadata.get("risk_client_order_id"):
        metadata["risk_client_order_id"] = client_order_id
    if _apply_lot_protection_metadata(lot, metadata):
        result["ledger_changed"] = True
    if _sync_lot_protective_prices(
        lot,
        metadata.get("sl_price", desired_sl),
        metadata.get("tp_price", desired_tp),
    ):
        result["ledger_changed"] = True
    result["sl"] = coerce_float(lot.get("sl", desired_sl), desired_sl)
    result["tp"] = coerce_float(lot.get("tp", desired_tp), desired_tp)
    result["broker_changed"] = True
    result["status"] = "created"
    return result


async def sync_ledger_broker_protection(ledger, market_price):
    """Ensure every lot in the ledger has matching broker-side protection."""
    result = {
        "ledger_changed": False,
        "broker_changed": False,
        "action_logs": [],
    }
    for lot in ledger or []:
        sync_result = await sync_lot_broker_protection(lot, market_price)
        result["ledger_changed"] = result["ledger_changed"] or sync_result["ledger_changed"]
        result["broker_changed"] = result["broker_changed"] or sync_result["broker_changed"]

        if sync_result.get("status") == "created":
            result["action_logs"].append(
                f"🛡 Broker OCO armed Lot {lot.get('id')} -> SL: ${sync_result['sl']:.2f} | TP: ${sync_result['tp']:.2f}"
            )
        elif sync_result.get("status") == "updated":
            result["action_logs"].append(
                f"🛡 Broker protection updated Lot {lot.get('id')} -> SL: ${sync_result['sl']:.2f} | TP: ${sync_result['tp']:.2f}"
            )
        elif sync_result.get("status") == "linked":
            result["action_logs"].append(
                f"🛡 Broker protection linked Lot {lot.get('id')} -> SL: ${sync_result['sl']:.2f} | TP: ${sync_result['tp']:.2f}"
            )
        elif sync_result.get("error"):
            msg = f"⚠️ Broker protection sync failed for lot {lot.get('id')}: {sync_result['error']}"
            result["action_logs"].append(msg)
            # Also ensure these failures are recorded in application logs.
            logger.warning(msg)
    return result


async def cancel_lot_broker_protection(lot):
    """Cancel any broker-side TP/SL orders linked to one lot."""
    result = {
        "ledger_changed": False,
        "broker_changed": False,
        "error": None,
        "cancel_pending": False,
    }
    order_ids = []
    for field_name in ("tp_order_id", "sl_order_id", "risk_order_group_id"):
        order_id = lot.get(field_name)
        if order_id and str(order_id) not in order_ids:
            order_ids.append(str(order_id))

    if not order_ids:
        return result

    for order_id in order_ids:
        try:
            await asyncio.to_thread(trading_client.cancel_order_by_id, order_id)
            result["broker_changed"] = True
        except Exception as e:
            result["error"] = str(e)

    cancel_settled = False
    if result["broker_changed"]:
        cancel_settled = await _wait_for_protective_orders_to_clear(order_ids)
        result["cancel_pending"] = not cancel_settled
        if result["cancel_pending"] and not result.get("error"):
            result["error"] = "protective order cancel still pending at the broker"

    if cancel_settled and _clear_lot_protection_metadata(lot):
        result["ledger_changed"] = True
    return result


async def _wait_for_protective_orders_to_clear(order_ids):
    """Return True once the given broker order ids no longer appear as open."""
    pending_ids = {str(order_id) for order_id in (order_ids or []) if order_id}
    if not pending_ids:
        return True

    for attempt in range(PROTECTIVE_CANCEL_SETTLE_ATTEMPTS):
        try:
            open_orders = await asyncio.to_thread(
                get_open_orders_for_symbol,
                config_manager.TARGET_SYMBOL,
            )
        except Exception:
            open_orders = []

        remaining_ids = {
            str(_get_object_value(order, "id", "") or "")
            for order in (open_orders or [])
            if str(_get_object_value(order, "id", "") or "") in pending_ids
        }
        if not remaining_ids:
            return True

        if attempt + 1 < PROTECTIVE_CANCEL_SETTLE_ATTEMPTS:
            await asyncio.sleep(PROTECTIVE_CANCEL_SETTLE_INTERVAL_SECONDS)

    return False

# ------------------------------------------------------------------ #
#  Position helpers
# ------------------------------------------------------------------ #

def get_position_broker_volume(position):
    """Return the signed MT5 broker volume for one live position."""
    if position is None:
        return 0.0

    explicit_broker_volume = _coerce_broker_numeric(
        _get_object_value(position, "broker_volume", 0.0),
        0.0,
    )
    if abs(explicit_broker_volume) > config_manager.LEDGER_QTY_EPSILON:
        return explicit_broker_volume

    return _coerce_broker_numeric(_get_object_value(position, "qty", 0.0), 0.0)

def get_position_qty(position):
    """Return the logical lot-count quantity for a broker Position object."""
    if position is None:
        return 0

    raw_qty = _coerce_broker_numeric(_get_object_value(position, "qty", 0.0), 0.0)
    if abs(raw_qty) >= 1:
        return raw_qty

    raw_broker_volume = get_position_broker_volume(position)
    if abs(raw_broker_volume) <= config_manager.LEDGER_QTY_EPSILON:
        return 0.0

    if _extract_position_ticket(_get_object_value(position, "ticket")) is not None:
        return 1.0 if raw_broker_volume > 0 else -1.0
    return raw_broker_volume


def get_position_entry_price(position, fallback_price=0.0):
    """Return the average entry price for a broker Position, or *fallback_price*."""
    if position is None:
        return fallback_price
    avg_entry_price = _coerce_broker_numeric(
        _get_object_value(position, "avg_entry_price", fallback_price),
        fallback_price,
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

    When the broker omits ``current_price`` on the position object, derive a price
    that is still mathematically consistent with the aggregate broker
    ``unrealized_pl`` instead of falling back to a bar close that may not
    reconcile with the broker's position P&L.
    """
    if position is None:
        return fallback_price, "UNAVAILABLE"

    direct_price = _coerce_broker_numeric(_get_object_value(position, "current_price", 0.0), 0.0)
    if direct_price > 0:
        return direct_price, "BROKER_POSITION_CURRENT_PRICE"

    if _get_object_value(position, "broker_volume", None) is not None:
        fallback_price = coerce_float(fallback_price, 0.0)
        if fallback_price > 0:
            return fallback_price, "FALLBACK_MARKET_PRICE"
        return 0.0, "UNAVAILABLE"

    entry_price = get_position_entry_price(position, fallback_price)
    abs_qty = abs(get_position_qty(position))
    unrealized_pl = _coerce_broker_numeric(_get_object_value(position, "unrealized_pl", 0.0), 0.0)
    if entry_price > 0 and abs_qty > 0:
        per_share_pnl = unrealized_pl / abs_qty
        if get_broker_position_side(position) == "SELL":
            derived_price = entry_price - per_share_pnl
        else:
            derived_price = entry_price + per_share_pnl
        if derived_price > 0:
            return derived_price, "DERIVED_FROM_BROKER_UNREALIZED_PL"

    fallback_price = coerce_float(fallback_price, 0.0)
    if fallback_price > 0:
        return fallback_price, "FALLBACK_MARKET_PRICE"
    return 0.0, "UNAVAILABLE"


def get_position_pnl_snapshot(position, fallback_price=0.0):
    """Return the broker aggregate unrealized P&L snapshot for an open position.

    The broker already signs ``unrealized_pl`` and ``unrealized_plpc`` correctly for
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
    broker_volume = get_position_broker_volume(position)
    current_price, current_price_source = get_position_current_price(position, fallback_price)
    explicit_cost_basis = get_explicit_position_cost_basis(position)
    cost_basis = explicit_cost_basis or get_position_cost_basis(position, current_price)
    raw_unrealized_pl = _get_object_value(position, "unrealized_pl", None)
    has_explicit_unrealized_pl = isinstance(raw_unrealized_pl, (str, Number))
    unrealized_pl = _coerce_broker_numeric(raw_unrealized_pl, 0.0)
    unrealized_plpc = _coerce_broker_numeric(_get_object_value(position, "unrealized_plpc", 0.0), 0.0)
    market_value = abs(_coerce_broker_numeric(_get_object_value(position, "market_value", 0.0), 0.0))
    if market_value <= 0 and current_price > 0:
        position_size = abs(broker_volume) if abs(broker_volume) > config_manager.LEDGER_QTY_EPSILON else abs(qty)
        market_value = position_size * current_price

    derived_unrealized_pl = unrealized_pl
    derived_unrealized_pl_source = "BROKER_POSITION"
    if explicit_cost_basis > 0 and market_value > 0:
        candidate_derived_unrealized_pl = (
            explicit_cost_basis - market_value
            if side == "SELL"
            else market_value - explicit_cost_basis
        )
    else:
        candidate_derived_unrealized_pl = None

    if candidate_derived_unrealized_pl is not None and (
        not has_explicit_unrealized_pl
        or abs(candidate_derived_unrealized_pl - unrealized_pl)
        <= BROKER_UNREALIZED_PL_ROUNDING_TOLERANCE
    ):
        derived_unrealized_pl = candidate_derived_unrealized_pl
        derived_unrealized_pl_source = "BROKER_POSITION_COST_BASIS"

    return {
        "symbol": _get_object_value(position, "symbol", config_manager.TARGET_SYMBOL),
        "qty": qty,
        "qty_abs": abs(qty),
        "signed_qty": signed_qty,
        "broker_volume": broker_volume,
        "broker_volume_abs": abs(broker_volume),
        "side": side,
        "entry_price": get_position_entry_price(position, current_price),
        "current_price": current_price,
        "current_price_source": current_price_source,
        "cost_basis": cost_basis,
        "market_value": market_value,
        "unrealized_pl": unrealized_pl,
        "derived_unrealized_pl": derived_unrealized_pl,
        "derived_unrealized_pl_source": derived_unrealized_pl_source,
        "unrealized_plpc": unrealized_plpc,
        "unrealized_pl_pct": unrealized_plpc * 100.0,
        "pnl_source": "BROKER_POSITION",
    }


def get_target_positions(positions, symbol):
    """Return all broker positions that belong to *symbol*."""
    return [
        position
        for position in (positions or [])
        if getattr(position, "symbol", None) == symbol
    ]


def aggregate_positions(positions, fallback_price=0.0):
    """Return one aggregate broker position view for multiple MT5 tickets."""
    target_positions = [position for position in (positions or []) if get_position_qty(position) != 0]
    if not target_positions:
        return None
    if len(target_positions) == 1:
        return target_positions[0]

    total_signed_qty = 0
    total_abs_qty = 0
    total_signed_broker_volume = 0.0
    total_abs_broker_volume = 0.0
    total_cost_basis = 0.0
    total_unrealized_pl = 0.0
    weighted_current_price = 0.0
    current_price_source = "UNAVAILABLE"

    for position in target_positions:
        qty = get_position_qty(position)
        abs_qty = abs(qty)
        broker_volume = get_position_broker_volume(position)
        abs_broker_volume = abs(broker_volume)
        if abs_qty <= 0:
            continue

        total_signed_qty += qty
        total_abs_qty += abs_qty
        total_signed_broker_volume += broker_volume
        weight = abs_broker_volume if abs_broker_volume > config_manager.LEDGER_QTY_EPSILON else abs_qty
        total_abs_broker_volume += weight
        current_price, price_source = get_position_current_price(position, fallback_price)
        weighted_current_price += current_price * weight
        if current_price_source == "UNAVAILABLE" and current_price > 0:
            current_price_source = price_source
        total_cost_basis += get_position_cost_basis(position, current_price or fallback_price)
        total_unrealized_pl += _coerce_broker_numeric(_get_object_value(position, "unrealized_pl", 0.0), 0.0)

    price_weight = total_abs_broker_volume if total_abs_broker_volume > 0 else total_abs_qty
    current_price = (weighted_current_price / price_weight) if price_weight > 0 else coerce_float(fallback_price, 0.0)
    avg_entry_price = (total_cost_basis / price_weight) if price_weight > 0 else coerce_float(fallback_price, 0.0)
    side = "BUY" if total_signed_qty > 0 else "SELL" if total_signed_qty < 0 else "MIXED"

    return SimpleNamespace(
        symbol=_get_object_value(target_positions[0], "symbol", config_manager.TARGET_SYMBOL),
        qty=total_signed_qty,
        broker_volume=total_signed_broker_volume,
        side=side,
        avg_entry_price=avg_entry_price,
        current_price=current_price,
        current_price_source=current_price_source,
        cost_basis=total_cost_basis,
        market_value=(current_price * price_weight) if current_price > 0 else 0.0,
        unrealized_pl=total_unrealized_pl,
        unrealized_plpc=(total_unrealized_pl / total_cost_basis) if total_cost_basis > 0 else 0.0,
        sl=0.0,
        tp=0.0,
        comment="",
        ticket=None,
        position_count=len(target_positions),
    )


def get_positions_pnl_snapshot(positions, fallback_price=0.0):
    """Return an aggregate P&L snapshot for one symbol's broker positions."""
    target_positions = [position for position in (positions or []) if get_position_qty(position) != 0]
    if not target_positions:
        return None

    aggregate_position = aggregate_positions(target_positions, fallback_price)
    if aggregate_position is None:
        return None

    snapshot = get_position_pnl_snapshot(aggregate_position, fallback_price)
    if snapshot is None:
        return None

    # Build per-position snapshots so callers can access ticket-level PnL
    per_positions = []
    positions_by_ticket = {}
    for pos in target_positions:
        pos_snap = get_position_pnl_snapshot(pos, fallback_price)
        if pos_snap is None:
            continue
        per_positions.append(pos_snap)
        ticket = _extract_position_ticket(_get_object_value(pos, "ticket"))
        if ticket is not None:
            # Use stringified ticket keys to be robust against different position
            # object types (SDK objects vs dicts) during tests and mocks.
            positions_by_ticket[str(ticket)] = pos_snap

    snapshot["positions"] = per_positions
    snapshot["positions_by_ticket"] = positions_by_ticket
    snapshot["position_count"] = len(per_positions)
    # Keep qty in the top-level snapshot consistent with returned per-position qtys
    snapshot["qty"] = sum(int(coerce_float(p.get("qty", 0), 0)) for p in per_positions) if per_positions else snapshot.get("qty", 0)
    snapshot["pnl_source"] = (
        "BROKER_POSITIONS_AGGREGATE"
        if snapshot.get("position_count", 0) > 1
        else snapshot.get("pnl_source", "BROKER_POSITION")
    )
    return snapshot

def get_target_position(positions, symbol):
    """Return the effective broker position for *symbol*.

    In hedging mode MT5 can expose many live tickets for the same symbol. The
    bot still needs one aggregate broker snapshot for equity, P&L, and
    high-level exposure checks, so multiple symbol-level positions are combined
    into one synthetic position view here.
    """
    return aggregate_positions(get_target_positions(positions, symbol))


def _get_object_value(obj, field_name, fallback=None):
    """Return *field_name* from an SDK object or plain dict."""
    if isinstance(obj, dict):
        return obj.get(field_name, fallback)
    return getattr(obj, field_name, fallback)


def _coerce_broker_numeric(value, fallback=0.0):
    """Coerce broker SDK numeric fields without treating mocks as real values."""
    if isinstance(value, bool):
        return coerce_float(int(value), fallback)
    if isinstance(value, (str, Number)):
        return coerce_float(value, fallback)
    return fallback


def _extract_filled_avg_price(order, fallback=0.0):
    """Best-effort extraction of the broker average fill price from an order."""
    return coerce_float(_get_object_value(order, "filled_avg_price", fallback), fallback)


def get_position_cost_basis(position, fallback_price=0.0):
    """Return the broker position cost basis, falling back to avg-entry math."""
    if position is None:
        return 0.0

    cost_basis = get_explicit_position_cost_basis(position)
    if cost_basis > 0:
        return cost_basis
    broker_volume = abs(get_position_broker_volume(position))
    position_size = broker_volume if broker_volume > config_manager.LEDGER_QTY_EPSILON else abs(get_position_qty(position))
    return position_size * get_position_entry_price(position, fallback_price)


def get_explicit_position_cost_basis(position):
    """Return the broker explicit cost basis when the field is present and numeric."""
    if position is None:
        return 0.0
    return _coerce_broker_numeric(_get_object_value(position, "cost_basis", 0.0), 0.0)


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
        "order_id": _normalize_order_identifier(order_id),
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
                       entry_price_source="ORDER_FILL", broker_position_ticket=None,
                       broker_volume=None):
    """Build one internal ledger lot from a specific execution fill.

    The broker aggregates the live position by symbol, so the bot stores one lot
    record per entry fill locally. Each record carries its own entry fill, SL,
    and TP so the trading loop can manage risk independently per lot.
    """
    normalized_entry_price = coerce_float(entry_price, 0.0)
    normalized_qty = max(int(coerce_float(qty, 1)), 1)
    normalized_broker_volume = coerce_float(broker_volume, 0.0)
    if normalized_broker_volume <= 0:
        raw_qty = coerce_float(qty, 1.0)
        normalized_broker_volume = raw_qty if raw_qty > 0 else 1.0
    timestamp = created_at or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    return {
        "id": str(lot_id) if lot_id is not None else f"manual_{str(uuid.uuid4())[:6]}",
        "side": str(side).upper(),
        "qty": normalized_qty,
        "broker_volume": round(normalized_broker_volume, 6),
        "entry": normalized_entry_price,
        "entry_fill_price": normalized_entry_price,
        "entry_order_id": _normalize_order_identifier(entry_order_id),
        "broker_position_ticket": (
            _extract_position_ticket(broker_position_ticket)
            or _extract_position_ticket(entry_order_id)
        ),
        "entry_price_source": entry_price_source,
        "sl": coerce_float(sl, 0.0),
        "tp": coerce_float(tp, 0.0),
        "risk_order_group_id": None,
        "risk_order_class": None,
        "risk_client_order_id": None,
        "tp_order_id": None,
        "sl_order_id": None,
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


LEDGER_COST_BASIS_SYNC_TOLERANCE = 0.005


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
        lot["current_price_source"] = str(price_source or "BROKER_POSITION_CURRENT_PRICE")
        lot["last_price_sync_at"] = synced_at or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    else:
        lot.setdefault("current_price", 0.0)
        lot.setdefault("current_price_source", "UNAVAILABLE")
        lot.setdefault("last_price_sync_at", None)
    return lot


def _rebuild_fallback_lot_entries_from_average_snapshots(ledger, broker_cost_basis):
    """Repair legacy/manual lots whose saved entry was a running broker average.

    Before exact fill hints were persisted reliably, some synthetic lots were
    created using the broker aggregate ``avg_entry_price`` at the moment the
    position size increased. Those snapshots are enough to reconstruct the
    actual per-lot fills in order, which brings the ledger back in line with
    the current broker cost basis.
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


def _get_cost_basis_sync_target_lot(ledger):
    """Return the newest lot that should absorb any residual broker delta."""
    if not ledger:
        return None

    sorted_lots = sorted(ledger, key=_get_lot_sort_key)
    preferred_sources = {
        "POSITION_AVG_FALLBACK",
        "LEGACY_POSITION_AVG",
        "POSITION_AVG_RECONSTRUCTED",
        "ORDER_FILL_BROKER_SYNC",
        "BROKER_POSITION_COST_BASIS_SYNC",
    }
    preferred_lots = [
        lot for lot in sorted_lots
        if _get_entry_price_source(lot) in preferred_sources or not lot.get("entry_order_id")
    ]
    return (preferred_lots or sorted_lots)[-1]


def _sync_residual_ledger_cost_basis_to_broker(ledger, broker_cost_basis):
    """Apply the broker aggregate cost basis as the final ledger authority."""
    if not ledger or broker_cost_basis <= 0:
        return False

    residual_delta = broker_cost_basis - _get_ledger_cost_basis(ledger)
    if abs(residual_delta) <= LEDGER_COST_BASIS_SYNC_TOLERANCE:
        return True

    target_lot = _get_cost_basis_sync_target_lot(ledger)
    if target_lot is None:
        return False

    target_qty = get_lot_qty(target_lot)
    current_fill = coerce_float(
        target_lot.get("entry_fill_price", target_lot.get("entry", 0.0)),
        0.0,
    )
    corrected_fill = current_fill + (residual_delta / max(target_qty, 1))
    if corrected_fill <= 0:
        return False

    corrected_fill = round(corrected_fill, 6)
    target_lot["entry_fill_price"] = corrected_fill
    target_lot["entry"] = corrected_fill

    source = _get_entry_price_source(target_lot)
    if source == "ORDER_FILL":
        target_lot["entry_price_source"] = "ORDER_FILL_BROKER_SYNC"
    elif source in {"POSITION_AVG_FALLBACK", "LEGACY_POSITION_AVG", "POSITION_AVG_RECONSTRUCTED"}:
        target_lot["entry_price_source"] = "POSITION_AVG_RECONSTRUCTED"
    else:
        target_lot["entry_price_source"] = "BROKER_POSITION_COST_BASIS_SYNC"

    return abs(_get_ledger_cost_basis(ledger) - broker_cost_basis) <= LEDGER_COST_BASIS_SYNC_TOLERANCE


async def get_latest_market_price(symbol, fallback_price=0.0):
    """Fetch the latest available close/mark price for *symbol* from MT5.

    The bot is single-symbol, so one fresh broker price fetch is enough to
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
    """Fetch the latest bid/ask quote snapshot for *symbol* from MT5."""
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
            "source": "BROKER_LATEST_QUOTE",
        }
    except Exception as e:
        logger.error(f"{PRICE_SYNC_ERROR_PREFIX} Latest quote lookup failed for {symbol}: {e}")
        return None


async def get_order_fill_price(order, fallback_price=None):
    """Fetch the broker filled-average price for *order* when available.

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

def sync_ledger_with_broker_position(position, current_price):
    """Reconcile the local ledger with the broker's position for the target symbol."""
    _prune_entry_fill_hints()
    ledger = config_manager.load_ledger()
    ledger_qty = get_ledger_net_qty(ledger)
    broker_qty = get_position_qty(position)
    broker_volume = abs(get_position_broker_volume(position))
    broker_market_price, broker_market_price_source = get_position_current_price(position, current_price)
    sync_timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    reference_entry_price = get_position_entry_price(position, broker_market_price or current_price)
    explicit_broker_cost_basis = get_explicit_position_cost_basis(position)
    broker_cost_basis = get_position_cost_basis(position, reference_entry_price)

    if broker_qty == 0:
        if ledger:
            config_manager._save_ledger_sync([])
        return []

    broker_side = "BUY" if broker_qty > 0 else "SELL"
    broker_abs_qty = abs(broker_qty)
    ledger_side = get_position_side(ledger)
    ledger_abs_qty = abs(ledger_qty)
    broker_lot_count = max(int(round(broker_abs_qty)), 0)
    ledger_lot_count = max(int(round(ledger_abs_qty)), 0)

    if ledger_side not in {None, broker_side}:
        ledger = []
        ledger_lot_count = 0

    normalized_ledger = []
    for lot in ledger:
        normalized_lot = dict(lot)
        normalized_lot["side"] = broker_side
        normalized_lot["qty"] = get_lot_qty(normalized_lot)
        normalized_lot["broker_volume"] = get_lot_broker_volume(normalized_lot)
        normalized_lot.setdefault("broker_position_ticket", get_lot_position_ticket(normalized_lot))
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
            fill_hint = _consume_entry_fill_hint_record(broker_side)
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
        if broker_abs_qty == 1:
            position_ticket = _extract_position_ticket(_get_object_value(position, "ticket"))
            if position_ticket is not None:
                normalized_lot["broker_position_ticket"] = position_ticket
                normalized_lot["broker_volume"] = broker_volume or normalized_lot.get("broker_volume", 0.0)
                if not normalized_lot.get("entry_order_id"):
                    normalized_lot["entry_order_id"] = f"entry:{position_ticket}"
                _apply_lot_protection_metadata(normalized_lot, _build_position_protection_metadata(position))
                _sync_lot_protective_prices(
                    normalized_lot,
                    _coerce_broker_numeric(_get_object_value(position, "sl", 0.0), 0.0),
                    _coerce_broker_numeric(_get_object_value(position, "tp", 0.0), 0.0),
                )
        _sync_lot_market_snapshot(
            normalized_lot,
            broker_market_price,
            broker_market_price_source,
            synced_at=sync_timestamp,
        )
        normalized_ledger.append(normalized_lot)
    ledger = normalized_ledger

    if ledger_lot_count > broker_lot_count:
        logger.warning(
            f"Broker quantity ({broker_abs_qty}) is below local ledger quantity "
            f"({ledger_abs_qty}); trimming local lots because lot-level broker "
            "reconciliation is unavailable."
        )
        ledger = ledger[-broker_lot_count:] if broker_lot_count > 0 else []
    elif ledger_lot_count < broker_lot_count:
        for _ in range(broker_lot_count - ledger_lot_count):
            fill_hint = _consume_entry_fill_hint_record(broker_side) or {}
            entry_price = coerce_float(fill_hint.get("price", reference_entry_price), reference_entry_price)
            new_lot = build_internal_lot(
                broker_side,
                1,
                entry_price,
                entry_order_id=fill_hint.get("order_id"),
                entry_price_source=(
                    "ORDER_FILL"
                    if coerce_float(fill_hint.get("price", 0.0), 0.0) > 0
                    else "POSITION_AVG_FALLBACK"
                ),
                broker_volume=(broker_volume if broker_lot_count == 1 else 1.0),
            )
            _sync_lot_market_snapshot(
                new_lot,
                broker_market_price,
                broker_market_price_source,
                synced_at=sync_timestamp,
            )
            ledger.append(new_lot)

    if ledger and explicit_broker_cost_basis > 0:
        ledger_cost_basis = _get_ledger_cost_basis(ledger)
        if abs(ledger_cost_basis - explicit_broker_cost_basis) > 0.02:
            rebuilt = _rebuild_fallback_lot_entries_from_average_snapshots(
                ledger,
                explicit_broker_cost_basis,
            )
            if rebuilt:
                logger.warning(
                    "Rebuilt legacy/manual lot entry fills from broker average-entry snapshots "
                    "to realign the ledger cost basis with the broker."
                )
            ledger_cost_basis = _get_ledger_cost_basis(ledger)

        if abs(ledger_cost_basis - explicit_broker_cost_basis) > LEDGER_COST_BASIS_SYNC_TOLERANCE:
            if _sync_residual_ledger_cost_basis_to_broker(ledger, explicit_broker_cost_basis):
                logger.warning(
                    "Adjusted the most recent ledger lot entry by the broker aggregate cost-basis delta "
                    "so cycle-level P&L totals stay broker-authoritative."
                )

    for lot in ledger:
        _sync_lot_market_snapshot(
            lot,
            broker_market_price,
            broker_market_price_source,
            synced_at=sync_timestamp,
        )

    # When the broker provides a position object, it usually includes an
    # authoritative `unrealized_pl` for the position. Distribute that value
    # onto each ledger lot (pro-rata by lot qty) so downstream reporting
    # and quick lookups can prefer the broker's per-ticket PnL when available.
    try:
        pos_snap = get_position_pnl_snapshot(position, broker_market_price or current_price)
    except Exception:
        pos_snap = None

    if pos_snap is not None and ledger:
        try:
            total_pos_qty = abs(get_position_qty(position))
            total_pos_qty = int(max(1, total_pos_qty))
            total_pl = coerce_float(pos_snap.get("derived_unrealized_pl", pos_snap.get("unrealized_pl", 0.0)), 0.0)
            per_share = total_pl / total_pos_qty if total_pos_qty else 0.0
            for lot in ledger:
                lot_qty = get_lot_qty(lot)
                lot_pl = per_share * lot_qty
                lot["broker_unrealized_pl"] = round(lot_pl, 6)
                lot["broker_unrealized_pl_source"] = pos_snap.get(
                    "derived_unrealized_pl_source", pos_snap.get("pnl_source", "BROKER_POSITION")
                )
        except Exception:
            # Best-effort only; do not abort reconciliation on per-lot PnL attach.
            pass

    config_manager._save_ledger_sync(ledger)
    return ledger


def build_minimal_ledger_from_position(position, current_price):
    """Build a minimal, broker-authoritative ledger list from one broker position.

    This function creates one consolidated lot that mirrors the broker aggregate
    position. It is intended for use when the bot prefers a broker-authoritative
    ledger for immediate cycle evaluation instead of attempting to reconstruct
    detailed per-fill lots from locally cached hints.
    """
    from datetime import datetime

    ledger = []
    qty = get_position_qty(position)
    if qty == 0:
        return ledger

    side = get_broker_position_side(position)
    entry_price = get_position_entry_price(position, fallback_price=current_price)
    normalized_entry_price = coerce_float(entry_price, 0.0)
    position_ticket = _extract_position_ticket(_get_object_value(position, "ticket"))
    lot = build_internal_lot(
        side,
        abs(qty),
        normalized_entry_price,
        entry_order_id=(f"entry:{position_ticket}" if position_ticket is not None else None),
        sl=coerce_float(_get_object_value(position, "sl", 0.0), 0.0),
        tp=coerce_float(_get_object_value(position, "tp", 0.0), 0.0),
        lot_id=(f"broker_{position_ticket}" if position_ticket is not None else f"broker_{int(datetime.now().timestamp())}"),
        created_at=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        broker_position_ticket=position_ticket,
        broker_volume=abs(get_position_broker_volume(position)) or abs(qty),
    )
    lot["entry_price_source"] = "BROKER_POSITION"
    lot["entry_fill_price"] = normalized_entry_price
    lot["entry"] = normalized_entry_price
    _apply_lot_protection_metadata(lot, _build_position_protection_metadata(position))
    ledger.append(lot)
    return ledger


def build_minimal_ledger_from_positions(positions, current_price):
    """Build one broker-authoritative lot per live MT5 position ticket."""
    target_positions = [position for position in (positions or []) if get_position_qty(position) != 0]
    if not target_positions:
        config_manager._save_ledger_sync([])
        return []

    existing_ledger = config_manager.load_ledger()
    existing_lots_by_ticket = {}
    for existing_lot in existing_ledger:
        ticket = get_lot_position_ticket(existing_lot)
        if ticket is not None and ticket not in existing_lots_by_ticket:
            existing_lots_by_ticket[ticket] = existing_lot

    normalized_ledger = []
    sync_timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    sorted_positions = sorted(
        target_positions,
        key=lambda candidate: _extract_position_ticket(_get_object_value(candidate, "ticket")) or 0,
    )
    for position in sorted_positions:
        # Keep lot identity stable per broker ticket so later close/protection
        # actions can target the exact live MT5 position.
        ticket = _extract_position_ticket(_get_object_value(position, "ticket"))
        existing_lot = existing_lots_by_ticket.get(ticket)
        qty = abs(get_position_qty(position))
        if qty <= 0:
            continue

        entry_price = get_position_entry_price(position, current_price)
        market_price, market_price_source = get_position_current_price(position, current_price)
        lot = build_internal_lot(
            get_broker_position_side(position),
            qty,
            entry_price,
            entry_order_id=(f"entry:{ticket}" if ticket is not None else None),
            sl=coerce_float(_get_object_value(position, "sl", 0.0), 0.0),
            tp=coerce_float(_get_object_value(position, "tp", 0.0), 0.0),
            lot_id=(existing_lot.get("id") if isinstance(existing_lot, dict) and existing_lot.get("id") else f"broker_{ticket}"),
            created_at=(existing_lot.get("time") if isinstance(existing_lot, dict) and existing_lot.get("time") else datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
            entry_price_source="BROKER_POSITION",
            broker_position_ticket=ticket,
            broker_volume=abs(get_position_broker_volume(position)) or qty,
        )
        if isinstance(existing_lot, dict):
            lot["peak_price"] = coerce_float(existing_lot.get("peak_price", lot["peak_price"]), lot["peak_price"])
            lot["peak_profit"] = coerce_float(existing_lot.get("peak_profit", 0.0), 0.0)

        _apply_lot_protection_metadata(lot, _build_position_protection_metadata(position))
        # Attach per-position PnL snapshot when available so the ledger can
        # present broker-authoritative per-ticket unrealized P&L without
        # depending solely on locally-computed lot values.
        try:
            pos_snap = get_position_pnl_snapshot(position, current_price)
        except Exception:
            pos_snap = None
        if pos_snap is not None:
            lot["broker_unrealized_pl"] = coerce_float(
                pos_snap.get("derived_unrealized_pl", pos_snap.get("unrealized_pl", 0.0)),
                0.0,
            )
            lot["broker_unrealized_pl_source"] = pos_snap.get(
                "derived_unrealized_pl_source", pos_snap.get("pnl_source", "BROKER_POSITION")
            )
            # Preserve broker-provided mark when present
            lot["current_price"] = coerce_float(pos_snap.get("current_price", market_price), market_price)
            lot["current_price_source"] = pos_snap.get("current_price_source", market_price_source)
            lot["last_price_sync_at"] = sync_timestamp

        _sync_lot_market_snapshot(
            lot,
            market_price,
            market_price_source,
            synced_at=sync_timestamp,
        )
        normalized_ledger.append(lot)

    config_manager._save_ledger_sync(normalized_ledger)
    return normalized_ledger

# ------------------------------------------------------------------ #
#  Broker state refresh
# ------------------------------------------------------------------ #

async def refresh_broker_state(symbol, current_price):
    """Fetch positions + open orders and reconcile the ledger in one shot."""
    positions, open_orders = await asyncio.gather(
        asyncio.to_thread(trading_client.get_all_positions),
        asyncio.to_thread(get_open_orders_for_symbol, symbol),
    )
    target_positions = get_target_positions(positions or [], symbol)
    position = aggregate_positions(target_positions, current_price)
    if len(target_positions) > 1:
        # Hedging accounts can hold many same-symbol tickets; rebuild the local
        # ledger directly from the broker instead of collapsing them to one lot.
        ledger = await asyncio.to_thread(
            build_minimal_ledger_from_positions,
            target_positions,
            current_price,
        )
    else:
        ledger = await asyncio.to_thread(
            sync_ledger_with_broker_position,
            target_positions[0] if target_positions else None,
            current_price,
        )
    position_pnl_snapshot = get_positions_pnl_snapshot(target_positions, current_price)
    return position, ledger, list(open_orders or []), position_pnl_snapshot

# ------------------------------------------------------------------ #
#  Safe order submission
# ------------------------------------------------------------------ #

async def safe_submit_order(app, order_request, symbol, price=None,
                            context="Order Submit"):
    """Submit *order_request* with full error handling and broker resync."""
    # Lazy import to break circular dependency with telegram_interface
    from src.telegram_interface import send_telegram_error

    async def _retry_advanced_order_price_threshold(retry_payload):
        """Retry one advanced order when the broker returns a tighter base_price."""
        if not isinstance(retry_payload, dict):
            return None

        if retry_payload.get("code") != 42210000:
            return None

        message = str(retry_payload.get("message", ""))
        if not any(
            field_name in message
            for field_name in ("stop_loss.stop_price", "take_profit.limit_price")
        ):
            return None

        request_side = _normalize_order_text(getattr(order_request, "side", ""))
        if request_side not in {"BUY", "SELL"}:
            return None

        stop_loss = getattr(order_request, "stop_loss", None)
        take_profit = getattr(order_request, "take_profit", None)
        current_sl = coerce_float(_get_object_value(stop_loss, "stop_price", 0.0), 0.0)
        current_tp = coerce_float(_get_object_value(take_profit, "limit_price", 0.0), 0.0)
        retry_base_price = coerce_float(retry_payload.get("base_price", 0.0), 0.0)
        if retry_base_price <= 0 or current_sl <= 0 or current_tp <= 0:
            return None

        minimum_stop_gap = (
            BROKER_ENTRY_STOP_GAP
            if "ENTRY" in str(context).upper()
            else BROKER_MIN_STOP_GAP
        )
        adjusted_prices = prepare_broker_protective_prices(
            request_side,
            retry_base_price,
            current_sl,
            current_tp,
            minimum_stop_gap=minimum_stop_gap,
        )
        adjusted_sl = adjusted_prices["sl"]
        adjusted_tp = adjusted_prices["tp"]
        if (
            _prices_match(current_sl, adjusted_sl)
            and _prices_match(current_tp, adjusted_tp)
        ):
            return None

        if stop_loss is None or take_profit is None:
            return None

        setattr(stop_loss, "stop_price", adjusted_sl)
        setattr(take_profit, "limit_price", adjusted_tp)
        logger.warning(
            f"SOURCE: {context} | Retrying advanced order with broker base_price={retry_base_price:.2f} "
            f"-> SL ${adjusted_sl:.2f}, TP ${adjusted_tp:.2f}."
        )
        return await asyncio.to_thread(trading_client.submit_order, order_request)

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
            await send_telegram_error(app, context, f"Order rejected: {reason}", log_error=False)
            try:
                await refresh_broker_state(symbol, price or 0.0)
            except Exception as sync_err:
                logger.error(
                    f"SOURCE: {context} | Broker resync failed after rejection: {sync_err}"
                )
            return None

        request_side = _normalize_order_text(getattr(order_request, "side", ""))
        if request_side in {"BUY", "SELL"} and "ENTRY" in str(context).upper():
            entry_fill_price = await get_order_fill_price(order, fallback_price=None)
            if entry_fill_price > 0:
                _queue_entry_fill_hint(
                    request_side,
                    entry_fill_price,
                    order_id=_get_object_value(order, "id"),
                )

        return order
    except Exception as e:
        error_payload, extracted_error = _extract_broker_error_payload(e)
        retried_order = await _retry_advanced_order_price_threshold(error_payload)
        if retried_order is not None:
            retry_status = None
            try:
                retry_status = getattr(retried_order, "status", None) or (
                    retried_order.get("status") if isinstance(retried_order, dict) else None
                )
            except Exception:
                retry_status = None

            if retry_status and str(retry_status).lower() in {
                "rejected", "failed", "canceled", "cancelled",
            }:
                retry_reason = (
                    getattr(retried_order, "reject_reason", None)
                    or (retried_order.get("reject_reason") if isinstance(retried_order, dict) else None)
                    or str(retried_order)
                )
                logger.error(f"SOURCE: {context} | Retry order rejected: {retry_reason}")
            else:
                request_side = _normalize_order_text(getattr(order_request, "side", ""))
                if request_side in {"BUY", "SELL"} and "ENTRY" in str(context).upper():
                    entry_fill_price = await get_order_fill_price(retried_order, fallback_price=None)
                    if entry_fill_price > 0:
                        _queue_entry_fill_hint(
                            request_side,
                            entry_fill_price,
                            order_id=_get_object_value(retried_order, "id"),
                        )
                logger.info(
                    f"SOURCE: {context} | Advanced order retry succeeded after price-threshold adjustment."
                )
                return retried_order

        detailed_error = extracted_error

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
        await send_telegram_error(app, context, detailed_error, log_error=False)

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

            _, refreshed_ledger, open_orders, _ = await refresh_broker_state(symbol, price or 0.0)
            if open_orders:
                blocking_orders, protective_orders = split_open_orders_by_role(
                    open_orders,
                    refreshed_ledger,
                )
                if blocking_orders:
                    logger.warning(
                        f"SOURCE: {context} | Open blocking orders after failure on {symbol}: "
                        f"{summarize_open_orders(blocking_orders)}"
                    )
                elif protective_orders:
                    logger.info(
                        f"SOURCE: {context} | Existing protective orders remain armed on {symbol}: "
                        f"{summarize_open_orders(protective_orders)}"
                    )
        except Exception as sync_err:
            logger.error(
                f"SOURCE: {context} | Broker resync failed after exception: {sync_err}"
            )

        return None
