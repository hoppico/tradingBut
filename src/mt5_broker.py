"""
mt5_broker — MetaTrader5 compatibility adapter for the bot broker interface.

The trading engine and the legacy broker facade are built around a small set
of request objects, enums, and client methods. This module preserves that
surface while translating the calls to the MetaTrader5 Python package.

The bot continues to use ``TARGET_SYMBOL`` for strategy, reporting, and
sentiment work. Actual broker calls are routed to ``BROKER_SYMBOL`` so MT5
deployments can use broker-specific tickers such as ``USOIL`` or ``XTIUSD``
without changing the rest of the bot.

Closing positions
~~~~~~~~~~~~~~~~~
This adapter implements position closes by submitting a market "deal" to
the MetaTrader5 terminal. The compatibility layer accepts a ``position_id``
attribute on ``MarketOrderRequest`` and maps it into the MT5 request
dictionary as the ``position`` field when calling ``mt5.order_send`` with an
action of ``TRADE_ACTION_DEAL``. Using an explicit broker ticket keeps
hedging-mode closes position-specific and avoids accidentally closing the
wrong aggregated symbol exposure.

Protective legs and SELL TP semantics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Protective stop/take-profit logic enforces broker-side stop/limit thresholds
that are valid against the live book. In particular, when building or
normalising protective exits for a SELL lot the adapter guarantees the take
profit (TP) is placed strictly below the market/reference price (by at least
the configured minimum gap) so a TP leg for a SELL position represents a
realizable profit target (TP < close/reference price). The helper
``prepare_broker_protective_prices`` and the decision-layer normalisation
helpers implement this behaviour.

"""

import json
import os
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd

try:
    import MetaTrader5 as _mt5
except Exception:
    _mt5 = None

from src import config_manager
from src.logger import logger
from src.utilities import coerce_float


_logged_mt5_issues = set()
_cached_orders = {}
_resolved_broker_symbols = {}
_logged_symbol_selections = {}
DEFAULT_LOGICAL_SYMBOL = getattr(config_manager, "DEFAULT_LOGICAL_SYMBOL", "OIL")
SYMBOL_FILLING_FLAG_FOK = 1
SYMBOL_FILLING_FLAG_IOC = 2
SYMBOL_FILLING_FLAG_BOC = 4
TRADE_RETCODE_INVALID_STOPS = 10016
TRADE_RETCODE_INVALID_FILL = 10030
GENERIC_OIL_LOGICAL_SYMBOLS = {
    "OIL",
    "CRUDE",
    "CRUDEOIL",
    "CRUDE_OIL",
    "WTI",
    "BRENT",
    "USO",
}


class OrderSide:
    BUY = "BUY"
    SELL = "SELL"


class OrderClass:
    BRACKET = "BRACKET"
    OCO = "OCO"
    SIMPLE = "SIMPLE"


class TimeInForce:
    GTC = "GTC"
    DAY = "DAY"


class QueryOrderStatus:
    OPEN = "OPEN"
    CLOSED = "CLOSED"


class TimeFrameUnit:
    Minute = "MINUTE"
    MINUTE = Minute


class TimeFrame:
    def __init__(self, value, unit):
        self.value = int(value)
        self.unit = unit

    def __repr__(self):
        return f"TimeFrame(value={self.value}, unit={self.unit!r})"

    def __str__(self):
        unit_suffix = "Min" if self.unit == TimeFrameUnit.Minute else str(self.unit)
        return f"{self.value}{unit_suffix}"

    def __eq__(self, other):
        return (
            isinstance(other, TimeFrame)
            and self.value == other.value
            and self.unit == other.unit
        )


TimeFrame.Minute = TimeFrame(1, TimeFrameUnit.Minute)


class DataFeed:
    IEX = "IEX"


class _RequestBase:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class GetOrdersRequest(_RequestBase):
    pass


class GetOrderByIdRequest(_RequestBase):
    pass


class ReplaceOrderRequest(_RequestBase):
    pass


class TakeProfitRequest(_RequestBase):
    pass


class StopLossRequest(_RequestBase):
    pass


class MarketOrderRequest(_RequestBase):
    pass


class LimitOrderRequest(_RequestBase):
    pass


class StockBarsRequest(_RequestBase):
    pass


class StockLatestQuoteRequest(_RequestBase):
    pass


_TRADING_REQUESTS_MODULE = SimpleNamespace(
    GetOrdersRequest=GetOrdersRequest,
    GetOrderByIdRequest=GetOrderByIdRequest,
    ReplaceOrderRequest=ReplaceOrderRequest,
    TakeProfitRequest=TakeProfitRequest,
    StopLossRequest=StopLossRequest,
    MarketOrderRequest=MarketOrderRequest,
    LimitOrderRequest=LimitOrderRequest,
)

_TRADING_ENUMS_MODULE = SimpleNamespace(
    OrderSide=OrderSide,
    OrderClass=OrderClass,
    TimeInForce=TimeInForce,
    QueryOrderStatus=QueryOrderStatus,
)


def get_trading_requests_module():
    """Return the local broker request compatibility namespace."""
    return _TRADING_REQUESTS_MODULE


def get_trading_enums_module():
    """Return the local broker enum compatibility namespace."""
    return _TRADING_ENUMS_MODULE


def _normalize_logical_symbol(symbol=None):
    """Return the logical symbol used internally by the strategy."""
    logical_symbol = str(
        symbol
        or getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        or DEFAULT_LOGICAL_SYMBOL
    ).strip()
    return logical_symbol or DEFAULT_LOGICAL_SYMBOL


def _normalize_symbol_key(symbol_text):
    """Return a normalized symbol key for cache lookups and comparisons."""
    return str(symbol_text or "").strip().upper().replace("-", "").replace("_", "")


def _unique_strings(values):
    """Return a list of unique non-empty strings while preserving order."""
    unique_values = []
    for value in values or []:
        normalized = str(value or "").strip()
        if normalized and normalized not in unique_values:
            unique_values.append(normalized)
    return unique_values


def _normalize_reference_time(reference_time=None):
    """Return the current trading timestamp localized to the configured timezone."""
    timezone_name = getattr(config_manager, "TRADING_TIMEZONE", "Europe/Lisbon")
    local_zone = ZoneInfo(timezone_name)
    if reference_time is None:
        return datetime.now(local_zone)
    if reference_time.tzinfo is None:
        return reference_time.replace(tzinfo=local_zone)
    return reference_time.astimezone(local_zone)


def _get_volume_precision(volume_step):
    """Return the number of decimal places implied by an MT5 volume step."""
    try:
        decimal_step = Decimal(str(volume_step)).normalize()
    except Exception:
        return 2
    return max(-decimal_step.as_tuple().exponent, 0)


def _round_volume_to_step(volume, volume_step, *, round_down=True):
    """Return *volume* snapped to the MT5 step grid."""
    decimal_step = Decimal(str(volume_step or 0.01))
    if decimal_step <= 0:
        decimal_step = Decimal("0.01")

    decimal_volume = Decimal(str(max(coerce_float(volume, 0.0), 0.0)))
    scaled = (decimal_volume / decimal_step).to_integral_value(
        rounding=ROUND_FLOOR if round_down else ROUND_CEILING,
    )
    return float(scaled * decimal_step)


def get_symbol_volume_constraints(symbol=None, *, symbol_info=None, mt5_module=None):
    """Return the MT5 min/step/max volume rules for *symbol*."""
    logical_symbol = _normalize_logical_symbol(symbol)
    mt5_module = mt5_module or _get_mt5(logical_symbol)
    broker_symbol = resolve_broker_symbol(logical_symbol)

    if symbol_info is None and mt5_module is not None:
        try:
            symbol_info = mt5_module.symbol_info(broker_symbol)
        except Exception:
            symbol_info = None

    volume_step = coerce_float(getattr(symbol_info, "volume_step", 0.0), 0.0)
    volume_min = coerce_float(getattr(symbol_info, "volume_min", 0.0), 0.0)
    volume_max = coerce_float(getattr(symbol_info, "volume_max", 0.0), 0.0)

    if volume_step <= 0:
        volume_step = volume_min if volume_min > 0 else 0.01
    if volume_min <= 0:
        volume_min = volume_step if volume_step > 0 else 0.01
    if volume_max <= 0:
        volume_max = max(volume_min, 100.0)

    return {
        "symbol": logical_symbol,
        "broker_symbol": broker_symbol,
        "volume_min": volume_min,
        "volume_step": volume_step,
        "volume_max": volume_max,
        "volume_precision": _get_volume_precision(volume_step),
        "symbol_info": symbol_info,
        "mt5_module": mt5_module,
    }


def normalize_symbol_volume(requested_volume, symbol=None, *, volume_constraints=None):
    """Return a broker-valid MT5 volume for *requested_volume*."""
    constraints = volume_constraints or get_symbol_volume_constraints(symbol)
    volume_min = coerce_float(constraints.get("volume_min", 0.01), 0.01)
    volume_step = coerce_float(constraints.get("volume_step", volume_min), volume_min)
    volume_max = coerce_float(constraints.get("volume_max", volume_min), volume_min)
    volume_precision = int(constraints.get("volume_precision", _get_volume_precision(volume_step)))

    requested_volume = coerce_float(requested_volume, 0.0)
    if requested_volume <= 0:
        requested_volume = volume_min

    requested_volume = min(requested_volume, volume_max)
    if requested_volume < volume_min:
        requested_volume = volume_min

    normalized_volume = _round_volume_to_step(requested_volume, volume_step, round_down=True)
    if 0 < normalized_volume < volume_min:
        normalized_volume = volume_min
    normalized_volume = min(max(normalized_volume, 0.0), volume_max)
    return round(normalized_volume, volume_precision)


def get_default_entry_volume(symbol=None):
    """Return the default broker opening volume for a new MT5 entry."""
    configured_volume = coerce_float(
        config_manager.bot_state.get("entry_volume", os.getenv("MT5_ENTRY_VOLUME", 0.0)),
        0.0,
    )
    constraints = get_symbol_volume_constraints(symbol)
    if configured_volume > 0:
        return normalize_symbol_volume(configured_volume, symbol, volume_constraints=constraints)
    return round(
        coerce_float(constraints.get("volume_min", 0.01), 0.01),
        int(constraints.get("volume_precision", 2)),
    )


def _should_use_session_routing(logical_symbol):
    """Return True when *logical_symbol* should resolve through the oil schedule."""
    normalized_symbol = _normalize_symbol_key(logical_symbol)
    configured_target = _normalize_symbol_key(getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL))
    if normalized_symbol == configured_target:
        return True
    return normalized_symbol in GENERIC_OIL_LOGICAL_SYMBOLS


def get_oil_market_session_snapshot(reference_time=None):
    """Return the active WTI/Brent oil-session view in the configured timezone.

    Public trading-hour references used for this schedule:
    - WTI / NYMEX energy hours: 23:00-22:00 Lisbon with a 22:00-23:00 daily break.
    - Brent / ICE London hours: 01:00-23:00 Lisbon with a 23:00-01:00 daily break.

    Together they provide full weekday coverage from Sunday 23:00 Lisbon
    through Friday 23:00 Lisbon.
    """
    local_now = _normalize_reference_time(reference_time)
    weekday = local_now.weekday()
    minute_of_day = (local_now.hour * 60) + local_now.minute

    wti_open = False
    brent_open = False
    if weekday == 6:
        wti_open = minute_of_day >= (23 * 60)
        brent_open = minute_of_day >= (23 * 60)
    elif weekday in {0, 1, 2, 3}:
        wti_open = minute_of_day < (22 * 60) or minute_of_day >= (23 * 60)
        brent_open = (60 <= minute_of_day < (23 * 60))
    elif weekday == 4:
        wti_open = minute_of_day < (22 * 60)
        brent_open = (60 <= minute_of_day < (23 * 60))

    active_markets = []
    if wti_open:
        active_markets.append("WTI")
    if brent_open:
        active_markets.append("BRENT")

    preferred_market = str(getattr(config_manager, "MT5_PRIMARY_MARKET", "WTI") or "WTI").upper()
    if preferred_market not in {"WTI", "BRENT"}:
        preferred_market = "WTI"

    if preferred_market in active_markets:
        selected_market = preferred_market
    elif active_markets:
        selected_market = active_markets[0]
    else:
        selected_market = None

    market_candidates = {
        "WTI": list(getattr(config_manager, "MT5_WTI_SYMBOLS", ())),
        "BRENT": list(getattr(config_manager, "MT5_BRENT_SYMBOLS", ())),
    }

    return {
        "timezone": getattr(config_manager, "TRADING_TIMEZONE", "Europe/Lisbon"),
        "lisbon_now": local_now.isoformat(),
        "selected_market": selected_market,
        "preferred_market": preferred_market,
        "active_markets": active_markets,
        "markets": {
            "WTI": {
                "is_open": wti_open,
                "session_hours": "23:00-22:00 Lisbon (22:00-23:00 daily break)",
                "candidate_symbols": market_candidates["WTI"],
            },
            "BRENT": {
                "is_open": brent_open,
                "session_hours": "01:00-23:00 Lisbon (23:00-01:00 daily break)",
                "candidate_symbols": market_candidates["BRENT"],
            },
        },
        "candidate_symbols": market_candidates.get(selected_market or preferred_market, []),
    }


def get_candidate_broker_symbols(symbol=None, reference_time=None):
    """Return broker-symbol candidates for *symbol* in priority order."""
    logical_symbol = _normalize_logical_symbol(symbol)
    if not _should_use_session_routing(logical_symbol):
        return [logical_symbol]

    session_snapshot = get_oil_market_session_snapshot(reference_time)
    markets_to_try = []
    selected_market = session_snapshot.get("selected_market")
    preferred_market = session_snapshot.get("preferred_market")
    active_markets = list(session_snapshot.get("active_markets") or [])

    for market_name in (selected_market, preferred_market):
        if market_name and market_name not in markets_to_try:
            markets_to_try.append(market_name)
    for market_name in active_markets:
        if market_name not in markets_to_try:
            markets_to_try.append(market_name)
    for market_name in ("WTI", "BRENT"):
        if market_name not in markets_to_try:
            markets_to_try.append(market_name)

    candidates = []
    for market_name in markets_to_try:
        if market_name == "WTI":
            candidates.extend(getattr(config_manager, "MT5_WTI_SYMBOLS", ()))
        elif market_name == "BRENT":
            candidates.extend(getattr(config_manager, "MT5_BRENT_SYMBOLS", ()))

    return _unique_strings(candidates) or [logical_symbol]


def resolve_broker_symbol(symbol=None, reference_time=None):
    """Return the MT5 broker symbol used for live requests."""
    logical_symbol = _normalize_logical_symbol(symbol)
    if not _should_use_session_routing(logical_symbol):
        return logical_symbol

    cache_key = _normalize_symbol_key(logical_symbol)
    cached_symbol = _resolved_broker_symbols.get(cache_key)
    session_candidates = get_candidate_broker_symbols(logical_symbol, reference_time)
    if cached_symbol in session_candidates:
        return cached_symbol
    return session_candidates[0]


def _select_broker_symbol(logical_symbol, mt5_module, reference_time=None):
    """Select the first available broker symbol for *logical_symbol*."""
    cache_key = _normalize_symbol_key(logical_symbol)
    attempted_symbols = []
    for broker_symbol in get_candidate_broker_symbols(logical_symbol, reference_time):
        attempted_symbols.append(broker_symbol)
        try:
            if mt5_module.symbol_info(broker_symbol) is None:
                continue
            if not mt5_module.symbol_select(broker_symbol, True):
                continue
        except Exception:
            continue
        previous_symbol = _resolved_broker_symbols.get(cache_key)
        _resolved_broker_symbols[cache_key] = broker_symbol
        if previous_symbol != broker_symbol:
            session_snapshot = get_oil_market_session_snapshot(reference_time)
            selection_key = f"{cache_key}:{broker_symbol}:{session_snapshot.get('selected_market') or 'UNKNOWN'}"
            if selection_key not in _logged_symbol_selections:
                _logged_symbol_selections[selection_key] = True
                logger.info(
                    "MT5 oil symbol selected: logical=%s broker=%s market=%s Lisbon=%s active=%s",
                    logical_symbol,
                    broker_symbol,
                    session_snapshot.get("selected_market") or "UNKNOWN",
                    session_snapshot.get("lisbon_now"),
                    ",".join(session_snapshot.get("active_markets") or []) or "NONE",
                )
        return broker_symbol

    attempted_label = ", ".join(attempted_symbols) or "<none>"
    _log_mt5_issue_once(
        f"symbol_select:{cache_key}:{attempted_label}",
        f"MetaTrader5 could not select any oil symbol for {logical_symbol!r}. Tried: {attempted_label}.",
    )
    return None


def get_live_oil_market_snapshot(reference_time=None):
    """Return a live MT5 oil-market/account snapshot for diagnostics and tests."""
    logical_symbol = _normalize_logical_symbol()
    session_snapshot = get_oil_market_session_snapshot(reference_time)
    mt5_module = _get_mt5(logical_symbol)
    broker_symbol = resolve_broker_symbol(logical_symbol, reference_time)

    snapshot = {
        "logical_symbol": logical_symbol,
        "timezone": session_snapshot.get("timezone"),
        "lisbon_now": session_snapshot.get("lisbon_now"),
        "selected_market": session_snapshot.get("selected_market"),
        "preferred_market": session_snapshot.get("preferred_market"),
        "active_markets": session_snapshot.get("active_markets"),
        "broker_symbol": broker_symbol,
        "candidate_symbols": session_snapshot.get("candidate_symbols"),
        "wti_open": bool((session_snapshot.get("markets") or {}).get("WTI", {}).get("is_open")),
        "brent_open": bool((session_snapshot.get("markets") or {}).get("BRENT", {}).get("is_open")),
        "connected": False,
        "trade_enabled": False,
        "balance": 0.0,
        "equity": 0.0,
        "bid": 0.0,
        "ask": 0.0,
        "tick_time": None,
        "symbol_description": "",
    }
    if mt5_module is None:
        return snapshot

    broker_symbol = _select_broker_symbol(logical_symbol, mt5_module, reference_time) or broker_symbol
    account_info = None
    symbol_info = None
    tick = None
    try:
        account_info = mt5_module.account_info()
    except Exception:
        account_info = None
    try:
        symbol_info = mt5_module.symbol_info(broker_symbol)
        tick = mt5_module.symbol_info_tick(broker_symbol)
    except Exception:
        symbol_info = None
        tick = None

    disabled_mode = getattr(mt5_module, "SYMBOL_TRADE_MODE_DISABLED", None)
    snapshot.update({
        "broker_symbol": broker_symbol,
        "connected": bool(mt5_module.terminal_info()),
        "trade_enabled": bool(account_info and getattr(account_info, "trade_allowed", False))
        and getattr(symbol_info, "trade_mode", None) != disabled_mode,
        "balance": coerce_float(getattr(account_info, "balance", 0.0), 0.0),
        "equity": coerce_float(getattr(account_info, "equity", 0.0), 0.0),
        "bid": coerce_float(getattr(tick, "bid", 0.0), 0.0) if tick else 0.0,
        "ask": coerce_float(getattr(tick, "ask", 0.0), 0.0) if tick else 0.0,
        "tick_time": getattr(tick, "time", None) if tick else None,
        "symbol_description": str(getattr(symbol_info, "description", "") or "") if symbol_info else "",
    })
    return snapshot


def _log_mt5_issue_once(issue_key, message):
    """Log one MT5 environment issue once to avoid noisy repeated warnings."""
    if issue_key in _logged_mt5_issues:
        return
    _logged_mt5_issues.add(issue_key)
    logger.warning(message)


def _get_mt5_initialize_kwargs():
    """Build MT5 initialize kwargs from environment variables."""
    kwargs = {}

    terminal_path = os.getenv("MT5_TERMINAL_PATH") or os.getenv("MT5_PATH")
    if terminal_path:
        kwargs["path"] = terminal_path

    login = os.getenv("MT5_LOGIN")
    if login:
        try:
            kwargs["login"] = int(float(login))
        except Exception:
            _log_mt5_issue_once("bad_login", f"Ignoring invalid MT5_LOGIN value: {login!r}")

    password = os.getenv("MT5_PASSWORD")
    if password:
        kwargs["password"] = password

    server = os.getenv("MT5_SERVER")
    if server:
        kwargs["server"] = server

    timeout_ms = os.getenv("MT5_TIMEOUT_MS")
    if timeout_ms:
        try:
            kwargs["timeout"] = int(float(timeout_ms))
        except Exception:
            _log_mt5_issue_once("bad_timeout", f"Ignoring invalid MT5_TIMEOUT_MS value: {timeout_ms!r}")

    portable = os.getenv("MT5_PORTABLE")
    if portable and portable.strip().lower() in {"1", "true", "yes", "on"}:
        kwargs["portable"] = True

    return kwargs


def _get_mt5(symbol=None):
    """Return the MetaTrader5 module after ensuring the terminal is ready."""
    if _mt5 is None:
        _log_mt5_issue_once(
            "package_missing",
            "MetaTrader5 package is not installed; broker calls will stay unavailable until the dependency is installed.",
        )
        return None

    try:
        terminal_info = _mt5.terminal_info()
    except Exception:
        terminal_info = None

    if terminal_info is None:
        init_kwargs = _get_mt5_initialize_kwargs()
        try:
            initialized = _mt5.initialize(**init_kwargs)
        except Exception as exc:
            _log_mt5_issue_once(
                "initialize_exception",
                f"MetaTrader5 initialize raised an exception: {exc}",
            )
            return None

        if not initialized:
            _log_mt5_issue_once(
                "initialize_failed",
                f"MetaTrader5 initialize failed: {_mt5.last_error()}",
            )
            return None

    broker_symbol = _select_broker_symbol(_normalize_logical_symbol(symbol), _mt5)
    if broker_symbol is None:
        return None

    return _mt5


def _success_retcodes(mt5_module):
    """Return the set of MT5 retcodes that indicate a successful request."""
    codes = {10008, 10009, 10010}
    for attr_name in (
        "TRADE_RETCODE_PLACED",
        "TRADE_RETCODE_DONE",
        "TRADE_RETCODE_DONE_PARTIAL",
    ):
        value = getattr(mt5_module, attr_name, None)
        if value is not None:
            codes.add(int(value))
    return codes


def _normalize_order_text(value):
    """Return enum-like values as a normalized uppercase string."""
    text = str(value or "").strip().upper()
    if "." in text:
        text = text.split(".")[-1]
    return text


def _extract_position_ticket(order_id):
    """Return a position ticket from a synthetic or numeric order identifier."""
    if order_id is None:
        return None

    text = str(order_id).strip()
    if not text:
        return None

    if ":" in text:
        _, ticket_text = text.split(":", 1)
        try:
            return int(ticket_text)
        except Exception:
            return None

    try:
        return int(text)
    except Exception:
        return None


def _extract_order_kind(order_id):
    """Return the synthetic order kind prefix for an adapter-managed id."""
    text = str(order_id or "")
    if ":" not in text:
        return ""
    return text.split(":", 1)[0].strip().lower()


def _position_side_from_type(position_type, mt5_module):
    """Return BUY or SELL from an MT5 position type."""
    if position_type == getattr(mt5_module, "POSITION_TYPE_SELL", 1):
        return OrderSide.SELL
    return OrderSide.BUY


def _order_side_from_type(order_type, mt5_module):
    """Return BUY or SELL from an MT5 order type."""
    sell_types = {
        getattr(mt5_module, "ORDER_TYPE_SELL", 1),
        getattr(mt5_module, "ORDER_TYPE_SELL_LIMIT", 3),
        getattr(mt5_module, "ORDER_TYPE_SELL_STOP", 5),
        getattr(mt5_module, "ORDER_TYPE_SELL_STOP_LIMIT", 7),
    }
    return OrderSide.SELL if order_type in sell_types else OrderSide.BUY


def _order_type_text(order_type, mt5_module):
    """Return a normalized text label for an MT5 order type."""
    type_map = {
        getattr(mt5_module, "ORDER_TYPE_BUY", 0): "MARKET",
        getattr(mt5_module, "ORDER_TYPE_SELL", 1): "MARKET",
        getattr(mt5_module, "ORDER_TYPE_BUY_LIMIT", 2): "LIMIT",
        getattr(mt5_module, "ORDER_TYPE_SELL_LIMIT", 3): "LIMIT",
        getattr(mt5_module, "ORDER_TYPE_BUY_STOP", 4): "STOP",
        getattr(mt5_module, "ORDER_TYPE_SELL_STOP", 5): "STOP",
        getattr(mt5_module, "ORDER_TYPE_BUY_STOP_LIMIT", 6): "STOP_LIMIT",
        getattr(mt5_module, "ORDER_TYPE_SELL_STOP_LIMIT", 7): "STOP_LIMIT",
    }
    return type_map.get(order_type, "UNKNOWN")


def _mt5_timeframe(timeframe, mt5_module):
    """Map a compatibility timeframe object to an MT5 timeframe constant."""
    value = getattr(timeframe, "value", None)
    unit = getattr(timeframe, "unit", None)
    if timeframe == TimeFrame.Minute or (value == 1 and unit == TimeFrameUnit.Minute):
        return getattr(mt5_module, "TIMEFRAME_M1", 1)

    if unit == TimeFrameUnit.Minute:
        mapping = {
            1: getattr(mt5_module, "TIMEFRAME_M1", 1),
            5: getattr(mt5_module, "TIMEFRAME_M5", 5),
            15: getattr(mt5_module, "TIMEFRAME_M15", 15),
            30: getattr(mt5_module, "TIMEFRAME_M30", 30),
            60: getattr(mt5_module, "TIMEFRAME_H1", 60),
        }
        return mapping.get(int(value), getattr(mt5_module, "TIMEFRAME_M1", 1))

    return getattr(mt5_module, "TIMEFRAME_M1", 1)


def _normalize_rates_frame(rates):
    """Return a pandas DataFrame normalized to the bot's bar schema."""
    if rates is None:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "trade_count"])

    try:
        frame = pd.DataFrame.from_records(rates)
    except Exception:
        frame = pd.DataFrame(list(rates))
    if frame.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "trade_count"])

    if "time" not in frame.columns:
        dtype_names = getattr(getattr(rates, "dtype", None), "names", None)
        if dtype_names:
            try:
                frame = pd.DataFrame.from_records(rates, columns=list(dtype_names))
            except Exception:
                pass

    if "time" not in frame.columns and frame.shape[1] >= 6:
        mt5_columns = [
            "time", "open", "high", "low", "close",
            "tick_volume", "spread", "real_volume",
        ]
        frame.columns = mt5_columns[:frame.shape[1]]

    if "time" not in frame.columns:
        available_columns = ", ".join(str(column_name) for column_name in frame.columns) or "<none>"
        logger.warning(
            "MetaTrader5 returned bars without a time column; available columns: %s",
            available_columns,
        )
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "trade_count"])

    time_values = frame["time"]
    if pd.api.types.is_numeric_dtype(time_values):
        frame["time"] = pd.to_datetime(time_values, unit="s", utc=True, errors="coerce")
    else:
        frame["time"] = pd.to_datetime(time_values, utc=True, errors="coerce")
    frame = frame.dropna(subset=["time"])
    if frame.empty:
        logger.warning("MetaTrader5 returned bar data, but every timestamp was invalid after normalization.")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "trade_count"])
    frame = frame.set_index("time").sort_index()

    if "tick_volume" in frame.columns and "volume" not in frame.columns:
        frame = frame.rename(columns={"tick_volume": "volume"})
    if "real_volume" in frame.columns:
        real_volume = frame["real_volume"].fillna(0)
        if "volume" not in frame.columns:
            frame["volume"] = real_volume
        else:
            frame["volume"] = real_volume.where(real_volume > 0, frame["volume"])
    if "spread" in frame.columns and "trade_count" not in frame.columns:
        frame["trade_count"] = frame["spread"].fillna(0)
    if "volume" not in frame.columns:
        frame["volume"] = 0.0
    if "trade_count" not in frame.columns:
        frame["trade_count"] = 0

    desired_columns = ["open", "high", "low", "close", "volume", "trade_count"]
    for column_name in desired_columns:
        if column_name not in frame.columns:
            frame[column_name] = 0.0
    return frame[desired_columns]


def _normalize_account(account_info):
    """Return a lightweight account view from MT5 account info."""
    if account_info is None:
        return SimpleNamespace(
            equity=0.0,
            balance=0.0,
            currency="",
            shorting_enabled=False,
            multiplier=0.0,
            trade_allowed=False,
        )

    leverage = coerce_float(getattr(account_info, "leverage", 0.0), 0.0)
    trade_allowed = bool(getattr(account_info, "trade_allowed", False))
    return SimpleNamespace(
        equity=coerce_float(getattr(account_info, "equity", 0.0), 0.0),
        balance=coerce_float(getattr(account_info, "balance", 0.0), 0.0),
        currency=str(getattr(account_info, "currency", "") or ""),
        shorting_enabled=trade_allowed and leverage > 0,
        multiplier=leverage,
        trade_allowed=trade_allowed,
    )


def _symbol_supports_shorts(symbol_info, mt5_module):
    """Return True when the symbol trade mode looks compatible with shorts."""
    if symbol_info is None:
        return False

    trade_mode = getattr(symbol_info, "trade_mode", None)
    disabled_mode = getattr(mt5_module, "SYMBOL_TRADE_MODE_DISABLED", None)
    long_only_mode = getattr(mt5_module, "SYMBOL_TRADE_MODE_LONGONLY", None)
    close_only_mode = getattr(mt5_module, "SYMBOL_TRADE_MODE_CLOSEONLY", None)

    if trade_mode in {disabled_mode, long_only_mode, close_only_mode}:
        return False
    return True


def _normalize_asset(symbol_info, logical_symbol, broker_symbol, mt5_module):
    """Return a lightweight asset view from MT5 symbol info."""
    shortable = _symbol_supports_shorts(symbol_info, mt5_module)
    return SimpleNamespace(
        symbol=logical_symbol,
        broker_symbol=broker_symbol,
        shortable=shortable,
        easy_to_borrow=shortable,
        trade_mode=getattr(symbol_info, "trade_mode", None) if symbol_info is not None else None,
        visible=bool(getattr(symbol_info, "visible", False)) if symbol_info is not None else False,
    )


def _normalize_position(position, logical_symbol, broker_symbol, mt5_module):
    """Return a compatibility position view from an MT5 position."""
    side = _position_side_from_type(getattr(position, "type", 0), mt5_module)
    broker_volume_abs = coerce_float(getattr(position, "volume", 0.0), 0.0)
    signed_broker_volume = broker_volume_abs if side == OrderSide.BUY else -broker_volume_abs
    signed_qty = 0.0
    if broker_volume_abs > 0:
        signed_qty = 1.0 if side == OrderSide.BUY else -1.0
    entry_price = coerce_float(getattr(position, "price_open", 0.0), 0.0)
    current_price = coerce_float(getattr(position, "price_current", 0.0), 0.0)
    market_value = abs(signed_broker_volume) * current_price
    cost_basis = abs(signed_broker_volume) * entry_price
    unrealized_pl = coerce_float(getattr(position, "profit", 0.0), 0.0)
    unrealized_plpc = (unrealized_pl / cost_basis) if cost_basis > 0 else 0.0
    ticket = int(coerce_float(getattr(position, "ticket", 0), 0.0))
    return SimpleNamespace(
        ticket=ticket,
        id=f"pos:{ticket}",
        symbol=logical_symbol,
        broker_symbol=broker_symbol,
        qty=signed_qty,
        broker_volume=signed_broker_volume,
        avg_entry_price=entry_price,
        current_price=current_price,
        unrealized_pl=unrealized_pl,
        unrealized_plpc=unrealized_plpc,
        cost_basis=cost_basis,
        market_value=market_value,
        side=side,
        sl=coerce_float(getattr(position, "sl", 0.0), 0.0),
        tp=coerce_float(getattr(position, "tp", 0.0), 0.0),
        comment=str(getattr(position, "comment", "") or ""),
    )


def _cache_order(order_view):
    """Persist a compatibility order view for later fill-price lookups."""
    if not isinstance(order_view, dict):
        return order_view
    order_id = str(order_view.get("id") or "").strip()
    if order_id:
        _cached_orders[order_id] = dict(order_view)
    return order_view


def _build_position_order_view(position, *, kind="entry"):
    """Return a synthetic order view for an MT5 position with SL/TP legs."""
    side = _normalize_order_text(getattr(position, "side", OrderSide.BUY) or OrderSide.BUY)
    side_text = side.lower()
    exit_side_text = "sell" if side == OrderSide.BUY else "buy"
    ticket = int(coerce_float(getattr(position, "ticket", 0), 0.0))
    tp_price = coerce_float(getattr(position, "tp", 0.0), 0.0)
    sl_price = coerce_float(getattr(position, "sl", 0.0), 0.0)
    entry_price = coerce_float(getattr(position, "avg_entry_price", 0.0), 0.0)
    qty_abs = abs(coerce_float(getattr(position, "broker_volume", getattr(position, "qty", 0.0)), 0.0))

    if kind == "risk":
        order_id = f"risk:{ticket}"
        order_class = "oco"
        order_type = "limit"
    else:
        order_id = f"entry:{ticket}"
        order_class = "bracket" if tp_price > 0 or sl_price > 0 else "simple"
        order_type = "market"

    order_view = {
        "id": order_id,
        "order_class": order_class,
        "side": side_text,
        "type": order_type,
        "status": "filled",
        "client_order_id": str(getattr(position, "comment", "") or ""),
        "filled_avg_price": entry_price,
        "qty": qty_abs,
        "legs": [],
    }

    if kind == "risk" and tp_price > 0:
        order_view["limit_price"] = tp_price

    if kind != "risk" and tp_price > 0:
        order_view["legs"].append(
            {
                "id": f"tp:{ticket}",
                "order_class": order_class,
                "side": exit_side_text,
                "type": "limit",
                "status": "new",
                "limit_price": tp_price,
            }
        )

    if sl_price > 0:
        order_view["legs"].append(
            {
                "id": f"sl:{ticket}",
                "order_class": order_class,
                "side": exit_side_text,
                "type": "stop",
                "status": "new",
                "stop_price": sl_price,
            }
        )

    return _cache_order(order_view)


def _cached_order_by_prefix(prefix, ticket):
    """Return a cached order view for a given synthetic prefix and ticket."""
    return _cached_orders.get(f"{prefix}:{ticket}")


def _get_recent_position_by_ticket(ticket, logical_symbol=None):
    """Return a normalized MT5 position for a specific ticket when available."""
    mt5_module = _get_mt5(logical_symbol)
    if mt5_module is None or ticket is None:
        return None

    logical = logical_symbol or getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
    broker_symbol = resolve_broker_symbol(logical)

    positions = []
    for kwargs in ({"ticket": ticket}, {"symbol": broker_symbol}, {}):
        try:
            positions = mt5_module.positions_get(**kwargs) or []
        except TypeError:
            try:
                positions = mt5_module.positions_get(kwargs.get("symbol")) or []
            except Exception:
                positions = []
        except Exception:
            positions = []

        for position in positions:
            raw_ticket = int(coerce_float(getattr(position, "ticket", 0), 0.0))
            if raw_ticket == ticket:
                return _normalize_position(position, logical, broker_symbol, mt5_module)

    return None


def _build_result_payload(result, *, symbol, broker_symbol, action):
    """Return a JSON-serializable MT5 error payload."""
    if result is None:
        return {
            "code": "MT5_NO_RESULT",
            "message": f"MetaTrader5 returned no result for {action}.",
            "symbol": symbol,
            "broker_symbol": broker_symbol,
        }
    return {
        "code": int(coerce_float(getattr(result, "retcode", 0), 0.0)),
        "message": str(getattr(result, "comment", "MetaTrader5 request failed") or "MetaTrader5 request failed"),
        "symbol": symbol,
        "broker_symbol": broker_symbol,
        "action": action,
    }


def _get_tick(symbol):
    """Return the latest MT5 tick for a broker symbol."""
    mt5_module = _get_mt5(symbol)
    if mt5_module is None:
        return None
    broker_symbol = resolve_broker_symbol(symbol)
    try:
        return mt5_module.symbol_info_tick(broker_symbol)
    except Exception:
        return None


def _get_fill_mode(symbol_info, mt5_module):
    """Return concrete ORDER_FILLING candidates for one immediate market request.

    MetaTrader exposes ``symbol_info.filling_mode`` as a bitmask of allowed
    policies, while ``order_send(..., type_filling=...)`` expects exactly one
    ``ORDER_FILLING_*`` enum value. Passing the raw bitmask can trigger
    retcode ``10030`` (invalid/unsupported filling mode).
    """
    order_fok = getattr(mt5_module, "ORDER_FILLING_FOK", 0)
    order_ioc = getattr(mt5_module, "ORDER_FILLING_IOC", 1)
    order_return = getattr(mt5_module, "ORDER_FILLING_RETURN", 2)

    execution_mode = getattr(symbol_info, "trade_exemode", None)
    instant_execution = execution_mode == getattr(mt5_module, "SYMBOL_TRADE_EXECUTION_INSTANT", 1)
    request_execution = execution_mode == getattr(mt5_module, "SYMBOL_TRADE_EXECUTION_REQUEST", 0)
    market_execution = execution_mode == getattr(mt5_module, "SYMBOL_TRADE_EXECUTION_MARKET", 2)

    fill_mask = int(coerce_float(getattr(symbol_info, "filling_mode", 0), 0.0))
    candidates = []

    def add_candidate(fill_mode):
        if fill_mode is not None and fill_mode not in candidates:
            candidates.append(fill_mode)

    if market_execution:
        if fill_mask & SYMBOL_FILLING_FLAG_FOK:
            add_candidate(order_fok)
        if fill_mask & SYMBOL_FILLING_FLAG_IOC:
            add_candidate(order_ioc)
        if not candidates:
            add_candidate(order_fok)
            add_candidate(order_ioc)
        return candidates

    add_candidate(order_return)

    if (fill_mask & SYMBOL_FILLING_FLAG_IOC) or instant_execution or request_execution:
        add_candidate(order_ioc)
    if (fill_mask & SYMBOL_FILLING_FLAG_FOK) or instant_execution or request_execution:
        add_candidate(order_fok)

    if not candidates:
        add_candidate(order_return)
        add_candidate(order_ioc)
        add_candidate(order_fok)
    return candidates


def _fill_mode_name(fill_mode, mt5_module):
    """Return a readable label for one ORDER_FILLING enum value."""
    fill_mode_names = {
        getattr(mt5_module, "ORDER_FILLING_FOK", 0): "FOK",
        getattr(mt5_module, "ORDER_FILLING_IOC", 1): "IOC",
        getattr(mt5_module, "ORDER_FILLING_RETURN", 2): "RETURN",
        getattr(mt5_module, "ORDER_FILLING_BOC", 3): "BOC",
    }
    return fill_mode_names.get(fill_mode, str(fill_mode))


def _symbol_price_step(symbol_info):
    """Return the smallest tradable price increment for one MT5 symbol."""
    tick_size = coerce_float(getattr(symbol_info, "trade_tick_size", 0.0), 0.0)
    point = coerce_float(getattr(symbol_info, "point", 0.0), 0.0)
    step = tick_size if tick_size > 0 else point
    return step if step > 0 else 0.01


def _round_price_to_step(price, step, rounding):
    """Round *price* to *step* using the specified Decimal rounding mode."""
    numeric_price = coerce_float(price, 0.0)
    numeric_step = coerce_float(step, 0.0)
    if numeric_price <= 0 or numeric_step <= 0:
        return numeric_price

    price_decimal = Decimal(str(numeric_price))
    step_decimal = Decimal(str(numeric_step))
    rounded_price = (
        (price_decimal / step_decimal).to_integral_value(rounding=rounding)
        * step_decimal
    )
    return float(rounded_price)


def _prices_differ(left_price, right_price, tolerance):
    """Return True when two prices differ more than the allowed tolerance."""
    return abs(coerce_float(left_price, 0.0) - coerce_float(right_price, 0.0)) > abs(coerce_float(tolerance, 0.0))


def _minimum_market_order_stop_gap(symbol_info):
    """Return the minimum market-order stop gap implied by MT5 symbol metadata."""
    point = coerce_float(getattr(symbol_info, "point", 0.0), 0.0)
    stop_level_points = coerce_float(getattr(symbol_info, "trade_stops_level", 0.0), 0.0)
    metadata_gap = stop_level_points * point if point > 0 else 0.0
    return max(metadata_gap, _symbol_price_step(symbol_info))


def _build_market_stop_gap_candidates(base_gap, spread, price_step):
    """Return widening stop-gap candidates for market-order validation."""
    normalized_base_gap = max(coerce_float(base_gap, 0.0), coerce_float(price_step, 0.0), 0.0)
    normalized_spread = max(coerce_float(spread, 0.0), 0.0)
    normalized_step = max(coerce_float(price_step, 0.0), 0.0)

    raw_candidates = [
        normalized_base_gap,
        max(normalized_base_gap, normalized_spread),
        max(normalized_base_gap, normalized_spread + normalized_step),
        max(normalized_base_gap, normalized_spread + (2 * normalized_step)),
        max(normalized_base_gap, normalized_spread * 1.5 if normalized_spread > 0 else 0.0),
        max(normalized_base_gap, 0.05),
        max(normalized_base_gap, 0.10),
    ]

    candidates = []
    for candidate in raw_candidates:
        numeric_candidate = coerce_float(candidate, 0.0)
        if numeric_candidate > 0 and numeric_candidate not in candidates:
            candidates.append(numeric_candidate)
    return candidates


def _adjust_market_order_stops(request_side, stop_price, limit_price, tick, symbol_info, gap):
    """Align one market order's SL/TP to the current bid/ask and tick size."""
    normalized_side = _normalize_order_text(request_side) or OrderSide.BUY
    price_step = _symbol_price_step(symbol_info)
    enforced_gap = max(coerce_float(gap, 0.0), price_step)
    bid_price = coerce_float(getattr(tick, "bid", 0.0), 0.0)
    ask_price = coerce_float(getattr(tick, "ask", 0.0), 0.0)
    reference_price = ask_price if normalized_side == OrderSide.SELL else bid_price
    if reference_price <= 0:
        reference_price = coerce_float(getattr(tick, "last", 0.0), 0.0)

    adjusted_stop = coerce_float(stop_price, 0.0)
    adjusted_limit = coerce_float(limit_price, 0.0)

    if normalized_side == OrderSide.SELL:
        if adjusted_stop > 0:
            adjusted_stop = _round_price_to_step(reference_price + enforced_gap, price_step, ROUND_CEILING)
        if adjusted_limit > 0:
            adjusted_limit = _round_price_to_step(reference_price - enforced_gap, price_step, ROUND_FLOOR)
    else:
        if adjusted_stop > 0:
            adjusted_stop = _round_price_to_step(reference_price - enforced_gap, price_step, ROUND_FLOOR)
        if adjusted_limit > 0:
            adjusted_limit = _round_price_to_step(reference_price + enforced_gap, price_step, ROUND_CEILING)

    return adjusted_stop, adjusted_limit, reference_price


def _order_check_result(mt5_module, request_payload):
    """Return ``(accepted, result)`` for one MT5 order_check request."""
    order_check = getattr(mt5_module, "order_check", None)
    if not callable(order_check):
        return True, None

    try:
        result = order_check(request_payload)
    except Exception:
        return True, None

    retcode = int(coerce_float(getattr(result, "retcode", 0), 0.0))
    accepted = retcode == 0 or retcode in _success_retcodes(mt5_module)
    return accepted, result


def _prepare_market_order_request(request_payload, request_side, tick, symbol_info, mt5_module,
                                  logical_symbol, broker_symbol):
    """Return a market-order payload whose inline stops match the live tick."""
    # Strategy:
    # - Determine the live reference price (bid/ask) according to the order side.
    # - Build a list of widening gap candidates that respect the broker's
    #   minimum stop gap and the current spread/tick size.
    # - For each candidate, adjust SL/TP to the live book and perform
    #   `order_check` (when available). Return the first candidate accepted
    #   by the broker; otherwise return a best-effort payload.
    original_stop = coerce_float(request_payload.get("sl", 0.0), 0.0)
    original_limit = coerce_float(request_payload.get("tp", 0.0), 0.0)
    if original_stop <= 0 and original_limit <= 0:
        return request_payload, None

    normalized_side = _normalize_order_text(request_side) or OrderSide.BUY
    bid_price = coerce_float(getattr(tick, "bid", 0.0), 0.0)
    ask_price = coerce_float(getattr(tick, "ask", 0.0), 0.0)
    reference_price = ask_price if normalized_side == OrderSide.SELL else bid_price
    if reference_price <= 0:
        reference_price = coerce_float(getattr(tick, "last", 0.0), 0.0)

    spread = max(abs(ask_price - bid_price), 0.0)
    price_step = _symbol_price_step(symbol_info)
    minimum_gap = _minimum_market_order_stop_gap(symbol_info)

    if normalized_side == OrderSide.SELL:
        desired_stop_gap = max(original_stop - reference_price, 0.0) if original_stop > 0 else 0.0
        desired_limit_gap = max(reference_price - original_limit, 0.0) if original_limit > 0 else 0.0
    else:
        desired_stop_gap = max(reference_price - original_stop, 0.0) if original_stop > 0 else 0.0
        desired_limit_gap = max(original_limit - reference_price, 0.0) if original_limit > 0 else 0.0

    base_gap = max(minimum_gap, desired_stop_gap, desired_limit_gap)
    selected_payload = dict(request_payload)
    last_check_result = None

    for gap_candidate in _build_market_stop_gap_candidates(base_gap, spread, price_step):
        adjusted_stop, adjusted_limit, live_reference = _adjust_market_order_stops(
            normalized_side,
            original_stop,
            original_limit,
            tick,
            symbol_info,
            gap_candidate,
        )
        candidate_payload = dict(request_payload)
        if original_stop > 0:
            candidate_payload["sl"] = adjusted_stop
        if original_limit > 0:
            candidate_payload["tp"] = adjusted_limit

        accepted, check_result = _order_check_result(mt5_module, candidate_payload)
        last_check_result = check_result
        selected_payload = candidate_payload
        if accepted:
            tolerance = price_step / 2 if price_step > 0 else 0.0
            if _prices_differ(original_stop, adjusted_stop, tolerance) or _prices_differ(original_limit, adjusted_limit, tolerance):
                logger.debug(
                    "Adjusted MT5 inline stops for %s via %s | ref=%.3f spread=%.3f gap=%.3f | SL %.3f -> %.3f | TP %.3f -> %.3f",
                    logical_symbol,
                    broker_symbol,
                    live_reference,
                    spread,
                    gap_candidate,
                    original_stop,
                    adjusted_stop,
                    original_limit,
                    adjusted_limit,
                )
            return candidate_payload, check_result

    return selected_payload, last_check_result


def _adjust_position_sltp_prices(request_side, stop_price, limit_price, tick, symbol_info,
                                 stop_gap, limit_gap):
    """Clamp one position SL/TP update to broker-valid live prices."""
    normalized_side = _normalize_order_text(request_side) or OrderSide.BUY
    price_step = _symbol_price_step(symbol_info)
    stop_gap = max(coerce_float(stop_gap, 0.0), price_step)
    limit_gap = max(coerce_float(limit_gap, 0.0), price_step)
    bid_price = coerce_float(getattr(tick, "bid", 0.0), 0.0)
    ask_price = coerce_float(getattr(tick, "ask", 0.0), 0.0)
    reference_price = ask_price if normalized_side == OrderSide.SELL else bid_price
    if reference_price <= 0:
        reference_price = coerce_float(getattr(tick, "last", 0.0), 0.0)

    adjusted_stop = coerce_float(stop_price, 0.0)
    adjusted_limit = coerce_float(limit_price, 0.0)

    if normalized_side == OrderSide.SELL:
        if adjusted_stop > 0:
            minimum_stop = reference_price + stop_gap
            adjusted_stop = _round_price_to_step(max(adjusted_stop, minimum_stop), price_step, ROUND_CEILING)
        if adjusted_limit > 0:
            maximum_limit = reference_price - limit_gap
            adjusted_limit = _round_price_to_step(min(adjusted_limit, maximum_limit), price_step, ROUND_FLOOR)
    else:
        if adjusted_stop > 0:
            maximum_stop = reference_price - stop_gap
            adjusted_stop = _round_price_to_step(min(adjusted_stop, maximum_stop), price_step, ROUND_FLOOR)
        if adjusted_limit > 0:
            minimum_limit = reference_price + limit_gap
            adjusted_limit = _round_price_to_step(max(adjusted_limit, minimum_limit), price_step, ROUND_CEILING)

    return adjusted_stop, adjusted_limit, reference_price


def _prepare_position_sltp_request(request_payload, request_side, tick, symbol_info, mt5_module,
                                   logical_symbol, broker_symbol):
    """Return a position SL/TP payload adjusted against the live bid/ask."""
    # Strategy mirrors `_prepare_market_order_request` but focuses on
    # updating an existing position's SL/TP. It iterates gap candidates and
    # prefers the smallest adjustment that passes broker validation.
    original_stop = coerce_float(request_payload.get("sl", 0.0), 0.0)
    original_limit = coerce_float(request_payload.get("tp", 0.0), 0.0)
    if original_stop <= 0 and original_limit <= 0:
        return request_payload, None

    normalized_side = _normalize_order_text(request_side) or OrderSide.BUY
    bid_price = coerce_float(getattr(tick, "bid", 0.0), 0.0)
    ask_price = coerce_float(getattr(tick, "ask", 0.0), 0.0)
    reference_price = ask_price if normalized_side == OrderSide.SELL else bid_price
    if reference_price <= 0:
        reference_price = coerce_float(getattr(tick, "last", 0.0), 0.0)

    spread = max(abs(ask_price - bid_price), 0.0)
    price_step = _symbol_price_step(symbol_info)
    minimum_gap = _minimum_market_order_stop_gap(symbol_info)

    if normalized_side == OrderSide.SELL:
        valid_stop_gap = max(original_stop - reference_price, 0.0) if original_stop > reference_price else 0.0
        valid_limit_gap = max(reference_price - original_limit, 0.0) if 0 < original_limit < reference_price else 0.0
    else:
        valid_stop_gap = max(reference_price - original_stop, 0.0) if 0 < original_stop < reference_price else 0.0
        valid_limit_gap = max(original_limit - reference_price, 0.0) if original_limit > reference_price else 0.0

    selected_payload = dict(request_payload)
    last_check_result = None

    for gap_candidate in _build_market_stop_gap_candidates(minimum_gap, spread, price_step):
        stop_gap = max(valid_stop_gap, gap_candidate) if original_stop > 0 else 0.0
        limit_gap = max(valid_limit_gap, gap_candidate) if original_limit > 0 else 0.0
        adjusted_stop, adjusted_limit, live_reference = _adjust_position_sltp_prices(
            normalized_side,
            original_stop,
            original_limit,
            tick,
            symbol_info,
            stop_gap,
            limit_gap,
        )
        candidate_payload = dict(request_payload)
        if original_stop > 0:
            candidate_payload["sl"] = adjusted_stop
        if original_limit > 0:
            candidate_payload["tp"] = adjusted_limit

        accepted, check_result = _order_check_result(mt5_module, candidate_payload)
        last_check_result = check_result
        selected_payload = candidate_payload
        if accepted:
            tolerance = price_step / 2 if price_step > 0 else 0.0
            if _prices_differ(original_stop, adjusted_stop, tolerance) or _prices_differ(original_limit, adjusted_limit, tolerance):
                logger.debug(
                    "Adjusted MT5 position protection for %s via %s | ref=%.3f spread=%.3f | SL %.3f -> %.3f | TP %.3f -> %.3f",
                    logical_symbol,
                    broker_symbol,
                    live_reference,
                    spread,
                    original_stop,
                    adjusted_stop,
                    original_limit,
                    adjusted_limit,
                )
            return candidate_payload, check_result

    return selected_payload, last_check_result


def _send_position_sltp(position_ticket, logical_symbol, *, stop_price=None, limit_price=None, clear_sl=False, clear_tp=False):
    """Apply SL/TP changes to one MT5 position."""
    position = _get_recent_position_by_ticket(position_ticket, logical_symbol)
    if position is None:
        raise RuntimeError(
            json.dumps(
                {
                    "code": "MT5_POSITION_NOT_FOUND",
                    "message": f"No MT5 position found for ticket {position_ticket}.",
                    "symbol": logical_symbol,
                    "broker_symbol": resolve_broker_symbol(logical_symbol),
                }
            )
        )

    mt5_module = _get_mt5(logical_symbol)
    if mt5_module is None:
        raise RuntimeError(
            json.dumps(
                {
                    "code": "MT5_UNAVAILABLE",
                    "message": "MetaTrader5 is unavailable.",
                    "symbol": logical_symbol,
                    "broker_symbol": resolve_broker_symbol(logical_symbol),
                }
            )
        )

    broker_symbol = resolve_broker_symbol(logical_symbol)
    symbol_info = mt5_module.symbol_info(broker_symbol)
    tick = _get_tick(logical_symbol)
    request_side = _normalize_order_text(getattr(position, "side", OrderSide.BUY) or OrderSide.BUY)
    next_sl = 0.0 if clear_sl else position.sl
    next_tp = 0.0 if clear_tp else position.tp

    if stop_price is not None:
        next_sl = coerce_float(stop_price, next_sl)
    if limit_price is not None:
        next_tp = coerce_float(limit_price, next_tp)

    request_payload = {
        "action": getattr(mt5_module, "TRADE_ACTION_SLTP", 6),
        "symbol": broker_symbol,
        "position": int(position_ticket),
        "sl": next_sl,
        "tp": next_tp,
    }
    if symbol_info is not None and tick is not None:
        request_payload, _ = _prepare_position_sltp_request(
            request_payload,
            request_side,
            tick,
            symbol_info,
            mt5_module,
            logical_symbol,
            broker_symbol,
        )

    result = mt5_module.order_send(request_payload)
    retcode = int(coerce_float(getattr(result, "retcode", 0), 0.0))
    if retcode == TRADE_RETCODE_INVALID_STOPS and (request_payload.get("sl") or request_payload.get("tp")):
        refreshed_tick = _get_tick(logical_symbol) or tick
        if symbol_info is not None and refreshed_tick is not None:
            request_payload, _ = _prepare_position_sltp_request(
                request_payload,
                request_side,
                refreshed_tick,
                symbol_info,
                mt5_module,
                logical_symbol,
                broker_symbol,
            )
            result = mt5_module.order_send(request_payload)
            retcode = int(coerce_float(getattr(result, "retcode", 0), 0.0))

    if retcode not in _success_retcodes(mt5_module):
        error_payload = _build_result_payload(
            result,
            symbol=logical_symbol,
            broker_symbol=broker_symbol,
            action="sltp_update",
        )
        error_payload["side"] = request_side
        error_payload["sl"] = coerce_float(request_payload.get("sl", 0.0), 0.0)
        error_payload["tp"] = coerce_float(request_payload.get("tp", 0.0), 0.0)
        error_payload["bid"] = coerce_float(getattr(tick, "bid", 0.0), 0.0) if tick is not None else 0.0
        error_payload["ask"] = coerce_float(getattr(tick, "ask", 0.0), 0.0) if tick is not None else 0.0
        raise RuntimeError(json.dumps(error_payload))

    refreshed = _get_recent_position_by_ticket(position_ticket, logical_symbol)
    if refreshed is None:
        refreshed = position
    _build_position_order_view(refreshed, kind="entry")
    _build_position_order_view(refreshed, kind="risk")
    return _build_position_order_view(refreshed, kind="risk")


class MT5TradingClient:
    """MetaTrader5-backed trading client exposing the bot's broker surface."""

    def get_account(self):
        mt5_module = _get_mt5(getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL))
        if mt5_module is None:
            return _normalize_account(None)
        try:
            return _normalize_account(mt5_module.account_info())
        except Exception:
            return _normalize_account(None)

    def get_asset(self, symbol):
        logical_symbol = symbol or getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        mt5_module = _get_mt5(logical_symbol)
        broker_symbol = resolve_broker_symbol(logical_symbol)
        if mt5_module is None:
            return _normalize_asset(None, logical_symbol, broker_symbol, SimpleNamespace())
        try:
            symbol_info = mt5_module.symbol_info(broker_symbol)
        except Exception:
            symbol_info = None
        return _normalize_asset(symbol_info, logical_symbol, broker_symbol, mt5_module)

    def get_clock(self):
        logical_symbol = getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        market_snapshot = get_live_oil_market_snapshot()
        is_open = coerce_float(market_snapshot.get("bid", 0.0), 0.0) > 0 or coerce_float(market_snapshot.get("ask", 0.0), 0.0) > 0
        return SimpleNamespace(
            is_open=is_open,
            symbol=logical_symbol,
            broker_symbol=market_snapshot.get("broker_symbol"),
            selected_market=market_snapshot.get("selected_market"),
        )

    def get_orders(self, filter=None, **kwargs):
        symbols = getattr(filter, "symbols", None) or kwargs.get("symbols") or [getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)]
        logical_symbol = symbols[0] if symbols else getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        mt5_module = _get_mt5(logical_symbol)
        if mt5_module is None:
            return []

        requested_symbols = get_candidate_broker_symbols(logical_symbol)
        orders = []
        for broker_symbol in requested_symbols:
            try:
                orders.extend(list(mt5_module.orders_get(symbol=broker_symbol) or []))
            except Exception:
                continue

        oil_symbol_keys = {_normalize_symbol_key(item) for item in get_candidate_broker_symbols(logical_symbol)}

        normalized_orders = []
        for order in orders:
            order_type = getattr(order, "type", None)
            raw_symbol = str(getattr(order, "symbol", "") or "")
            normalized_symbol = logical_symbol if _normalize_symbol_key(raw_symbol) in oil_symbol_keys else raw_symbol
            normalized_orders.append(
                {
                    "id": str(getattr(order, "ticket", "") or ""),
                    "symbol": normalized_symbol,
                    "broker_symbol": raw_symbol,
                    "client_order_id": str(getattr(order, "comment", "") or ""),
                    "side": _order_side_from_type(order_type, mt5_module).lower(),
                    "type": _order_type_text(order_type, mt5_module).lower(),
                    "status": "new",
                    "order_class": "simple",
                    "limit_price": coerce_float(getattr(order, "price_open", 0.0), 0.0),
                    "stop_price": coerce_float(getattr(order, "price_stoplimit", 0.0), 0.0),
                    "qty": coerce_float(getattr(order, "volume_current", getattr(order, "volume_initial", 0.0)), 0.0),
                }
            )
        return normalized_orders

    def get_all_orders(self):
        return self.get_orders(symbols=[getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)])

    def get_all_positions(self):
        logical_symbol = getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        mt5_module = _get_mt5(logical_symbol)
        if mt5_module is None:
            return []

        try:
            positions = mt5_module.positions_get() or []
        except Exception:
            positions = []

        normalized_positions = []
        oil_symbol_keys = {_normalize_symbol_key(item) for item in get_candidate_broker_symbols(logical_symbol)}
        for position in positions:
            raw_symbol = str(getattr(position, "symbol", "") or "")
            normalized_logical_symbol = logical_symbol if _normalize_symbol_key(raw_symbol) in oil_symbol_keys else raw_symbol
            normalized_positions.append(
                _normalize_position(position, normalized_logical_symbol, raw_symbol or resolve_broker_symbol(logical_symbol), mt5_module)
            )
        return normalized_positions

    def get_order_by_id(self, order_id, *args, **kwargs):
        logical_symbol = getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        order_kind = _extract_order_kind(order_id)
        position_ticket = _extract_position_ticket(order_id)

        if position_ticket is not None and order_kind in {"entry", "risk", "tp", "sl", "pos"}:
            position = _get_recent_position_by_ticket(position_ticket, logical_symbol)
            if position is not None:
                kind = "risk" if order_kind == "risk" else "entry"
                return _build_position_order_view(position, kind=kind)

            for cache_prefix in (order_kind, "entry", "risk"):
                cached = _cached_order_by_prefix(cache_prefix, position_ticket)
                if cached is not None:
                    return dict(cached)
            return None

        cached_order = _cached_orders.get(str(order_id))
        if cached_order is not None:
            return dict(cached_order)

        mt5_module = _get_mt5(logical_symbol)
        if mt5_module is None:
            return None

        numeric_ticket = _extract_position_ticket(order_id)
        if numeric_ticket is None:
            return None

        try:
            open_orders = mt5_module.orders_get(ticket=numeric_ticket) or []
        except Exception:
            open_orders = []
        if open_orders:
            order = open_orders[0]
            order_type = getattr(order, "type", None)
            return {
                "id": str(getattr(order, "ticket", "") or ""),
                "symbol": logical_symbol,
                "client_order_id": str(getattr(order, "comment", "") or ""),
                "side": _order_side_from_type(order_type, mt5_module).lower(),
                "type": _order_type_text(order_type, mt5_module).lower(),
                "status": "new",
                "order_class": "simple",
                "limit_price": coerce_float(getattr(order, "price_open", 0.0), 0.0),
                "stop_price": coerce_float(getattr(order, "price_stoplimit", 0.0), 0.0),
                "qty": coerce_float(getattr(order, "volume_current", getattr(order, "volume_initial", 0.0)), 0.0),
            }

        return None

    def replace_order_by_id(self, order_id, order_data=None):
        logical_symbol = getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        order_kind = _extract_order_kind(order_id)
        position_ticket = _extract_position_ticket(order_id)
        limit_price = coerce_float(getattr(order_data, "limit_price", 0.0), 0.0)
        stop_price = coerce_float(getattr(order_data, "stop_price", 0.0), 0.0)

        if position_ticket is not None and order_kind in {"entry", "risk", "tp", "sl", "pos"}:
            updated = _send_position_sltp(
                position_ticket,
                logical_symbol,
                stop_price=stop_price if stop_price > 0 else None,
                limit_price=limit_price if limit_price > 0 else None,
            )
            return {
                "id": f"risk:{position_ticket}",
                "status": "accepted",
                "order_class": "oco",
                "client_order_id": updated.get("client_order_id"),
            }

        return {"id": str(order_id)}

    def cancel_order_by_id(self, order_id):
        logical_symbol = getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        order_kind = _extract_order_kind(order_id)
        position_ticket = _extract_position_ticket(order_id)

        if position_ticket is not None and order_kind in {"risk", "tp", "sl", "entry", "pos"}:
            clear_sl = order_kind in {"sl", "risk", "entry", "pos"}
            clear_tp = order_kind in {"tp", "risk", "entry", "pos"}
            _send_position_sltp(
                position_ticket,
                logical_symbol,
                clear_sl=clear_sl,
                clear_tp=clear_tp,
            )
            return True

        mt5_module = _get_mt5(logical_symbol)
        if mt5_module is None:
            return False

        numeric_ticket = _extract_position_ticket(order_id)
        if numeric_ticket is None:
            return False

        broker_symbol = resolve_broker_symbol(logical_symbol)
        request_payload = {
            "action": getattr(mt5_module, "TRADE_ACTION_REMOVE", 8),
            "order": numeric_ticket,
            "symbol": broker_symbol,
        }
        result = mt5_module.order_send(request_payload)
        if int(coerce_float(getattr(result, "retcode", 0), 0.0)) not in _success_retcodes(mt5_module):
            raise RuntimeError(json.dumps(_build_result_payload(result, symbol=logical_symbol, broker_symbol=broker_symbol, action="cancel_order")))
        return True

    def _submit_position_protection(self, order_request):
        logical_symbol = getattr(order_request, "symbol", None) or getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        position = None
        for candidate in self.get_all_positions():
            if getattr(candidate, "symbol", None) == logical_symbol:
                position = candidate
                break

        broker_symbol = resolve_broker_symbol(logical_symbol)

        if position is None:
            raise RuntimeError(
                json.dumps(
                    {
                        "code": "MT5_POSITION_NOT_FOUND",
                        "message": f"No open MT5 position is available for protection on {logical_symbol}.",
                        "symbol": logical_symbol,
                        "broker_symbol": broker_symbol,
                    }
                )
            )

        take_profit = getattr(order_request, "take_profit", None)
        stop_loss = getattr(order_request, "stop_loss", None)
        limit_price = coerce_float(
            getattr(take_profit, "limit_price", getattr(order_request, "limit_price", 0.0)),
            0.0,
        )
        stop_price = coerce_float(getattr(stop_loss, "stop_price", 0.0), 0.0)

        _send_position_sltp(
            int(position.ticket),
            logical_symbol,
            stop_price=stop_price if stop_price > 0 else None,
            limit_price=limit_price if limit_price > 0 else None,
        )
        refreshed = _get_recent_position_by_ticket(int(position.ticket), logical_symbol) or position
        order_view = _build_position_order_view(refreshed, kind="risk")
        if getattr(order_request, "client_order_id", None):
            order_view["client_order_id"] = str(order_request.client_order_id)
        return _cache_order(order_view)

    def _submit_market_order(self, order_request):
        logical_symbol = getattr(order_request, "symbol", None) or getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        mt5_module = _get_mt5(logical_symbol)
        broker_symbol = resolve_broker_symbol(logical_symbol)
        if mt5_module is None:
            raise RuntimeError(
                json.dumps(
                    {
                        "code": "MT5_UNAVAILABLE",
                        "message": "MetaTrader5 is unavailable.",
                        "symbol": logical_symbol,
                        "broker_symbol": broker_symbol,
                    }
                )
            )

        symbol_info = mt5_module.symbol_info(broker_symbol)
        tick = _get_tick(logical_symbol)
        if symbol_info is None or tick is None:
            raise RuntimeError(
                json.dumps(
                    {
                        "code": "MT5_SYMBOL_UNAVAILABLE",
                        "message": f"MetaTrader5 could not load symbol {broker_symbol!r}.",
                        "symbol": logical_symbol,
                        "broker_symbol": broker_symbol,
                    }
                )
            )

        request_side = _normalize_order_text(getattr(order_request, "side", OrderSide.BUY) or OrderSide.BUY)
        requested_qty = max(coerce_float(getattr(order_request, "qty", 0.0), 0.0), 0.0)
        if requested_qty <= 0:
            raise RuntimeError(
                json.dumps(
                    {
                        "code": "MT5_BAD_QTY",
                        "message": "Order quantity must be positive.",
                        "symbol": logical_symbol,
                        "broker_symbol": broker_symbol,
                    }
                )
            )

        volume_constraints = get_symbol_volume_constraints(
            logical_symbol,
            symbol_info=symbol_info,
            mt5_module=mt5_module,
        )
        qty = normalize_symbol_volume(
            requested_qty,
            logical_symbol,
            volume_constraints=volume_constraints,
        )
        if qty <= 0:
            raise RuntimeError(
                json.dumps(
                    {
                        "code": "MT5_BAD_QTY",
                        "message": "Normalized broker volume must be positive.",
                        "symbol": logical_symbol,
                        "broker_symbol": broker_symbol,
                        "requested_volume": requested_qty,
                    }
                )
            )

        price = coerce_float(tick.ask if request_side == OrderSide.BUY else tick.bid, 0.0)
        if price <= 0:
            price = coerce_float(getattr(tick, "last", 0.0), 0.0)

        type_code = (
            getattr(mt5_module, "ORDER_TYPE_BUY", 0)
            if request_side == OrderSide.BUY
            else getattr(mt5_module, "ORDER_TYPE_SELL", 1)
        )
        stop_loss = getattr(order_request, "stop_loss", None)
        take_profit = getattr(order_request, "take_profit", None)
        stop_price = coerce_float(getattr(stop_loss, "stop_price", 0.0), 0.0)
        limit_price = coerce_float(getattr(take_profit, "limit_price", 0.0), 0.0)
        explicit_position_id = int(coerce_float(getattr(order_request, "position_id", 0), 0.0))
        comment = str(
            getattr(order_request, "client_order_id", "")
            or f"tradebot_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        )[:31]

        request_payload = {
            "action": getattr(mt5_module, "TRADE_ACTION_DEAL", 1),
            "symbol": broker_symbol,
            "volume": qty,
            "type": type_code,
            "price": price,
            "deviation": int(coerce_float(os.getenv("MT5_DEVIATION", 20), 20)),
            "type_time": getattr(mt5_module, "ORDER_TIME_GTC", 0),
            "comment": comment,
        }
        if stop_price > 0:
            request_payload["sl"] = stop_price
        if limit_price > 0:
            request_payload["tp"] = limit_price

        request_payload, _ = _prepare_market_order_request(
            request_payload,
            request_side,
            tick,
            symbol_info,
            mt5_module,
            logical_symbol,
            broker_symbol,
        )

        current_positions = [p for p in self.get_all_positions() if getattr(p, "symbol", None) == logical_symbol]
        is_position_close = False
        if explicit_position_id > 0:
            # Hedging-mode closes must point at the intended position ticket.
            request_payload["position"] = explicit_position_id
            is_position_close = True
        elif current_positions:
            current_position = current_positions[0]
            current_side = _normalize_order_text(getattr(current_position, "side", OrderSide.BUY) or OrderSide.BUY)
            if current_side != request_side:
                request_payload["position"] = int(getattr(current_position, "ticket", 0) or 0)
                is_position_close = True

        required_margin = 0.0
        margin_free = 0.0
        account_info = None
        if not is_position_close and callable(getattr(mt5_module, "account_info", None)):
            try:
                account_info = mt5_module.account_info()
            except Exception:
                account_info = None
        if account_info is not None:
            margin_free = coerce_float(getattr(account_info, "margin_free", 0.0), 0.0)
        if (
            not is_position_close
            and callable(getattr(mt5_module, "order_calc_margin", None))
            and price > 0
        ):
            try:
                required_margin = coerce_float(
                    mt5_module.order_calc_margin(type_code, broker_symbol, qty, price),
                    0.0,
                )
            except Exception:
                required_margin = 0.0
            if required_margin > 0 and margin_free > 0 and required_margin > margin_free:
                affordable_candidate = qty * (margin_free / required_margin)
                minimum_volume = coerce_float(volume_constraints.get("volume_min", 0.01), 0.01)
                if affordable_candidate >= minimum_volume:
                    max_affordable_volume = normalize_symbol_volume(
                        affordable_candidate,
                        logical_symbol,
                        volume_constraints=volume_constraints,
                    )
                else:
                    max_affordable_volume = 0.0
                raise RuntimeError(
                    json.dumps(
                        {
                            "code": 10019,
                            "message": "No money",
                            "symbol": logical_symbol,
                            "broker_symbol": broker_symbol,
                            "action": "market_order",
                            "requested_volume": requested_qty,
                            "volume": qty,
                            "volume_min": volume_constraints["volume_min"],
                            "volume_step": volume_constraints["volume_step"],
                            "volume_max": volume_constraints["volume_max"],
                            "margin_required": required_margin,
                            "margin_free": margin_free,
                            "max_affordable_volume": max_affordable_volume,
                            "price": price,
                            "bid": coerce_float(getattr(tick, "bid", 0.0), 0.0),
                            "ask": coerce_float(getattr(tick, "ask", 0.0), 0.0),
                        }
                    )
                )

        fill_mode_candidates = _get_fill_mode(symbol_info, mt5_module)
        result = None
        selected_fill_mode = None
        post_fill_protection = None
        for candidate_index, fill_mode in enumerate(fill_mode_candidates):
            request_payload["type_filling"] = fill_mode
            selected_fill_mode = fill_mode
            result = mt5_module.order_send(request_payload)
            retcode = int(coerce_float(getattr(result, "retcode", 0), 0.0))
            if retcode in _success_retcodes(mt5_module):
                break
            if retcode != TRADE_RETCODE_INVALID_FILL or candidate_index >= len(fill_mode_candidates) - 1:
                break
            logger.warning(
                "MetaTrader5 rejected fill mode %s for %s via %s (retcode=%s); retrying with the next supported mode.",
                _fill_mode_name(fill_mode, mt5_module),
                logical_symbol,
                broker_symbol,
                retcode,
            )

        retcode = int(coerce_float(getattr(result, "retcode", 0), 0.0))
        if retcode == TRADE_RETCODE_INVALID_STOPS and (request_payload.get("sl") or request_payload.get("tp")):
            refreshed_tick = _get_tick(logical_symbol) or tick
            request_payload, _ = _prepare_market_order_request(
                request_payload,
                request_side,
                refreshed_tick,
                symbol_info,
                mt5_module,
                logical_symbol,
                broker_symbol,
            )
            request_payload["type_filling"] = selected_fill_mode
            result = mt5_module.order_send(request_payload)
            retcode = int(coerce_float(getattr(result, "retcode", 0), 0.0))

        if retcode == TRADE_RETCODE_INVALID_STOPS and (request_payload.get("sl") or request_payload.get("tp")):
            post_fill_protection = {
                "sl": coerce_float(request_payload.get("sl", 0.0), 0.0),
                "tp": coerce_float(request_payload.get("tp", 0.0), 0.0),
            }
            logger.warning(
                "MetaTrader5 still rejected inline stops for %s via %s; retrying market entry without SL/TP and applying protection after fill.",
                logical_symbol,
                broker_symbol,
            )
            request_payload.pop("sl", None)
            request_payload.pop("tp", None)
            request_payload["type_filling"] = selected_fill_mode
            result = mt5_module.order_send(request_payload)
            retcode = int(coerce_float(getattr(result, "retcode", 0), 0.0))

        if retcode not in _success_retcodes(mt5_module):
            error_payload = _build_result_payload(
                result,
                symbol=logical_symbol,
                broker_symbol=broker_symbol,
                action="market_order",
            )
            error_payload["fill_mode"] = _fill_mode_name(selected_fill_mode, mt5_module)
            error_payload["fill_mode_candidates"] = [
                _fill_mode_name(fill_mode, mt5_module) for fill_mode in fill_mode_candidates
            ]
            error_payload["requested_volume"] = requested_qty
            error_payload["volume"] = qty
            error_payload["volume_min"] = volume_constraints["volume_min"]
            error_payload["volume_step"] = volume_constraints["volume_step"]
            error_payload["price"] = coerce_float(request_payload.get("price", 0.0), 0.0)
            error_payload["sl"] = coerce_float(request_payload.get("sl", 0.0), 0.0)
            error_payload["tp"] = coerce_float(request_payload.get("tp", 0.0), 0.0)
            error_payload["bid"] = coerce_float(getattr(tick, "bid", 0.0), 0.0)
            error_payload["ask"] = coerce_float(getattr(tick, "ask", 0.0), 0.0)
            if required_margin > 0:
                error_payload["margin_required"] = required_margin
            if margin_free > 0:
                error_payload["margin_free"] = margin_free
            raise RuntimeError(json.dumps(error_payload))

        if len(fill_mode_candidates) > 1 and selected_fill_mode != fill_mode_candidates[0]:
            logger.info(
                "MetaTrader5 market-order fill-mode fallback succeeded: logical=%s broker=%s fill_mode=%s",
                logical_symbol,
                broker_symbol,
                _fill_mode_name(selected_fill_mode, mt5_module),
            )

        ticket = int(
            coerce_float(
                getattr(result, "order", 0) or getattr(result, "deal", 0) or request_payload.get("position", 0),
                0.0,
            )
        )
        position = _get_recent_position_by_ticket(ticket, logical_symbol)
        if position is None:
            current_positions = [p for p in self.get_all_positions() if getattr(p, "symbol", None) == logical_symbol]
            position = current_positions[0] if current_positions else None

        if post_fill_protection and position is not None:
            try:
                _send_position_sltp(
                    int(getattr(position, "ticket", ticket) or ticket),
                    logical_symbol,
                    stop_price=post_fill_protection["sl"] if post_fill_protection["sl"] > 0 else None,
                    limit_price=post_fill_protection["tp"] if post_fill_protection["tp"] > 0 else None,
                )
                position = _get_recent_position_by_ticket(int(getattr(position, "ticket", ticket) or ticket), logical_symbol) or position
            except Exception as protection_error:
                logger.error(
                    "Post-fill MT5 protection sync failed for %s via %s: %s",
                    logical_symbol,
                    broker_symbol,
                    protection_error,
                )

        filled_avg_price = coerce_float(getattr(result, "price", 0.0), price)
        if position is not None:
            order_view = _build_position_order_view(position, kind="entry")
            order_view["filled_avg_price"] = filled_avg_price
            order_view["status"] = "filled"
            order_view["client_order_id"] = comment
            return _cache_order(order_view)

        order_id = f"entry:{ticket}" if ticket > 0 else comment
        return _cache_order(
            {
                "id": order_id,
                "symbol": logical_symbol,
                "side": request_side.lower(),
                "type": "market",
                "status": "accepted",
                "order_class": _normalize_order_text(getattr(order_request, "order_class", OrderClass.SIMPLE) or OrderClass.SIMPLE).lower(),
                "client_order_id": comment,
                "filled_avg_price": filled_avg_price,
                "qty": qty,
                "broker_volume": qty,
                "legs": [],
            }
        )

    def submit_order(self, order_request):
        order_class = _normalize_order_text(getattr(order_request, "order_class", "") or "")
        if order_class == OrderClass.OCO:
            return self._submit_position_protection(order_request)
        return self._submit_market_order(order_request)


class MT5DataClient:
    """MetaTrader5-backed data client exposing the bot's bar/quote surface."""

    def get_stock_bars(self, request):
        logical_symbol = (
            (getattr(request, "symbol_or_symbols", None) or [getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)])[0]
        )
        mt5_module = _get_mt5(logical_symbol)
        if mt5_module is None:
            return SimpleNamespace(df=pd.DataFrame(), data={})
        broker_symbol = resolve_broker_symbol(logical_symbol)

        timeframe = _mt5_timeframe(getattr(request, "timeframe", TimeFrame.Minute), mt5_module)
        end = getattr(request, "end", None) or datetime.now(timezone.utc)
        limit = max(int(coerce_float(getattr(request, "limit", 0), 0.0)), 1)

        try:
            rates = mt5_module.copy_rates_from(broker_symbol, timeframe, end, limit)
        except Exception as exc:
            _log_mt5_issue_once(
                f"copy_rates_exception:{broker_symbol}:{timeframe}:{limit}",
                f"MetaTrader5 bar fetch failed for {logical_symbol} via {broker_symbol}: {exc}",
            )
            rates = None

        frame = _normalize_rates_frame(rates)
        if rates is None:
            _log_mt5_issue_once(
                f"copy_rates_none:{broker_symbol}:{timeframe}:{limit}",
                f"MetaTrader5 returned no bars for {logical_symbol} via {broker_symbol}. last_error={getattr(mt5_module, 'last_error', lambda: None)()}",
            )
        elif frame.empty:
            _log_mt5_issue_once(
                f"copy_rates_empty:{broker_symbol}:{timeframe}:{limit}",
                f"MetaTrader5 returned unusable bar data for {logical_symbol} via {broker_symbol}; frame normalization produced no usable rows.",
            )
        records = frame.to_dict("records") if not frame.empty else []
        return SimpleNamespace(df=frame, data={logical_symbol: records} if records else {})

    def get_stock_latest_quote(self, request):
        logical_symbol = getattr(request, "symbol_or_symbols", None) or getattr(config_manager, "TARGET_SYMBOL", DEFAULT_LOGICAL_SYMBOL)
        mt5_module = _get_mt5(logical_symbol)
        if mt5_module is None:
            return {}
        broker_symbol = resolve_broker_symbol(logical_symbol)

        try:
            tick = mt5_module.symbol_info_tick(broker_symbol)
        except Exception:
            tick = None
        if tick is None:
            return {}

        timestamp = datetime.fromtimestamp(
            coerce_float(getattr(tick, "time", 0.0), 0.0),
            tz=timezone.utc,
        ) if getattr(tick, "time", None) is not None else datetime.now(timezone.utc)

        quote = SimpleNamespace(
            bid_price=coerce_float(getattr(tick, "bid", 0.0), 0.0),
            ask_price=coerce_float(getattr(tick, "ask", 0.0), 0.0),
            bid_size=int(coerce_float(getattr(tick, "volume", 0.0), 0.0)),
            ask_size=int(coerce_float(getattr(tick, "volume_real", getattr(tick, "volume", 0.0)), 0.0)),
            timestamp=timestamp,
        )
        return {logical_symbol: quote}


trading_client = MT5TradingClient()
data_client = MT5DataClient()