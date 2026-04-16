from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src import config_manager
from src import mt5_trader
from src import trading_engine


class _DummyTimeInForce:
    GTC = "GTC"


class _DummyMarketOrderRequest:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _StopLoop(BaseException):
    pass


@pytest.fixture(autouse=True)
def _patch_broker_order_helpers(monkeypatch):
    monkeypatch.setattr(
        trading_engine,
        "_get_trading_requests_module",
        lambda: SimpleNamespace(MarketOrderRequest=_DummyMarketOrderRequest),
    )
    monkeypatch.setattr(
        trading_engine,
        "_get_trading_enums_module",
        lambda: SimpleNamespace(TimeInForce=_DummyTimeInForce),
    )


def _bullish_rule_inputs():
    return {
        "ema_signal": "BULLISH",
        "macd_signal": "BULLISH",
        "macd_hist_slope": 0.1,
        "price_vs_vwap": "ABOVE",
        "price_vs_sma50": "ABOVE",
        "obv_signal": "BULLISH",
        "price_slope": 0.03,
        "di_plus": 18.0,
        "di_minus": 10.0,
    }


def _bearish_rule_inputs():
    return {
        "ema_signal": "BEARISH",
        "macd_signal": "BEARISH",
        "macd_hist_slope": -0.1,
        "price_vs_vwap": "BELOW",
        "price_vs_sma50": "BELOW",
        "obv_signal": "BEARISH",
        "price_slope": -0.03,
        "di_plus": 10.0,
        "di_minus": 18.0,
    }


def _neutral_rule_inputs():
    return {
        "ema_signal": "BEARISH",
        "macd_signal": "BULLISH",
        "macd_hist_slope": 0.0,
        "price_vs_vwap": "BELOW",
        "price_vs_sma50": "ABOVE",
        "obv_signal": "NEUTRAL",
        "price_slope": 0.0,
        "di_plus": 10.0,
        "di_minus": 10.0,
    }


def _reset_runtime_state():
    runtime_state = trading_engine._get_runtime_state()
    runtime_state["shared_ledger"] = []
    runtime_state["ledger_generation"] = 0
    runtime_state["last_price"] = 0.0
    runtime_state["last_atr_value"] = 0.0
    runtime_state["last_rule_inputs"] = None
    runtime_state["last_rule_inputs_at"] = None
    return runtime_state


def test_watchdog_evaluation_trails_profitable_bullish_buy_lot_after_three_cents():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_buy_up",
        sl=69.0,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.07,
        0.2,
        rule_inputs=_bullish_rule_inputs(),
        quote_snapshot={"bid_price": 70.05, "ask_price": 70.07},
    )

    assert result["ledger_changed"] is True
    assert result["updated_lot_ids"] == ["lot_buy_up"]
    assert result["close_candidate_ids"] == []
    assert lot["current_price"] == pytest.approx(70.05)
    assert lot["current_price_source"] == "WATCHDOG_CLOSE_BID"
    assert lot["sl"] == pytest.approx(70.02, abs=1e-3)


def test_watchdog_evaluation_does_not_trail_bullish_buy_lot_below_three_cents():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_buy_small_profit",
        sl=69.0,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.04,
        0.2,
        rule_inputs=_bullish_rule_inputs(),
        quote_snapshot={"bid_price": 70.02, "ask_price": 70.04},
    )

    assert result["ledger_changed"] is False
    assert result["updated_lot_ids"] == []
    assert result["close_candidate_ids"] == []
    assert lot["sl"] == pytest.approx(69.0)


def test_watchdog_evaluation_uses_executable_exit_price_for_profit_zone_threshold():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_buy_threshold",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.10,
        0.2,
        rule_inputs=_bearish_rule_inputs(),
        quote_snapshot={"bid_price": 70.07, "ask_price": 70.10},
    )

    assert result["close_candidate_ids"] == []
    assert result["ledger_changed"] is False
    assert lot["current_price"] == pytest.approx(70.07)


def test_watchdog_evaluation_closes_profitable_bearish_buy_lot_after_eight_cents():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_buy_down",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.12,
        0.2,
        rule_inputs=_bearish_rule_inputs(),
        quote_snapshot={"bid_price": 70.10, "ask_price": 70.12},
    )

    assert result["close_candidate_ids"] == ["lot_buy_down"]
    assert result["ledger_changed"] is False


def test_watchdog_evaluation_keeps_profit_zone_lot_open_when_tendency_is_neutral():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_buy_neutral",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.12,
        0.2,
        rule_inputs=_neutral_rule_inputs(),
        quote_snapshot={"bid_price": 70.10, "ask_price": 70.12},
    )

    assert result["close_candidate_ids"] == []
    assert result["ledger_changed"] is False


def test_watchdog_evaluation_keeps_loss_zone_lot_open_until_stop_loss_hits():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_loss_hold",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        69.82,
        0.2,
        rule_inputs=_bearish_rule_inputs(),
        quote_snapshot={"bid_price": 69.80, "ask_price": 69.82},
    )

    assert result["close_candidate_ids"] == []
    assert result["ledger_changed"] is False


def test_watchdog_evaluation_closes_loss_zone_lot_when_stop_loss_hits():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_loss_stop",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        69.42,
        0.2,
        rule_inputs=_bearish_rule_inputs(),
        quote_snapshot={"bid_price": 69.40, "ask_price": 69.42},
    )

    assert result["close_candidate_ids"] == ["lot_loss_stop"]


def test_watchdog_evaluation_trails_profitable_bearish_sell_lot_after_eight_cents():
    lot = mt5_trader.build_internal_lot(
        "SELL",
        1,
        70.0,
        lot_id="lot_sell_down",
        sl=70.8,
        tp=68.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        69.88,
        0.2,
        rule_inputs=_bearish_rule_inputs(),
        quote_snapshot={"bid_price": 69.88, "ask_price": 69.90},
    )

    assert result["close_candidate_ids"] == []
    assert result["ledger_changed"] is True
    assert result["updated_lot_ids"] == ["lot_sell_down"]
    assert lot["current_price"] == pytest.approx(69.90)
    assert lot["current_price_source"] == "WATCHDOG_CLOSE_ASK"
    assert lot["sl"] == pytest.approx(69.93, abs=1e-3)


def test_watchdog_broker_profit_state_uses_per_unit_thresholds():
    state = trading_engine._get_watchdog_broker_profit_state({
        "qty_abs": 2,
        "derived_unrealized_pl": 0.10,
        "derived_unrealized_pl_source": "BROKER_POSITION_COST_BASIS",
    })

    assert state["available"] is True
    assert state["per_unit_profit"] == pytest.approx(0.05)
    assert state["supports_profit_lock"] is True
    assert state["supports_reversal_close"] is False
    assert state["source"] == "BROKER_POSITION_COST_BASIS"


def test_watchdog_evaluation_closes_profitable_bullish_sell_lot_after_eight_cents():
    lot = mt5_trader.build_internal_lot(
        "SELL",
        1,
        70.0,
        lot_id="lot_sell_up",
        sl=70.8,
        tp=68.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        69.88,
        0.2,
        rule_inputs=_bullish_rule_inputs(),
        quote_snapshot={"bid_price": 69.88, "ask_price": 69.90},
    )

    assert result["close_candidate_ids"] == ["lot_sell_up"]
    assert result["ledger_changed"] is False


@pytest.mark.asyncio
async def test_watchdog_loop_refreshes_broker_ledger_before_evaluation(monkeypatch):
    runtime_state = _reset_runtime_state()
    runtime_state["last_price"] = 70.10
    runtime_state["last_atr_value"] = 0.2
    saved_ledgers = []
    refresh_calls = []
    broker_ledger = [
        mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_refresh",
            sl=69.5,
            tp=72.0,
        )
    ]

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_refresh_shared_broker_state(symbol, current_price, force_broker_ledger=False):
        refresh_calls.append((symbol, current_price, force_broker_ledger))
        return None, [dict(entry) for entry in broker_ledger], [], None

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        assert symbol == config_manager.TARGET_SYMBOL
        return 70.10

    async def fake_get_latest_quote_snapshot(symbol):
        assert symbol == config_manager.TARGET_SYMBOL
        return {"bid_price": 70.08, "ask_price": 70.10}

    async def fake_get_watchdog_rule_inputs(symbol, runtime_state):
        assert symbol == config_manager.TARGET_SYMBOL
        return _bullish_rule_inputs()

    async def fake_sync_ledger_broker_protection(ledger, market_price):
        assert market_price == pytest.approx(70.10)
        return {"action_logs": [], "ledger_changed": False, "broker_changed": False}

    async def fake_save_ledger(ledger):
        runtime_state["shared_ledger"] = [dict(entry) for entry in ledger]
        saved_ledgers.append([dict(entry) for entry in ledger])

    async def fake_sleep(_seconds):
        raise _StopLoop()

    async def fail_send_telegram_error(app, context_label, error_text):
        raise AssertionError(f"watchdog loop should not hit error reporting: {context_label} | {error_text}")

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "_refresh_shared_broker_state", fake_refresh_shared_broker_state)
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
    monkeypatch.setattr(trading_engine, "_get_watchdog_rule_inputs", fake_get_watchdog_rule_inputs)
    monkeypatch.setattr(trading_engine, "sync_ledger_broker_protection", fake_sync_ledger_broker_protection)
    monkeypatch.setattr(trading_engine, "send_telegram_error", fail_send_telegram_error)
    monkeypatch.setattr(config_manager, "save_ledger", fake_save_ledger)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)
    monkeypatch.setitem(config_manager.bot_state, "verbose", True)

    app = MagicMock(bot=AsyncMock())

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert len(refresh_calls) == 1
    assert refresh_calls[0][2] is True
    assert saved_ledgers[-1][0]["sl"] > 70.0


@pytest.mark.asyncio
async def test_watchdog_loop_fetches_rule_inputs_from_broker_profit_snapshot(monkeypatch):
    runtime_state = _reset_runtime_state()
    runtime_state["last_price"] = 70.07
    runtime_state["last_atr_value"] = 0.2
    runtime_state["shared_ledger"] = [
        mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_broker_profit",
            sl=69.0,
            tp=72.0,
        )
    ]
    saved_ledgers = []
    rule_inputs_called = False

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_refresh_shared_broker_state(symbol, current_price, force_broker_ledger=False):
        return None, [dict(entry) for entry in runtime_state["shared_ledger"]], [], {
            "qty_abs": 1,
            "derived_unrealized_pl": 0.05,
            "derived_unrealized_pl_source": "BROKER_POSITION_COST_BASIS",
        }

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        return 70.07

    async def fake_get_latest_quote_snapshot(symbol):
        return {"bid_price": 70.05, "ask_price": 70.07}

    async def fake_get_watchdog_rule_inputs(symbol, runtime_state):
        nonlocal rule_inputs_called
        rule_inputs_called = True
        return _bullish_rule_inputs()

    async def fake_sync_ledger_broker_protection(ledger, market_price):
        return {"action_logs": [], "ledger_changed": False, "broker_changed": False}

    async def fake_save_ledger(ledger):
        runtime_state["shared_ledger"] = [dict(entry) for entry in ledger]
        saved_ledgers.append([dict(entry) for entry in ledger])

    async def fake_sleep(_seconds):
        raise _StopLoop()

    async def fail_send_telegram_error(app, context_label, error_text):
        raise AssertionError(f"watchdog loop should not hit error reporting: {context_label} | {error_text}")

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "_refresh_shared_broker_state", fake_refresh_shared_broker_state)
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
    monkeypatch.setattr(trading_engine, "_ledger_has_watchdog_profit_candidate", lambda *args, **kwargs: False)
    monkeypatch.setattr(trading_engine, "_get_watchdog_rule_inputs", fake_get_watchdog_rule_inputs)
    monkeypatch.setattr(trading_engine, "sync_ledger_broker_protection", fake_sync_ledger_broker_protection)
    monkeypatch.setattr(trading_engine, "send_telegram_error", fail_send_telegram_error)
    monkeypatch.setattr(config_manager, "save_ledger", fake_save_ledger)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)
    monkeypatch.setitem(config_manager.bot_state, "verbose", True)

    app = MagicMock(bot=AsyncMock())

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert rule_inputs_called is True
    assert saved_ledgers[-1][0]["sl"] == pytest.approx(70.02, abs=1e-3)


@pytest.mark.asyncio
async def test_watchdog_loop_closes_loss_zone_lot_from_stop_loss_without_trend_fetch(monkeypatch):
    runtime_state = _reset_runtime_state()
    runtime_state["last_price"] = 69.42
    runtime_state["last_atr_value"] = 0.2
    runtime_state["shared_ledger"] = [
        mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_stop_loop",
            sl=69.5,
            tp=72.0,
        )
    ]
    saved_ledgers = []

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_refresh_shared_broker_state(symbol, current_price, force_broker_ledger=False):
        return None, [dict(entry) for entry in runtime_state["shared_ledger"]], [], None

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        assert symbol == config_manager.TARGET_SYMBOL
        return 69.42

    async def fake_get_latest_quote_snapshot(symbol):
        return {"bid_price": 69.40, "ask_price": 69.42}

    async def fake_cancel_lot_broker_protection(lot):
        return {"ledger_changed": False, "broker_changed": False, "error": None}

    async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
        assert symbol == config_manager.TARGET_SYMBOL
        assert context == "Watchdog SL Close"
        return {"id": "close-stop", "status": "filled"}

    async def fake_get_order_fill_price(order, fallback_price=None):
        assert order["id"] == "close-stop"
        return 69.40

    async def fake_save_ledger(ledger):
        runtime_state["shared_ledger"] = [dict(entry) for entry in ledger]
        saved_ledgers.append([dict(entry) for entry in ledger])

    async def fake_sleep(_seconds):
        raise _StopLoop()

    async def fail_watchdog_rule_inputs(symbol, runtime_state):
        raise AssertionError("trend snapshot should not be fetched for a loss-zone stop-loss close")

    async def fail_send_telegram_error(app, context_label, error_text):
        raise AssertionError(f"watchdog loop should not hit error reporting: {context_label} | {error_text}")

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "_refresh_shared_broker_state", fake_refresh_shared_broker_state)
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
    monkeypatch.setattr(trading_engine, "_get_watchdog_rule_inputs", fail_watchdog_rule_inputs)
    monkeypatch.setattr(trading_engine, "cancel_lot_broker_protection", fake_cancel_lot_broker_protection)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)
    monkeypatch.setattr(trading_engine, "get_order_fill_price", fake_get_order_fill_price)
    monkeypatch.setattr(trading_engine, "send_telegram_error", fail_send_telegram_error)
    monkeypatch.setattr(config_manager, "save_ledger", fake_save_ledger)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)
    monkeypatch.setitem(config_manager.bot_state, "verbose", True)

    app = MagicMock(bot=AsyncMock())

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert runtime_state["shared_ledger"] == []
    assert saved_ledgers[-1] == []


@pytest.mark.asyncio
async def test_watchdog_loop_closes_profit_zone_reversal_lot(monkeypatch):
    runtime_state = _reset_runtime_state()
    runtime_state["last_price"] = 71.00
    runtime_state["last_atr_value"] = 0.2
    runtime_state["shared_ledger"] = [
        mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_profit_close",
            sl=69.0,
            tp=72.0,
        )
    ]
    saved_ledgers = []

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_refresh_shared_broker_state(symbol, current_price, force_broker_ledger=False):
        return None, [dict(entry) for entry in runtime_state["shared_ledger"]], [], None

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        return 71.00

    async def fake_get_latest_quote_snapshot(symbol):
        return {"bid_price": 71.00, "ask_price": 71.02}

    async def fake_get_watchdog_rule_inputs(symbol, runtime_state):
        return _bearish_rule_inputs()

    async def fake_cancel_lot_broker_protection(lot):
        return {"ledger_changed": False, "broker_changed": False, "error": None}

    async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
        assert context == "Watchdog SL Close"
        return {"id": "close-profit", "status": "filled"}

    async def fake_get_order_fill_price(order, fallback_price=None):
        return 71.00

    async def fake_save_ledger(ledger):
        runtime_state["shared_ledger"] = [dict(entry) for entry in ledger]
        saved_ledgers.append([dict(entry) for entry in ledger])

    async def fake_sleep(_seconds):
        raise _StopLoop()

    async def fail_send_telegram_error(app, context_label, error_text):
        raise AssertionError(f"watchdog loop should not hit error reporting: {context_label} | {error_text}")

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "_refresh_shared_broker_state", fake_refresh_shared_broker_state)
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
    monkeypatch.setattr(trading_engine, "_get_watchdog_rule_inputs", fake_get_watchdog_rule_inputs)
    monkeypatch.setattr(trading_engine, "cancel_lot_broker_protection", fake_cancel_lot_broker_protection)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)
    monkeypatch.setattr(trading_engine, "get_order_fill_price", fake_get_order_fill_price)
    monkeypatch.setattr(trading_engine, "send_telegram_error", fail_send_telegram_error)
    monkeypatch.setattr(config_manager, "save_ledger", fake_save_ledger)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)
    monkeypatch.setitem(config_manager.bot_state, "verbose", True)

    app = MagicMock(bot=AsyncMock())

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert runtime_state["shared_ledger"] == []
    assert saved_ledgers[-1] == []


@pytest.mark.asyncio
async def test_watchdog_loop_defers_close_while_protective_cancel_is_pending(monkeypatch):
    runtime_state = _reset_runtime_state()
    runtime_state["last_price"] = 71.00
    runtime_state["last_atr_value"] = 0.2
    runtime_state["shared_ledger"] = [
        mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_pending_cancel",
            sl=69.0,
            tp=72.0,
        )
    ]

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_refresh_shared_broker_state(symbol, current_price, force_broker_ledger=False):
        return None, [dict(entry) for entry in runtime_state["shared_ledger"]], [], None

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        return 71.00

    async def fake_get_latest_quote_snapshot(symbol):
        return {"bid_price": 71.00, "ask_price": 71.02}

    async def fake_get_watchdog_rule_inputs(symbol, runtime_state):
        return _bearish_rule_inputs()

    async def fake_cancel_lot_broker_protection(lot):
        return {
            "ledger_changed": False,
            "broker_changed": True,
            "error": "protective order cancel still pending at broker",
            "cancel_pending": True,
        }

    async def fail_safe_submit_order(*args, **kwargs):
        raise AssertionError("watchdog should not submit a close while protective cancel is pending")

    async def fake_sleep(_seconds):
        raise _StopLoop()

    async def fail_send_telegram_error(app, context_label, error_text):
        raise AssertionError(f"watchdog loop should not hit error reporting: {context_label} | {error_text}")

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "_refresh_shared_broker_state", fake_refresh_shared_broker_state)
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
    monkeypatch.setattr(trading_engine, "_get_watchdog_rule_inputs", fake_get_watchdog_rule_inputs)
    monkeypatch.setattr(trading_engine, "cancel_lot_broker_protection", fake_cancel_lot_broker_protection)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fail_safe_submit_order)
    monkeypatch.setattr(trading_engine, "send_telegram_error", fail_send_telegram_error)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)
    monkeypatch.setitem(config_manager.bot_state, "verbose", True)

    app = MagicMock(bot=AsyncMock())

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert len(runtime_state["shared_ledger"]) == 1