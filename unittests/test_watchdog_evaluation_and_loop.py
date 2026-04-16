from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src import mt5_trader
from src import config_manager
from src import trading_engine


class _DummyTimeInForce:
    GTC = "GTC"


class _DummyMarketOrderRequest:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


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


def test_watchdog_evaluation_trails_profitable_bullish_lot_after_eight_cents():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_a",
        sl=69.0,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.10,
        0.2,
        rule_inputs={
            "ema_signal": "BULLISH",
            "macd_signal": "BULLISH",
            "macd_hist_slope": 0.1,
            "price_vs_vwap": "ABOVE",
            "price_vs_sma50": "ABOVE",
            "obv_signal": "BULLISH",
            "price_slope": 0.05,
            "di_plus": 20.0,
            "di_minus": 10.0,
        },
    )

    assert result["ledger_changed"] is True
    assert result["updated_lot_ids"] == ["lot_a"]
    assert result["close_candidate_ids"] == []
    assert lot["sl"] == pytest.approx(70.06)


def test_watchdog_evaluation_trails_small_profitable_bullish_lot():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_b_small",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.07,
        0.2,
        rule_inputs={
            "ema_signal": "BULLISH",
            "macd_signal": "BULLISH",
            "macd_hist_slope": 0.1,
            "price_vs_vwap": "ABOVE",
            "price_vs_sma50": "ABOVE",
            "obv_signal": "BULLISH",
            "price_slope": 0.03,
            "di_plus": 18.0,
            "di_minus": 10.0,
        },
    )

    assert result["close_candidate_ids"] == []
    assert result["ledger_changed"] is True
    assert result["updated_lot_ids"] == ["lot_b_small"]
    assert lot["sl"] == pytest.approx(70.03)


def test_watchdog_evaluation_closes_profitable_bearish_lot_after_eight_cents():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_small_profit",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.10,
        0.2,
        rule_inputs={
            "ema_signal": "BEARISH",
            "macd_signal": "BEARISH",
            "macd_hist_slope": -0.1,
            "price_vs_vwap": "BELOW",
            "price_vs_sma50": "BELOW",
            "obv_signal": "BEARISH",
            "price_slope": -0.03,
            "di_plus": 10.0,
            "di_minus": 18.0,
        },
    )

    assert result["close_candidate_ids"] == ["lot_small_profit"]
    assert result["ledger_changed"] is False


def test_watchdog_evaluation_closes_profit_lot_when_trend_is_neutral_and_eight_cents_up():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_small",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.10,
        0.2,
        rule_inputs={
            "ema_signal": "BEARISH",
            "macd_signal": "BULLISH",
            "macd_hist_slope": 0.0,
            "price_vs_vwap": "BELOW",
            "price_vs_sma50": "ABOVE",
            "obv_signal": "NEUTRAL",
            "price_slope": 0.0,
            "di_plus": 10.0,
            "di_minus": 10.0,
        },
    )

    assert result["close_candidate_ids"] == ["lot_small"]
    assert result["ledger_changed"] is False


def test_watchdog_evaluation_keeps_small_non_bull_winner_open():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_small_non_bull",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        70.07,
        0.2,
        rule_inputs={
            "ema_signal": "BEARISH",
            "macd_signal": "BEARISH",
            "macd_hist_slope": -0.1,
            "price_vs_vwap": "BELOW",
            "price_vs_sma50": "BELOW",
            "obv_signal": "BEARISH",
            "price_slope": -0.03,
            "di_plus": 10.0,
            "di_minus": 18.0,
        },
    )

    assert result["close_candidate_ids"] == []
    assert result["ledger_changed"] is False


def test_watchdog_evaluation_keeps_loss_zone_lot_open_until_stop_loss_hits():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_loss",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        69.8,
        0.2,
        rule_inputs={
            "ema_signal": "BEARISH",
            "macd_signal": "BEARISH",
            "macd_hist_slope": -0.1,
            "price_vs_vwap": "BELOW",
            "price_vs_sma50": "BELOW",
            "obv_signal": "BEARISH",
            "price_slope": -0.03,
            "di_plus": 10.0,
            "di_minus": 18.0,
        },
    )

    assert result["close_candidate_ids"] == []
    assert result["ledger_changed"] is False


def test_watchdog_evaluation_closes_loss_zone_lot_when_stop_loss_hits():
    lot = mt5_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_stop",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions(
        [lot],
        69.4,
        0.2,
        rule_inputs={
            "ema_signal": "BEARISH",
            "macd_signal": "BEARISH",
            "macd_hist_slope": -0.1,
            "price_vs_vwap": "BELOW",
            "price_vs_sma50": "BELOW",
            "obv_signal": "BEARISH",
            "price_slope": -0.03,
            "di_plus": 10.0,
            "di_minus": 18.0,
        },
    )

    assert result["close_candidate_ids"] == ["lot_stop"]


@pytest.mark.asyncio
async def test_watchdog_loop_trails_profitable_bullish_lot_and_persists(monkeypatch):
    runtime_state = trading_engine._get_runtime_state()
    runtime_state["shared_ledger"].clear()
    runtime_state["shared_ledger"].append(
        mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_c",
            sl=69.5,
            tp=72.0,
        )
    )
    runtime_state["last_price"] = 70.2
    runtime_state["last_atr_value"] = 0.2
    saved_ledgers = []

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        assert symbol == config_manager.TARGET_SYMBOL
        return 70.2

    async def fake_get_watchdog_rule_inputs(symbol, runtime_state):
        assert symbol == config_manager.TARGET_SYMBOL
        return {
            "ema_signal": "BULLISH",
            "macd_signal": "BULLISH",
            "macd_hist_slope": 0.1,
            "price_vs_vwap": "ABOVE",
            "price_vs_sma50": "ABOVE",
            "obv_signal": "BULLISH",
            "price_slope": 0.02,
            "di_plus": 18.0,
            "di_minus": 10.0,
        }

    async def fake_sync_ledger_broker_protection(ledger, market_price):
        assert market_price == pytest.approx(70.2)
        return {"action_logs": [], "ledger_changed": False, "broker_changed": False}

    async def fake_save_ledger(ledger):
        saved_ledgers.append([dict(entry) for entry in ledger])

    class _StopLoop(BaseException):
        pass

    async def fake_sleep(_seconds):
        raise _StopLoop()

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "_get_watchdog_rule_inputs", fake_get_watchdog_rule_inputs)
    monkeypatch.setattr(trading_engine, "sync_ledger_broker_protection", fake_sync_ledger_broker_protection)
    monkeypatch.setattr(config_manager, "save_ledger", fake_save_ledger)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)

    app = MagicMock(bot=AsyncMock())
    # Ensure verbose messaging is enabled for this test
    monkeypatch.setitem(config_manager.bot_state, "verbose", True)

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert len(runtime_state["shared_ledger"]) == 1
    assert runtime_state["shared_ledger"][0]["sl"] == pytest.approx(70.16)
    assert saved_ledgers[-1][0]["sl"] == pytest.approx(70.16)
    app.bot.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_watchdog_loop_closes_loss_zone_lot_from_stop_loss_without_trend_fetch(monkeypatch):
    runtime_state = trading_engine._get_runtime_state()
    runtime_state["shared_ledger"].clear()
    runtime_state["shared_ledger"].append(
        mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_stop_loop",
            sl=69.5,
            tp=72.0,
        )
    )
    runtime_state["last_price"] = 69.4
    runtime_state["last_atr_value"] = 0.2
    saved_ledgers = []

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        assert symbol == config_manager.TARGET_SYMBOL
        return 69.4

    async def fake_cancel_lot_broker_protection(lot):
        return {"ledger_changed": False, "broker_changed": False, "error": None}

    async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
        assert symbol == config_manager.TARGET_SYMBOL
        assert context == "Watchdog SL Close"
        return {"id": "close-stop", "status": "filled"}

    async def fake_get_order_fill_price(order, fallback_price=None):
        assert order["id"] == "close-stop"
        return 69.4

    async def fake_sync_ledger_broker_protection(ledger, market_price):
        return {"action_logs": [], "ledger_changed": False, "broker_changed": False}

    async def fake_save_ledger(ledger):
        saved_ledgers.append([dict(entry) for entry in ledger])

    class _StopLoop(BaseException):
        pass

    async def fake_sleep(_seconds):
        raise _StopLoop()

    async def fail_watchdog_rule_inputs(symbol, runtime_state):
        raise AssertionError("trend snapshot should not be fetched for a loss-zone stop-loss close")

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "_get_watchdog_rule_inputs", fail_watchdog_rule_inputs)
    monkeypatch.setattr(trading_engine, "cancel_lot_broker_protection", fake_cancel_lot_broker_protection)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)
    monkeypatch.setattr(trading_engine, "get_order_fill_price", fake_get_order_fill_price)
    monkeypatch.setattr(trading_engine, "sync_ledger_broker_protection", fake_sync_ledger_broker_protection)
    monkeypatch.setattr(config_manager, "save_ledger", fake_save_ledger)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)

    app = MagicMock(bot=AsyncMock())
    # Ensure verbose messaging is enabled for this test
    monkeypatch.setitem(config_manager.bot_state, "verbose", True)

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert runtime_state["shared_ledger"] == []
    assert saved_ledgers[-1] == []
    assert app.bot.send_message.await_count == 1


@pytest.mark.asyncio
async def test_watchdog_loop_closes_non_bull_profit_lot_without_telegram_spam(monkeypatch):
    runtime_state = trading_engine._get_runtime_state()
    runtime_state["shared_ledger"].clear()
    runtime_state["shared_ledger"].append(
        mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_d",
            sl=69.0,
            tp=72.0,
        )
    )
    runtime_state["last_price"] = 71.0
    runtime_state["last_atr_value"] = 0.2
    saved_ledgers = []

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        assert symbol == config_manager.TARGET_SYMBOL
        return 71.0

    async def fake_get_watchdog_rule_inputs(symbol, runtime_state):
        assert symbol == config_manager.TARGET_SYMBOL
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

    async def fake_cancel_lot_broker_protection(lot):
        return {"ledger_changed": False, "broker_changed": False, "error": None}

    async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
        assert symbol == config_manager.TARGET_SYMBOL
        assert context == "Watchdog SL Close"
        return {"id": "close-d", "status": "filled"}

    async def fake_get_order_fill_price(order, fallback_price=None):
        assert order["id"] == "close-d"
        return 71.0

    async def fake_sync_ledger_broker_protection(ledger, market_price):
        return {"action_logs": [], "ledger_changed": False, "broker_changed": False}

    async def fake_save_ledger(ledger):
        saved_ledgers.append([dict(entry) for entry in ledger])

    class _StopLoop(BaseException):
        pass

    async def fake_sleep(_seconds):
        raise _StopLoop()

    info_log = MagicMock()

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "_get_watchdog_rule_inputs", fake_get_watchdog_rule_inputs)
    monkeypatch.setattr(trading_engine, "cancel_lot_broker_protection", fake_cancel_lot_broker_protection)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)
    monkeypatch.setattr(trading_engine, "get_order_fill_price", fake_get_order_fill_price)
    monkeypatch.setattr(trading_engine, "sync_ledger_broker_protection", fake_sync_ledger_broker_protection)
    monkeypatch.setattr(config_manager, "save_ledger", fake_save_ledger)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(trading_engine.logger, "info", info_log)

    app = MagicMock(bot=AsyncMock())

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert runtime_state["shared_ledger"] == []
    assert saved_ledgers[-1] == []
    info_log.assert_not_called()
    assert app.bot.send_message.await_count == 1


@pytest.mark.asyncio
async def test_watchdog_loop_defers_close_while_protective_cancel_is_pending(monkeypatch):
    runtime_state = trading_engine._get_runtime_state()
    runtime_state["shared_ledger"].clear()
    runtime_state["shared_ledger"].append(
        mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_pending_cancel",
            sl=69.0,
            tp=72.0,
        )
    )
    runtime_state["last_price"] = 71.0
    runtime_state["last_atr_value"] = 0.2

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        assert symbol == config_manager.TARGET_SYMBOL
        return 71.0

    async def fake_get_watchdog_rule_inputs(symbol, runtime_state):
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

    async def fake_cancel_lot_broker_protection(lot):
        return {
            "ledger_changed": False,
            "broker_changed": True,
            "error": "protective order cancel still pending at broker",
            "cancel_pending": True,
        }

    async def fail_safe_submit_order(*args, **kwargs):
        raise AssertionError("watchdog should not submit a close while protective cancel is pending")

    class _StopLoop(BaseException):
        pass

    async def fake_sleep(_seconds):
        raise _StopLoop()

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "_get_watchdog_rule_inputs", fake_get_watchdog_rule_inputs)
    monkeypatch.setattr(trading_engine, "cancel_lot_broker_protection", fake_cancel_lot_broker_protection)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fail_safe_submit_order)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)

    app = MagicMock(bot=AsyncMock())
    monkeypatch.setitem(config_manager.bot_state, "verbose", True)

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert len(runtime_state["shared_ledger"]) == 1
    app.bot.send_message.assert_not_awaited()
