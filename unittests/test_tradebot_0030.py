import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

importlib.import_module("alpaca.trading.requests")
importlib.import_module("alpaca.trading.enums")

from src import alpaca_trader
from src import config_manager
from src import trading_engine


class _DummyTimeInForce:
    GTC = "GTC"


class _DummyMarketOrderRequest:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


@pytest.fixture(autouse=True)
def _patch_alpaca_order_helpers(monkeypatch):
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


def test_watchdog_evaluation_tightens_profitable_long_stop():
    lot = alpaca_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_a",
        sl=69.0,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions([lot], 71.0, 0.2)

    assert result["ledger_changed"] is True
    assert result["updated_lot_ids"] == ["lot_a"]
    assert result["close_candidate_ids"] == []
    assert lot["sl"] > 70.0


def test_watchdog_evaluation_marks_stop_breach_for_close():
    lot = alpaca_trader.build_internal_lot(
        "BUY",
        1,
        70.0,
        lot_id="lot_b",
        sl=69.5,
        tp=72.0,
    )

    result = trading_engine._evaluate_watchdog_positions([lot], 69.4, 0.2)

    assert "lot_b" in result["close_candidate_ids"]


@pytest.mark.asyncio
async def test_watchdog_loop_closes_stopped_lot_and_persists(monkeypatch):
    runtime_state = trading_engine._get_runtime_state()
    runtime_state["shared_ledger"].clear()
    runtime_state["shared_ledger"].append(
        alpaca_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_c",
            sl=69.5,
            tp=72.0,
        )
    )
    runtime_state["last_price"] = 69.0
    runtime_state["last_atr_value"] = 0.2
    saved_ledgers = []

    class _DummyTradingClient:
        def get_clock(self):
            return SimpleNamespace(is_open=True)

    async def fake_get_latest_market_price(symbol, fallback_price=0.0):
        assert symbol == config_manager.TARGET_SYMBOL
        return 69.0

    async def fake_cancel_lot_broker_protection(lot):
        return {"ledger_changed": False, "broker_changed": False, "error": None}

    async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
        assert symbol == config_manager.TARGET_SYMBOL
        assert context == "Watchdog SL Close"
        assert getattr(order_request, "qty", None) == 1
        return {"id": "close-1", "status": "filled"}

    async def fake_get_order_fill_price(order, fallback_price=None):
        assert order["id"] == "close-1"
        return 69.0

    async def fake_sync_ledger_broker_protection(ledger, market_price):
        return {"action_logs": [], "ledger_changed": False, "broker_changed": False}

    async def fake_save_ledger(ledger):
        saved_ledgers.append([dict(entry) for entry in ledger])

    class _StopLoop(BaseException):
        pass

    async def fake_sleep(_seconds):
        raise _StopLoop()

    monkeypatch.setattr(trading_engine, "trading_client", _DummyTradingClient())
    monkeypatch.setattr(trading_engine, "get_latest_market_price", fake_get_latest_market_price)
    monkeypatch.setattr(trading_engine, "cancel_lot_broker_protection", fake_cancel_lot_broker_protection)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)
    monkeypatch.setattr(trading_engine, "get_order_fill_price", fake_get_order_fill_price)
    monkeypatch.setattr(trading_engine, "sync_ledger_broker_protection", fake_sync_ledger_broker_protection)
    monkeypatch.setattr(config_manager, "save_ledger", fake_save_ledger)
    monkeypatch.setattr(trading_engine.asyncio, "sleep", fake_sleep)

    app = MagicMock(bot=AsyncMock())

    with pytest.raises(_StopLoop):
        await trading_engine.watchdog_loop(app)

    assert runtime_state["shared_ledger"] == []
    assert saved_ledgers[-1] == []
    assert app.bot.send_message.await_count == 1
