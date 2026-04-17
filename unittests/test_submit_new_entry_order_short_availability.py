from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src import trading_engine


class DummyOrderRequest:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


def _patch_trading_engine_broker_helpers(monkeypatch):
    request_module = SimpleNamespace(
        MarketOrderRequest=DummyOrderRequest,
        TakeProfitRequest=DummyOrderRequest,
        StopLossRequest=DummyOrderRequest,
    )
    enum_module = SimpleNamespace(
        OrderSide=SimpleNamespace(BUY='BUY', SELL='SELL'),
        TimeInForce=SimpleNamespace(GTC='GTC'),
        OrderClass=SimpleNamespace(BRACKET='BRACKET'),
    )
    monkeypatch.setattr(trading_engine, '_get_trading_requests_module', lambda: request_module)
    monkeypatch.setattr(trading_engine, '_get_trading_enums_module', lambda: enum_module)


@pytest.mark.asyncio
async def test_submit_new_entry_order_submits_short_when_available(monkeypatch):
    submitted = {}

    async def fake_submit(app, order_request, symbol, price, context=None):
        submitted["side"] = order_request.side
        submitted["symbol"] = symbol
        submitted["price"] = price
        submitted["context"] = context
        return MagicMock(id="short-order")

    _patch_trading_engine_broker_helpers(monkeypatch)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_submit)

    result = await trading_engine._submit_new_entry_order(
        MagicMock(),
        "SELL",
        [],
        70.25,
        "Bearish scorecard.",
        {
            "short_entries_available": True,
            "short_entries_status_reason": "MT5 confirms the active oil symbol can open new short positions.",
        },
        submitted_close_count=0,
        max_positions=3,
    )

    assert result["submitted_short_count"] == 1
    assert result["submitted_buy_count"] == 0
    assert submitted["side"] == "SELL"
    assert submitted["context"] == "New Short Entry"
    assert "NEW SHORT BRACKET ORDER SUBMITTED" in result["action_logs"][0]


@pytest.mark.asyncio
async def test_submit_new_entry_order_uses_scalp_short_context_when_fast_path(monkeypatch):
    submitted = {}

    async def fake_submit(app, order_request, symbol, price, context=None):
        submitted["side"] = order_request.side
        submitted["context"] = context
        return MagicMock(id="short-scalp-order")

    _patch_trading_engine_broker_helpers(monkeypatch)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_submit)

    result = await trading_engine._submit_new_entry_order(
        MagicMock(),
        "SELL",
        [],
        70.25,
        "Bearish volatile scalp.",
        {
            "short_entries_available": True,
            "short_entries_status_reason": "MT5 confirms the active oil symbol can open new short positions.",
        },
        submitted_close_count=0,
        max_positions=3,
        fast_path_trade=True,
    )

    assert result["submitted_short_count"] == 1
    assert submitted["side"] == "SELL"
    assert submitted["context"] == "Scalp Short Entry"
    assert "SCALP SHORT BRACKET ORDER SUBMITTED" in result["action_logs"][0]


@pytest.mark.asyncio
async def test_submit_new_entry_order_skips_short_when_unavailable(monkeypatch):
    fake_submit = AsyncMock()

    _patch_trading_engine_broker_helpers(monkeypatch)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_submit)

    result = await trading_engine._submit_new_entry_order(
        MagicMock(),
        "SELL",
        [],
        70.25,
        "Bearish scorecard.",
        {
            "short_entries_available": False,
            "short_entries_status_reason": "MT5 reports the active oil symbol is not currently available for new short positions.",
        },
        submitted_close_count=0,
        max_positions=3,
    )

    assert result["submitted_short_count"] == 0
    assert result["submission_blocked"] is False
    assert result["action_logs"] == [
        "⏭ SELL skipped: MT5 reports the active oil symbol is not currently available for new short positions."
    ]
    fake_submit.assert_not_awaited()
