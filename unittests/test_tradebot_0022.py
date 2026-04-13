from unittest.mock import AsyncMock, MagicMock

import pytest

from src import trading_engine


class DummyOrderRequest:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


@pytest.mark.asyncio
async def test_submit_new_entry_order_submits_short_when_available(monkeypatch):
    submitted = {}

    async def fake_submit(app, order_request, symbol, price, context=None):
        submitted["side"] = order_request.side
        submitted["symbol"] = symbol
        submitted["price"] = price
        submitted["context"] = context
        return MagicMock(id="short-order")

    monkeypatch.setattr(trading_engine, "MarketOrderRequest", DummyOrderRequest)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_submit)

    result = await trading_engine._submit_new_entry_order(
        MagicMock(),
        "SELL",
        [],
        70.25,
        "Bearish scorecard.",
        {
            "short_entries_available": True,
            "short_entries_status_reason": "Broker confirms the symbol is borrowable for new short entries.",
        },
        submitted_close_count=0,
        max_positions=3,
    )

    assert result["submitted_short_count"] == 1
    assert result["submitted_buy_count"] == 0
    assert submitted["side"] == trading_engine.OrderSide.SELL
    assert submitted["context"] == "New Short Entry"
    assert "NEW SHORT ORDER SUBMITTED" in result["action_logs"][0]


@pytest.mark.asyncio
async def test_submit_new_entry_order_skips_short_when_unavailable(monkeypatch):
    fake_submit = AsyncMock()

    monkeypatch.setattr(trading_engine, "MarketOrderRequest", DummyOrderRequest)
    monkeypatch.setattr(trading_engine, "safe_submit_order", fake_submit)

    result = await trading_engine._submit_new_entry_order(
        MagicMock(),
        "SELL",
        [],
        70.25,
        "Bearish scorecard.",
        {
            "short_entries_available": False,
            "short_entries_status_reason": "Broker reports the symbol is not borrowable for new short entries.",
        },
        submitted_close_count=0,
        max_positions=3,
    )

    assert result["submitted_short_count"] == 0
    assert result["submission_blocked"] is False
    assert result["action_logs"] == [
        "⏭ SELL skipped: Broker reports the symbol is not borrowable for new short entries."
    ]
    fake_submit.assert_not_awaited()