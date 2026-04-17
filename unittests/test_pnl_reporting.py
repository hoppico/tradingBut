from unittest.mock import AsyncMock, MagicMock

import pytest

from src import decision_maker
from src import mt5_broker
from src import mt5_trader
from src import telegram_interface


def test_get_position_pnl_snapshot_preserves_explicit_broker_profit_for_sell_ticket():
    position = {
        "symbol": "OIL",
        "qty": -1,
        "broker_volume": -1.0,
        "side": "SELL",
        "avg_entry_price": 75.00,
        "current_price": 75.01,
        "cost_basis": 75.00,
        "market_value": 75.01,
        "unrealized_pl": -4.25,
        "unrealized_plpc": (-4.25 / 75.00),
        "ticket": 53820059,
    }

    snapshot = mt5_trader.get_position_pnl_snapshot(position, 75.01)

    assert snapshot is not None
    assert snapshot["unrealized_pl"] == pytest.approx(-4.25)
    assert snapshot["derived_unrealized_pl"] == pytest.approx(-4.25)
    assert snapshot["derived_unrealized_pl_source"] == "BROKER_POSITION"


def test_get_unrealized_pnl_snapshot_prefers_broker_profit_attached_to_lot():
    lot = mt5_trader.build_internal_lot(
        "SELL",
        1,
        75.00,
        lot_id="broker_53820059",
        broker_position_ticket=53820059,
    )
    lot["current_price"] = 75.01
    lot["current_price_source"] = "BROKER_POSITION_CURRENT_PRICE"
    lot["broker_unrealized_pl"] = -4.25
    lot["broker_unrealized_pl_source"] = "BROKER_POSITION"

    snapshot = decision_maker.get_unrealized_pnl_snapshot(lot, 75.01, None)

    assert snapshot["pnl_value"] == pytest.approx(-4.25)
    assert snapshot["pnl_pct"] == pytest.approx((-4.25 / 75.0) * 100.0)
    assert snapshot["source"] == "BROKER_POSITION"


@pytest.mark.asyncio
async def test_cmd_status_reports_broker_profit_value_instead_of_tiny_local_delta(monkeypatch):
    account = MagicMock()
    account.equity = "10000.00"
    mock_client = MagicMock()
    mock_client.get_account.return_value = account
    monkeypatch.setattr(mt5_trader, "trading_client", mock_client)

    lot = mt5_trader.build_internal_lot(
        "SELL",
        1,
        75.00,
        lot_id="broker_53820059",
        sl=75.50,
        tp=74.00,
        broker_position_ticket=53820059,
    )
    lot["current_price"] = 75.01
    lot["current_price_source"] = "BROKER_POSITION_CURRENT_PRICE"
    lot["broker_unrealized_pl"] = -4.25
    lot["broker_unrealized_pl_source"] = "BROKER_POSITION"

    broker_position_snapshot = {
        "current_price": 75.01,
        "current_price_source": "BROKER_POSITION_CURRENT_PRICE",
    }

    monkeypatch.setattr(
        mt5_trader,
        "refresh_broker_state",
        AsyncMock(return_value=(None, [lot], [], broker_position_snapshot)),
    )
    monkeypatch.setattr(
        mt5_trader,
        "get_latest_market_price",
        AsyncMock(return_value=75.01),
    )
    monkeypatch.setattr(
        mt5_broker,
        "get_live_oil_market_snapshot",
        lambda: {"selected_market": "WTI", "broker_symbol": "USOUSD"},
    )

    update = MagicMock()
    update.effective_user.id = telegram_interface.MY_ID
    update.message = MagicMock()
    update.message.reply_text = AsyncMock()
    context = MagicMock()

    await telegram_interface.cmd_status(update, context)

    sent_text = update.message.reply_text.await_args.args[0]
    assert "Per-LOT Unrealized P&amp;L: -4.25 (-5.67%)" in sent_text
    assert "Per-LOT Unrealized P&amp;L: -0.01" not in sent_text
