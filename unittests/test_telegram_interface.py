import pytest
from unittest.mock import AsyncMock

from src import config_manager
from src.telegram_interface import (
    MY_ID,
    cmd_help,
    cmd_setwdfreq,
    format_lot_action_message,
)


def test_format_lot_action_includes_expectation():
    lot = {'id': 'L1', 'side': 'BUY'}
    line = format_lot_action_message(
        lot,
        action_label='HOLD',
        pnl_value=1.23,
        pnl_pct=0.45,
        market_price=100.0,
        sl=99.0,
        tp=105.0,
        note='EntryFill: $100.00',
        expectation='Expect retest of VWAP; watching momentum'
    )
    assert 'Expectation:' in line
    assert 'Expect retest of VWAP' in line


@pytest.mark.asyncio
async def test_cmd_help_mentions_watchdog_command():
    message = AsyncMock()
    update = type(
        "DummyUpdate",
        (),
        {
            "effective_user": type("DummyUser", (), {"id": MY_ID})(),
            "message": message,
        },
    )()
    context = type("DummyContext", (), {"args": []})()

    await cmd_help(update, context)

    help_text = message.reply_text.await_args.args[0]
    assert "/wdfreq <milliseconds>" in help_text


@pytest.mark.asyncio
async def test_cmd_setwdfreq_updates_runtime_config(monkeypatch):
    saved_configs = []
    message = AsyncMock()
    update = type(
        "DummyUpdate",
        (),
        {
            "effective_user": type("DummyUser", (), {"id": MY_ID})(),
            "message": message,
        },
    )()
    context = type("DummyContext", (), {"args": ["750"]})()

    async def fake_save_config(config):
        saved_configs.append(dict(config))

    monkeypatch.setattr(config_manager, "save_config", fake_save_config)

    await cmd_setwdfreq(update, context)

    assert config_manager.bot_state["watchdog_frequency_ms"] == 750
    assert saved_configs[-1]["watchdog_frequency_ms"] == 750
    assert "750ms" in message.reply_text.await_args.args[0]
