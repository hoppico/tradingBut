import pytest

from src.telegram_interface import format_lot_action_message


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
