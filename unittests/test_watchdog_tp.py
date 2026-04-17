import pytest

from src import trading_engine
from src.utilities import coerce_float


def test_watchdog_adjusts_tp_with_profit_lock(monkeypatch):
    # Prepare a simple BUY lot that is profitable vs close_price
    lot = {
        "id": "test1",
        "side": "BUY",
        "entry": 80.0,
        "sl": 0.0,
        "tp": 100.0,
    }
    ledger = [lot]

    # Simulate close-side price and ATR such that atr_multiple >= 1.0
    close_price = 100.0
    atr_value = 10.0

    # Patch get_unrealized_pnl_snapshot to return a positive pnl so profit lock applies
    def fake_unrealized_pnl_snapshot(l, price, broker_position_snapshot=None):
        return {"pnl_value": 20.0}

    monkeypatch.setattr(trading_engine, "get_unrealized_pnl_snapshot", fake_unrealized_pnl_snapshot)

    # Provide rule_inputs that classify the fast tendency as UP
    rule_inputs = {
        "ema_signal": "BULLISH",
        "macd_signal": "BULLISH",
        "macd_hist_slope": 1.0,
        "price_vs_vwap": "ABOVE",
        "price_vs_sma50": "ABOVE",
        "obv_signal": "BULLISH",
        "price_slope": 1.0,
        "di_plus": 1.0,
        "di_minus": 0.0,
    }

    result = trading_engine._evaluate_watchdog_positions(
        ledger,
        current_price=close_price,
        atr_value=atr_value,
        rule_inputs=rule_inputs,
        quote_snapshot=None,
        broker_position_snapshot=None,
    )

    # TP should have been adjusted upwards from 100.0 to at least close_price + buffer
    assert ledger[0]["tp"] > 100.0
    assert str(lot["id"]) in result["updated_lot_ids"]
