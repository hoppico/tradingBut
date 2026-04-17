from src.decision_maker import evaluate_lot_management_snapshot


def test_tp_guard_blocks_close_when_tp_yields_loss():
    lot = {
        "id": "test_loss_tp",
        "side": "BUY",
        "qty": 1,
        "entry": 100.0,
        "entry_fill_price": 100.0,
        "sl": 95.0,
        "tp": 99.0,  # TP below entry -> would realise a loss
    }
    current_price = 100.5
    rule_inputs = {"atr": 1.0, "adx": 10.0, "macd_signal": "NEUTRAL", "macd_hist_slope": 0.0}
    signal_score_state = {"overall": "HOLD/NEUTRAL"}

    snapshot = evaluate_lot_management_snapshot(lot, current_price, rule_inputs, signal_score_state)
    assert snapshot["recommended_action"] != "CLOSE"
    # Reason should reference profit/TP guard behavior; accept any profit-related phrasing
    assert "profit" in snapshot["recommended_reason"].lower()
