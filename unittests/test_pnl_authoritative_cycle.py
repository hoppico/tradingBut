from src.decision_maker import validate_position_pnl_alignment


def test_pnl_authoritative_cycle_skips_check():
    ledger = [
        {"id": "lot1", "side": "BUY", "qty": 1, "entry_fill_price": 100.0, "entry": 100.0}
    ]
    current_price = 100.0
    broker_snapshot = {
        "derived_unrealized_pl": 0.0,
        "current_price": 100.0,
        "current_price_source": "BROKER_POSITION_CURRENT_PRICE",
        "authoritative_cycle": True,
    }
    result = validate_position_pnl_alignment(ledger, current_price, broker_snapshot)
    assert result["checked"] is False
    assert result["is_valid"] is True
    assert result["message"] is None
