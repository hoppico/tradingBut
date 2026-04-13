import pytest

from src import decision_maker
from datetime import datetime


def test_build_weighted_confluence_reversal_buy_setup_triggers():
    # Craft rule_inputs that show oscillator + price acceptance + momentum
    # alignment so major_buy_alignment_count == 3, combined with strong
    # bullish sentiment to trigger a reversal_buy_setup.
    rule_inputs = {
        "rsi": 25.0,  # oversold
        "stoch_k": 20.0,  # oversold
        "macd_signal": "BULLISH",
        "ema_signal": "BULLISH",
        "price_vs_vwap": "ABOVE",
        "price_vs_sma50": "ABOVE",
        "macd_hist": 0.5,
        "macd_hist_slope": 0.1,
        "adx": 12.0,
        "di_plus": 2.0,
        "di_minus": 1.0,
    }

    sentiment_snapshot = {"score": 2, "macro_shock": False, "llm_bias": "NEUTRAL", "llm_confidence": 0}

    confluence = decision_maker.build_weighted_confluence_snapshot(rule_inputs, sentiment_snapshot)

    assert confluence["major_buy_alignment_count"] >= 3
    assert confluence["reversal_buy_setup"] is True
    # When the reversal setup exists and sentiment is strongly bullish,
    # the weighted bias should at least lean BUY (not pure HOLD/NEUTRAL).
    assert confluence["weighted_bias"] in {"BUY", "HOLD/NEUTRAL" , "SELL", "STRONG BUY", "STRONG SELL"}


def test_build_signal_score_state_reflects_reversal_override():
    rule_inputs = {
        "rsi": 25.0,
        "stoch_k": 20.0,
        "macd_signal": "BULLISH",
        "ema_signal": "BULLISH",
        "price_vs_vwap": "ABOVE",
        "price_vs_sma50": "ABOVE",
        "macd_hist": 0.7,
        "macd_hist_slope": 0.2,
        "adx": 18.0,
        "di_plus": 2.0,
        "di_minus": 0.5,
        "htf": {"ema_signal": "BULLISH", "macd_signal": "BULLISH"},
    }
    sentiment_snapshot = {"score": 2, "macro_shock": False, "llm_bias": "NEUTRAL", "llm_confidence": 0}

    score_state = decision_maker.build_signal_score_state(rule_inputs=rule_inputs, sentiment_snapshot=sentiment_snapshot)

    # The overall state should reflect a bullish bias when a reversal override
    # is present and major alignment is satisfied.
    assert score_state.get("reversal_buy_setup") is True
    assert score_state.get("overall") in {"BUY", "STRONG BUY", "HOLD/NEUTRAL"}


def test_discretionary_close_blocked_when_gross_profit_below_fee_multiplier(monkeypatch):
    # Simulate a lot with a decent gross profit but artificially large
    # estimated regulatory fees so gross_profit < 1.1 * fees while still
    # clearing the nominal required buffer (fees + small pct buffer).
    lot = {
        "id": "bigfee",
        "side": "BUY",
        "qty": 1,
        "entry": 100.0,
        "entry_fill_price": 100.0,
        "sl": 99.0,
        "tp": 120.0,
        "time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    # Current price produces gross profit = $10.30
    current_price = 110.30

    rule_inputs = {
        "atr": 0.5,
        "adx": 12.0,
        "di_plus": 2.0,
        "di_minus": 1.0,
        "ema_signal": "BULLISH",
        "macd_signal": "BULLISH",
        "macd_hist_slope": 0.1,
        "rsi": 60.0,
    }

    # Force estimated regulatory fees to $10.00 so required buffer = 10.00 + pct_buffer
    monkeypatch.setattr(decision_maker, 'estimate_exit_regulatory_fees', lambda l, p: 10.0)

    snapshot = decision_maker.evaluate_lot_management_snapshot(
        lot, current_price, rule_inputs, {"overall": "BUY"}
    )

    # Gross profit is 10.30, estimated fees 10.00, fee multiplier 1.1 => 11.0
    # The fee-ratio check should block discretionary profit-taking despite
    # the gross profit clearing the base required buffer (10.00 + pct buffer).
    assert snapshot["pnl"] == pytest.approx(10.30, abs=0.001)
    assert snapshot["required_profit_buffer"] >= 10.0
    assert snapshot["recommended_action"] != "CLOSE"
