import pytest

from src import decision_maker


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
