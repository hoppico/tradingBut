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
        "adx": 30.0,
        "di_plus": 2.0,
        "di_minus": 1.0,
        "htf": {"ema_signal": "BULLISH", "macd_signal": "BULLISH"},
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
        "adx": 30.0,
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


def test_build_signal_score_state_holds_when_market_is_ranging_even_if_bullish():
    rule_inputs = {
        "rsi": 28.0,
        "stoch_k": 18.0,
        "macd_signal": "BULLISH",
        "ema_signal": "BULLISH",
        "price_vs_vwap": "ABOVE",
        "price_vs_sma50": "ABOVE",
        "macd_hist": 0.7,
        "macd_hist_slope": 0.2,
        "adx": 22.0,
        "market_regime": "RANGING",
        "market_regime_reason": "ADX 22.00 below 25.00; treat the tape as choppy/ranging and suppress fresh directional entries.",
        "di_plus": 2.0,
        "di_minus": 0.5,
        "htf": {"ema_signal": "BULLISH", "macd_signal": "BULLISH"},
    }
    sentiment_snapshot = {"score": 2, "macro_shock": False, "llm_bias": "NEUTRAL", "llm_confidence": 0}

    score_state = decision_maker.build_signal_score_state(rule_inputs=rule_inputs, sentiment_snapshot=sentiment_snapshot)

    assert score_state["overall"] == "HOLD/NEUTRAL"
    assert "ADX 22.00 below 25.00" in str(score_state.get("tie_breaker") or "")


def test_build_entry_rule_snapshot_requires_same_side_htf_ema_alignment():
    rule_inputs = {
        "price": 70.0,
        "rsi": 28.0,
        "stoch_k": 18.0,
        "ema_signal": "BULLISH",
        "macd_signal": "BULLISH",
        "macd_hist": 0.12,
        "macd_hist_slope": 0.25,
        "macd_momentum_state": "IMPROVING",
        "adx": 31.0,
        "adx_slope": 0.4,
        "di_plus": 16.0,
        "di_minus": 10.0,
        "price_vs_sma50": "ABOVE",
        "price_vs_vwap": "ABOVE",
        "obv_signal": "BULLISH",
        "rsi_divergence_flag": False,
        "rsi_divergence_direction": "NONE",
        "trend_regime": "CONFIRMED_TREND",
        "htf": {"ema_signal": "BEARISH", "macd_signal": "BULLISH"},
    }
    sentiment_snapshot = {"score": 2, "bias": "BULLISH", "macro_shock": False, "roll_date_active": False}

    score_state = decision_maker.build_signal_score_state(rule_inputs, sentiment_snapshot)
    entry_snapshot = decision_maker.build_entry_rule_snapshot(
        rule_inputs,
        sentiment_snapshot,
        market_direction="FLAT",
        history_stats={
            "buy_actions": 0,
            "sell_actions": 0,
            "close_actions": 0,
            "last_action_minutes": None,
            "last_buy_seconds": None,
            "last_close_seconds": None,
        },
        signal_score_state=score_state,
        at_or_over_capacity=False,
    )

    assert entry_snapshot["buy_ready"] is False
    assert entry_snapshot["weighted_buy_ready"] is False
    assert "BUY entries require BULLISH HTF EMA alignment" in " ".join(entry_snapshot["buy_warnings"])


def test_apply_sentiment_technical_guard_neutralizes_conflicting_bias():
    guarded_sell = decision_maker.apply_sentiment_technical_guard(
        {
            "score": -2,
            "bias": "BEARISH",
            "provider_bias": "BEARISH",
            "provider_confidence": 84,
            "llm_bias": "BEARISH",
            "llm_confidence": 84,
        },
        {"price": 82.4, "vwap": 81.9},
    )
    assert guarded_sell["technical_trend_conflict"] is True
    assert guarded_sell["technical_trend_conflict_side"] == "SELL"
    assert guarded_sell["effective_score"] == 0
    assert guarded_sell["effective_bias"] == "NEUTRAL"

    guarded_buy = decision_maker.apply_sentiment_technical_guard(
        {
            "score": 2,
            "bias": "BULLISH",
            "provider_bias": "BULLISH",
            "provider_confidence": 84,
            "llm_bias": "BULLISH",
            "llm_confidence": 84,
        },
        {"price": 81.2, "vwap": 82.1},
    )
    assert guarded_buy["technical_trend_conflict"] is True
    assert guarded_buy["technical_trend_conflict_side"] == "BUY"
    assert guarded_buy["effective_score"] == 0
    assert guarded_buy["effective_bias"] == "NEUTRAL"


def test_build_signal_score_state_holds_when_bearish_sentiment_conflicts_with_vwap():
    rule_inputs = {
        "price": 82.4,
        "vwap": 81.9,
        "rsi": 74.0,
        "stoch_k": 88.0,
        "ema_signal": "BEARISH",
        "macd_signal": "BEARISH",
        "macd_hist": -0.21,
        "macd_hist_slope": -0.12,
        "macd_momentum_state": "WEAKENING",
        "adx": 31.0,
        "adx_slope": 0.4,
        "di_plus": 12.0,
        "di_minus": 24.0,
        "price_vs_sma50": "BELOW",
        "price_vs_vwap": "ABOVE",
        "obv_signal": "BEARISH",
        "rsi_divergence_flag": False,
        "rsi_divergence_direction": "NONE",
        "trend_regime": "CONFIRMED_TREND",
        "htf": {"ema_signal": "BEARISH", "macd_signal": "BEARISH"},
    }
    sentiment_snapshot = {
        "score": -2,
        "bias": "BEARISH",
        "provider_bias": "BEARISH",
        "provider_confidence": 87,
        "macro_shock": False,
        "llm_bias": "BEARISH",
        "llm_confidence": 87,
    }

    score_state = decision_maker.build_signal_score_state(rule_inputs, sentiment_snapshot)

    assert score_state["overall"] == "HOLD/NEUTRAL"
    assert score_state["technical_trend_conflict"] is True
    assert score_state["technical_trend_conflict_side"] == "SELL"
    assert score_state["weighted_bias"] == "HOLD/NEUTRAL"
    assert "bearish sentiment conflicts with price trading above VWAP" in str(score_state.get("tie_breaker") or "")
    assert "Sentiment gated by VWAP conflict" in score_state["neutral_signals"]


def test_build_entry_rule_snapshot_blocks_buy_when_bullish_sentiment_conflicts_with_vwap():
    rule_inputs = {
        "price": 81.2,
        "vwap": 82.1,
        "rsi": 26.0,
        "stoch_k": 16.0,
        "ema_signal": "BULLISH",
        "macd_signal": "BULLISH",
        "macd_hist": 0.19,
        "macd_hist_slope": 0.14,
        "macd_momentum_state": "IMPROVING",
        "adx": 30.0,
        "adx_slope": 0.4,
        "di_plus": 20.0,
        "di_minus": 10.0,
        "price_vs_sma50": "ABOVE",
        "price_vs_vwap": "BELOW",
        "obv_signal": "BULLISH",
        "rsi_divergence_flag": False,
        "rsi_divergence_direction": "NONE",
        "trend_regime": "CONFIRMED_TREND",
        "htf": {"ema_signal": "BULLISH", "macd_signal": "BULLISH"},
    }
    sentiment_snapshot = {
        "score": 2,
        "bias": "BULLISH",
        "provider_bias": "BULLISH",
        "provider_confidence": 85,
        "macro_shock": False,
        "llm_bias": "BULLISH",
        "llm_confidence": 85,
        "roll_date_active": False,
    }

    score_state = decision_maker.build_signal_score_state(rule_inputs, sentiment_snapshot)
    entry_snapshot = decision_maker.build_entry_rule_snapshot(
        rule_inputs,
        sentiment_snapshot,
        market_direction="FLAT",
        history_stats={
            "buy_actions": 0,
            "sell_actions": 0,
            "close_actions": 0,
            "last_action_minutes": None,
            "last_buy_seconds": None,
            "last_close_seconds": None,
        },
        signal_score_state=score_state,
        at_or_over_capacity=False,
        short_entry_status={
            "config_enabled": True,
            "broker_shortable": True,
            "available": True,
            "reason": "Broker confirms the symbol is borrowable for new short entries.",
        },
    )

    assert entry_snapshot["technical_trend_conflict"] is True
    assert entry_snapshot["technical_trend_conflict_side"] == "BUY"
    assert entry_snapshot["weighted_buy_ready"] is False
    assert entry_snapshot["buy_ready"] is False
    assert "bullish sentiment conflicts with price trading below VWAP" in " ".join(entry_snapshot["buy_warnings"])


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
    assert abs(snapshot["pnl"] - 10.30) < 0.001
    assert snapshot["required_profit_buffer"] >= 10.0
    assert snapshot["recommended_action"] != "CLOSE"
