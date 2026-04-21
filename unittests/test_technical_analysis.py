"""
Tests for mathematical / technical-analysis helpers:
  compute_vwap_value, compute_technical_signals, build_market_rule_inputs,
  compute_higher_tf_context, coerce_float, extract_atr_value,
  get_adjusted_risk_buffers, get_default_risk_levels, normalize_risk_levels.
"""
import math
import numpy as np
import pandas as pd
import pytest

from src import utilities
from src import technical_analysis
from src import decision_maker


# ---------------------------------------------------------------------------
# helpers to build realistic OHLCV DataFrames
# ---------------------------------------------------------------------------

def _make_ohlcv(n=200, base=70.0, spread=0.5, tz="America/New_York"):
    """Return an OHLCV DataFrame with *n* 1-minute bars."""
    rng = np.random.default_rng(42)
    closes = base + np.cumsum(rng.normal(0, 0.05, n))
    highs = closes + rng.uniform(0.01, spread, n)
    lows = closes - rng.uniform(0.01, spread, n)
    opens = closes + rng.normal(0, 0.02, n)
    volumes = rng.integers(1000, 50000, n).astype(float)

    idx = pd.date_range("2026-04-08 09:30", periods=n, freq="1min", tz=tz)
    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=idx,
    )
    return df


# ===================================================================
# coerce_float
# ===================================================================

class TestCoerceFloat:
    def test_valid_int(self):
        assert utilities.coerce_float(42, 0.0) == 42.0

    def test_valid_float_string(self):
        assert utilities.coerce_float("3.14", 0.0) == pytest.approx(3.14)

    def test_nan_returns_fallback(self):
        assert utilities.coerce_float(float("nan"), -1.0) == -1.0

    def test_inf_returns_fallback(self):
        assert utilities.coerce_float(float("inf"), 5.0) == 5.0

    def test_none_returns_fallback(self):
        assert utilities.coerce_float(None, 99.0) == 99.0

    def test_garbage_string_returns_fallback(self):
        assert utilities.coerce_float("abc", 7.0) == 7.0

    def test_negative_infinity(self):
        assert utilities.coerce_float(float("-inf"), 0.0) == 0.0

    def test_empty_string(self):
        assert utilities.coerce_float("", 0.0) == 0.0


# ===================================================================
# compute_vwap_value
# ===================================================================

class TestComputeVwapValue:
    def test_returns_positive_float_for_valid_df(self):
        df = _make_ohlcv(100)
        vwap = technical_analysis.compute_vwap_value(df)
        assert vwap is not None
        assert vwap > 0

    def test_none_when_no_volume_column(self):
        df = _make_ohlcv(100).drop(columns=["volume"])
        assert technical_analysis.compute_vwap_value(df) is None

    def test_none_when_df_is_none(self):
        assert technical_analysis.compute_vwap_value(None) is None

    def test_works_with_utc_index(self):
        df = _make_ohlcv(100, tz="UTC")
        vwap = technical_analysis.compute_vwap_value(df)
        assert vwap is not None
        assert vwap > 0

    def test_works_without_timezone(self):
        df = _make_ohlcv(100, tz=None)
        vwap = technical_analysis.compute_vwap_value(df)
        # tz-naive still valid for pandas_ta VWAP
        assert vwap is None or vwap > 0

    def test_returns_none_for_empty_df(self):
        df = _make_ohlcv(0)
        assert technical_analysis.compute_vwap_value(df) is None


# ===================================================================
# compute_technical_signals
# ===================================================================

class TestComputeTechnicalSignals:
    def test_full_summary_with_enough_bars(self):
        df = _make_ohlcv(200)
        result = technical_analysis.compute_technical_signals(df)
        assert isinstance(result, str)
        assert "RSI" in result
        assert "MACD" in result
        assert "ADX" in result
        assert "Bollinger" in result
        assert "VWAP" in result

    def test_insufficient_bars_message(self):
        df = _make_ohlcv(10)
        result = technical_analysis.compute_technical_signals(df)
        assert "Not enough data" in result

    def test_none_df(self):
        result = technical_analysis.compute_technical_signals(None)
        assert "Not enough data" in result

    def test_rsi_value_in_range(self):
        df = _make_ohlcv(200)
        result = technical_analysis.compute_technical_signals(df)
        # Extract RSI from output
        import re
        m = re.search(r"RSI \(14\): ([0-9.]+)", result)
        assert m is not None
        rsi = float(m.group(1))
        assert 0 <= rsi <= 100


class TestIndicatorClassifiers:
    @pytest.mark.parametrize(
        ("rsi_value", "expected_state"),
        [
            (30.0, "OVERSOLD"),
            (33.0, "BEARISH"),
            (50.0, "NEUTRAL"),
            (58.0, "BULLISH"),
            (70.0, "OVERBOUGHT"),
        ],
    )
    def test_classify_rsi_state(self, rsi_value, expected_state):
        assert technical_analysis.classify_rsi_state(rsi_value) == expected_state

    @pytest.mark.parametrize(
        ("stochastic_value", "expected_state"),
        [
            (20.0, "OVERSOLD"),
            (50.0, "NEUTRAL"),
            (80.0, "OVERBOUGHT"),
        ],
    )
    def test_classify_stochastic_state(self, stochastic_value, expected_state):
        assert technical_analysis.classify_stochastic_state(stochastic_value) == expected_state


# ===================================================================
# build_market_rule_inputs
# ===================================================================

class TestBuildMarketRuleInputs:
    def test_returns_dict_with_required_keys(self):
        df = _make_ohlcv(200)
        result = technical_analysis.build_market_rule_inputs(df)
        assert result is not None
        for key in [
            "price", "rsi", "ema9", "ema21", "macd", "atr",
            "adx", "di_plus", "di_minus", "stoch_k", "stoch_d",
            "ema_signal", "macd_signal", "trend_regime",
            "vwap", "obv_slope", "obv_signal",
            "atr_avg", "atr_ratio",
            "bollinger_lower", "bollinger_mid", "bollinger_upper",
            "bb_width", "bb_width_avg", "bb_width_slope", "bb_width_ratio",
            "volume", "volume_avg", "volume_ratio",
            "market_regime", "market_regime_reason",
            "price_touches_lower_band", "price_touches_upper_band",
        ]:
            assert key in result, f"Missing key: {key}"

    def test_rsi_within_bounds(self):
        df = _make_ohlcv(200)
        result = technical_analysis.build_market_rule_inputs(df)
        assert 0 <= result["rsi"] <= 100

    def test_trend_regime_values(self):
        df = _make_ohlcv(200)
        result = technical_analysis.build_market_rule_inputs(df)
        assert result["trend_regime"] in {"NO_TREND", "EMERGING_TREND", "CONFIRMED_TREND"}

    def test_ema_signal_values(self):
        df = _make_ohlcv(200)
        result = technical_analysis.build_market_rule_inputs(df)
        assert result["ema_signal"] in {"BULLISH", "BEARISH", "NEUTRAL"}

    def test_returns_none_for_insufficient_bars(self):
        df = _make_ohlcv(10)
        assert technical_analysis.build_market_rule_inputs(df) is None

    def test_returns_none_for_none(self):
        assert technical_analysis.build_market_rule_inputs(None) is None

    def test_exposes_shared_indicator_states(self):
        df = _make_ohlcv(200)
        result = technical_analysis.build_market_rule_inputs(df)
        assert result["rsi_state"] == technical_analysis.classify_rsi_state(result["rsi"])
        assert result["stochastic_state"] == technical_analysis.classify_stochastic_state(result["stoch_k"])
        assert result["ranging_filter_active"] == (
            result["market_regime"] == technical_analysis.MARKET_REGIME_RANGING
        )


class TestDetectMarketRegime:
    def test_flags_ranging_when_adx_is_below_confirmed_threshold(self):
        result = technical_analysis.detect_market_regime({
            "atr": 1.4,
            "atr_avg": 1.0,
            "bb_width": 1.8,
            "bb_width_avg": 1.0,
            "bb_width_slope": 0.2,
            "volume": 2500.0,
            "volume_avg": 1000.0,
            "adx": 21.0,
        })

        assert result["market_regime"] == technical_analysis.MARKET_REGIME_RANGING
        assert "ADX 21.00 below 25.00" in result["reason"]

    def test_flags_volatile_when_atr_bbw_and_volume_spike_together(self):
        result = technical_analysis.detect_market_regime({
            "atr": 1.8,
            "atr_avg": 1.0,
            "bb_width": 2.1,
            "bb_width_avg": 1.0,
            "bb_width_slope": 0.25,
            "volume": 3200.0,
            "volume_avg": 1000.0,
            "adx": 30.0,
        })

        assert result["market_regime"] == technical_analysis.MARKET_REGIME_VOLATILE
        assert result["atr_ratio"] == pytest.approx(1.8)
        assert result["bb_width_ratio"] == pytest.approx(2.1)
        assert result["volume_ratio"] == pytest.approx(3.2)
        assert "ATR" in result["reason"]
        assert "BBW" in result["reason"]

    def test_stays_normal_without_volatility_breakout(self):
        result = technical_analysis.detect_market_regime({
            "atr": 1.05,
            "atr_avg": 1.0,
            "bb_width": 1.02,
            "bb_width_avg": 1.0,
            "bb_width_slope": -0.05,
            "volume": 1050.0,
            "volume_avg": 1000.0,
            "adx": 30.0,
        })

        assert result["market_regime"] == technical_analysis.MARKET_REGIME_NORMAL
        assert "normal ranges" in result["reason"]


# ===================================================================
# compute_higher_tf_context
# ===================================================================

class TestComputeHigherTfContext:
    def test_returns_dict_with_required_keys(self):
        df = _make_ohlcv(100, base=70.0)
        result = technical_analysis.compute_higher_tf_context(df)
        assert result is not None
        for key in ["rsi", "ema_signal", "macd_signal", "adx", "trend_regime"]:
            assert key in result

    def test_returns_none_for_short_df(self):
        df = _make_ohlcv(10)
        assert technical_analysis.compute_higher_tf_context(df) is None

    def test_returns_none_for_none(self):
        assert technical_analysis.compute_higher_tf_context(None) is None


# ===================================================================
# extract_atr_value
# ===================================================================

class TestExtractAtrValue:
    def test_extracts_from_valid_string(self):
        summary = "- Volatility (ATR 14): $0.1234"
        assert decision_maker.extract_atr_value(summary) == pytest.approx(0.1234)

    def test_returns_none_for_no_match(self):
        assert decision_maker.extract_atr_value("no ATR here") is None

    def test_returns_none_for_none(self):
        assert decision_maker.extract_atr_value(None) is None

    def test_integer_atr(self):
        summary = "- Volatility (ATR 14): $5"
        assert decision_maker.extract_atr_value(summary) == pytest.approx(5.0)


# ===================================================================
# get_adjusted_risk_buffers
# ===================================================================

class TestGetAdjustedRiskBuffers:
    def test_uses_atr_when_available(self):
        risk, reward = decision_maker.get_adjusted_risk_buffers(100.0, 0.5)
        assert risk == pytest.approx(1.0)  # 2x ATR
        assert reward == pytest.approx(1.5)  # 1.5x risk

    def test_fallback_when_no_atr(self):
        risk, reward = decision_maker.get_adjusted_risk_buffers(100.0, 0.0)
        assert risk == pytest.approx(0.8)  # 0.008 * 100
        assert reward == pytest.approx(1.2)

    def test_roll_date_reduces_buffers(self):
        risk, reward = decision_maker.get_adjusted_risk_buffers(100.0, 0.5, roll_date_active=True)
        assert risk == pytest.approx(0.8)  # 1.0 * 0.8
        assert reward == pytest.approx(1.2)

    def test_zero_price(self):
        risk, reward = decision_maker.get_adjusted_risk_buffers(0.0, 0.5)
        assert risk == 0.0
        assert reward == 0.0


# ===================================================================
# get_default_risk_levels
# ===================================================================

class TestGetDefaultRiskLevels:
    def test_buy_side(self):
        sl, tp = decision_maker.get_default_risk_levels(100.0, 0.5, side="BUY")
        assert sl < 100.0
        assert tp > 100.0

    def test_sell_side(self):
        sl, tp = decision_maker.get_default_risk_levels(100.0, 0.5, side="SELL")
        assert sl > 100.0  # SL above for short
        assert tp < 100.0  # TP below for short

    def test_zero_price(self):
        sl, tp = decision_maker.get_default_risk_levels(0.0, 0.5)
        assert sl == 0.0
        assert tp == 0.0


# ===================================================================
# normalize_risk_levels
# ===================================================================

class TestNormalizeRiskLevels:
    def test_valid_buy_levels_pass_through(self):
        # sl < price, tp > price, tp > sl → should be kept
        sl, tp = decision_maker.normalize_risk_levels(99.0, 102.0, 100.0, 0.5, side="BUY")
        assert sl == pytest.approx(99.0, abs=0.01)
        assert tp == pytest.approx(102.0, abs=0.01)

    def test_invalid_buy_sl_replaced_with_default(self):
        # sl > price → invalid for BUY, should get default
        sl, tp = decision_maker.normalize_risk_levels(101.0, 102.0, 100.0, 0.5, side="BUY")
        assert sl < 100.0  # default should be below price

    def test_invalid_sell_levels_replaced(self):
        # sl < price → invalid for SELL
        sl, tp = decision_maker.normalize_risk_levels(99.0, 98.0, 100.0, 0.5, side="SELL")
        assert sl > 100.0  # default for sell SL is above price

    def test_zero_sl_gets_default(self):
        sl, tp = decision_maker.normalize_risk_levels(0.0, 102.0, 100.0, 0.5, side="BUY")
        assert sl > 0

        def test_inverted_sl_tp_gets_defaults(self):
            # tp <= sl for BUY -> both get replaced
            sl, tp = decision_maker.normalize_risk_levels(99.5, 99.0, 100.0, 0.5, side="BUY")
            assert sl < 100.0
            assert tp > 100.0
            assert tp > sl


class TestExecuteScalpStrategy:
    def test_buys_when_volatile_oversold_band_touch_and_spread_is_tight(self):
        payload = decision_maker.execute_scalp_strategy(
            rule_inputs={
                "market_regime": technical_analysis.MARKET_REGIME_VOLATILE,
                "market_regime_reason": "ATR and BBW breakout",
                "price": 70.00,
                "atr": 0.40,
                "rsi": 28.5,
                "bollinger_lower": 70.03,
                "price_touches_lower_band": True,
            },
            entry_rule_snapshot={"buy_hard_blocked": False},
            ledger=[],
            lot_management_snapshots={},
            quote_snapshot={
                "bid_price": 69.98,
                "ask_price": 70.00,
                "spread": 0.02,
            },
        )

        assert payload["new_trade_decision"] == "BUY"
        assert payload["execution_mode"] == "SCALP_FAST_PATH"
        assert payload["llm_bypassed"] is True
        assert payload["new_trade_sl"] < 70.0
        assert payload["new_trade_tp"] > 70.0
        assert payload["scalp_quote_spread"] == pytest.approx(0.02)

    def test_sells_when_volatile_overbought_band_touch_and_short_is_available(self):
        payload = decision_maker.execute_scalp_strategy(
            rule_inputs={
                "market_regime": technical_analysis.MARKET_REGIME_VOLATILE,
                "market_regime_reason": "ATR and BBW breakout",
                "price": 70.00,
                "atr": 0.40,
                "rsi": 72.0,
                "bollinger_upper": 69.98,
                "price_touches_upper_band": True,
            },
            entry_rule_snapshot={
                "sell_hard_blocked": False,
                "sell_ready": True,
                "short_entries_available": True,
            },
            ledger=[],
            lot_management_snapshots={},
            quote_snapshot={
                "bid_price": 70.00,
                "ask_price": 70.02,
                "spread": 0.02,
            },
        )

        assert payload["new_trade_decision"] == "SELL"
        assert payload["execution_mode"] == "SCALP_FAST_PATH"
        assert payload["llm_bypassed"] is True
        assert payload["new_trade_sl"] > 70.0
        assert payload["new_trade_tp"] < 70.0
        assert payload["scalp_quote_spread"] == pytest.approx(0.02)

    def test_holds_when_volatile_buy_setup_conflicts_with_entry_filter(self):
        payload = decision_maker.execute_scalp_strategy(
            rule_inputs={
                "market_regime": technical_analysis.MARKET_REGIME_VOLATILE,
                "market_regime_reason": "ATR and BBW breakout",
                "price": 70.00,
                "atr": 0.40,
                "rsi": 28.5,
                "bollinger_lower": 70.03,
                "price_touches_lower_band": True,
            },
            entry_rule_snapshot={
                "buy_hard_blocked": False,
                "buy_ready": False,
                "weighted_buy_ready": False,
                "reversal_buy_setup": False,
            },
            ledger=[],
            lot_management_snapshots={},
            quote_snapshot={
                "bid_price": 69.98,
                "ask_price": 70.00,
                "spread": 0.02,
            },
        )

        assert payload["new_trade_decision"] == "HOLD"
        assert "filtered out" in payload["reason"]

    def test_holds_when_scalp_spread_is_too_wide(self):
        payload = decision_maker.execute_scalp_strategy(
            rule_inputs={
                "market_regime": technical_analysis.MARKET_REGIME_VOLATILE,
                "market_regime_reason": "ATR and BBW breakout",
                "price": 70.00,
                "atr": 0.40,
                "rsi": 28.5,
                "bollinger_lower": 70.03,
                "price_touches_lower_band": True,
            },
            entry_rule_snapshot={"buy_hard_blocked": False},
            ledger=[],
            lot_management_snapshots={},
            quote_snapshot={
                "bid_price": 69.70,
                "ask_price": 70.00,
                "spread": 0.30,
            },
        )

        assert payload["new_trade_decision"] == "HOLD"
        assert payload["execution_mode"] == "SCALP_FAST_PATH"
        assert "exceeds scalp threshold" in payload["reason"]

    def test_inverted_sl_tp_gets_defaults(self):
        # tp <= sl for BUY → both get replaced
        sl, tp = decision_maker.normalize_risk_levels(99.5, 99.0, 100.0, 0.5, side="BUY")
        assert sl < 100.0
        assert tp > 100.0
        assert tp > sl
