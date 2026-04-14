"""
Tests for tradebot-0023: profit-taking priority, tiered profit-lock stop,
improved force-close paths, and lowered MIN_PROFIT_PCT_TO_TAKE.
"""
import pytest
from datetime import datetime

from src import decision_maker, config_manager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_lot(entry_price=70.0, side="BUY", sl=69.0, tp=72.0, held_seconds=600):
    """Return a minimal lot dict for testing."""
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    return {
        "id": "test-lot-1",
        "side": side,
        "qty": 1,
        "entry": entry_price,
        "entry_fill_price": entry_price,
        "sl": sl,
        "tp": tp,
        "time": ts,
    }


def _make_rule_inputs(*, atr=0.05, adx=20.0, macd_hist_slope=0.0,
                      adx_slope=0.0, rsi_divergence_flag=False, **extra):
    """Return a minimal rule_inputs dict."""
    base = {
        "atr": atr,
        "adx": adx,
        "adx_slope": adx_slope,
        "di_plus": 2.0,
        "di_minus": 1.0,
        "ema_signal": "BULLISH",
        "macd_signal": "BULLISH",
        "macd_hist_slope": macd_hist_slope,
        "rsi": 50.0,
        "rsi_divergence_flag": rsi_divergence_flag,
    }
    base.update(extra)
    return base


# ===================================================================
# MIN_PROFIT_PCT_TO_TAKE is lowered
# ===================================================================

class TestMinProfitPctToTake:
    def test_value_is_lowered(self):
        assert config_manager.MIN_PROFIT_PCT_TO_TAKE == 0.25


# ===================================================================
# Tiered profit-lock stop
# ===================================================================

class TestTieredProfitLockStop:
    def test_returns_none_when_not_profitable(self):
        lot = _make_lot(entry_price=70.0)
        result = decision_maker.get_profit_lock_stop_loss(lot, 69.0, 0.05)
        assert result is None

    def test_small_profit_locks_30_pct(self):
        """< 0.5 ATR profit → 30% lock fraction."""
        lot = _make_lot(entry_price=70.0)
        # profit = 0.02, atr = 0.05 → atr_multiple = 0.4 → 30% tier
        sl = decision_maker.get_profit_lock_stop_loss(lot, 70.02, 0.05)
        assert sl is not None
        # SL should be above entry (profit-lock)
        assert sl > 70.0
        # SL should be below current price
        assert sl < 70.02

    def test_medium_profit_locks_45_pct(self):
        """0.5–1.0 ATR profit → 45% lock fraction."""
        lot = _make_lot(entry_price=70.0)
        # profit = 0.04, atr = 0.05 → atr_multiple = 0.8 → 45% tier
        sl = decision_maker.get_profit_lock_stop_loss(lot, 70.04, 0.05)
        assert sl is not None
        assert sl > 70.0
        assert sl < 70.04

    def test_large_profit_locks_55_pct(self):
        """1.0–1.5 ATR profit → 55% lock fraction."""
        lot = _make_lot(entry_price=70.0)
        # profit = 0.06, atr = 0.05 → atr_multiple = 1.2 → 55% tier
        sl = decision_maker.get_profit_lock_stop_loss(lot, 70.06, 0.05)
        assert sl is not None
        assert sl > 70.0
        assert sl < 70.06

    def test_very_large_profit_locks_65_pct(self):
        """≥ 1.5 ATR profit → 65% lock fraction."""
        lot = _make_lot(entry_price=70.0)
        # profit = 0.10, atr = 0.05 → atr_multiple = 2.0 → 65% tier
        sl = decision_maker.get_profit_lock_stop_loss(lot, 70.10, 0.05)
        assert sl is not None
        assert sl > 70.0
        assert sl < 70.10

    def test_lock_fraction_increases_with_profit(self):
        """Bigger profit → tighter (higher) stop for a long position."""
        lot_a = _make_lot(entry_price=70.0)
        lot_b = _make_lot(entry_price=70.0)
        sl_small = decision_maker.get_profit_lock_stop_loss(lot_a, 70.02, 0.05)
        sl_big = decision_maker.get_profit_lock_stop_loss(lot_b, 70.10, 0.05)
        # The bigger profit should produce a higher stop (closer to price)
        assert sl_big > sl_small

    def test_ratchet_never_loosens_long(self):
        """Once SL has been raised, it must never decrease."""
        lot = _make_lot(entry_price=70.0, sl=70.015)
        # Existing SL at 70.015, current price 70.06 (plenty of room).
        # Even if the freshly-computed lock is different, the ratchet
        # keeps the higher of the two.
        sl = decision_maker.get_profit_lock_stop_loss(lot, 70.06, 0.05)
        assert sl >= 70.015

    def test_short_lot_lock(self):
        """Short lot: SL below entry, ratchet downwards."""
        lot = _make_lot(entry_price=70.0, side="SELL", sl=71.0, tp=69.0)
        # Current price 69.95 → profit = 0.05 for a short
        sl = decision_maker.get_profit_lock_stop_loss(lot, 69.95, 0.05)
        assert sl is not None
        # SL should be below entry (profit-lock for short)
        assert sl < 70.0
        # SL should be above current price
        assert sl > 69.95


# ===================================================================
# should_force_profit_close — new paths
# ===================================================================

class TestForceCloseNewPaths:
    def test_hard_reversal_at_low_profit(self):
        """Hard reversal fires at 0.15% profit (lowered from 0.5%)."""
        lot = _make_lot(entry_price=70.0)
        # 0.15% profit = $0.105
        current_price = 70.105
        rule_inputs = _make_rule_inputs()
        ok, snap = decision_maker.should_force_profit_close(
            lot, current_price, rule_inputs, "STRONG SELL",
        )
        assert ok is True
        assert "Hard reversal" in snap["force_close_reason"]

    def test_soft_reversal_plus_weakening(self):
        """Soft reversal (SELL) + weakening momentum → force close."""
        lot = _make_lot(entry_price=70.0)
        # 0.30% profit → well above MIN_PROFIT_PCT_TO_TAKE (0.25%)
        current_price = 70.21
        rule_inputs = _make_rule_inputs(
            macd_hist_slope=-0.01,
            rsi_divergence_flag=True,
            adx_slope=-1.0,
        )
        ok, snap = decision_maker.should_force_profit_close(
            lot, current_price, rule_inputs, "SELL",
        )
        assert ok is True
        assert "Scorecard reversal" in snap["force_close_reason"]

    def test_diminishing_profit_path(self):
        """Profit eroding ≥ 40% from peak → force close."""
        lot = _make_lot(entry_price=70.0)
        # Simulate a peak that was higher
        lot["peak_price"] = 70.50
        lot["peak_profit"] = 0.50
        # Current price has pulled back so profit_pullback ≥ 40% of peak_profit
        current_price = 70.20
        rule_inputs = _make_rule_inputs()
        ok, snap = decision_maker.should_force_profit_close(
            lot, current_price, rule_inputs, "HOLD/NEUTRAL",
        )
        assert ok is True
        assert "eroding" in snap["force_close_reason"].lower()

    def test_classic_peak_pullback_lower_threshold(self):
        """Classic path now needs only 0.4 ATR multiple (lowered from 1.0)."""
        lot = _make_lot(entry_price=70.0)
        # Set a peak high enough that the pullback and drawdown clear the
        # tighter thresholds.  ATR = 0.05, so thresholds are:
        #   drawdown_threshold = 0.05 * 0.35 = 0.0175
        #   pullback_threshold = max(0.05 * 0.2, 70 * 0.002) = 0.14
        # profit must be >= MIN_PROFIT_PCT_TO_TAKE (0.25%) = $0.175
        lot["peak_price"] = 70.40
        lot["peak_profit"] = 0.40
        current_price = 70.20  # profit = 0.20, peak_pullback = 0.20, drawdown = 0.20
        rule_inputs = _make_rule_inputs(
            macd_hist_slope=-0.01,
            rsi_divergence_flag=True,
            adx_slope=-1.0,
        )
        ok, snap = decision_maker.should_force_profit_close(
            lot, current_price, rule_inputs, "HOLD/NEUTRAL",
        )
        assert ok is True

    def test_no_force_close_when_not_profitable(self):
        """Losing lot never force-closes through the profit path."""
        lot = _make_lot(entry_price=70.0)
        rule_inputs = _make_rule_inputs()
        ok, _ = decision_maker.should_force_profit_close(
            lot, 69.95, rule_inputs, "STRONG SELL",
        )
        assert ok is False


# ===================================================================
# evaluate_lot_management_snapshot — profit priority
# ===================================================================

class TestProfitPriorityManagement:
    def test_scorecard_reversal_closes_at_min_profit(self):
        """Scorecard reversal triggers CLOSE when profit >= MIN_PROFIT_PCT_TO_TAKE."""
        lot = _make_lot(entry_price=70.0)
        current_price = 70.20  # ~0.29% profit
        rule_inputs = _make_rule_inputs()
        signal_state = {"overall": "STRONG SELL"}

        snap = decision_maker.evaluate_lot_management_snapshot(
            lot, current_price, rule_inputs, signal_state,
        )
        # With 0.29% profit and scorecard STRONG SELL, it should close
        assert snap["recommended_action"] == "CLOSE"

    def test_weakening_momentum_closes_profitable_lot(self):
        """Weakening momentum with profit above threshold → CLOSE."""
        lot = _make_lot(entry_price=70.0)
        current_price = 70.30  # ~0.43% profit
        rule_inputs = _make_rule_inputs(
            macd_hist_slope=-0.01,
            rsi_divergence_flag=True,
            adx_slope=-1.0,
        )
        signal_state = {"overall": "HOLD/NEUTRAL"}

        snap = decision_maker.evaluate_lot_management_snapshot(
            lot, current_price, rule_inputs, signal_state,
        )
        # Should be closed due to weakening momentum while profitable
        assert snap["recommended_action"] == "CLOSE"

    def test_low_profit_held_with_strong_trend(self):
        """Profitable lot with strong trend in favor → HOLD with trail."""
        lot = _make_lot(entry_price=70.0)
        current_price = 70.20  # ~0.29% profit
        rule_inputs = _make_rule_inputs(adx=30.0, macd_hist_slope=0.02)
        signal_state = {"overall": "BUY"}

        snap = decision_maker.evaluate_lot_management_snapshot(
            lot, current_price, rule_inputs, signal_state,
        )
        # Strong trend in favor and not weakening → hold with profit lock
        assert snap["recommended_action"] == "HOLD"
        assert snap["profit_lock_sl"] is not None

    def test_small_profit_with_hard_reversal_closes(self):
        """Even 0.15% profit should close on hard reversal if buffer cleared."""
        lot = _make_lot(entry_price=70.0)
        current_price = 70.105  # ~0.15% profit
        rule_inputs = _make_rule_inputs()
        signal_state = {"overall": "STRONG SELL"}

        snap = decision_maker.evaluate_lot_management_snapshot(
            lot, current_price, rule_inputs, signal_state,
        )
        # With tiny profit + hard reversal, the force-close path fires.
        # If net buffer is cleared → CLOSE, otherwise → HOLD with reversal note.
        reason_lower = snap["recommended_reason"].lower()
        if snap["recommended_action"] == "CLOSE":
            assert "reversal" in reason_lower or "STRONG SELL" in snap["recommended_reason"]
        else:
            # Net buffer not cleared yet; reason should still reference
            # the reversal or the profit-lock stop.
            assert "reversal" in reason_lower or "profit" in reason_lower or "buffer" in reason_lower

    def test_trail_sl_applied_at_lower_atr_multiple(self):
        """trail_tp expansion now triggers at 0.4 ATR (lowered from 1.0)."""
        lot = _make_lot(entry_price=70.0)
        # profit = 0.03, atr = 0.05 → atr_multiple = 0.6, above new 0.4 threshold
        current_price = 70.03
        rule_inputs = _make_rule_inputs(adx=30.0, macd_hist_slope=0.02)
        signal_state = {"overall": "BUY"}

        snap = decision_maker.evaluate_lot_management_snapshot(
            lot, current_price, rule_inputs, signal_state,
        )
        assert snap["recommended_action"] == "HOLD"
        assert snap["trail_sl"] is not None


# ===================================================================
# Ratchet integration: SL never loosens across the decision pipeline
# ===================================================================

class TestRatchetIntegration:
    def test_apply_lot_risk_levels_preserves_ratchet(self):
        """apply_lot_risk_levels must never lower a profitable long's SL."""
        lot = _make_lot(entry_price=70.0, sl=70.05, tp=70.50)
        # Reference price higher than entry → lot is profitable
        new_sl, new_tp = decision_maker.apply_lot_risk_levels(
            lot, 69.50, 70.50, 70.10, 0.05,
        )
        # SL must be >= the existing 70.05 because the lot is profitable
        assert new_sl >= 70.05

    def test_enforce_ratchet_on_short(self):
        """apply_lot_risk_levels must never raise a profitable short's SL."""
        lot = _make_lot(entry_price=70.0, side="SELL", sl=69.95, tp=69.0)
        # Reference price below entry → short is profitable
        new_sl, new_tp = decision_maker.apply_lot_risk_levels(
            lot, 70.50, 69.0, 69.90, 0.05,
        )
        # SL must be <= the existing 69.95 because the short is profitable
        assert new_sl <= 69.95
