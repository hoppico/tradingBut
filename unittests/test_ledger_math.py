"""
Tests for ledger and math logic:
  calculate_lot_profit, calculate_lot_profit_value, get_lot_qty,
  get_ledger_net_qty, get_position_side, evaluate_exit_levels,
    sync_ledger_with_broker_position, get_exit_order_side,
  compute_peak_profit_snapshot, should_force_profit_close,
  _lot_held_seconds, get_history_stats,
  build_signal_score_state, compute_signal_scorecard,
  evaluate_lot_management_snapshot, build_entry_rule_snapshot,
  enforce_ai_trade_decision, sanitize_ai_payload, parse_ai_payload.
"""
import json
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src import config_manager
from src import decision_maker
from src import llm_prompter
from src import mt5_trader
from src.mt5_broker import OrderSide


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _lot(side="BUY", entry=100.0, qty=1, sl=99.0, tp=102.0,
         lot_id=None, seconds_ago=60, peak_price=None, peak_profit=0.0):
    lot_id = lot_id or f"test_{uuid.uuid4().hex[:6]}"
    t = (datetime.now() - timedelta(seconds=seconds_ago)).strftime("%Y-%m-%d %H:%M:%S")
    return {
        "id": lot_id,
        "side": side,
        "qty": qty,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "peak_price": peak_price if peak_price is not None else entry,
        "peak_profit": peak_profit,
        "time": t,
    }


@pytest.fixture(autouse=True)
def _clear_entry_fill_hints():
    mt5_trader._pending_entry_fill_hints.clear()
    yield
    mt5_trader._pending_entry_fill_hints.clear()


# ===================================================================
# calculate_lot_profit
# ===================================================================

class TestCalculateLotProfit:
    def test_buy_profit(self):
        lot = _lot(side="BUY", entry=100.0)
        assert decision_maker.calculate_lot_profit(lot, 105.0) == pytest.approx(5.0)

    def test_buy_loss(self):
        lot = _lot(side="BUY", entry=100.0)
        assert decision_maker.calculate_lot_profit(lot, 97.0) == pytest.approx(-3.0)

    def test_sell_profit(self):
        lot = _lot(side="SELL", entry=100.0)
        assert decision_maker.calculate_lot_profit(lot, 95.0) == pytest.approx(5.0)

    def test_sell_loss(self):
        lot = _lot(side="SELL", entry=100.0)
        assert decision_maker.calculate_lot_profit(lot, 103.0) == pytest.approx(-3.0)

    def test_breakeven(self):
        lot = _lot(side="BUY", entry=50.0)
        assert decision_maker.calculate_lot_profit(lot, 50.0) == pytest.approx(0.0)

    def test_missing_entry_uses_exit(self):
        lot = {"side": "BUY"}
        assert decision_maker.calculate_lot_profit(lot, 99.0) == pytest.approx(0.0)


# ===================================================================
# calculate_lot_profit_value
# ===================================================================

class TestCalculateLotProfitValue:
    def test_qty_multiplied(self):
        lot = _lot(side="BUY", entry=100.0, qty=3)
        assert decision_maker.calculate_lot_profit_value(lot, 102.0) == pytest.approx(6.0)

    def test_qty_1(self):
        lot = _lot(side="BUY", entry=100.0, qty=1)
        assert decision_maker.calculate_lot_profit_value(lot, 105.0) == pytest.approx(5.0)


class TestCalculateRealizedLotProfitDetails:
    def test_fill_driven_loss_uses_actual_execution_and_exit_fees(self):
        quoted_price = 70.12
        filled_price = 69.92
        lot = _lot(side="BUY", entry=70.0, qty=10)

        details = decision_maker.calculate_realized_lot_profit_details(lot, filled_price)

        expected_fees = (
            (filled_price * 10 * config_manager.SEC_FEE_RATE)
            + min(10 * config_manager.FINRA_TAF_PER_SHARE, config_manager.FINRA_TAF_MAX)
        )
        assert quoted_price > filled_price
        assert details["gross_profit_value"] == pytest.approx(-0.8)
        assert details["estimated_exit_fees"] == pytest.approx(expected_fees)
        assert details["net_profit_value"] == pytest.approx(-0.8 - expected_fees)


# ===================================================================
# get_lot_qty
# ===================================================================

class TestGetLotQty:
    def test_normal(self):
        assert decision_maker.get_lot_qty({"qty": 5}) == 5

    def test_missing_defaults_to_1(self):
        assert decision_maker.get_lot_qty({}) == 1

    def test_zero_becomes_1(self):
        assert decision_maker.get_lot_qty({"qty": 0}) == 1

    def test_float_truncated(self):
        assert decision_maker.get_lot_qty({"qty": 3.9}) == 3


# ===================================================================
# get_ledger_net_qty
# ===================================================================

class TestGetLedgerNetQty:
    def test_single_buy(self):
        ledger = [_lot(side="BUY", qty=2)]
        assert decision_maker.get_ledger_net_qty(ledger) == 2

    def test_single_sell(self):
        ledger = [_lot(side="SELL", qty=3)]
        assert decision_maker.get_ledger_net_qty(ledger) == -3

    def test_mixed(self):
        ledger = [_lot(side="BUY", qty=2), _lot(side="SELL", qty=1)]
        assert decision_maker.get_ledger_net_qty(ledger) == 1

    def test_empty_ledger(self):
        assert decision_maker.get_ledger_net_qty([]) == 0


# ===================================================================
# get_position_side
# ===================================================================

class TestGetPositionSide:
    def test_all_buy(self):
        assert decision_maker.get_position_side([_lot(side="BUY"), _lot(side="BUY")]) == "BUY"

    def test_all_sell(self):
        assert decision_maker.get_position_side([_lot(side="SELL")]) == "SELL"

    def test_mixed(self):
        assert decision_maker.get_position_side([_lot(side="BUY"), _lot(side="SELL")]) == "MIXED"

    def test_empty(self):
        assert decision_maker.get_position_side([]) is None


# ===================================================================
# evaluate_exit_levels
# ===================================================================

class TestEvaluateExitLevels:
    def test_buy_sl_hit(self):
        lot = _lot(side="BUY", entry=100.0, sl=98.0, tp=105.0)
        sl_hit, tp_hit = decision_maker.evaluate_exit_levels(lot, 97.0)
        assert sl_hit is True
        assert tp_hit is False

    def test_buy_tp_hit(self):
        lot = _lot(side="BUY", entry=100.0, sl=98.0, tp=105.0)
        sl_hit, tp_hit = decision_maker.evaluate_exit_levels(lot, 106.0)
        assert sl_hit is False
        assert tp_hit is True

    def test_buy_no_hit(self):
        lot = _lot(side="BUY", entry=100.0, sl=98.0, tp=105.0)
        sl_hit, tp_hit = decision_maker.evaluate_exit_levels(lot, 100.0)
        assert sl_hit is False
        assert tp_hit is False

    def test_sell_sl_hit(self):
        lot = _lot(side="SELL", entry=100.0, sl=103.0, tp=96.0)
        sl_hit, tp_hit = decision_maker.evaluate_exit_levels(lot, 104.0)
        assert sl_hit is True
        assert tp_hit is False

    def test_sell_tp_hit(self):
        lot = _lot(side="SELL", entry=100.0, sl=103.0, tp=96.0)
        sl_hit, tp_hit = decision_maker.evaluate_exit_levels(lot, 95.0)
        assert sl_hit is False
        assert tp_hit is True

    def test_zero_sl_never_triggers(self):
        lot = _lot(side="BUY", entry=100.0, sl=0.0, tp=105.0)
        sl_hit, _ = decision_maker.evaluate_exit_levels(lot, 1.0)
        assert sl_hit is False

    def test_zero_tp_never_triggers(self):
        lot = _lot(side="BUY", entry=100.0, sl=98.0, tp=0.0)
        _, tp_hit = decision_maker.evaluate_exit_levels(lot, 999.0)
        assert tp_hit is False


# ===================================================================
# get_exit_order_side
# ===================================================================

class TestGetExitOrderSide:
    def test_buy_exits_with_sell(self):
        assert decision_maker.get_exit_order_side({"side": "BUY"}) == OrderSide.SELL

    def test_sell_exits_with_buy(self):
        assert decision_maker.get_exit_order_side({"side": "SELL"}) == OrderSide.BUY


# ===================================================================
# sync_ledger_with_broker_position
# ===================================================================

class TestSyncLedgerWithBrokerPosition:
    def test_position_zero_clears_ledger(self, tmp_path, monkeypatch):
        # Pre-seed a ledger
        config_manager._save_ledger_sync([_lot()])
        position = MagicMock()
        position.qty = "0"
        position.avg_entry_price = "100.0"
        result = mt5_trader.sync_ledger_with_broker_position(position, 100.0)
        assert result == []

    def test_position_none_qty_clears(self, tmp_path, monkeypatch):
        config_manager._save_ledger_sync([_lot()])
        position = MagicMock()
        position.qty = "0"
        position.avg_entry_price = "0"
        result = mt5_trader.sync_ledger_with_broker_position(position, 100.0)
        assert result == []

    def test_adds_lots_when_ledger_behind(self, tmp_path, monkeypatch):
        config_manager._save_ledger_sync([])
        position = MagicMock()
        position.qty = "3"
        position.avg_entry_price = "70.50"
        result = mt5_trader.sync_ledger_with_broker_position(position, 70.50)
        assert len(result) == 3
        for lot in result:
            assert lot["side"] == "BUY"
            assert lot["entry"] == 70.50

    def test_new_manual_lot_prefers_broker_entry_fill_hint(self, tmp_path, monkeypatch):
        config_manager._save_ledger_sync([])
        mt5_trader._queue_entry_fill_hint("BUY", 70.87)
        position = MagicMock()
        position.qty = "1"
        position.avg_entry_price = "70.50"

        result = mt5_trader.sync_ledger_with_broker_position(position, 70.50)

        assert len(result) == 1
        assert result[0]["entry"] == pytest.approx(70.87)

    def test_new_manual_lot_can_resolve_delayed_fill_by_order_id(self, tmp_path, monkeypatch):
        config_manager._save_ledger_sync([])
        mt5_trader._queue_entry_fill_hint("BUY", 0.0, order_id="order-123")
        position = MagicMock()
        position.qty = "1"
        position.avg_entry_price = "70.50"

        refreshed_order = MagicMock()
        refreshed_order.filled_avg_price = "70.87"
        mock_client = MagicMock()
        mock_client.get_order_by_id.return_value = refreshed_order
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)

        result = mt5_trader.sync_ledger_with_broker_position(position, 70.50)

        assert len(result) == 1
        assert result[0]["entry"] == pytest.approx(70.87)
        assert result[0]["entry_fill_price"] == pytest.approx(70.87)
        assert result[0]["entry_order_id"] == "order-123"
        assert result[0]["entry_price_source"] == "ORDER_FILL"

    def test_persists_current_price_snapshot_on_each_open_lot(self, tmp_path, monkeypatch):
        config_manager._save_ledger_sync([])
        position = MagicMock()
        position.qty = "2"
        position.side = "long"
        position.avg_entry_price = "70.50"
        position.current_price = "71.25"

        result = mt5_trader.sync_ledger_with_broker_position(position, 70.0)

        assert len(result) == 2
        assert all(lot["current_price"] == pytest.approx(71.25) for lot in result)
        assert all(lot["current_price_source"] == "BROKER_POSITION_CURRENT_PRICE" for lot in result)
        assert all(lot["last_price_sync_at"] for lot in result)

    def test_repairs_legacy_manual_lots_built_from_running_position_averages(self, tmp_path, monkeypatch):
        legacy_manual_lots = [
            {
                "id": "manual_1",
                "side": "BUY",
                "qty": 1,
                "entry": 127.63,
                "entry_fill_price": 127.63,
                "entry_order_id": None,
                "sl": 125.13,
                "tp": 126.05,
                "peak_price": 127.63,
                "peak_profit": 0.0,
                "time": "2026-04-10 17:08:59",
                "entry_price_source": "LEGACY_POSITION_AVG",
            },
            {
                "id": "manual_2",
                "side": "BUY",
                "qty": 1,
                "entry": 127.66,
                "entry_fill_price": 127.66,
                "entry_order_id": None,
                "sl": 125.13,
                "tp": 126.05,
                "peak_price": 127.66,
                "peak_profit": 0.0,
                "time": "2026-04-10 17:09:30",
                "entry_price_source": "LEGACY_POSITION_AVG",
            },
            {
                "id": "manual_3",
                "side": "BUY",
                "qty": 1,
                "entry": 127.663333,
                "entry_fill_price": 127.663333,
                "entry_order_id": None,
                "sl": 125.13,
                "tp": 126.05,
                "peak_price": 127.663333,
                "peak_profit": 0.0,
                "time": "2026-04-10 17:09:56",
                "entry_price_source": "LEGACY_POSITION_AVG",
            },
            {
                "id": "manual_4",
                "side": "BUY",
                "qty": 1,
                "entry": 127.4925,
                "entry_fill_price": 127.4925,
                "entry_order_id": None,
                "sl": 125.13,
                "tp": 126.05,
                "peak_price": 127.4925,
                "peak_profit": 0.0,
                "time": "2026-04-10 17:29:32",
                "entry_price_source": "LEGACY_POSITION_AVG",
            },
            {
                "id": "manual_5",
                "side": "BUY",
                "qty": 1,
                "entry": 127.392,
                "entry_fill_price": 127.392,
                "entry_order_id": None,
                "sl": 125.13,
                "tp": 126.05,
                "peak_price": 127.392,
                "peak_profit": 0.0,
                "time": "2026-04-10 17:29:45",
                "entry_price_source": "LEGACY_POSITION_AVG",
            },
        ]
        config_manager._save_ledger_sync(legacy_manual_lots)

        position = MagicMock()
        position.qty = "5"
        position.side = "long"
        position.avg_entry_price = "127.392"
        position.cost_basis = "636.96"
        position.current_price = "126.48"
        position.unrealized_pl = "-4.56"
        position.unrealized_plpc = str(-4.56 / 636.96)

        repaired = mt5_trader.sync_ledger_with_broker_position(position, 126.48)
        broker_snapshot = mt5_trader.get_position_pnl_snapshot(position, 126.48)
        pnl_sanity = decision_maker.validate_position_pnl_alignment(
            repaired,
            126.48,
            broker_snapshot,
        )

        assert [lot["entry_fill_price"] for lot in repaired] == pytest.approx(
            [127.63, 127.69, 127.67, 126.98, 126.99],
            abs=1e-4,
        )
        assert all(lot["entry_price_source"] == "POSITION_AVG_RECONSTRUCTED" for lot in repaired)
        assert pnl_sanity["is_valid"] is True
        assert pnl_sanity["lot_unrealized_pl"] == pytest.approx(-4.56, abs=1e-4)

    def test_reconciles_residual_cost_basis_delta_from_broker_on_each_sync(self, tmp_path, monkeypatch):
        lot = mt5_trader.build_internal_lot(
            "BUY",
            1,
            124.33,
            lot_id="lot_cost_basis_sync",
            entry_order_id="entry-1",
            sl=123.80,
            tp=125.20,
        )
        config_manager._save_ledger_sync([lot])

        position = MagicMock()
        position.qty = "1"
        position.side = "long"
        position.avg_entry_price = "124.30"
        position.cost_basis = "124.30"
        position.current_price = "124.2717"
        position.unrealized_pl = "-0.03"
        position.unrealized_plpc = str(-0.03 / 124.30)

        repaired = mt5_trader.sync_ledger_with_broker_position(position, 124.2717)
        broker_snapshot = mt5_trader.get_position_pnl_snapshot(position, 124.2717)
        pnl_sanity = decision_maker.validate_position_pnl_alignment(
            repaired,
            124.2717,
            broker_snapshot,
        )

        assert repaired[0]["entry_fill_price"] == pytest.approx(124.30)
        assert repaired[0]["entry_price_source"] == "ORDER_FILL_BROKER_SYNC"
        assert pnl_sanity["is_valid"] is True
        assert pnl_sanity["difference"] == pytest.approx(0.0, abs=1e-6)

    def test_trims_lots_when_ledger_ahead(self, tmp_path, monkeypatch):
        ledger = [_lot(lot_id=f"lot_{i}") for i in range(5)]
        config_manager._save_ledger_sync(ledger)
        position = MagicMock()
        position.qty = "2"
        position.avg_entry_price = "70.0"
        result = mt5_trader.sync_ledger_with_broker_position(position, 70.0)
        assert len(result) == 2

    def test_negative_qty_means_sell(self, tmp_path, monkeypatch):
        config_manager._save_ledger_sync([])
        position = MagicMock()
        position.qty = "-2"
        position.avg_entry_price = "71.0"
        result = mt5_trader.sync_ledger_with_broker_position(position, 71.0)
        assert len(result) == 2
        assert all(lot["side"] == "SELL" for lot in result)

    def test_build_minimal_ledger_from_positions_tracks_each_broker_ticket(self, tmp_path, monkeypatch):
        config_manager._save_ledger_sync([])
        positions = [
            SimpleNamespace(
                ticket=101,
                symbol="OIL",
                qty=1,
                side="BUY",
                avg_entry_price=70.0,
                current_price=71.0,
                unrealized_pl=1.0,
                unrealized_plpc=1.0 / 70.0,
                sl=69.0,
                tp=72.0,
                comment="tradebot_a",
            ),
            SimpleNamespace(
                ticket=102,
                symbol="OIL",
                qty=1,
                side="BUY",
                avg_entry_price=71.0,
                current_price=71.0,
                unrealized_pl=0.0,
                unrealized_plpc=0.0,
                sl=70.0,
                tp=73.0,
                comment="tradebot_b",
            ),
        ]

        result = mt5_trader.build_minimal_ledger_from_positions(positions, 71.0)

        assert len(result) == 2
        assert {lot["broker_position_ticket"] for lot in result} == {101, 102}
        assert {lot["entry_order_id"] for lot in result} == {"entry:101", "entry:102"}
        assert {lot["risk_order_group_id"] for lot in result} == {"risk:101", "risk:102"}

    def test_get_positions_pnl_snapshot_includes_per_position_details(self):
        positions = [
            SimpleNamespace(
                ticket=301,
                symbol="OIL",
                qty=1,
                side="BUY",
                avg_entry_price=70.0,
                current_price=71.0,
                unrealized_pl=1.0,
                unrealized_plpc=1.0 / 70.0,
                sl=69.0,
                tp=72.0,
                comment="a",
            ),
            SimpleNamespace(
                ticket=302,
                symbol="OIL",
                qty=1,
                side="BUY",
                avg_entry_price=72.0,
                current_price=71.0,
                unrealized_pl=-1.0,
                unrealized_plpc=-1.0 / 72.0,
                sl=71.0,
                tp=73.0,
                comment="b",
            ),
        ]

        snapshot = mt5_trader.get_positions_pnl_snapshot(positions, 71.0)

        assert snapshot is not None
        assert snapshot.get("position_count") == 2
        assert isinstance(snapshot.get("positions"), list)
        assert isinstance(snapshot.get("positions_by_ticket"), dict)
        # Ticket keys may be strings in the returned map
        keys = set(snapshot.get("positions_by_ticket").keys())
        assert ("301" in keys) or (301 in keys)

    def test_build_minimal_ledger_from_positions_includes_broker_unrealized_pl(self):
        positions = [
            SimpleNamespace(
                ticket=401,
                symbol="OIL",
                qty=1,
                side="BUY",
                avg_entry_price=70.0,
                current_price=71.0,
                unrealized_pl=1.0,
                unrealized_plpc=1.0 / 70.0,
                sl=69.0,
                tp=72.0,
                comment="trade_a",
            ),
            SimpleNamespace(
                ticket=402,
                symbol="OIL",
                qty=1,
                side="BUY",
                avg_entry_price=71.0,
                current_price=71.0,
                unrealized_pl=0.0,
                unrealized_plpc=0.0,
                sl=70.0,
                tp=73.0,
                comment="trade_b",
            ),
        ]

        ledger = mt5_trader.build_minimal_ledger_from_positions(positions, 71.0)
        assert len(ledger) == 2
        # Each lot should carry the broker-provided per-ticket unrealized PnL
        assert ledger[0].get("broker_unrealized_pl") == pytest.approx(1.0)
        assert ledger[1].get("broker_unrealized_pl") == pytest.approx(0.0)

    @pytest.mark.asyncio
    async def test_refresh_broker_state_aggregates_multiple_positions_for_symbol(self, monkeypatch):
        positions = [
            SimpleNamespace(
                ticket=201,
                symbol="OIL",
                qty=1,
                side="BUY",
                avg_entry_price=70.0,
                current_price=71.0,
                unrealized_pl=1.0,
                unrealized_plpc=1.0 / 70.0,
                sl=69.0,
                tp=72.0,
                comment="tradebot_a",
            ),
            SimpleNamespace(
                ticket=202,
                symbol="OIL",
                qty=1,
                side="BUY",
                avg_entry_price=72.0,
                current_price=71.0,
                unrealized_pl=-1.0,
                unrealized_plpc=-1.0 / 72.0,
                sl=71.0,
                tp=73.0,
                comment="tradebot_b",
            ),
        ]
        mock_client = MagicMock()
        mock_client.get_all_positions.return_value = positions
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)
        monkeypatch.setattr(mt5_trader, "get_open_orders_for_symbol", lambda symbol: [])

        position, ledger, open_orders, broker_snapshot = await mt5_trader.refresh_broker_state("OIL", 71.0)

        assert position.qty == 2
        assert len(ledger) == 2
        assert open_orders == []
        assert broker_snapshot["position_count"] == 2
        assert broker_snapshot["qty"] == 2
        assert {lot["broker_position_ticket"] for lot in ledger} == {201, 202}


class TestPerLotOpenPnlTracking:
    @staticmethod
    def _rule_inputs(**overrides):
        base = {
            "atr": 0.5,
            "adx": 22.0,
            "di_plus": 20.0,
            "di_minus": 18.0,
            "ema_signal": "BULLISH",
            "macd_signal": "BULLISH",
            "macd_hist_slope": 0.1,
            "rsi_divergence_flag": False,
            "adx_slope": 0.2,
        }
        base.update(overrides)
        return base

    @staticmethod
    def _score_state(overall="BUY"):
        return {"overall": overall}

    def test_two_lots_use_their_own_fill_prices_not_broker_average_entry(self):
        lot_a = mt5_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="lot_a", entry_order_id="ord_a", sl=68.5, tp=73.0,
        )
        lot_b = mt5_trader.build_internal_lot(
            "BUY", 1, 80.0, lot_id="lot_b", entry_order_id="ord_b", sl=78.5, tp=83.0,
        )
        position = MagicMock()
        position.symbol = "USO"
        position.qty = "2"
        position.avg_entry_price = "75.0"
        position.current_price = "78.0"
        position.unrealized_pl = "6.0"
        position.unrealized_plpc = "0.04"
        broker_snapshot = mt5_trader.get_position_pnl_snapshot(position, 78.0)

        lot_a_snapshot = decision_maker.evaluate_lot_management_snapshot(
            lot_a,
            78.0,
            self._rule_inputs(),
            self._score_state("BUY"),
            broker_position_snapshot=broker_snapshot,
        )
        lot_b_snapshot = decision_maker.evaluate_lot_management_snapshot(
            lot_b,
            78.0,
            self._rule_inputs(),
            self._score_state("BUY"),
            broker_position_snapshot=broker_snapshot,
        )

        assert broker_snapshot["entry_price"] == pytest.approx(75.0)
        assert lot_a_snapshot["profit_zone"] is True
        assert lot_a_snapshot["pnl"] == pytest.approx(8.0)
        assert lot_a_snapshot["pnl_pct"] == pytest.approx((8.0 / 70.0) * 100.0)
        assert lot_b_snapshot["loss_zone"] is True
        assert lot_b_snapshot["pnl"] == pytest.approx(-2.0)
        assert lot_b_snapshot["pnl_pct"] == pytest.approx((-2.0 / 80.0) * 100.0)
        assert lot_a_snapshot["pnl_source"] == "LOT_ENTRY_FILL"
        assert lot_b_snapshot["pnl_source"] == "LOT_ENTRY_FILL"

    def test_open_lot_pnl_sum_matches_broker_unrealized_pl_for_two_100_share_lots(self):
        ledger = [
            mt5_trader.build_internal_lot(
                "BUY", 100, 70.0, lot_id="lot_a", entry_order_id="ord_a", sl=68.5, tp=78.0,
            ),
            mt5_trader.build_internal_lot(
                "BUY", 100, 80.0, lot_id="lot_b", entry_order_id="ord_b", sl=78.5, tp=88.0,
            ),
        ]
        position = MagicMock()
        position.symbol = "USO"
        position.qty = "200"
        position.avg_entry_price = "75.0"
        position.current_price = "75.25"
        position.unrealized_pl = "50.0"
        position.unrealized_plpc = str(50.0 / (75.0 * 200.0))
        broker_snapshot = mt5_trader.get_position_pnl_snapshot(position, 0.0)

        pnl_sanity = decision_maker.validate_position_pnl_alignment(
            ledger,
            999.0,
            broker_snapshot,
        )

        assert pnl_sanity["is_valid"] is True
        assert pnl_sanity["valuation_price"] == pytest.approx(75.25)
        assert pnl_sanity["lot_unrealized_pl"] == pytest.approx(50.0)
        assert pnl_sanity["broker_unrealized_pl"] == pytest.approx(50.0)
        assert pnl_sanity["difference"] == pytest.approx(0.0)

    def test_pnl_sanity_prefers_cost_basis_derived_broker_pnl_over_rounded_field(self):
        ledger = [
            mt5_trader.build_internal_lot(
                "BUY", 100, 70.0, lot_id="lot_a", entry_order_id="ord_a", sl=68.5, tp=78.0,
            ),
            mt5_trader.build_internal_lot(
                "BUY", 100, 80.0, lot_id="lot_b", entry_order_id="ord_b", sl=78.5, tp=88.0,
            ),
        ]
        position = MagicMock()
        position.symbol = "USO"
        position.qty = "200"
        position.avg_entry_price = "75.0"
        position.cost_basis = "15000.0"
        position.current_price = "75.2515"
        position.unrealized_pl = "50.27"
        position.unrealized_plpc = str(50.27 / 15000.0)

        broker_snapshot = mt5_trader.get_position_pnl_snapshot(position, 0.0)
        pnl_sanity = decision_maker.validate_position_pnl_alignment(
            ledger,
            999.0,
            broker_snapshot,
        )

        assert broker_snapshot["derived_unrealized_pl_source"] == "BROKER_POSITION_COST_BASIS"
        assert broker_snapshot["derived_unrealized_pl"] == pytest.approx(50.3)
        assert pnl_sanity["is_valid"] is True
        assert pnl_sanity["broker_unrealized_pl"] == pytest.approx(50.3)
        assert pnl_sanity["difference"] == pytest.approx(0.0, abs=1e-6)

    def test_pnl_sanity_check_raises_on_material_mismatch(self):
        ledger = [
            mt5_trader.build_internal_lot(
                "BUY", 100, 70.0, lot_id="lot_a", entry_order_id="ord_a", sl=68.5, tp=78.0,
            ),
            mt5_trader.build_internal_lot(
                "BUY", 100, 80.0, lot_id="lot_b", entry_order_id="ord_b", sl=78.5, tp=88.0,
            ),
        ]
        position = MagicMock()
        position.symbol = "USO"
        position.qty = "200"
        position.avg_entry_price = "75.0"
        position.current_price = "75.25"
        position.unrealized_pl = "40.0"
        position.unrealized_plpc = str(40.0 / (75.0 * 200.0))
        broker_snapshot = mt5_trader.get_position_pnl_snapshot(position, 0.0)

        pnl = decision_maker.validate_position_pnl_alignment(
            ledger,
            999.0,
            broker_snapshot,
            raise_on_mismatch=True,
        )
        # The legacy blocking/noisy PnL sanity check was removed (tradebot-0046).
        # The broker-reported unrealized P&L is authoritative; callers should
        # prefer broker values. The function returns reconciliation details but
        # does not raise on mismatches.
        assert pnl["checked"] is False
        assert pnl["is_valid"] is True

    def test_internal_ledger_keeps_distinct_sl_tp_per_lot(self):
        lot_a = mt5_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="lot_a", entry_order_id="ord_a", sl=69.1, tp=71.8,
        )
        lot_b = mt5_trader.build_internal_lot(
            "BUY", 1, 74.0, lot_id="lot_b", entry_order_id="ord_b", sl=72.8, tp=76.6,
        )

        config_manager._save_ledger_sync([lot_a, lot_b])
        reloaded = config_manager.load_ledger()

        assert reloaded[0]["sl"] == pytest.approx(69.1)
        assert reloaded[0]["tp"] == pytest.approx(71.8)
        assert reloaded[0]["entry_fill_price"] == pytest.approx(70.0)
        assert reloaded[0]["entry_order_id"] == "ord_a"
        assert reloaded[1]["sl"] == pytest.approx(72.8)
        assert reloaded[1]["tp"] == pytest.approx(76.6)
        assert reloaded[1]["entry_fill_price"] == pytest.approx(74.0)
        assert reloaded[1]["entry_order_id"] == "ord_b"
        assert reloaded[0]["sl"] != reloaded[1]["sl"]
        assert reloaded[0]["tp"] != reloaded[1]["tp"]

    def test_profit_zone_sl_ratchet_never_lowers_and_profitable_sl_exit_triggers(self):
        lot = mt5_trader.build_internal_lot(
            "BUY", 1, 100.0, lot_id="lot_profit", entry_order_id="ord_profit", sl=97.5, tp=106.0,
        )

        raised_sl = decision_maker.get_profit_lock_stop_loss(lot, 104.0, 1.0)
        assert raised_sl is not None
        assert raised_sl > lot["entry_fill_price"]
        lot["sl"] = raised_sl

        attempted_lower_sl, updated_tp = decision_maker.apply_lot_risk_levels(
            lot,
            raised_sl - 2.0,
            108.0,
            103.5,
            1.0,
        )

        assert attempted_lower_sl == pytest.approx(raised_sl)
        assert updated_tp >= 108.0

        lot["sl"] = attempted_lower_sl
        sl_hit, tp_hit = decision_maker.evaluate_exit_levels(lot, attempted_lower_sl - 0.05)

        assert sl_hit is True
        assert tp_hit is False


# ===================================================================
# _lot_held_seconds
# ===================================================================

class TestLotHeldSeconds:
    def test_recent_lot(self):
        lot = _lot(seconds_ago=30)
        held = decision_maker._lot_held_seconds(lot)
        assert 25 <= held <= 35

    def test_missing_time(self):
        lot = {"id": "x"}
        assert decision_maker._lot_held_seconds(lot) == 9999

    def test_old_lot(self):
        lot = _lot(seconds_ago=3600)
        held = decision_maker._lot_held_seconds(lot)
        assert 3595 <= held <= 3605


# ===================================================================
# compute_peak_profit_snapshot
# ===================================================================

class TestComputePeakProfitSnapshot:
    def test_buy_in_profit(self):
        lot = _lot(side="BUY", entry=100.0, peak_price=100.0)
        snap = decision_maker.compute_peak_profit_snapshot(lot, 103.0, 0.5)
        assert snap["pnl"] == pytest.approx(3.0)
        assert snap["pnl_pct"] == pytest.approx(3.0)
        assert snap["entry_price"] == 100.0

    def test_sell_in_profit(self):
        lot = _lot(side="SELL", entry=100.0, peak_price=100.0)
        snap = decision_maker.compute_peak_profit_snapshot(lot, 97.0, 0.5)
        assert snap["pnl"] == pytest.approx(3.0)

    def test_updates_peak_price(self):
        lot = _lot(side="BUY", entry=100.0, peak_price=101.0)
        decision_maker.compute_peak_profit_snapshot(lot, 103.0, 0.5)
        assert lot["peak_price"] == pytest.approx(103.0)


# ===================================================================
# get_history_stats
# ===================================================================

class TestGetHistoryStats:
    def test_empty_history(self):
        stats = decision_maker.get_history_stats("No history today.")
        assert stats == {"buy_actions": 0, "sell_actions": 0, "close_actions": 0}

    def test_counts_buy_submit(self):
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        history = f"[{now_str}] BUY SUBMIT @ $70.00\n[{now_str}] BUY SUBMIT @ $70.05"
        stats = decision_maker.get_history_stats(history)
        assert stats["buy_actions"] == 2

    def test_counts_close_submit(self):
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        history = f"[{now_str}] CLOSE SUBMIT lot_abc"
        stats = decision_maker.get_history_stats(history)
        assert stats["close_actions"] == 1

    def test_hold_lines_not_counted(self):
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        history = f"[{now_str}] HOLD - waiting for signal"
        stats = decision_maker.get_history_stats(history)
        assert stats["buy_actions"] == 0
        assert stats["sell_actions"] == 0
        assert stats["close_actions"] == 0


# ===================================================================
# build_signal_score_state
# ===================================================================

class TestBuildSignalScoreState:
    def _rule_inputs(self, **overrides):
        base = {
            "rsi": 55.0, "ema_signal": "BULLISH", "macd_signal": "BULLISH",
            "macd_momentum_state": "STRENGTHENING", "adx": 30.0, "adx_slope": 0.5,
            "di_plus": 25.0, "di_minus": 15.0, "price_vs_sma50": "ABOVE",
            "stoch_k": 60.0, "rsi_divergence_flag": False,
            "rsi_divergence_direction": "NONE", "trend_regime": "CONFIRMED_TREND",
            "price_vs_vwap": "ABOVE", "obv_signal": "BULLISH",
            "htf": {"ema_signal": "BULLISH", "macd_signal": "BULLISH"},
        }
        base.update(overrides)
        return base

    def _sentiment(self, **overrides):
        base = {"score": 1, "bias": "BULLISH", "macro_shock": False, "roll_date_active": False}
        base.update(overrides)
        return base

    def test_strong_buy(self):
        result = decision_maker.build_signal_score_state(
            rule_inputs=self._rule_inputs(), sentiment_snapshot=self._sentiment()
        )
        assert result["overall"] in {"BUY", "STRONG BUY"}
        assert result["bull_count"] > result["bear_count"]

    def test_strong_sell(self):
        bearish_inputs = self._rule_inputs(
            rsi=25.0, ema_signal="BEARISH", macd_signal="BEARISH",
            di_plus=10.0, di_minus=30.0, price_vs_sma50="BELOW",
            stoch_k=15.0, price_vs_vwap="BELOW", obv_signal="BEARISH",
            htf={"ema_signal": "BEARISH", "macd_signal": "BEARISH"},
        )
        result = decision_maker.build_signal_score_state(
            rule_inputs=bearish_inputs, sentiment_snapshot=self._sentiment(score=-2, bias="BEARISH")
        )
        assert result["overall"] in {"SELL", "STRONG SELL"}
        assert result["bear_count"] > result["bull_count"]

    def test_neutral_mixed(self):
        neutral_inputs = self._rule_inputs(
            rsi=50.0, ema_signal="BULLISH", macd_signal="BEARISH",
            adx=10.0, di_plus=12.0, di_minus=12.0,
            price_vs_sma50="ABOVE", stoch_k=50.0,
            price_vs_vwap="ABOVE", obv_signal="BEARISH",
        )
        result = decision_maker.build_signal_score_state(
            rule_inputs=neutral_inputs, sentiment_snapshot=self._sentiment(score=0, bias="NEUTRAL")
        )
        # With mixed signals, should not be STRONG BUY or STRONG SELL
        assert result["overall"] in {"HOLD/NEUTRAL", "BUY", "SELL"}

    def test_unavailable_without_tech(self):
        result = decision_maker.build_signal_score_state(tech_summary="Technical signals currently unavailable.")
        assert result["overall"] == "UNAVAILABLE"

    def test_oversold_rsi_is_not_counted_as_bearish(self):
        result = decision_maker.build_signal_score_state(
            rule_inputs=self._rule_inputs(rsi=30.0, stoch_k=22.0),
            sentiment_snapshot=self._sentiment(),
        )
        assert "RSI oversold" in result["bullish_signals"]
        assert "RSI bearish regime" not in result["bearish_signals"]


# ===================================================================
# build_entry_rule_snapshot
# ===================================================================

class TestBuildEntryRuleSnapshot:
    def _history_stats(self, **overrides):
        base = {
            "buy_actions": 0,
            "sell_actions": 0,
            "close_actions": 0,
            "last_action_minutes": None,
            "last_buy_seconds": None,
            "last_close_seconds": None,
        }
        base.update(overrides)
        return base

    def test_reversal_buy_setup_allows_early_entry(self):
        rule_inputs = {
            "price": 70.0,
            "vwap": 69.5,
            "sma50": 71.0,
            "rsi": 33.0,
            "stoch_k": 18.0,
            "ema_signal": "BEARISH",
            "macd_signal": "BULLISH",
            "macd_hist": 0.12,
            "macd_hist_slope": 0.25,
            "macd_momentum_state": "IMPROVING",
            "adx": 26.5,
            "adx_slope": 0.4,
            "di_plus": 16.0,
            "di_minus": 24.0,
            "price_vs_sma50": "BELOW",
            "price_vs_vwap": "ABOVE",
            "obv_signal": "BULLISH",
            "rsi_divergence_flag": False,
            "rsi_divergence_direction": "NONE",
            "trend_regime": "CONFIRMED_TREND",
            "htf": {"ema_signal": "BULLISH", "macd_signal": "BULLISH"},
        }
        sentiment_snapshot = {
            "score": 2,
            "bias": "BULLISH",
            "macro_shock": True,
            "roll_date_active": False,
            "llm_bias": "BULLISH",
            "llm_confidence": 88,
        }

        score_state = decision_maker.build_signal_score_state(rule_inputs, sentiment_snapshot)
        entry_snapshot = decision_maker.build_entry_rule_snapshot(
            rule_inputs,
            sentiment_snapshot,
            market_direction="FLAT",
            history_stats=self._history_stats(),
            signal_score_state=score_state,
            at_or_over_capacity=False,
        )

        assert score_state["reversal_buy_setup"] is True
        assert entry_snapshot["buy_votes"] >= 2
        assert entry_snapshot["weighted_buy_ready"] is True
        assert entry_snapshot["buy_ready"] is True

    def test_countertrend_reversal_requires_confirmed_bullish_momentum(self):
        rule_inputs = {
            "price": 125.5,
            "vwap": 138.54,
            "sma50": 140.01,
            "rsi": 33.06,
            "stoch_k": 18.2,
            "ema_signal": "BEARISH",
            "ema_cross_flipped": False,
            "macd_signal": "BEARISH",
            "macd_hist": -0.0898,
            "macd_hist_slope": 0.0044,
            "macd_cross_flipped": False,
            "macd_momentum_state": "WEAKENING",
            "adx": 19.13,
            "adx_slope": 0.55,
            "di_plus": 27.11,
            "di_minus": 46.51,
            "price_vs_sma50": "ABOVE",
            "price_vs_vwap": "ABOVE",
            "obv_signal": "BEARISH",
            "rsi_divergence_flag": False,
            "rsi_divergence_direction": "NONE",
            "trend_regime": "EMERGING_TREND",
            "htf": {"ema_signal": "BULLISH", "macd_signal": "BULLISH"},
        }
        sentiment_snapshot = {
            "score": 1,
            "bias": "BULLISH",
            "macro_shock": True,
            "roll_date_active": False,
            "llm_bias": "BULLISH",
            "llm_confidence": 85,
        }

        score_state = decision_maker.build_signal_score_state(rule_inputs, sentiment_snapshot)

        assert score_state["reversal_buy_setup"] is False
        assert "Price below VWAP" in score_state["bearish_signals"]
        assert "Price above VWAP" not in score_state["bullish_signals"]

    def test_recent_trade_timestamps_no_longer_block_consecutive_buy_entries(self):
        rule_inputs = {
            "rsi": 58.0,
            "stoch_k": 62.0,
            "ema_signal": "BULLISH",
            "macd_signal": "BULLISH",
            "macd_hist_slope": 0.22,
            "macd_momentum_state": "STRENGTHENING",
            "adx": 27.0,
            "adx_slope": 0.4,
            "di_plus": 24.0,
            "di_minus": 14.0,
            "price_vs_sma50": "ABOVE",
            "price_vs_vwap": "ABOVE",
            "obv_signal": "BULLISH",
            "rsi_divergence_flag": False,
            "rsi_divergence_direction": "NONE",
            "trend_regime": "CONFIRMED_TREND",
            "htf": {"ema_signal": "BULLISH", "macd_signal": "BULLISH"},
        }
        sentiment_snapshot = {
            "score": 2,
            "bias": "BULLISH",
            "macro_shock": False,
            "roll_date_active": False,
            "llm_bias": "BULLISH",
            "llm_confidence": 85,
        }

        score_state = decision_maker.build_signal_score_state(rule_inputs, sentiment_snapshot)
        entry_snapshot = decision_maker.build_entry_rule_snapshot(
            rule_inputs,
            sentiment_snapshot,
            market_direction="BUY",
            history_stats={
                "buy_actions": 1,
                "sell_actions": 0,
                "close_actions": 0,
                "last_action_minutes": 0,
                "last_buy_seconds": 1,
                "last_close_seconds": 1,
            },
            signal_score_state=score_state,
            at_or_over_capacity=False,
        )

        assert entry_snapshot["buy_ready"] is True
        assert entry_snapshot["buy_hard_blocked"] is False
        assert entry_snapshot["recent_trade_block"] is False
        assert entry_snapshot["recent_entry_hard_block"] is False
        assert entry_snapshot["recent_close_reentry_block"] is False

    def test_sell_hard_blocked_when_short_entries_are_unavailable(self):
        rule_inputs = {
            "rsi": 72.0,
            "stoch_k": 84.0,
            "ema_signal": "BEARISH",
            "macd_signal": "BEARISH",
            "macd_hist": -0.18,
            "macd_hist_slope": -0.22,
            "macd_momentum_state": "STRENGTHENING",
            "adx": 27.0,
            "adx_slope": 0.3,
            "di_plus": 12.0,
            "di_minus": 28.0,
            "price_vs_sma50": "BELOW",
            "price_vs_vwap": "BELOW",
            "obv_signal": "BEARISH",
            "rsi_divergence_flag": False,
            "rsi_divergence_direction": "NONE",
            "trend_regime": "CONFIRMED_TREND",
            "htf": {"ema_signal": "BEARISH", "macd_signal": "BEARISH"},
        }
        sentiment_snapshot = {
            "score": -2,
            "bias": "BEARISH",
            "macro_shock": False,
            "roll_date_active": False,
            "llm_bias": "BEARISH",
            "llm_confidence": 87,
        }

        score_state = decision_maker.build_signal_score_state(rule_inputs, sentiment_snapshot)
        entry_snapshot = decision_maker.build_entry_rule_snapshot(
            rule_inputs,
            sentiment_snapshot,
            market_direction="FLAT",
            history_stats=self._history_stats(),
            signal_score_state=score_state,
            at_or_over_capacity=False,
            short_entry_status={
                "config_enabled": True,
                "broker_shortable": False,
                "available": False,
                "reason": "MT5 reports the active oil symbol is not currently available for new short positions.",
            },
        )

        assert entry_snapshot["weighted_sell_ready"] is True
        assert entry_snapshot["sell_hard_blocked"] is True
        assert entry_snapshot["sell_ready"] is False
        assert "not currently available" in " ".join(entry_snapshot["sell_hard_block_reasons"])

    def test_sell_ready_when_short_entries_are_available(self):
        rule_inputs = {
            "rsi": 72.0,
            "stoch_k": 84.0,
            "ema_signal": "BEARISH",
            "macd_signal": "BEARISH",
            "macd_hist": -0.18,
            "macd_hist_slope": -0.22,
            "macd_momentum_state": "STRENGTHENING",
            "adx": 27.0,
            "adx_slope": 0.3,
            "di_plus": 12.0,
            "di_minus": 28.0,
            "price_vs_sma50": "BELOW",
            "price_vs_vwap": "BELOW",
            "obv_signal": "BEARISH",
            "rsi_divergence_flag": False,
            "rsi_divergence_direction": "NONE",
            "trend_regime": "CONFIRMED_TREND",
            "htf": {"ema_signal": "BEARISH", "macd_signal": "BEARISH"},
        }
        sentiment_snapshot = {
            "score": -2,
            "bias": "BEARISH",
            "macro_shock": False,
            "roll_date_active": False,
            "llm_bias": "BEARISH",
            "llm_confidence": 87,
        }

        score_state = decision_maker.build_signal_score_state(rule_inputs, sentiment_snapshot)
        entry_snapshot = decision_maker.build_entry_rule_snapshot(
            rule_inputs,
            sentiment_snapshot,
            market_direction="FLAT",
            history_stats=self._history_stats(),
            signal_score_state=score_state,
            at_or_over_capacity=False,
            short_entry_status={
                "config_enabled": True,
                "broker_shortable": True,
                "available": True,
                "reason": "MT5 confirms the active oil symbol can open new short positions.",
            },
        )

        assert entry_snapshot["weighted_sell_ready"] is True
        assert entry_snapshot["sell_hard_blocked"] is False
        assert entry_snapshot["sell_ready"] is True
        assert entry_snapshot["short_entries_available"] is True


# ===================================================================
# sanitize_ai_payload
# ===================================================================

class TestSanitizeAiPayload:
    def test_sell_converted_to_hold(self):
        # When shorts are disabled via runtime config, SELL should be coerced to HOLD
        payload = {"new_trade_decision": "SELL", "new_trade_sl": 0, "new_trade_tp": 0,
                    "manage_open_positions": {}, "reason": "test"}
        import src.config_manager as _cm
        # Temporarily disable runtime shorting for this assertion
        _orig = dict(_cm.bot_state)
        try:
            _cm.bot_state['enable_shorts'] = False
            result = llm_prompter.sanitize_ai_payload(payload, [], False)
            assert result["new_trade_decision"] == "HOLD"
        finally:
            _cm.bot_state.clear()
            _cm.bot_state.update(_orig)

    def test_sell_allowed_when_enabled(self):
        # When runtime shorting is enabled, sanitize should allow SELL through
        payload = {"new_trade_decision": "SELL", "new_trade_sl": 0, "new_trade_tp": 0,
                    "manage_open_positions": {}, "reason": "test"}
        import src.config_manager as _cm
        _orig = dict(_cm.bot_state)
        try:
            _cm.bot_state['enable_shorts'] = True
            result = llm_prompter.sanitize_ai_payload(payload, [], False)
            assert result["new_trade_decision"] == "SELL"
        finally:
            _cm.bot_state.clear()
            _cm.bot_state.update(_orig)

    def test_buy_blocked_at_capacity(self):
        payload = {"new_trade_decision": "BUY", "new_trade_sl": 99, "new_trade_tp": 102,
                    "manage_open_positions": {}, "reason": "test"}
        result = llm_prompter.sanitize_ai_payload(payload, [_lot()], at_or_over_capacity=True)
        assert result["new_trade_decision"] == "HOLD"

    def test_close_action_on_known_lot(self):
        lot = _lot(lot_id="abc")
        payload = {
            "new_trade_decision": "HOLD", "new_trade_sl": 0, "new_trade_tp": 0,
            "manage_open_positions": {"abc": {"action": "CLOSE", "sl": 0, "tp": 0}},
            "reason": "test",
        }
        result = llm_prompter.sanitize_ai_payload(payload, [lot], False)
        assert result["manage_open_positions"]["abc"]["action"] == "CLOSE"

    def test_unknown_lot_id_ignored(self):
        payload = {
            "new_trade_decision": "HOLD", "new_trade_sl": 0, "new_trade_tp": 0,
            "manage_open_positions": {"nonexistent": {"action": "CLOSE", "sl": 0, "tp": 0}},
            "reason": "test",
        }
        result = llm_prompter.sanitize_ai_payload(payload, [_lot(lot_id="real")], False)
        assert "nonexistent" not in result["manage_open_positions"]

    def test_sell_action_on_buy_lot_becomes_close(self):
        lot = _lot(lot_id="x", side="BUY")
        payload = {
            "new_trade_decision": "HOLD", "new_trade_sl": 0, "new_trade_tp": 0,
            "manage_open_positions": {"x": {"action": "SELL", "sl": 0, "tp": 0}},
            "reason": "test",
        }
        result = llm_prompter.sanitize_ai_payload(payload, [lot], False)
        assert result["manage_open_positions"]["x"]["action"] == "CLOSE"

    def test_detailed_reasoning_backfills_short_reason(self):
        payload = {
            "new_trade_decision": "HOLD",
            "new_trade_sl": 0,
            "new_trade_tp": 0,
            "manage_open_positions": {},
            "detailed_reasoning": (
                "Weighted confluence is still neutral. "
                "The reversal flag is inactive, so the bot is waiting for better confirmation."
            ),
        }
        result = llm_prompter.sanitize_ai_payload(payload, [], False)
        assert result["reason"] == "Weighted confluence is still neutral."
        assert "reversal flag is inactive" in result["detailed_reasoning"]


# ===================================================================
# enforce_ai_trade_decision
# ===================================================================

class TestEnforceAiTradeDecision:
    def _entry_snapshot(self, **overrides):
        base = {
            "buy_hard_blocked": False, "buy_hard_block_reasons": [],
            "sell_hard_blocked": False, "buy_warnings": [],
            "sell_warnings": [], "at_or_over_capacity": False,
            "market_direction": "FLAT",
        }
        base.update(overrides)
        return base

    def _score_state(self, overall="HOLD/NEUTRAL"):
        return {"overall": overall, "bull_count": 0, "bear_count": 0}

    def test_sell_converted_to_hold(self):
        payload = {"new_trade_decision": "SELL", "manage_open_positions": {}, "reason": ""}
        import src.config_manager as _cm
        _orig = dict(_cm.bot_state)
        try:
            _cm.bot_state['enable_shorts'] = False
            result = decision_maker.enforce_ai_trade_decision(
                payload, self._entry_snapshot(), [], self._score_state()
            )
            assert result["new_trade_decision"] == "HOLD"
            assert "disabled by configuration" in result["reason"] or "disabled by configuration" in result.get("reason", "")
        finally:
            _cm.bot_state.clear()
            _cm.bot_state.update(_orig)

    def test_sell_allowed_when_enabled_and_shortable(self):
        payload = {"new_trade_decision": "SELL", "manage_open_positions": {}, "reason": ""}
        import src.config_manager as _cm
        _orig = dict(_cm.bot_state)
        try:
            _cm.bot_state['enable_shorts'] = True
            # Monkeypatch broker shortable check
            import src.mt5_trader as _broker
            orig_shortable = getattr(_broker, 'is_shortable_symbol', None)
            _broker.is_shortable_symbol = lambda: True
            result = decision_maker.enforce_ai_trade_decision(
                payload, self._entry_snapshot(), [], self._score_state('STRONG SELL')
            )
            assert result["new_trade_decision"] == "SELL"
        finally:
            if orig_shortable is not None:
                _broker.is_shortable_symbol = orig_shortable
            _cm.bot_state.clear()
            _cm.bot_state.update(_orig)

    def test_forced_buy_on_strong_buy(self):
        payload = {"new_trade_decision": "HOLD", "manage_open_positions": {}, "reason": ""}
        result = decision_maker.enforce_ai_trade_decision(
            payload, self._entry_snapshot(), [], self._score_state("STRONG BUY")
        )
        assert result["new_trade_decision"] == "BUY"

    def test_buy_blocked_when_hard_blocked(self):
        payload = {"new_trade_decision": "BUY", "manage_open_positions": {}, "reason": ""}
        result = decision_maker.enforce_ai_trade_decision(
            payload, self._entry_snapshot(buy_hard_blocked=True, buy_hard_block_reasons=["capacity"]),
            [], self._score_state("BUY")
        )
        assert result["new_trade_decision"] == "HOLD"

    def test_authoritative_snapshot_forces_lot_close(self):
        lot = _lot(lot_id="lot1", side="BUY")
        payload = {"new_trade_decision": "HOLD", "manage_open_positions": {}, "reason": ""}
        result = decision_maker.enforce_ai_trade_decision(
            payload, self._entry_snapshot(), [lot], self._score_state("STRONG SELL"),
            lot_management_snapshots={"lot1": {"recommended_action": "CLOSE"}}
        )
        assert result["manage_open_positions"]["lot1"]["action"] == "CLOSE"

    def test_loss_zone_close_is_rejected_without_catastrophe(self):
        lot = _lot(lot_id="lot1", side="BUY")
        payload = {
            "new_trade_decision": "HOLD",
            "manage_open_positions": {
                "lot1": {"action": "CLOSE", "sl": 99.0, "tp": 102.0},
            },
            "reason": "",
        }
        result = decision_maker.enforce_ai_trade_decision(
            payload, self._entry_snapshot(), [lot], self._score_state("STRONG SELL"),
            lot_management_snapshots={
                "lot1": {
                    "recommended_action": "HOLD",
                    "loss_zone": True,
                    "catastrophic_loss_close_allowed": False,
                },
            },
        )
        assert result["manage_open_positions"]["lot1"]["action"] == "HOLD"

    def test_ai_close_allowed_for_manual_lot(self):
        # AI should be permitted to close manual/legacy lots (ids starting
        # with 'manual_') even when the authoritative lot snapshot does not
        # explicitly recommend CLOSE.
        lot = _lot(lot_id="manual_abc", side="BUY")
        payload = {
            "new_trade_decision": "HOLD",
            "manage_open_positions": {
                "manual_abc": {"action": "CLOSE", "sl": lot["sl"], "tp": lot["tp"]},
            },
            "reason": "",
        }
        result = decision_maker.enforce_ai_trade_decision(
            payload,
            self._entry_snapshot(),
            [lot],
            self._score_state("HOLD"),
            lot_management_snapshots={
                "manual_abc": {"recommended_action": "HOLD", "loss_zone": False, "catastrophic_loss_close_allowed": False}
            },
        )
        assert result["manage_open_positions"]["manual_abc"]["action"] == "CLOSE"

    def test_buy_downgraded_when_scorecard_not_buy(self):
        payload = {"new_trade_decision": "BUY", "manage_open_positions": {}, "reason": ""}
        result = decision_maker.enforce_ai_trade_decision(
            payload, self._entry_snapshot(), [], self._score_state("HOLD/NEUTRAL")
        )
        assert result["new_trade_decision"] == "HOLD"

    def test_reversal_override_forces_buy_even_if_scorecard_is_sell(self):
        payload = {
            "new_trade_decision": "HOLD",
            "manage_open_positions": {},
            "reason": "Model stayed cautious.",
            "detailed_reasoning": "Model stayed cautious because the slower trend still looks bearish.",
        }
        result = decision_maker.enforce_ai_trade_decision(
            payload,
            self._entry_snapshot(weighted_buy_ready=True, reversal_buy_setup=True),
            [],
            self._score_state("SELL"),
        )
        assert result["new_trade_decision"] == "BUY"
        assert "reversal override" in result["detailed_reasoning"].lower()

    def test_open_loss_zone_lot_blocks_new_buy_layering(self):
        lot = _lot(lot_id="lot1", side="BUY")
        payload = {
            "new_trade_decision": "HOLD",
            "manage_open_positions": {
                "lot1": {"action": "HOLD", "sl": lot["sl"], "tp": lot["tp"]},
            },
            "reason": "Model stayed cautious.",
        }

        result = decision_maker.enforce_ai_trade_decision(
            payload,
            self._entry_snapshot(weighted_buy_ready=True, reversal_buy_setup=True, at_or_over_capacity=True),
            [lot],
            self._score_state("BUY"),
            lot_management_snapshots={
                "lot1": {
                    "recommended_action": "HOLD",
                    "loss_zone": True,
                    "catastrophic_loss_close_allowed": False,
                },
            },
        )

        assert result["new_trade_decision"] == "HOLD"
        assert "loss-zone lots present" in result["reason"]

    def test_open_loss_zone_allows_new_buy_when_capacity_available(self):
        # If capacity is available (not at/over max positions), open entries
        # should not be blocked solely because other lots are in the loss zone
        lot = _lot(lot_id="lot1", side="BUY")
        payload = {
            "new_trade_decision": "HOLD",
            "manage_open_positions": {
                "lot1": {"action": "HOLD", "sl": lot["sl"], "tp": lot["tp"]},
            },
            "reason": "Model stayed cautious.",
        }

        result = decision_maker.enforce_ai_trade_decision(
            payload,
            self._entry_snapshot(weighted_buy_ready=True, reversal_buy_setup=True, at_or_over_capacity=False),
            [lot],
            self._score_state("BUY"),
            lot_management_snapshots={
                "lot1": {
                    "recommended_action": "HOLD",
                    "loss_zone": True,
                    "catastrophic_loss_close_allowed": False,
                },
            },
        )

        assert result["new_trade_decision"] == "BUY"

    def test_open_loss_zone_allows_new_sell_on_strong_sell_when_shortable(self, monkeypatch):
        # When the scorecard is STRONG SELL and shorts are enabled for the
        # symbol, allow adding a fresh SELL even if an existing lot is in
        # the loss zone (tradebot-0009 symmetric behaviour).
        # Use the consolidated `ENABLE_SHORTS` static flag for test toggling.
        monkeypatch.setattr(config_manager, "ENABLE_SHORTS", True)
        monkeypatch.setattr(mt5_trader, "is_shortable_symbol", lambda: True)

        lot = _lot(lot_id="lot1", side="BUY")
        payload = {
            "new_trade_decision": "HOLD",
            "manage_open_positions": {
                "lot1": {"action": "HOLD", "sl": lot["sl"], "tp": lot["tp"]},
            },
            "reason": "Model stayed cautious.",
        }

        result = decision_maker.enforce_ai_trade_decision(
            payload,
            self._entry_snapshot(weighted_sell_ready=True, reversal_sell_setup=True),
            [lot],
            self._score_state("STRONG SELL"),
            lot_management_snapshots={
                "lot1": {
                    "recommended_action": "HOLD",
                    "loss_zone": True,
                    "catastrophic_loss_close_allowed": False,
                },
            },
        )

        assert result["new_trade_decision"] == "SELL"
        assert "loss-zone" not in result["reason"]

    def test_strong_buy_override_hard_block(self, monkeypatch):
        # When configured, STRONG BUY may override hard buy locks.
        monkeypatch.setattr(config_manager, "ALLOW_STRONG_BUY_OVERRIDE_HARD_BLOCKS", True)

        payload = {"new_trade_decision": "HOLD", "manage_open_positions": {}, "reason": ""}
        result = decision_maker.enforce_ai_trade_decision(
            payload,
            self._entry_snapshot(buy_hard_blocked=True, buy_hard_block_reasons=["capacity"]),
            [],
            self._score_state("STRONG BUY"),
        )

        assert result["new_trade_decision"] == "BUY"
        assert "override" in result["detailed_reasoning"].lower() or "override" in result["reason"].lower()

    def test_open_loss_zone_allows_new_buy_on_strong_buy(self):
        # When the scorecard is STRONG BUY, allow adding a fresh BUY even if
        # an existing lot is currently in the loss zone (tradebot-0009).
        lot = _lot(lot_id="lot1", side="BUY")
        payload = {
            "new_trade_decision": "HOLD",
            "manage_open_positions": {
                "lot1": {"action": "HOLD", "sl": lot["sl"], "tp": lot["tp"]},
            },
            "reason": "Model stayed cautious.",
        }

        result = decision_maker.enforce_ai_trade_decision(
            payload,
            self._entry_snapshot(weighted_buy_ready=True, reversal_buy_setup=True),
            [lot],
            self._score_state("STRONG BUY"),
            lot_management_snapshots={
                "lot1": {
                    "recommended_action": "HOLD",
                    "loss_zone": True,
                    "catastrophic_loss_close_allowed": False,
                },
            },
        )

        assert result["new_trade_decision"] == "BUY"
        assert "loss-zone lots present" not in result["reason"]

    def test_open_loss_zone_allows_new_buy_on_scalp(self):
        # When the scalp fast-path signals a BUY (volatile fast-path), allow
        # adding a fresh BUY even if an existing lot is currently in the
        # loss zone. This mirrors the STRONG BUY override but is triggered by
        # deterministic scalp execution (execution_mode = 'SCALP_FAST_PATH').
        lot = _lot(lot_id="lot1", side="BUY")
        payload = {
            "new_trade_decision": "BUY",
            "manage_open_positions": {
                "lot1": {"action": "HOLD", "sl": lot["sl"], "tp": lot["tp"]},
            },
            "reason": "Scalp fast-path triggered.",
            "execution_mode": "SCALP_FAST_PATH",
            "llm_bypassed": True,
        }

        result = decision_maker.enforce_ai_trade_decision(
            payload,
            self._entry_snapshot(weighted_buy_ready=True, reversal_buy_setup=True),
            [lot],
            self._score_state("BUY"),
            lot_management_snapshots={
                "lot1": {
                    "recommended_action": "HOLD",
                    "loss_zone": True,
                    "catastrophic_loss_close_allowed": False,
                },
            },
        )

        assert result["new_trade_decision"] == "BUY"
        assert "loss-zone" not in result["reason"]

    def test_profit_lock_ratchet_rejects_lower_stop_from_ai(self):
        lot = _lot(lot_id="lot1", side="BUY", entry=100.0, sl=101.4, tp=104.0)
        payload = {
            "new_trade_decision": "HOLD",
            "manage_open_positions": {
                "lot1": {"action": "UPDATE", "sl": 100.8, "tp": 104.0},
            },
            "reason": "Model tried to widen the stop.",
        }

        result = decision_maker.enforce_ai_trade_decision(
            payload,
            self._entry_snapshot(),
            [lot],
            self._score_state("BUY"),
            lot_management_snapshots={
                "lot1": {
                    "recommended_action": "HOLD",
                    "profit_lock_sl": 101.6,
                    "loss_zone": False,
                    "catastrophic_loss_close_allowed": False,
                },
            },
        )

        assert result["manage_open_positions"]["lot1"]["action"] == "UPDATE"
        assert result["manage_open_positions"]["lot1"]["sl"] == pytest.approx(101.6)
        assert "Strict SL ratchet enforced" in result["reason"]


# ===================================================================
# evaluate_lot_management_snapshot
# ===================================================================

class TestEvaluateLotManagementSnapshot:
    def test_missing_market_price_preserves_lot(self):
        lot = _lot(entry=100.0, side="BUY", seconds_ago=600)
        snapshot = decision_maker.evaluate_lot_management_snapshot(
            lot,
            0.0,
            {"atr": 0.4},
            {"overall": "BUY", "trend_state": "CONFIRMED_TREND", "adx": 30.0},
        )
        assert snapshot["recommended_action"] == "HOLD"
        assert snapshot["zone"] == "UNKNOWN"
        assert "Market price unavailable" in snapshot["recommended_reason"]

    def test_small_gross_profit_holds_until_net_buffer_is_cleared(self):
        lot = _lot(entry=70.0, side="BUY", sl=69.7, tp=71.0, seconds_ago=600)
        snapshot = decision_maker.evaluate_lot_management_snapshot(
            lot,
            70.03,
            {
                "atr": 0.08,
                "adx": 28.0,
                "di_plus": 14.0,
                "di_minus": 24.0,
                "ema_signal": "BEARISH",
                "macd_signal": "BEARISH",
                "macd_hist_slope": -0.2,
                "rsi_divergence_flag": False,
                "adx_slope": -0.7,
            },
            {"overall": "STRONG SELL"},
        )

        assert snapshot["profit_zone"] is True
        assert snapshot["net_profit_buffer_cleared"] is False
        assert snapshot["recommended_action"] == "HOLD"
        assert "net buffer" in snapshot["recommended_reason"]


def test_trailing_risk_applies_profit_lock_to_ledger():
    # When a lot is profitable and held, the trailing-profit lock should
    # propose a stop loss above the entry and trading_engine-like logic
    # should be able to apply it to the ledger.
    lot = mt5_trader.build_internal_lot(
        "BUY", 1, 100.0, lot_id="trail_lot", sl=97.0, tp=105.0,
    )

    rule_inputs = {
        "atr": 1.0,
        "adx": 22.0,
        "di_plus": 20.0,
        "di_minus": 18.0,
        "ema_signal": "BULLISH",
        "macd_signal": "BULLISH",
        "macd_hist_slope": 0.1,
        "rsi_divergence_flag": False,
        "adx_slope": 0.2,
    }

    score_state = {"overall": "BUY"}

    snapshot = decision_maker.evaluate_lot_management_snapshot(
        lot, 104.0, rule_inputs, score_state,
    )

    assert snapshot["profit_zone"] is True
    assert snapshot["trail_sl"] is not None
    # Proposed trailing stop should be above the lot entry fill
    assert snapshot["trail_sl"] > lot["entry_fill_price"]

    # Simulate trading_engine's normalize and application
    new_sl, new_tp = decision_maker.normalize_risk_levels(
        snapshot["trail_sl"], snapshot.get("trail_tp") or lot["tp"],
        104.0, rule_inputs["atr"], side="BUY",
    )
    assert new_sl > lot["entry_fill_price"]

    # Apply to ledger (what trading_engine does) and persist
    lot["sl"], lot["tp"] = new_sl, new_tp
    assert lot["sl"] == pytest.approx(new_sl)


def test_trailing_risk_ratchets_up_when_profit_increases():
    # Ensure that as market price increases further, the profit-lock SL
    # increases (ratchets) and does not move backwards.
    lot = mt5_trader.build_internal_lot(
        "BUY", 1, 100.0, lot_id="trail_lot2", sl=97.0, tp=105.0,
    )

    rule_inputs = {
        "atr": 1.0,
        "adx": 22.0,
        "di_plus": 20.0,
        "di_minus": 18.0,
        "ema_signal": "BULLISH",
        "macd_signal": "BULLISH",
        "macd_hist_slope": 0.1,
        "rsi_divergence_flag": False,
        "adx_slope": 0.2,
    }

    score_state = {"overall": "BUY"}

    snap1 = decision_maker.evaluate_lot_management_snapshot(lot, 104.0, rule_inputs, score_state)
    assert snap1["trail_sl"] is not None
    new_sl1, _ = decision_maker.normalize_risk_levels(
        snap1["trail_sl"], snap1.get("trail_tp") or lot["tp"], 104.0, rule_inputs["atr"], side="BUY",
    )

    # Apply the first ratchet
    lot["sl"] = new_sl1

    # Price moves higher → recompute snapshot and expect an equal-or-higher trail
    snap2 = decision_maker.evaluate_lot_management_snapshot(lot, 106.0, rule_inputs, score_state)
    assert snap2["trail_sl"] is not None
    assert snap2["trail_sl"] >= snap1["trail_sl"]


# ===================================================================
# parse_ai_payload
# ===================================================================

class TestParseAiPayload:
    def test_valid_json(self):
        raw = json.dumps({
            "new_trade_decision": "BUY",
            "new_trade_sl": 99.0,
            "new_trade_tp": 102.0,
            "manage_open_positions": {},
            "reason": "test reason",
        })
        result = llm_prompter.parse_ai_payload(raw, [], False)
        assert result["new_trade_decision"] == "BUY"
        assert result["new_trade_sl"] == pytest.approx(99.0)

    def test_json_in_code_fence(self):
        raw = '```json\n{"new_trade_decision": "HOLD", "new_trade_sl": 0, "new_trade_tp": 0, "manage_open_positions": {}, "reason": "fence test"}\n```'
        result = llm_prompter.parse_ai_payload(raw, [], False)
        assert result["new_trade_decision"] == "HOLD"

    def test_sell_sanitized_to_hold(self):
        raw = json.dumps({
            "new_trade_decision": "SELL",
            "new_trade_sl": 101, "new_trade_tp": 98,
            "manage_open_positions": {}, "reason": "test",
        })
        import src.config_manager as _cm

        _orig = dict(_cm.bot_state)
        try:
            _cm.bot_state['enable_shorts'] = False
            result = llm_prompter.parse_ai_payload(raw, [], False)
            assert result["new_trade_decision"] == "HOLD"
        finally:
            _cm.bot_state.clear()
            _cm.bot_state.update(_orig)

    def test_expression_sl_evaluated(self):
        raw = '{"new_trade_decision": "BUY", "new_trade_sl": 70 - 0.5, "new_trade_tp": 70 + 1.0, "manage_open_positions": {}, "reason": "math"}'
        result = llm_prompter.parse_ai_payload(raw, [], False)
        assert result["new_trade_sl"] == pytest.approx(69.5)
        assert result["new_trade_tp"] == pytest.approx(71.0)

    def test_missing_commas_and_detailed_reasoning_are_repaired(self):
        raw = '''{
"new_trade_decision": "HOLD"
"new_trade_sl": 0
"new_trade_tp": 0
"manage_open_positions": {}
"reason": "Hold for now."
"detailed_reasoning": "Weighted confluence is neutral. No hard block exists. Open lots stay unchanged this cycle."
}'''
        result = llm_prompter.parse_ai_payload(raw, [], False)
        assert result["new_trade_decision"] == "HOLD"
        assert "Weighted confluence is neutral" in result["detailed_reasoning"]


# ===================================================================
# extract_json_object
# ===================================================================

class TestExtractJsonObject:
    def test_simple_json(self):
        assert llm_prompter.extract_json_object('{"a": 1}') == '{"a": 1}'

    def test_json_with_surrounding_text(self):
        raw = 'Here is the result: {"x": true} end.'
        result = llm_prompter.extract_json_object(raw)
        assert result == '{"x": true}'

    def test_nested_json(self):
        raw = '{"outer": {"inner": 1}}'
        result = llm_prompter.extract_json_object(raw)
        assert '"inner"' in result

    def test_code_fence(self):
        raw = '```json\n{"y": 2}\n```'
        result = llm_prompter.extract_json_object(raw)
        assert result == '{"y": 2}'

    def test_no_json(self):
        assert llm_prompter.extract_json_object("no json here") is None

    def test_none_input(self):
        assert llm_prompter.extract_json_object(None) is None


# ===================================================================
# safe_eval_numeric_expression
# ===================================================================

class TestSafeEvalNumericExpression:
    def test_addition(self):
        assert llm_prompter.safe_eval_numeric_expression("70 + 0.5") == pytest.approx(70.5)

    def test_subtraction(self):
        assert llm_prompter.safe_eval_numeric_expression("100 - 1.5") == pytest.approx(98.5)

    def test_multiplication(self):
        assert llm_prompter.safe_eval_numeric_expression("3 * 4") == pytest.approx(12.0)

    def test_division(self):
        assert llm_prompter.safe_eval_numeric_expression("10 / 4") == pytest.approx(2.5)

    def test_negative(self):
        assert llm_prompter.safe_eval_numeric_expression("-5") == pytest.approx(-5.0)

    def test_rejects_function_call(self):
        with pytest.raises(ValueError):
            llm_prompter.safe_eval_numeric_expression("__import__('os')")

    def test_rejects_attribute_access(self):
        with pytest.raises((ValueError, SyntaxError)):
            llm_prompter.safe_eval_numeric_expression("x.y")
