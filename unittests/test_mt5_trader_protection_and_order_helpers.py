import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src import config_manager
from src import mt5_trader
from src import trading_engine


class _DummyOrderClass:
    BRACKET = "BRACKET"
    OCO = "OCO"


class _DummyOrderSide:
    BUY = "BUY"
    SELL = "SELL"


class _DummyTimeInForce:
    GTC = "GTC"


class _DummyQueryOrderStatus:
    OPEN = "OPEN"


class _RequestBase:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _DummyGetOrdersRequest(_RequestBase):
    pass


class _DummyGetOrderByIdRequest(_RequestBase):
    pass


class _DummyReplaceOrderRequest(_RequestBase):
    pass


class _DummyTakeProfitRequest(_RequestBase):
    pass


class _DummyStopLossRequest(_RequestBase):
    pass


class _DummyMarketOrderRequest(_RequestBase):
    pass


class _DummyLimitOrderRequest(_RequestBase):
    pass


@pytest.fixture(autouse=True)
def _patch_broker_sdk_helpers(monkeypatch):
    request_module = SimpleNamespace(
        GetOrdersRequest=_DummyGetOrdersRequest,
        GetOrderByIdRequest=_DummyGetOrderByIdRequest,
        ReplaceOrderRequest=_DummyReplaceOrderRequest,
        TakeProfitRequest=_DummyTakeProfitRequest,
        StopLossRequest=_DummyStopLossRequest,
        MarketOrderRequest=_DummyMarketOrderRequest,
        LimitOrderRequest=_DummyLimitOrderRequest,
    )
    enum_module = SimpleNamespace(
        OrderClass=_DummyOrderClass,
        OrderSide=_DummyOrderSide,
        TimeInForce=_DummyTimeInForce,
        QueryOrderStatus=_DummyQueryOrderStatus,
    )
    monkeypatch.setattr(mt5_trader, "_get_trading_requests_module", lambda: request_module)
    monkeypatch.setattr(mt5_trader, "_get_trading_enums_module", lambda: enum_module)
    monkeypatch.setattr(trading_engine, "_get_trading_requests_module", lambda: request_module)
    monkeypatch.setattr(trading_engine, "_get_trading_enums_module", lambda: enum_module)


def _build_bracket_parent(entry_order_id="entry-1", tp_price=71.8, sl_price=69.1):
    return {
        "id": entry_order_id,
        "order_class": "bracket",
        "side": "buy",
        "type": "market",
        "client_order_id": "entry_client_1",
        "legs": [
            {
                "id": "tp-1",
                "order_class": "bracket",
                "side": "sell",
                "type": "limit",
                "status": "new",
                "limit_price": tp_price,
            },
            {
                "id": "sl-1",
                "order_class": "bracket",
                "side": "sell",
                "type": "stop",
                "status": "new",
                "stop_price": sl_price,
            },
        ],
    }


class TestBrokerOrderPriceHelpers:
    def test_normalize_stock_order_price_respects_broker_sub_penny_rules(self):
        assert mt5_trader.normalize_stock_order_price(70.123) == pytest.approx(70.12)
        assert mt5_trader.normalize_stock_order_price(0.123456) == pytest.approx(0.1235)

    def test_build_minimal_ledger_from_position_preserves_broker_protection(self):
        ledger = mt5_trader.build_minimal_ledger_from_position(
            SimpleNamespace(
                ticket=7001,
                qty=0.01,
                side="BUY",
                avg_entry_price=70.0,
                sl=69.1,
                tp=71.8,
                comment="tradebot_entry",
            ),
            70.5,
        )

        assert len(ledger) == 1
        assert ledger[0]["qty"] == 1
        assert ledger[0]["broker_volume"] == pytest.approx(0.01)
        assert ledger[0]["sl"] == pytest.approx(69.1)
        assert ledger[0]["tp"] == pytest.approx(71.8)
        assert ledger[0]["broker_position_ticket"] == 7001
        assert ledger[0]["entry_order_id"] == "entry:7001"
        assert ledger[0]["risk_order_group_id"] == "risk:7001"
        assert ledger[0]["tp_order_id"] == "tp:7001"
        assert ledger[0]["sl_order_id"] == "sl:7001"

    def test_prepare_broker_protective_prices_enforces_long_stop_gap(self):
        prices = mt5_trader.prepare_broker_protective_prices(
            "BUY", 70.0, 70.0, 70.0,
        )

        assert prices["sl"] == pytest.approx(69.99)
        assert prices["tp"] == pytest.approx(70.01)
        assert prices["tp"] > prices["sl"]

    def test_prepare_broker_protective_prices_enforces_short_stop_gap(self):
        prices = mt5_trader.prepare_broker_protective_prices(
            "SELL", 70.0, 70.0, 70.0,
        )

        assert prices["sl"] == pytest.approx(70.01)
        assert prices["tp"] == pytest.approx(69.99)
        assert prices["tp"] < prices["sl"]

    def test_prepare_broker_protective_prices_enforces_long_take_profit_gap(self):
        prices = mt5_trader.prepare_broker_protective_prices(
            "BUY", 70.0, 69.95, 70.01,
            minimum_stop_gap=0.02,
        )

        assert prices["sl"] == pytest.approx(69.95)
        assert prices["tp"] == pytest.approx(70.02)

    def test_prepare_broker_protective_prices_enforces_short_take_profit_gap(self):
        prices = mt5_trader.prepare_broker_protective_prices(
            "SELL", 70.0, 70.05, 69.99,
            minimum_stop_gap=0.02,
        )

        assert prices["sl"] == pytest.approx(70.05)
        assert prices["tp"] == pytest.approx(69.98)


class TestOpenOrderClassification:
    def test_lot_metadata_identifiers_are_json_serializable(self):
        lot_id = uuid.uuid4()
        entry_order_id = uuid.uuid4()
        lot = mt5_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id=lot_id, entry_order_id=entry_order_id, sl=69.1, tp=71.8,
        )
        mt5_trader._apply_lot_protection_metadata(
            lot,
            {
                "risk_order_group_id": uuid.uuid4(),
                "risk_order_class": "OCO",
                "risk_client_order_id": uuid.uuid4(),
                "tp_order_id": uuid.uuid4(),
                "sl_order_id": uuid.uuid4(),
            },
        )

        json.dumps([lot], indent=2)

        assert lot["id"] == str(lot_id)
        assert lot["entry_order_id"] == str(entry_order_id)
        assert isinstance(lot["risk_order_group_id"], str)

    def test_split_open_orders_by_role_keeps_protection_non_blocking(self):
        lot = mt5_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="lot_a", sl=69.1, tp=71.8,
        )
        lot.update({
            "risk_order_group_id": "oco-parent",
            "risk_order_class": "OCO",
            "risk_client_order_id": "risk_lot_a_1234",
            "tp_order_id": "tp-1",
            "sl_order_id": "sl-1",
        })

        open_orders = [
            {
                "id": "tp-1",
                "client_order_id": "risk_lot_a_1234",
                "order_class": "oco",
                "side": "sell",
                "type": "limit",
            },
            {
                "id": "bracket-leg-1",
                "order_class": "bracket",
                "side": "sell",
                "type": "stop",
            },
            {
                "id": "manual-close",
                "order_class": "simple",
                "side": "sell",
                "type": "market",
            },
        ]

        blocking, protective = mt5_trader.split_open_orders_by_role(open_orders, [lot])

        assert [order["id"] for order in blocking] == ["manual-close"]
        assert {order["id"] for order in protective} == {"tp-1", "bracket-leg-1"}


class TestLotBrokerProtectionSync:
    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_hydrates_bracket_legs(self, monkeypatch):
        lot = mt5_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="lot_a", entry_order_id="entry-1", sl=69.1, tp=71.8,
        )

        class DummyClient:
            def get_order_by_id(self, order_id, *args, **kwargs):
                assert order_id == "entry-1"
                return _build_bracket_parent(entry_order_id=order_id)

        monkeypatch.setattr(mt5_trader, "trading_client", DummyClient())

        result = await mt5_trader.sync_lot_broker_protection(lot, 70.0)

        assert result["status"] == "linked"
        assert lot["risk_order_group_id"] == "entry-1"
        assert lot["risk_order_class"] == "BRACKET"
        assert lot["tp_order_id"] == "tp-1"
        assert lot["sl_order_id"] == "sl-1"

    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_replaces_existing_oco_prices(self, monkeypatch):
        lot = mt5_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="lot_a", sl=69.1, tp=71.8,
        )
        lot.update({
            "risk_order_group_id": "oco-parent",
            "risk_order_class": "OCO",
            "risk_client_order_id": "risk_lot_a_1234",
            "tp_order_id": "oco-parent",
            "sl_order_id": "sl-1",
        })

        class DummyClient:
            def __init__(self):
                self.tp_price = 71.5
                self.sl_price = 69.5
                self.replace_calls = []

            def get_order_by_id(self, order_id, *args, **kwargs):
                assert order_id == "oco-parent"
                return {
                    "id": "oco-parent",
                    "order_class": "oco",
                    "client_order_id": "risk_lot_a_1234",
                    "side": "sell",
                    "type": "limit",
                    "limit_price": self.tp_price,
                    "legs": [
                        {
                            "id": "sl-1",
                            "order_class": "oco",
                            "side": "sell",
                            "type": "stop",
                            "stop_price": self.sl_price,
                        },
                    ],
                }

            def replace_order_by_id(self, order_id, order_data=None):
                limit_price = getattr(order_data, "limit_price", None)
                stop_price = getattr(order_data, "stop_price", None)
                if limit_price is not None:
                    self.tp_price = float(limit_price)
                if stop_price is not None:
                    self.sl_price = float(stop_price)
                self.replace_calls.append((order_id, limit_price, stop_price))
                return {"id": "oco-parent"}

        dummy_client = DummyClient()
        monkeypatch.setattr(mt5_trader, "trading_client", dummy_client)

        result = await mt5_trader.sync_lot_broker_protection(lot, 70.0)

        assert result["status"] == "updated"
        assert len(dummy_client.replace_calls) == 2
        assert dummy_client.tp_price == pytest.approx(71.8)
        assert dummy_client.sl_price == pytest.approx(69.1)

    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_creates_oco_for_legacy_lot(self, monkeypatch):
        lot = mt5_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="legacy_lot", sl=69.1, tp=71.8,
        )

        class DummyClient:
            def __init__(self):
                self.submitted_request = None

            def submit_order(self, order_request):
                self.submitted_request = order_request
                return {
                    "id": "oco-parent",
                    "status": "accepted",
                    "client_order_id": order_request.client_order_id,
                    "order_class": "oco",
                    "side": "sell",
                    "type": "limit",
                    "limit_price": order_request.limit_price,
                }

            def get_order_by_id(self, order_id, *args, **kwargs):
                assert order_id == "oco-parent"
                return {
                    "id": "oco-parent",
                    "order_class": "oco",
                    "client_order_id": self.submitted_request.client_order_id,
                    "side": "sell",
                    "type": "limit",
                    "limit_price": self.submitted_request.limit_price,
                    "legs": [
                        {
                            "id": "sl-1",
                            "order_class": "oco",
                            "side": "sell",
                            "type": "stop",
                            "stop_price": self.submitted_request.stop_loss.stop_price,
                        },
                    ],
                }

        dummy_client = DummyClient()
        monkeypatch.setattr(mt5_trader, "trading_client", dummy_client)

        result = await mt5_trader.sync_lot_broker_protection(lot, 70.0)

        assert result["status"] == "created"
        assert str(dummy_client.submitted_request.order_class).upper().endswith("OCO")
        assert float(dummy_client.submitted_request.take_profit.limit_price) == pytest.approx(71.8)
        assert float(dummy_client.submitted_request.stop_loss.stop_price) == pytest.approx(69.1)
        assert lot["risk_order_group_id"] == "oco-parent"
        assert lot["risk_order_class"] == "OCO"
        assert lot["tp_order_id"] == "oco-parent"
        assert lot["sl_order_id"] == "sl-1"

    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_tracks_broker_adjusted_prices(self, monkeypatch):
        lot = mt5_trader.build_internal_lot(
            "BUY", 1, 92.0, lot_id="broker_lot", sl=91.6, tp=91.92,
        )
        lot.update({
            "risk_order_group_id": "oco-parent",
            "risk_order_class": "OCO",
            "risk_client_order_id": "risk_broker_lot_1234",
            "tp_order_id": "oco-parent",
            "sl_order_id": "sl-1",
        })

        class DummyClient:
            def __init__(self):
                self.tp_price = 93.969
                self.sl_price = 91.6
                self.replace_calls = []

            def get_order_by_id(self, order_id, *args, **kwargs):
                assert order_id == "oco-parent"
                return {
                    "id": "oco-parent",
                    "order_class": "oco",
                    "client_order_id": "risk_broker_lot_1234",
                    "side": "sell",
                    "type": "limit",
                    "limit_price": self.tp_price,
                    "legs": [
                        {
                            "id": "sl-1",
                            "order_class": "oco",
                            "side": "sell",
                            "type": "stop",
                            "stop_price": self.sl_price,
                        },
                    ],
                }

            def replace_order_by_id(self, order_id, order_data=None):
                self.replace_calls.append((order_id, getattr(order_data, "limit_price", None), getattr(order_data, "stop_price", None)))
                return {"id": "oco-parent"}

        dummy_client = DummyClient()
        monkeypatch.setattr(mt5_trader, "trading_client", dummy_client)

        result = await mt5_trader.sync_lot_broker_protection(lot, 92.784)

        assert result["status"] in {"linked", "updated"}
        assert lot["tp"] == pytest.approx(93.969)
        assert result["tp"] == pytest.approx(93.969)

    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_links_existing_related_order(self, monkeypatch):
        lot = mt5_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="legacy_lot", sl=69.1, tp=71.8,
        )
        error_payload = {
            "available": "0",
            "code": 40310000,
            "existing_qty": "1",
            "held_for_orders": "1",
            "message": "insufficient qty available for order (requested: 1, available: 0)",
            "related_orders": ["oco-parent"],
            "symbol": config_manager.TARGET_SYMBOL,
        }

        class DummyClient:
            def submit_order(self, order_request):
                raise Exception(json.dumps(error_payload))

            def get_order_by_id(self, order_id, *args, **kwargs):
                assert order_id == "oco-parent"
                return {
                    "id": "oco-parent",
                    "order_class": "oco",
                    "client_order_id": "risk_legacy_lot_1234",
                    "side": "sell",
                    "type": "limit",
                    "limit_price": 71.8,
                    "legs": [
                        {
                            "id": "sl-1",
                            "order_class": "oco",
                            "side": "sell",
                            "type": "stop",
                            "stop_price": 69.1,
                        },
                    ],
                }

        dummy_client = DummyClient()
        monkeypatch.setattr(mt5_trader, "trading_client", dummy_client)

        result = await mt5_trader.sync_lot_broker_protection(lot, 70.0)

        assert result["status"] == "linked"
        assert result["error"] is None
        assert lot["risk_order_group_id"] == "oco-parent"
        assert lot["risk_order_class"] == "OCO"
        assert lot["tp_order_id"] == "oco-parent"
        assert lot["sl_order_id"] == "sl-1"

    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_handles_no_changes_gracefully(self, monkeypatch):
        """When the broker returns a 'No changes' (code 10025) response while
        attempting to replace order prices, the sync should treat it as
        informational and not surface an error in the result nor spam action logs.
        """
        lot = mt5_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="lot_no_change", sl=69.1, tp=71.8,
        )
        lot.update({
            "risk_order_group_id": "oco-parent",
            "risk_order_class": "OCO",
            "risk_client_order_id": "risk_lot_no_change",
            "tp_order_id": "oco-parent",
            "sl_order_id": "sl-1",
        })

        class DummyClient:
            def get_order_by_id(self, order_id, *args, **kwargs):
                assert order_id == "oco-parent"
                return {
                    "id": "oco-parent",
                    "order_class": "oco",
                    "client_order_id": "risk_lot_no_change",
                    "side": "sell",
                    "type": "limit",
                    "limit_price": 71.5,
                    "legs": [
                        {
                            "id": "sl-1",
                            "order_class": "oco",
                            "side": "sell",
                            "type": "stop",
                            "stop_price": 69.5,
                        },
                    ],
                }

            def replace_order_by_id(self, order_id, order_data=None):
                # Simulate broker returning a JSON error indicating no changes
                raise Exception(json.dumps({
                    "code": 10025,
                    "message": "No changes",
                    "symbol": config_manager.TARGET_SYMBOL,
                }))

        dummy_client = DummyClient()
        monkeypatch.setattr(mt5_trader, "trading_client", dummy_client)

        result = await mt5_trader.sync_lot_broker_protection(lot, 70.0)

        assert result["error"] is None
        # Should not append a failure action log for a benign 'no changes' response
        assert all("Broker protection sync failed" not in a for a in result.get("action_logs", []))


class TestBracketEntrySubmission:
    @pytest.mark.asyncio
    async def test_submit_new_entry_order_uses_bracket_order(self, monkeypatch):
        captured = {}

        async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
            captured["request"] = order_request
            captured["symbol"] = symbol
            captured["price"] = price
            captured["context"] = context
            return {"id": "entry-1", "status": "accepted"}

        monkeypatch.setattr(trading_engine, "get_default_entry_volume", lambda symbol: 1)
        monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)

        result = await trading_engine._submit_new_entry_order(
            MagicMock(bot=AsyncMock()),
            "BUY",
            [],
            70.0,
            "Strong scorecard",
            {"short_entries_available": True},
            0,
            3,
            fast_path_trade=False,
            entry_sl=69.1,
            entry_tp=71.8,
            atr_value=0.2,
            roll_date_active=False,
        )

        order_request = captured["request"]
        assert captured["symbol"] == config_manager.TARGET_SYMBOL
        assert str(order_request.order_class).upper().endswith("BRACKET")
        assert float(order_request.take_profit.limit_price) == pytest.approx(71.8)
        assert float(order_request.stop_loss.stop_price) == pytest.approx(69.1)
        assert result["submitted_buy_count"] == 1

    @pytest.mark.asyncio
    async def test_submit_new_entry_order_uses_broker_default_entry_volume(self, monkeypatch):
        captured = {}

        async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
            captured["request"] = order_request
            return {"id": "entry-1", "status": "accepted"}

        monkeypatch.setattr(trading_engine, "get_default_entry_volume", lambda symbol: 0.01)
        monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)

        result = await trading_engine._submit_new_entry_order(
            MagicMock(bot=AsyncMock()),
            "BUY",
            [],
            70.0,
            "Sized by broker minimum",
            {"short_entries_available": True},
            0,
            3,
            fast_path_trade=False,
            entry_sl=69.1,
            entry_tp=71.8,
            atr_value=0.2,
            roll_date_active=False,
        )

        assert captured["request"].qty == pytest.approx(0.01)
        assert result["submitted_buy_count"] == 1

    @pytest.mark.asyncio
    async def test_submit_new_entry_order_buffers_market_stop_gap(self, monkeypatch):
        captured = {}

        async def fake_get_latest_quote_snapshot(symbol):
            assert symbol == config_manager.TARGET_SYMBOL
            return None

        async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
            captured["request"] = order_request
            return {"id": "entry-1", "status": "accepted"}

        monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
        monkeypatch.setattr(trading_engine, "get_default_entry_volume", lambda symbol: 1)
        monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)

        result = await trading_engine._submit_new_entry_order(
            MagicMock(bot=AsyncMock()),
            "BUY",
            [],
            70.0,
            "Strong scorecard",
            {"short_entries_available": True},
            0,
            3,
            fast_path_trade=False,
            entry_sl=69.99,
            entry_tp=70.05,
            atr_value=0.2,
            roll_date_active=False,
        )

        order_request = captured["request"]
        assert float(order_request.stop_loss.stop_price) == pytest.approx(69.98)
        assert result["submitted_buy_count"] == 1

    @pytest.mark.asyncio
    async def test_submit_new_entry_order_buffers_market_take_profit_gap(self, monkeypatch):
        captured = {}

        async def fake_get_latest_quote_snapshot(symbol):
            assert symbol == config_manager.TARGET_SYMBOL
            return None

        async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
            captured["request"] = order_request
            return {"id": "entry-1", "status": "accepted"}

        monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
        monkeypatch.setattr(trading_engine, "get_default_entry_volume", lambda symbol: 1)
        monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)

        result = await trading_engine._submit_new_entry_order(
            MagicMock(bot=AsyncMock()),
            "BUY",
            [],
            70.0,
            "Strong scorecard",
            {"short_entries_available": True},
            0,
            3,
            fast_path_trade=False,
            entry_sl=69.90,
            entry_tp=70.01,
            atr_value=0.2,
            roll_date_active=False,
        )

        order_request = captured["request"]
        assert float(order_request.take_profit.limit_price) == pytest.approx(70.02)
        assert result["submitted_buy_count"] == 1

    @pytest.mark.asyncio
    async def test_submit_new_entry_order_uses_conservative_quote_base(self, monkeypatch):
        captured = {}

        async def fake_get_latest_quote_snapshot(symbol):
            assert symbol == config_manager.TARGET_SYMBOL
            return {
                "bid_price": 69.95,
                "ask_price": 70.05,
                "mid_price": 70.0,
            }

        async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
            captured["request"] = order_request
            return {"id": "entry-1", "status": "accepted"}

        monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
        monkeypatch.setattr(trading_engine, "get_default_entry_volume", lambda symbol: 1)
        monkeypatch.setattr(trading_engine, "safe_submit_order", fake_safe_submit_order)

        await trading_engine._submit_new_entry_order(
            MagicMock(bot=AsyncMock()),
            "BUY",
            [],
            70.0,
            "Strong scorecard",
            {"short_entries_available": True},
            0,
            3,
            fast_path_trade=False,
            entry_sl=69.94,
            entry_tp=70.10,
            atr_value=0.2,
            roll_date_active=False,
        )

        order_request = captured["request"]
        assert float(order_request.stop_loss.stop_price) == pytest.approx(69.93)
