import json
import importlib
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

importlib.import_module("alpaca.trading.requests")
importlib.import_module("alpaca.trading.enums")

from src import alpaca_trader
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
def _patch_alpaca_sdk_helpers(monkeypatch):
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
    monkeypatch.setattr(alpaca_trader, "_get_trading_requests_module", lambda: request_module)
    monkeypatch.setattr(alpaca_trader, "_get_trading_enums_module", lambda: enum_module)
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
    def test_normalize_stock_order_price_respects_alpaca_sub_penny_rules(self):
        assert alpaca_trader.normalize_stock_order_price(70.123) == pytest.approx(70.12)
        assert alpaca_trader.normalize_stock_order_price(0.123456) == pytest.approx(0.1235)

    def test_prepare_broker_protective_prices_enforces_long_stop_gap(self):
        prices = alpaca_trader.prepare_broker_protective_prices(
            "BUY", 70.0, 70.0, 70.0,
        )

        assert prices["sl"] == pytest.approx(69.99)
        assert prices["tp"] == pytest.approx(70.01)
        assert prices["tp"] > prices["sl"]

    def test_prepare_broker_protective_prices_enforces_short_stop_gap(self):
        prices = alpaca_trader.prepare_broker_protective_prices(
            "SELL", 70.0, 70.0, 70.0,
        )

        assert prices["sl"] == pytest.approx(70.01)
        assert prices["tp"] == pytest.approx(69.99)
        assert prices["tp"] < prices["sl"]

    def test_prepare_broker_protective_prices_enforces_long_take_profit_gap(self):
        prices = alpaca_trader.prepare_broker_protective_prices(
            "BUY", 70.0, 69.95, 70.01,
            minimum_stop_gap=0.02,
        )

        assert prices["sl"] == pytest.approx(69.95)
        assert prices["tp"] == pytest.approx(70.02)

    def test_prepare_broker_protective_prices_enforces_short_take_profit_gap(self):
        prices = alpaca_trader.prepare_broker_protective_prices(
            "SELL", 70.0, 70.05, 69.99,
            minimum_stop_gap=0.02,
        )

        assert prices["sl"] == pytest.approx(70.05)
        assert prices["tp"] == pytest.approx(69.98)


class TestOpenOrderClassification:
    def test_lot_metadata_identifiers_are_json_serializable(self):
        lot_id = uuid.uuid4()
        entry_order_id = uuid.uuid4()
        lot = alpaca_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id=lot_id, entry_order_id=entry_order_id, sl=69.1, tp=71.8,
        )
        alpaca_trader._apply_lot_protection_metadata(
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
        lot = alpaca_trader.build_internal_lot(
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

        blocking, protective = alpaca_trader.split_open_orders_by_role(open_orders, [lot])

        assert [order["id"] for order in blocking] == ["manual-close"]
        assert {order["id"] for order in protective} == {"tp-1", "bracket-leg-1"}


class TestLotBrokerProtectionSync:
    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_hydrates_bracket_legs(self, monkeypatch):
        lot = alpaca_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="lot_a", entry_order_id="entry-1", sl=69.1, tp=71.8,
        )

        class DummyClient:
            def get_order_by_id(self, order_id, *args, **kwargs):
                assert order_id == "entry-1"
                return _build_bracket_parent(entry_order_id=order_id)

        monkeypatch.setattr(alpaca_trader, "trading_client", DummyClient())

        result = await alpaca_trader.sync_lot_broker_protection(lot, 70.0)

        assert result["status"] == "linked"
        assert lot["risk_order_group_id"] == "entry-1"
        assert lot["risk_order_class"] == "BRACKET"
        assert lot["tp_order_id"] == "tp-1"
        assert lot["sl_order_id"] == "sl-1"

    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_replaces_existing_oco_prices(self, monkeypatch):
        lot = alpaca_trader.build_internal_lot(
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
        monkeypatch.setattr(alpaca_trader, "trading_client", dummy_client)

        result = await alpaca_trader.sync_lot_broker_protection(lot, 70.0)

        assert result["status"] == "updated"
        assert len(dummy_client.replace_calls) == 2
        assert dummy_client.tp_price == pytest.approx(71.8)
        assert dummy_client.sl_price == pytest.approx(69.1)

    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_creates_oco_for_legacy_lot(self, monkeypatch):
        lot = alpaca_trader.build_internal_lot(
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
        monkeypatch.setattr(alpaca_trader, "trading_client", dummy_client)

        result = await alpaca_trader.sync_lot_broker_protection(lot, 70.0)

        assert result["status"] == "created"
        assert str(dummy_client.submitted_request.order_class).upper().endswith("OCO")
        assert float(dummy_client.submitted_request.take_profit.limit_price) == pytest.approx(71.8)
        assert float(dummy_client.submitted_request.stop_loss.stop_price) == pytest.approx(69.1)
        assert lot["risk_order_group_id"] == "oco-parent"
        assert lot["risk_order_class"] == "OCO"
        assert lot["tp_order_id"] == "oco-parent"
        assert lot["sl_order_id"] == "sl-1"

    @pytest.mark.asyncio
    async def test_sync_lot_broker_protection_links_existing_related_order(self, monkeypatch):
        lot = alpaca_trader.build_internal_lot(
            "BUY", 1, 70.0, lot_id="legacy_lot", sl=69.1, tp=71.8,
        )
        error_payload = {
            "available": "0",
            "code": 40310000,
            "existing_qty": "1",
            "held_for_orders": "1",
            "message": "insufficient qty available for order (requested: 1, available: 0)",
            "related_orders": ["oco-parent"],
            "symbol": "USO",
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
        monkeypatch.setattr(alpaca_trader, "trading_client", dummy_client)

        result = await alpaca_trader.sync_lot_broker_protection(lot, 70.0)

        assert result["status"] == "linked"
        assert result["error"] is None
        assert lot["risk_order_group_id"] == "oco-parent"
        assert lot["risk_order_class"] == "OCO"
        assert lot["tp_order_id"] == "oco-parent"
        assert lot["sl_order_id"] == "sl-1"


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
        assert captured["symbol"] == "USO"
        assert str(order_request.order_class).upper().endswith("BRACKET")
        assert float(order_request.take_profit.limit_price) == pytest.approx(71.8)
        assert float(order_request.stop_loss.stop_price) == pytest.approx(69.1)
        assert result["submitted_buy_count"] == 1

    @pytest.mark.asyncio
    async def test_submit_new_entry_order_buffers_market_stop_gap(self, monkeypatch):
        captured = {}

        async def fake_get_latest_quote_snapshot(symbol):
            assert symbol == "USO"
            return None

        async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
            captured["request"] = order_request
            return {"id": "entry-1", "status": "accepted"}

        monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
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
            assert symbol == "USO"
            return None

        async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
            captured["request"] = order_request
            return {"id": "entry-1", "status": "accepted"}

        monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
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
            assert symbol == "USO"
            return {
                "bid_price": 69.95,
                "ask_price": 70.05,
                "mid_price": 70.0,
            }

        async def fake_safe_submit_order(app, order_request, symbol, price=None, context="Order Submit"):
            captured["request"] = order_request
            return {"id": "entry-1", "status": "accepted"}

        monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", fake_get_latest_quote_snapshot)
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
