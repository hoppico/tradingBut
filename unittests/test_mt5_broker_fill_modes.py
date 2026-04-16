import json

from types import SimpleNamespace

from src.mt5_broker import MT5TradingClient, MarketOrderRequest, OrderSide, _get_fill_mode, _send_position_sltp


def _build_mt5_stub(order_send_impl):
    return SimpleNamespace(
        ORDER_FILLING_FOK=0,
        ORDER_FILLING_IOC=1,
        ORDER_FILLING_RETURN=2,
        ORDER_FILLING_BOC=3,
        SYMBOL_TRADE_EXECUTION_REQUEST=0,
        SYMBOL_TRADE_EXECUTION_INSTANT=1,
        SYMBOL_TRADE_EXECUTION_MARKET=2,
        SYMBOL_TRADE_EXECUTION_EXCHANGE=3,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
        TRADE_ACTION_DEAL=1,
        ORDER_TIME_GTC=0,
        TRADE_RETCODE_DONE=10009,
        TRADE_RETCODE_DONE_PARTIAL=10010,
        TRADE_RETCODE_PLACED=10008,
        symbol_info=lambda symbol: SimpleNamespace(
            filling_mode=3,
            trade_exemode=2,
            trade_tick_size=0.001,
            point=0.001,
            trade_stops_level=0,
            volume_min=0.01,
            volume_step=0.01,
            volume_max=50.0,
        ),
        account_info=lambda: SimpleNamespace(margin_free=100000.0),
        order_calc_margin=lambda order_type, symbol, volume, price: volume * 10.0,
        order_send=order_send_impl,
    )


def test_market_execution_fill_modes_expand_flag_mask_to_concrete_candidates():
    mt5_module = _build_mt5_stub(lambda request_payload: None)
    symbol_info = SimpleNamespace(filling_mode=3, trade_exemode=mt5_module.SYMBOL_TRADE_EXECUTION_MARKET)

    assert _get_fill_mode(symbol_info, mt5_module) == [mt5_module.ORDER_FILLING_FOK, mt5_module.ORDER_FILLING_IOC]


def test_submit_market_order_retries_after_invalid_fill(monkeypatch):
    attempted_fill_modes = []

    def order_send(request_payload):
        attempted_fill_modes.append(request_payload["type_filling"])
        if request_payload["type_filling"] == 0:
            return SimpleNamespace(retcode=10030, comment="Unsupported filling mode")
        return SimpleNamespace(retcode=10009, comment="done", order=123, deal=123, price=91.0)

    mt5_module = _build_mt5_stub(order_send)
    client = MT5TradingClient()

    monkeypatch.setattr("src.mt5_broker._get_mt5", lambda symbol=None: mt5_module)
    monkeypatch.setattr("src.mt5_broker.resolve_broker_symbol", lambda symbol=None, reference_time=None: "USOUSD")
    monkeypatch.setattr("src.mt5_broker._get_tick", lambda symbol: SimpleNamespace(ask=91.0, bid=90.9, last=90.95))
    monkeypatch.setattr(client, "get_all_positions", lambda: [])
    monkeypatch.setattr(
        "src.mt5_broker._get_recent_position_by_ticket",
        lambda ticket, logical_symbol=None: SimpleNamespace(
            ticket=ticket,
            side=OrderSide.BUY,
            avg_entry_price=91.0,
            qty=1.0,
            sl=0.0,
            tp=0.0,
            comment="",
        ),
    )

    result = client._submit_market_order(
        MarketOrderRequest(symbol="OIL", qty=1, side=OrderSide.BUY),
    )

    assert attempted_fill_modes == [mt5_module.ORDER_FILLING_FOK, mt5_module.ORDER_FILLING_IOC]
    assert result["id"] == "entry:123"
    assert result["status"] == "filled"


def test_submit_market_order_adjusts_invalid_inline_stops_with_order_check(monkeypatch):
    sent_payloads = []

    def order_send(request_payload):
        sent_payloads.append(dict(request_payload))
        return SimpleNamespace(retcode=10009, comment="done", order=321, deal=321, price=91.05)

    def order_check(request_payload):
        if request_payload.get("sl", 0.0) >= 91.0:
            return SimpleNamespace(retcode=10016, comment="Invalid stops")
        if request_payload.get("tp", 0.0) <= 91.0:
            return SimpleNamespace(retcode=10016, comment="Invalid stops")
        return SimpleNamespace(retcode=0, comment="Done")

    mt5_module = _build_mt5_stub(order_send)
    mt5_module.order_check = order_check
    client = MT5TradingClient()

    monkeypatch.setattr("src.mt5_broker._get_mt5", lambda symbol=None: mt5_module)
    monkeypatch.setattr("src.mt5_broker.resolve_broker_symbol", lambda symbol=None, reference_time=None: "USOUSD")
    monkeypatch.setattr("src.mt5_broker._get_tick", lambda symbol: SimpleNamespace(ask=91.1, bid=91.0, last=91.05))
    monkeypatch.setattr(client, "get_all_positions", lambda: [])
    monkeypatch.setattr(
        "src.mt5_broker._get_recent_position_by_ticket",
        lambda ticket, logical_symbol=None: SimpleNamespace(
            ticket=ticket,
            side=OrderSide.BUY,
            avg_entry_price=91.05,
            qty=1.0,
            sl=90.999,
            tp=91.001,
            comment="",
        ),
    )

    result = client._submit_market_order(
        MarketOrderRequest(
            symbol="OIL",
            qty=1,
            side=OrderSide.BUY,
            stop_loss=SimpleNamespace(stop_price=91.02),
            take_profit=SimpleNamespace(limit_price=90.98),
        ),
    )

    assert sent_payloads[0]["sl"] < 91.0
    assert sent_payloads[0]["tp"] > 91.0
    assert result["id"] == "entry:321"
    assert result["status"] == "filled"


def test_send_position_sltp_adjusts_invalid_stops_with_order_check(monkeypatch):
    sent_payloads = []

    def order_send(request_payload):
        sent_payloads.append(dict(request_payload))
        return SimpleNamespace(retcode=10009, comment="done", order=654, deal=654, price=91.05)

    def order_check(request_payload):
        if request_payload.get("sl", 0.0) >= 91.0:
            return SimpleNamespace(retcode=10016, comment="Invalid stops")
        if request_payload.get("tp", 0.0) <= 91.0:
            return SimpleNamespace(retcode=10016, comment="Invalid stops")
        return SimpleNamespace(retcode=0, comment="Done")

    mt5_module = _build_mt5_stub(order_send)
    mt5_module.order_check = order_check

    monkeypatch.setattr("src.mt5_broker._get_mt5", lambda symbol=None: mt5_module)
    monkeypatch.setattr("src.mt5_broker.resolve_broker_symbol", lambda symbol=None, reference_time=None: "USOUSD")
    monkeypatch.setattr("src.mt5_broker._get_tick", lambda symbol: SimpleNamespace(ask=91.1, bid=91.0, last=91.05))
    monkeypatch.setattr(
        "src.mt5_broker._get_recent_position_by_ticket",
        lambda ticket, logical_symbol=None: SimpleNamespace(
            ticket=ticket,
            side=OrderSide.BUY,
            avg_entry_price=91.05,
            qty=1.0,
            sl=90.999,
            tp=91.001,
            comment="",
        ),
    )

    result = _send_position_sltp(654, "OIL", stop_price=91.02, limit_price=90.98)

    assert sent_payloads[0]["sl"] < 91.0
    assert sent_payloads[0]["tp"] > 91.0
    assert result["id"] == "risk:654"
    assert result["limit_price"] > 91.0


def test_submit_market_order_honors_explicit_position_id(monkeypatch):
    sent_payloads = []

    def order_send(request_payload):
        sent_payloads.append(dict(request_payload))
        return SimpleNamespace(retcode=10009, comment="done", order=777, deal=777, price=91.0)

    mt5_module = _build_mt5_stub(order_send)
    client = MT5TradingClient()

    monkeypatch.setattr("src.mt5_broker._get_mt5", lambda symbol=None: mt5_module)
    monkeypatch.setattr("src.mt5_broker.resolve_broker_symbol", lambda symbol=None, reference_time=None: "USOUSD")
    monkeypatch.setattr("src.mt5_broker._get_tick", lambda symbol: SimpleNamespace(ask=91.0, bid=90.9, last=90.95))
    monkeypatch.setattr(
        client,
        "get_all_positions",
        lambda: [SimpleNamespace(ticket=123, symbol="OIL", side=OrderSide.BUY)],
    )
    monkeypatch.setattr(
        "src.mt5_broker._get_recent_position_by_ticket",
        lambda ticket, logical_symbol=None: None,
    )

    client._submit_market_order(
        MarketOrderRequest(symbol="OIL", qty=1, side=OrderSide.SELL, position_id=999),
    )

    assert sent_payloads[0]["position"] == 999


def test_submit_market_order_prechecks_no_money_with_margin_details(monkeypatch):
    mt5_module = _build_mt5_stub(lambda request_payload: (_ for _ in ()).throw(AssertionError("order_send should not run")))
    mt5_module.account_info = lambda: SimpleNamespace(margin_free=5.0)
    mt5_module.order_calc_margin = lambda order_type, symbol, volume, price: 7.75
    client = MT5TradingClient()

    monkeypatch.setattr("src.mt5_broker._get_mt5", lambda symbol=None: mt5_module)
    monkeypatch.setattr("src.mt5_broker.resolve_broker_symbol", lambda symbol=None, reference_time=None: "USOUSD")
    monkeypatch.setattr("src.mt5_broker._get_tick", lambda symbol: SimpleNamespace(ask=91.316, bid=91.284, last=91.30))
    monkeypatch.setattr(client, "get_all_positions", lambda: [])

    try:
        client._submit_market_order(
            MarketOrderRequest(symbol="OIL", qty=0.01, side=OrderSide.BUY),
        )
        assert False, "Expected insufficient-margin precheck to raise"
    except RuntimeError as exc:
        payload = json.loads(str(exc))

    assert payload["code"] == 10019
    assert payload["message"] == "No money"
    assert payload["volume"] == 0.01
    assert payload["margin_required"] == 7.75
    assert payload["margin_free"] == 5.0
    assert payload["max_affordable_volume"] == 0.0