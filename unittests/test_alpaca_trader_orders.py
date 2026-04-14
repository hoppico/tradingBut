from types import SimpleNamespace

import pytest

from src import alpaca_trader


def test_get_open_orders_request_filter(monkeypatch):
    # Simulate a GetOrdersRequest class and a trading_client that accepts it
    class DummyFilter:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    monkeypatch.setattr(
        alpaca_trader,
        '_get_trading_requests_module',
        lambda: SimpleNamespace(GetOrdersRequest=DummyFilter),
    )
    monkeypatch.setattr(
        alpaca_trader,
        '_get_trading_enums_module',
        lambda: SimpleNamespace(QueryOrderStatus=SimpleNamespace(OPEN='OPEN')),
    )

    class DummyClient:
        def get_orders(self, filter=None, **kwargs):
            assert isinstance(filter, DummyFilter)
            return ['order_a', 'order_b']

    monkeypatch.setattr(alpaca_trader, 'trading_client', DummyClient())

    orders = alpaca_trader.get_open_orders_for_symbol('USO')
    assert orders == ['order_a', 'order_b']


def test_get_open_orders_kwarg_fallback(monkeypatch):
    # Simulate a client that raises TypeError when given 'filter', but accepts kwargs
    def get_orders(*args, **kwargs):
        if 'filter' in kwargs:
            raise TypeError('filter not supported')
        if kwargs.get('status') is not None and kwargs.get('symbols'):
            return ['order_kw']
        return []

    client = type('C', (), {'get_orders': staticmethod(get_orders)})()
    monkeypatch.setattr(alpaca_trader, 'trading_client', client)
    monkeypatch.setattr(
        alpaca_trader,
        '_get_trading_requests_module',
        lambda: SimpleNamespace(GetOrdersRequest=lambda **kw: 'REQ'),
    )
    monkeypatch.setattr(
        alpaca_trader,
        '_get_trading_enums_module',
        lambda: SimpleNamespace(QueryOrderStatus=SimpleNamespace(OPEN='OPEN')),
    )

    orders = alpaca_trader.get_open_orders_for_symbol('USO')
    assert orders == ['order_kw']


def test_get_open_orders_get_all_orders_fallback_list(monkeypatch):
    # Both get_orders calls fail, but get_all_orders exists and returns a list
    def bad_get_orders(*args, **kwargs):
        raise TypeError('no')

    class Client:
        def get_orders(self, *a, **k):
            return bad_get_orders()

        def get_all_orders(self):
            return ['global1', 'global2']

    monkeypatch.setattr(alpaca_trader, 'trading_client', Client())
    orders = alpaca_trader.get_open_orders_for_symbol('USO')
    assert orders == ['global1', 'global2']


def test_get_open_orders_get_all_orders_fallback_dict(monkeypatch):
    # get_all_orders returns a dict mapping symbol->orders
    def bad_get_orders(*args, **kwargs):
        raise TypeError('no')

    class Client:
        def get_orders(self, *a, **k):
            return bad_get_orders()

        def get_all_orders(self):
            return {'USO': ['mapped_order'], 'OTHER': ['x']}

    monkeypatch.setattr(alpaca_trader, 'trading_client', Client())
    orders = alpaca_trader.get_open_orders_for_symbol('USO')
    assert orders == ['mapped_order']
