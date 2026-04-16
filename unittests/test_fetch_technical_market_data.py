import asyncio
import pandas as pd
import pytest
from unittest.mock import MagicMock, AsyncMock

from src import trading_engine


class DummyBars:
    def __init__(self):
        self.data = {}
        self.df = pd.DataFrame()


def test_fetch_technical_uses_cached_when_available(monkeypatch):
    # Prepare a cached rule_inputs and tech summary
    trading_engine._cached_rule_inputs = {"price": 77.77, "adx": 1.0}
    trading_engine._cached_tech = "CACHED TECH"

    # Simulate the broker data feed returning no bars
    monkeypatch.setattr(trading_engine.data_client, "get_stock_bars", lambda req: DummyBars())

    price, tech, rule_inputs = asyncio.run(trading_engine._fetch_technical_market_data(MagicMock()))

    assert rule_inputs == trading_engine._cached_rule_inputs
    assert "CACHED TECH" in tech


def test_fetch_technical_builds_price_fallback_when_no_cache(monkeypatch):
    # Clear cache
    trading_engine._cached_rule_inputs = None
    trading_engine._cached_tech = None

    monkeypatch.setattr(trading_engine.data_client, "get_stock_bars", lambda req: DummyBars())
    # Ensure latest market price fallback is used
    monkeypatch.setattr(trading_engine, "get_latest_market_price", AsyncMock(return_value=88.88))

    price, tech, rule_inputs = asyncio.run(trading_engine._fetch_technical_market_data(MagicMock()))

    assert rule_inputs is not None
    assert float(rule_inputs.get("price", 0)) == round(88.88, 4)
