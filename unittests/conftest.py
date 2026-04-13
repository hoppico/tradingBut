"""
conftest.py — Patch external dependencies so the src package can be imported
without live API keys, network calls, or GPU/model downloads.
"""
import os
import sys
import json
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# 1. Env vars required at import time (used by TradingClient / DataClient)
# ---------------------------------------------------------------------------
os.environ.setdefault("ALPACA_API_KEY", "test_key")
os.environ.setdefault("ALPACA_SECRET_KEY", "test_secret")
os.environ.setdefault("FINNHUB_API_KEY", "test_finnhub")
os.environ.setdefault("MY_TELEGRAM_ID", "123456")
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "")
os.environ.setdefault("GEMINI_API_KEY", "")


# ---------------------------------------------------------------------------
# 1b. Lightweight stubs for third-party packages that may not be available
#     in the test environment. Creating these minimal modules in
#     ``sys.modules`` lets the subsequent ``patch(...)`` calls succeed
#     without requiring heavy external installs.
import types
for mod_path in (
    'alpaca', 'alpaca.trading', 'alpaca.trading.client',
    'alpaca.data', 'alpaca.data.historical',
):
    if mod_path not in sys.modules:
        parts = mod_path.split('.')
        sys.modules[mod_path] = types.ModuleType(parts[-1])

# Provide minimal attributes that the patch() calls expect to replace
if not hasattr(sys.modules['alpaca.trading.client'], 'TradingClient'):
    setattr(sys.modules['alpaca.trading.client'], 'TradingClient', lambda *a, **k: None)
if not hasattr(sys.modules['alpaca.data.historical'], 'StockHistoricalDataClient'):
    setattr(sys.modules['alpaca.data.historical'], 'StockHistoricalDataClient', lambda *a, **k: None)

import importlib

# Stub common data/science libraries only when they are not importable in the
# test environment. If the real packages are available (installed into the
# venv), prefer them instead of lightweight stubs so numerical code executes
# correctly in tests.
for heavy_mod in ('pandas', 'pandas_ta_classic', 'numpy'):
    try:
        importlib.import_module(heavy_mod)
    except Exception:
        sys.modules[heavy_mod] = types.ModuleType(heavy_mod)
        # provide a minimal to_numeric for pandas usage in imported modules
        if heavy_mod == 'pandas':
            setattr(sys.modules['pandas'], 'to_numeric', lambda *a, **k: a[0])

# Minimal Alpaca enums stub used by decision_maker
if 'alpaca.trading.enums' not in sys.modules:
    enums_mod = types.ModuleType('enums')
    class OrderSide:
        SELL = 'SELL'
        BUY = 'BUY'
    setattr(enums_mod, 'OrderSide', OrderSide)
    class QueryOrderStatus:
        OPEN = 'open'
        CLOSED = 'closed'
    setattr(enums_mod, 'QueryOrderStatus', QueryOrderStatus)
    class TimeInForce:
        DAY = 'day'
        GTC = 'gtc'
    setattr(enums_mod, 'TimeInForce', TimeInForce)
    sys.modules['alpaca.trading.enums'] = enums_mod

# Minimal requests objects used by alpaca_trader imports
if 'alpaca.trading.requests' not in sys.modules:
    req_mod = types.ModuleType('requests')
    class GetOrdersRequest:
        pass
    class MarketOrderRequest:
        pass
    setattr(req_mod, 'GetOrdersRequest', GetOrdersRequest)
    setattr(req_mod, 'MarketOrderRequest', MarketOrderRequest)
    sys.modules['alpaca.trading.requests'] = req_mod

# Minimal data.requests / timeframe / enums used by alpaca_trader imports
if 'alpaca.data.requests' not in sys.modules:
    data_req = types.ModuleType('data_requests')
    class StockBarsRequest:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)
    class StockLatestQuoteRequest:
        pass
    setattr(data_req, 'StockBarsRequest', StockBarsRequest)
    setattr(data_req, 'StockLatestQuoteRequest', StockLatestQuoteRequest)
    sys.modules['alpaca.data.requests'] = data_req

if 'alpaca.data.timeframe' not in sys.modules:
    tf_mod = types.ModuleType('timeframe')
    class TimeFrame:
        Minute = '1Min'
        def __init__(self, value=None, unit=None):
            if value is None:
                self.value = None
            else:
                self.value = f"{value}{unit}"
        def __repr__(self):
            return str(self.value)
        def __str__(self):
            return str(self.value)
    class TimeFrameUnit:
        MINUTE = '1Min'
        Minute = MINUTE
    setattr(tf_mod, 'TimeFrame', TimeFrame)
    setattr(tf_mod, 'TimeFrameUnit', TimeFrameUnit)
    sys.modules['alpaca.data.timeframe'] = tf_mod

if 'alpaca.data.enums' not in sys.modules:
    enums_data = types.ModuleType('data_enums')
    class DataFeed:
        IEX = 'iex'
    setattr(enums_data, 'DataFeed', DataFeed)
    sys.modules['alpaca.data.enums'] = enums_data

# ---------------------------------------------------------------------------
# 2. Patch heavy SDK constructors BEFORE src modules are imported
# ---------------------------------------------------------------------------
_alpaca_trading_patcher = patch(
    "alpaca.trading.client.TradingClient", return_value=MagicMock()
)
_alpaca_data_patcher = patch(
    "alpaca.data.historical.StockHistoricalDataClient", return_value=MagicMock()
)
_genai_patcher = patch("google.genai.Client", return_value=MagicMock())
_telegram_app_patcher = patch(
    "telegram.ext.Application.builder", return_value=MagicMock()
)

_alpaca_trading_patcher.start()
_alpaca_data_patcher.start()
_genai_patcher.start()
_telegram_app_patcher.start()


# ---------------------------------------------------------------------------
# 3. Now import the modules under test
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import config_manager  # noqa: E402
from src import utilities  # noqa: E402
from src import logger as logger_module  # noqa: E402
# Defer importing heavy modules (technical_analysis, decision_maker, alpaca_trader)
# to individual test modules so tests that don't need them won't fail at
# collection time. Import the LLM prompter which this test specifically targets.
from src import llm_prompter  # noqa: E402


# ---------------------------------------------------------------------------
# 4. Provide a temp directory for ledger/config so tests don't touch real files
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _isolate_filesystem(tmp_path, monkeypatch):
    """Redirect all file-writing paths to a temp directory per test."""
    monkeypatch.setattr(config_manager, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(config_manager, "CONFIG_PATH", str(tmp_path / "config.json"))
    monkeypatch.setattr(config_manager, "LEDGER_PATH", str(tmp_path / "ledger.json"))
    os.makedirs(tmp_path / "logs", exist_ok=True)
    os.makedirs(tmp_path / "report", exist_ok=True)
    os.makedirs(tmp_path / "superverbose", exist_ok=True)
    logger_module.configure_file_logging(str(tmp_path))
