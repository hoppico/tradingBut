"""
conftest.py — Patch external dependencies so the src package can be imported
without live API keys, network calls, or model downloads.

MetaTrader5 is stubbed by default for deterministic unit tests. Set
RUN_LIVE_MT5_TESTS=1 when you explicitly want the suite to use the real MT5
terminal for live integration checks.
"""

import importlib
import os
import sys
import types
from unittest.mock import MagicMock

import pytest


os.environ.setdefault("FINNHUB_API_KEY", "test_finnhub")
os.environ.setdefault("MY_TELEGRAM_ID", "123456")
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "")
os.environ.setdefault("GEMINI_API_KEY", "")

USE_REAL_MT5 = os.getenv("RUN_LIVE_MT5_TESTS") == "1"


def _ensure_stub_module(module_name):
    """Create a lightweight stub module and register it in sys.modules."""
    if module_name in sys.modules:
        return sys.modules[module_name]

    module = types.ModuleType(module_name.split(".")[-1])
    sys.modules[module_name] = module

    parent_name, _, child_name = module_name.rpartition(".")
    if parent_name:
        parent_module = _ensure_stub_module(parent_name)
        setattr(parent_module, child_name, module)
    return module


def _ensure_optional_module(module_name, *, force_stub=False):
    """Import an optional module when available, otherwise create a stub."""
    if not force_stub:
        try:
            return importlib.import_module(module_name)
        except Exception:
            pass
    return _ensure_stub_module(module_name)


genai_mod = _ensure_optional_module("google.genai")
telegram_mod = _ensure_optional_module("telegram")
telegram_ext_mod = _ensure_optional_module("telegram.ext")
mt5_mod = _ensure_optional_module("MetaTrader5", force_stub=not USE_REAL_MT5)
ollama_mod = _ensure_optional_module("ollama")


if not hasattr(genai_mod, "Client"):
    setattr(genai_mod, "Client", lambda *a, **k: MagicMock())


# Provide lightweight defaults for common Ollama attributes so tests can
# safely monkeypatch them (monkeypatch.setattr(..., raising=True) expects
# the attribute to exist). Tests will normally override these stubs.
if not hasattr(ollama_mod, 'chat'):
    def _default_ollama_chat(*args, **kwargs):
        # Return a minimal shaped response similar to the real Ollama client
        return {'message': {'content': '{"new_trade_decision":"HOLD","new_trade_sl":0.0,"new_trade_tp":0.0,"manage_open_positions":{},"reason":"ok","detailed_reasoning":"ok"}'}}
    setattr(ollama_mod, 'chat', _default_ollama_chat)

if not hasattr(ollama_mod, 'generate'):
    def _default_ollama_generate(*args, **kwargs):
        return {'response': 'OK'}
    setattr(ollama_mod, 'generate', _default_ollama_generate)

if not hasattr(ollama_mod, 'ps'):
    def _default_ollama_ps(*args, **kwargs):
        return {'models': []}
    setattr(ollama_mod, 'ps', _default_ollama_ps)


if not hasattr(telegram_mod, "Update"):
    class Update:
        pass

    setattr(telegram_mod, "Update", Update)


if not hasattr(telegram_mod, "KeyboardButton"):
    class KeyboardButton:
        def __init__(self, text):
            self.text = text

    setattr(telegram_mod, "KeyboardButton", KeyboardButton)


if not hasattr(telegram_mod, "ReplyKeyboardMarkup"):
    class ReplyKeyboardMarkup:
        def __init__(self, keyboard=None, **kwargs):
            self.keyboard = keyboard or []
            self.kwargs = kwargs

    setattr(telegram_mod, "ReplyKeyboardMarkup", ReplyKeyboardMarkup)


if not hasattr(telegram_ext_mod, "Application"):
    class Application:
        @staticmethod
        def builder():
            return MagicMock()

    setattr(telegram_ext_mod, "Application", Application)


if not hasattr(telegram_ext_mod, "ContextTypes"):
    class _DefaultType:
        DEFAULT_TYPE = object

    setattr(telegram_ext_mod, "ContextTypes", _DefaultType)


if not hasattr(mt5_mod, "initialize"):
    setattr(mt5_mod, "initialize", lambda *a, **k: True)
if not hasattr(mt5_mod, "shutdown"):
    setattr(mt5_mod, "shutdown", lambda: True)
if not hasattr(mt5_mod, "terminal_info"):
    setattr(mt5_mod, "terminal_info", lambda: object())
if not hasattr(mt5_mod, "symbols_get"):
    setattr(mt5_mod, "symbols_get", lambda *a, **k: [])
if not hasattr(mt5_mod, "symbol_select"):
    setattr(mt5_mod, "symbol_select", lambda *a, **k: True)
if not hasattr(mt5_mod, "account_info"):
    setattr(mt5_mod, "account_info", lambda: None)
if not hasattr(mt5_mod, "symbol_info"):
    setattr(mt5_mod, "symbol_info", lambda *a, **k: None)
if not hasattr(mt5_mod, "symbol_info_tick"):
    setattr(mt5_mod, "symbol_info_tick", lambda *a, **k: None)
if not hasattr(mt5_mod, "positions_get"):
    setattr(mt5_mod, "positions_get", lambda *a, **k: [])
if not hasattr(mt5_mod, "orders_get"):
    setattr(mt5_mod, "orders_get", lambda *a, **k: [])
if not hasattr(mt5_mod, "order_send"):
    setattr(mt5_mod, "order_send", lambda *a, **k: types.SimpleNamespace(retcode=10009, comment="ok"))
if not hasattr(mt5_mod, "copy_rates_from"):
    setattr(mt5_mod, "copy_rates_from", lambda *a, **k: [])
if not hasattr(mt5_mod, "last_error"):
    setattr(mt5_mod, "last_error", lambda: (0, "ok"))

for name, value in {
    "POSITION_TYPE_BUY": 0,
    "POSITION_TYPE_SELL": 1,
    "ORDER_TYPE_BUY": 0,
    "ORDER_TYPE_SELL": 1,
    "ORDER_TYPE_BUY_LIMIT": 2,
    "ORDER_TYPE_SELL_LIMIT": 3,
    "ORDER_TYPE_BUY_STOP": 4,
    "ORDER_TYPE_SELL_STOP": 5,
    "ORDER_TYPE_BUY_STOP_LIMIT": 6,
    "ORDER_TYPE_SELL_STOP_LIMIT": 7,
    "TRADE_ACTION_DEAL": 1,
    "TRADE_ACTION_SLTP": 6,
    "TRADE_ACTION_REMOVE": 8,
    "ORDER_TIME_GTC": 0,
    "ORDER_FILLING_RETURN": 2,
    "TRADE_RETCODE_PLACED": 10008,
    "TRADE_RETCODE_DONE": 10009,
    "TRADE_RETCODE_DONE_PARTIAL": 10010,
    "SYMBOL_TRADE_MODE_DISABLED": 0,
    "SYMBOL_TRADE_MODE_LONGONLY": 1,
    "SYMBOL_TRADE_MODE_CLOSEONLY": 2,
    "SYMBOL_TRADE_MODE_FULL": 4,
    "TIMEFRAME_M1": 1,
    "TIMEFRAME_M5": 5,
    "TIMEFRAME_M15": 15,
    "TIMEFRAME_M30": 30,
    "TIMEFRAME_H1": 60,
}.items():
    if not hasattr(mt5_mod, name):
        setattr(mt5_mod, name, value)


for heavy_mod in ("pandas", "pandas_ta_classic", "numpy"):
    try:
        importlib.import_module(heavy_mod)
    except Exception:
        stub_mod = _ensure_stub_module(heavy_mod)
        if heavy_mod == "pandas" and not hasattr(stub_mod, "to_numeric"):
            setattr(stub_mod, "to_numeric", lambda *a, **k: a[0])


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import config_manager  # noqa: E402
from src import utilities  # noqa: E402
from src import logger as logger_module  # noqa: E402
from src import llm_prompter  # noqa: E402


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
