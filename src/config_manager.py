"""
config_manager — Configuration, ledger persistence, and global constants.

Responsibilities
~~~~~~~~~~~~~~~~
* Load / save the JSON configuration file (``config.json``).
* Load / save the JSON ledger file (``ledger.json``).
* Provide atomic file-write helpers used by other modules (reports, logs).
* Define all trading-parameter constants (thresholds, cooldowns, etc.).
* Expose thread locks for shared-resource writes.

This module deliberately has **no** imports from other ``src`` modules
except ``utilities`` so that it stays at the bottom of the dependency
graph.
"""

import os
import json
import uuid
import asyncio
import threading
import time
from datetime import datetime

from dotenv import load_dotenv

from src.utilities import coerce_float  # noqa: F401  (re-exported for convenience)

# ------------------------------------------------------------------ #
#  Load environment variables early so every module can use os.getenv
# ------------------------------------------------------------------ #
load_dotenv()

# ------------------------------------------------------------------ #
#  Directory layout
# ------------------------------------------------------------------ #

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
BASE_DIR = os.path.abspath(os.getenv('TRADEBOT_BASE_DIR', PROJECT_ROOT))
os.makedirs(f"{BASE_DIR}/logs", exist_ok=True)
os.makedirs(f"{BASE_DIR}/report", exist_ok=True)
os.makedirs(f"{BASE_DIR}/superverbose", exist_ok=True)

CONFIG_PATH = f"{BASE_DIR}/config.json"
LEDGER_PATH = f"{BASE_DIR}/ledger.json"


def _parse_env_list(raw_value, fallback_csv):
    """Return a tuple of unique comma-separated values from the environment."""
    source_text = raw_value if raw_value is not None else fallback_csv
    values = []
    for item in str(source_text or "").split(","):
        normalized = item.strip()
        if normalized and normalized not in values:
            values.append(normalized)
    return tuple(values)

# ------------------------------------------------------------------ #
#  Target instrument
# ------------------------------------------------------------------ #

DEFAULT_LOGICAL_SYMBOL = 'OIL'
TRADING_TIMEZONE = os.getenv('TRADING_TIMEZONE', 'Europe/Lisbon')
TARGET_SYMBOL = os.getenv('TARGET_SYMBOL', DEFAULT_LOGICAL_SYMBOL)
MT5_PRIMARY_MARKET = (os.getenv('MT5_PRIMARY_MARKET', 'WTI') or 'WTI').strip().upper()
MT5_WTI_SYMBOL = os.getenv('MT5_WTI_SYMBOL', os.getenv('MT5_SYMBOL', 'USOUSD'))
MT5_BRENT_SYMBOL = os.getenv('MT5_BRENT_SYMBOL', 'UKOUSD')
MT5_WTI_SYMBOLS = _parse_env_list(
    os.getenv('MT5_WTI_SYMBOLS'),
    f"{MT5_WTI_SYMBOL},USOUSD,USOIL,XTIUSD,WTI,WTIUSD,CL",
)
MT5_BRENT_SYMBOLS = _parse_env_list(
    os.getenv('MT5_BRENT_SYMBOLS'),
    f"{MT5_BRENT_SYMBOL},UKOUSD,UKOIL,BCOUSD,BRENT,BRN",
)
BROKER_SYMBOL = MT5_WTI_SYMBOL
FINNHUB_KEY = os.getenv('FINNHUB_API_KEY')

# ------------------------------------------------------------------ #
#  Default configuration
# ------------------------------------------------------------------ #

DEFAULT_CONFIG = {
    "frequency": 5,
    "research_frequency": 90,
    "watchdog_frequency_ms": 500,
    "max_positions": 3,
    "verbose": True,
    "superverbose": True,
    "is_trading": True,
    "is_paused": False,
    # Runtime toggle: allow the bot to open new short entries when True.
    # Default: True for MT5 oil deployments so the strategy can trade both
    # directions. Set this to False in `config.json` to force long-only mode.
    "enable_shorts": True,
    "llm_engine": "local"
}

# ------------------------------------------------------------------ #
#  Trading-parameter constants
# ------------------------------------------------------------------ #

LEDGER_QTY_EPSILON = 1e-8
MIN_TA_BARS = 50
ADX_MICRO_TREND_THRESHOLD = 15.0
ADX_CONFIRMED_TREND_THRESHOLD = 25.0
ADX_ENTRY_THRESHOLD = 12.0
ENTRY_VOTE_THRESHOLD = 3
RECENT_TRADE_COOLDOWN_MINUTES = 3
OVERTRADE_SAME_DIR_LIMIT = 5
MIN_OPPOSING_LOSS_PCT_TO_CLOSE = 0.35
MIN_PROFIT_PCT_TO_TAKE = 0.25
# Minimum gross-profit buffer (percent of entry price × qty) required
# in addition to estimated regulatory fees before allowing discretionary
# profit-taking. Increased from 0.08% to 0.25% to be more conservative
# and ensure exits cover fees and slippage in typical crude-oil microstructure.
MIN_NET_PROFIT_BUFFER_PCT = 0.25
MIN_NET_PROFIT_BUFFER_PER_SHARE = 0.05
SEC_FEE_RATE = 0.0000278
FINRA_TAF_PER_SHARE = 0.000166
FINRA_TAF_MAX = 8.30
MARKET_DATA_BAR_LIMIT = 200
VWAP_SESSION_TIMEZONE = TRADING_TIMEZONE

# ------------------------------------------------------------------ #
#  Feature toggles (runtime flags that enable optional behaviors)
# ------------------------------------------------------------------ #
# When True, allow a `STRONG BUY` scorecard to override deterministic
# buy hard-block locks (capacity/cooldown). Default: False (safety-first).
ALLOW_STRONG_BUY_OVERRIDE_HARD_BLOCKS = False

# When True, permit opening new short entries when the SIGNAL SCORECARD
# is `STRONG SELL` and MT5 reports the active oil symbol supports shorts,
# even if the runtime configuration is otherwise more restrictive.
# Global static toggle for shorting behaviour. MT5 oil deployments should
# generally prefer the runtime `bot_state['enable_shorts']` toggle; this
# constant exists for backward-compatible feature-flagging and overrides
# when an explicit runtime config is not present.
ENABLE_SHORTS = True

# ------------------------------------------------------------------ #
#  Report CSV schema
# ------------------------------------------------------------------ #

REPORT_FIELDNAMES = [
    'Timestamp', 'Symbol', 'Price', 'Decision',
    'Profit', 'Reason', 'MarketStatus',
]

# ------------------------------------------------------------------ #
#  Thread locks for shared-resource writes
# ------------------------------------------------------------------ #

CONFIG_WRITE_LOCK = threading.Lock()
LEDGER_WRITE_LOCK = threading.Lock()
REPORT_WRITE_LOCK = threading.Lock()

# ------------------------------------------------------------------ #
#  Atomic file-write helpers
# ------------------------------------------------------------------ #

def _atomic_write_text_unlocked(path, text, newline=None):
    """Write *text* to *path* atomically (write-tmp → fsync → rename)."""
    temp_path = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temp_path, 'w', encoding='utf-8', newline=newline) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        # On Windows the target file can transiently be locked (for example
        # by antivirus scanners or a concurrent reader) which causes
        # os.replace() to raise PermissionError / WinError 5. Retry a few
        # times with short backoff to reduce race-like failures.
        max_attempts = 6
        for attempt in range(1, max_attempts + 1):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError:
                if attempt == max_attempts:
                    raise
                time.sleep(0.05 * attempt)
            except OSError as e:
                # Some platforms or Python builds populate `winerror`.
                winerr = getattr(e, 'winerror', None)
                if (winerr == 5 or e.errno in (5, 13)) and attempt < max_attempts:
                    time.sleep(0.05 * attempt)
                    continue
                raise
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _atomic_write_text(path, text, lock=None, newline=None):
    """Thread-safe wrapper around :func:`_atomic_write_text_unlocked`."""
    if lock is None:
        _atomic_write_text_unlocked(path, text, newline=newline)
        return
    with lock:
        _atomic_write_text_unlocked(path, text, newline=newline)


# ------------------------------------------------------------------ #
#  Config persistence
# ------------------------------------------------------------------ #

def _save_config_sync(config):
    """Synchronously write the config dict to disk (thread-safe)."""
    _atomic_write_text(CONFIG_PATH, json.dumps(config, indent=4), lock=CONFIG_WRITE_LOCK)


def load_config():
    """Load the configuration from disk, falling back to defaults."""
    if not os.path.exists(CONFIG_PATH):
        _save_config_sync(DEFAULT_CONFIG)
        return dict(DEFAULT_CONFIG)
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        conf = json.load(f)
        conf.pop("sl", None)
        conf.pop("tp", None)
        if "watchdog_frequency_ms" not in conf:
            conf["watchdog_frequency_ms"] = DEFAULT_CONFIG["watchdog_frequency_ms"]
        if "enable_shorts" not in conf:
            conf["enable_shorts"] = DEFAULT_CONFIG["enable_shorts"]
        if "llm_engine" not in conf:
            conf["llm_engine"] = "local"
        if "is_paused" not in conf:
            conf["is_paused"] = False
        return conf


async def save_config(config):
    """Async wrapper that writes config on a background thread."""
    await asyncio.to_thread(_save_config_sync, config)


# ------------------------------------------------------------------ #
#  Ledger persistence
# ------------------------------------------------------------------ #

def _save_ledger_sync(ledger):
    """Synchronously write the ledger list to disk (thread-safe)."""
    _atomic_write_text(
        LEDGER_PATH,
        json.dumps(ledger, indent=4, default=str),
        lock=LEDGER_WRITE_LOCK,
    )


def load_ledger():
    """Load the ledger from disk, applying safe defaults per lot."""
    if not os.path.exists(LEDGER_PATH):
        return []
    try:
        with open(LEDGER_PATH, 'r', encoding='utf-8') as f:
            ledger = json.load(f)
        for lot in ledger:
            lot.setdefault("side", "BUY")
            lot.setdefault("qty", 1)
            lot.setdefault("broker_volume", coerce_float(lot.get("qty", 1), 1.0))
            entry_price = coerce_float(
                lot.get("entry_fill_price", lot.get("entry", 0.0)),
                0.0,
            )
            if coerce_float(lot.get("entry", 0.0), 0.0) <= 0 and entry_price > 0:
                lot["entry"] = entry_price
            lot.setdefault("entry_fill_price", entry_price)
            lot.setdefault("entry_order_id", None)
            if "broker_position_ticket" not in lot:
                # Older ledgers only stored the synthetic entry id; recover the
                # broker ticket so close requests can stay position-specific.
                entry_order_id = str(lot.get("entry_order_id", "") or "").strip()
                ticket_text = entry_order_id.split(":", 1)[1] if ":" in entry_order_id else ""
                try:
                    lot["broker_position_ticket"] = int(float(ticket_text)) if ticket_text else None
                except Exception:
                    lot["broker_position_ticket"] = None
            if "entry_price_source" not in lot:
                if lot.get("entry_order_id"):
                    lot["entry_price_source"] = "ORDER_FILL"
                elif str(lot.get("id", "")).startswith("manual_"):
                    lot["entry_price_source"] = "LEGACY_POSITION_AVG"
                else:
                    lot["entry_price_source"] = "LEGACY_UNKNOWN"
            lot.setdefault("current_price", 0.0)
            lot.setdefault("current_price_source", "UNAVAILABLE")
            lot.setdefault("last_price_sync_at", None)
            lot.setdefault("risk_order_group_id", None)
            lot.setdefault("risk_order_class", None)
            lot.setdefault("risk_client_order_id", None)
            lot.setdefault("tp_order_id", None)
            lot.setdefault("sl_order_id", None)
            lot.setdefault("peak_price", entry_price)
            lot.setdefault("peak_profit", 0.0)
        return ledger
    except Exception:
        return []


async def save_ledger(ledger):
    """Async wrapper that writes the ledger on a background thread."""
    await asyncio.to_thread(_save_ledger_sync, ledger)


# ------------------------------------------------------------------ #
#  Module-level mutable state
# ------------------------------------------------------------------ #

bot_state = load_config()
