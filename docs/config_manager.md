# config_manager.py — Configuration & persistence

Purpose
-------
Manage project-level configuration and the trading ledger on disk. Provides
atomic write helpers, JSON load/save wrappers, and the canonical runtime
constants used throughout the bot.

Key functions & objects
- **BASE_DIR, CONFIG_PATH, LEDGER_PATH**: filesystem locations used by the bot.
- **DEFAULT_CONFIG**: baseline configuration written when no config exists.
- **_atomic_write_text / _atomic_write_text_unlocked**: safe atomic file writes.
  On Windows transient permission errors during the final `rename/replace`
  (for example `WinError 5` from antivirus scans or brief file locks) are
  retried with a short backoff to avoid spurious failures.
- **load_config / save_config**: read/write `config.json` (async convenience).
- **load_ledger / save_ledger**: read/write `ledger.json` with lot defaults.
- **CONFIG_WRITE_LOCK / LEDGER_WRITE_LOCK**: thread locks for concurrent writes.
- **bot_state**: module-level mutable config loaded at import time.

Important notes
- `load_dotenv()` runs at import time so environment variables are available
  to other modules.
- `bot_state` is eagerly loaded from disk which simplifies runtime access but
  means tests should isolate or patch the file paths when needed.
 - **Shorting toggle**: `DEFAULT_CONFIG` contains `"enable_shorts": True` by default.
   This runtime flag (`bot_state['enable_shorts']`) is the authoritative control
   for whether the bot may open new short entries; tests and operators can
   flip it without changing module-level constants. A single static fallback
   flag `ENABLE_SHORTS` exists for backwards-compatible gating in legacy
   environments and tests, but `bot_state['enable_shorts']` should be used in
   deployments.
 - **Watchdog interval**: `DEFAULT_CONFIG` contains `"watchdog_frequency_ms": 500`.
   `load_config()` backfills the key for older `config.json` files so the fast
   watchdog loop always has a defined interval even after upgrades.

Usage
```
from src import config_manager
cfg = config_manager.bot_state
await config_manager.save_config(cfg)
```

TODO
- Consider deferring `bot_state` load to an initialisation helper for easier
  test isolation.

Synced with source: 2026-04-17.
