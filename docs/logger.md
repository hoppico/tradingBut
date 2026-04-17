# logger.py — Logging, trade-report I/O, and daily history

Purpose
-------
Configure the application logger and provide helpers for writing the CSV trade
report and super-verbose diagnostic files used by the LLM prompt and for
post-mortem debugging.

Key functions
- **logger**: module-level `logging.Logger` instance using a `QueueHandler`
  and `TimedRotatingFileHandler`.
- **get_daily_history / _get_daily_history_sync**: return recent executed
  trade rows for LLM context.
- **schedule_trade_report / log_trade_report**: write a trade decision row
  to today's CSV report (async wrapper available).
- **schedule_super_verbose / log_super_verbose**: write heavy diagnostic
  files only when `superverbose` is enabled.
- **format_profit_label, format_executed_trade_history_row**: helpers used in
  human readable messages and CSV formatting.

Important notes
- CSV report writes are atomic and schema-migrated by `ensure_report_schema`.
- The logging queue keeps the event loop from blocking on disk I/O.
- File log lines now use a bracketed prefix format such as
  `[2026-04-16 13:18:19,291] - [WARNING] - [TradeBot] - ...` so timestamp,
  level, and logger name are visually distinct in the system log.

Fixes
- The `schedule_super_verbose` function previously did not perform any write
  even when `superverbose` was enabled. It now writes the cycle diagnostics
  immediately using a background thread so files appear on disk as expected.
  The `critical()` wrapper no longer attempts to schedule a superverbose
  dump using undefined variables.

Testing tips
- Use temporary `BASE_DIR` paths and monkeypatch `config_manager` constants to
  validate `_write_report_rows` and `ensure_report_schema` behavior.

Unicode & encoding
- Log files are written using UTF-8 encoding by default so emoji and other
  non-ASCII characters (for example: `🧪`, `🚀`, `漢字`) are supported.
  A small smoke test exists at `unittests/test_logging.py` which emits a
  unicode-rich log line and asserts that no encoding-related exception is raised.

Synced with source: 2026-04-17.
