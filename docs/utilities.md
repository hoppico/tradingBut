# utilities.py — Small pure helpers

Purpose
-------
Reusable utility functions used across the package. Intentionally dependency-
free so other modules can import them early.

Key functions
- **coerce_float(value, fallback=0.0)**: safely convert inputs to finite floats;
  returns `fallback` when value is None, NaN, Inf, or non-numeric.
- **escape_telegram_html(value)**: escape HTML special characters for Telegram
  HTML parse mode.

Testing tips
- `coerce_float` should be exercised with None, numeric strings, infinities,
  and invalid types.

Synced with source: 2026-04-17.
