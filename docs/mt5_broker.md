# mt5_broker.py — MetaTrader5 compatibility adapter

Purpose
-------
`src/mt5_broker.py` is the low-level broker adapter that translates the bot's
existing request/enum/client interface into MetaTrader5 API calls.

It exists so the rest of the bot can keep using the established broker surface
without a disruptive refactor of the trading engine, ledger math, and tests.

Key responsibilities
- Initialize and validate the MetaTrader5 terminal session on demand.
- Resolve the logical strategy symbol (`TARGET_SYMBOL`) to the broker-facing
  MT5 symbol (`BROKER_SYMBOL` / `MT5_SYMBOL`).
- Expose compatibility enums and request objects such as
  `MarketOrderRequest`, `LimitOrderRequest`, `OrderSide`, and `TimeFrame`.
- Normalize MT5 positions, orders, bars, and quotes into the shapes expected
  by the rest of the bot.
- Translate fresh entries into MT5 market orders with inline SL/TP.
- Translate broker-protection sync updates into MT5 position-level SL/TP
  modifications.
- Translate discretionary and rule-based closes into MT5 market orders that
  can target a specific live position ticket when the ledger already knows the
  broker ticket.
- Normalize requested MT5 volume to the broker's `volume_min` / `volume_step`
  rules before submission, and pre-check opening-order margin when the terminal
  exposes `order_calc_margin()` and free-margin data.

Important notes
- MT5 requires the desktop terminal to be installed, logged in, and running.
- The strategy reasons about `TARGET_SYMBOL` (default `OIL`) for reports,
  prompts, and sentiment work.
- Oil routing is session-aware in the configured `TRADING_TIMEZONE`
  (default `Europe/Lisbon`). The adapter prefers the active WTI market during
  the WTI session and falls back to Brent during the WTI maintenance break,
  using broker-specific candidate lists such as `USOUSD` and `UKOUSD`.
- The adapter uses synthetic identifiers such as `entry:<ticket>`,
  `risk:<ticket>`, `tp:<ticket>`, and `sl:<ticket>` so the legacy protection
  and fill-lookup helpers can keep working even though MT5 models SL/TP at the
  position level instead of as standalone exit orders.
- In hedging mode, close requests should carry `position:<ticket>` for the
  exact MT5 position being exited; otherwise the terminal may apply the close
  against a different same-symbol ticket or open an unintended opposite-side
  position.
- New entries now default to the broker's minimum tradable volume unless an
  explicit MT5 entry volume override is configured. When that minimum volume is
  still unaffordable, the raised error payload includes `margin_required`,
  `margin_free`, and `max_affordable_volume` so the operator can distinguish a
  real margin limit from a routing bug.
- Standing MT5 position SL/TP protection is treated as broker-side protection,
  not as blocking open orders.

Testing notes
- The unit tests stub MetaTrader5 in `unittests/conftest.py` so the suite runs
  without a live terminal.
- The full suite passed after the migration: `321 passed`.

Synced with source: 2026-04-17.