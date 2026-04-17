# mt5_trader.py — MT5-backed broker facade

Purpose
-------
`src/mt5_trader.py` is the broker-facing trading facade built on top of the
MetaTrader5 adapter.

It handles order submission, position/ledger reconciliation, broker-managed
per-lot protection, and price/quote lookups while providing helpers to convert
broker objects into the bot's internal ledger model.

Key functions
- **is_shortable_symbol**: Check whether the target symbol can open a new
  short with the active MT5 symbol. This considers account permission and the
  MT5 symbol trade mode exposed by the adapter.
- **get_open_orders_for_symbol**: Return a list of open orders for a symbol.
- **summarize_open_orders**: One-line summary for Telegram messages.
- **normalize_stock_order_price / prepare_broker_protective_prices**: Round
  prices to the bot's broker-safe increments and enforce the stop-gap rules
  used by the protection helpers.
- **split_open_orders_by_role**: Separate true blocking orders from standing
  protective exit state so the trading loop can keep running.
- **get_position_qty / get_position_entry_price**: Broker position helpers.
- **get_position_current_price**: Derive a broker-consistent mark price.
- **get_position_pnl_snapshot**: Aggregate P&L snapshot from the broker position.
  When the broker already exposes `unrealized_pl`, that value is preserved as
  the authoritative profit instead of being overwritten by a fallback
  cost-basis reconstruction.
  - **get_positions_pnl_snapshot**: Aggregate P&L snapshot for multiple same-symbol
    positions. This now exposes a `positions` list and a `positions_by_ticket`
    map so callers can obtain broker-authoritative per-ticket unrealized P&L
    without relying only on locally-computed lot sums.
- **build_internal_lot**: Create an internal ledger lot from an execution fill.
- **get_latest_market_price** (async): Fetch the latest bar close from MT5.
- **get_latest_quote_snapshot** (async): Fetch the latest bid/ask quote.
- **get_order_fill_price** (async): Poll for an order's filled average price.
- **sync_ledger_with_broker_position**: Reconcile the local ledger with the
  broker position.
- **refresh_broker_state** (async): Fetch positions + open orders and reconcile.
- **sync_lot_broker_protection / sync_ledger_broker_protection** (async):
  ensure every lot has broker-side protection that matches the local SL/TP
  values.
- **cancel_lot_broker_protection** (async): Cancel a lot's broker-side exit
  group before a discretionary/manual close.
- **safe_submit_order** (async): Submit order with robust error handling & resync.

- **Closing positions**: Close requests target the exact MT5 position ticket
  when available by passing a `position_id` on the compatibility
  `MarketOrderRequest`. The underlying adapter maps this to the MT5
  `position` field and issues a `TRADE_ACTION_DEAL` via `order_send` so a
  single-position close is applied to the intended ticket (important in
  hedging accounts).


Important notes
- Uses module-level `trading_client` and `data_client` imported from
  `src.mt5_broker`.
- MT5 execution uses session-aware oil symbol routing. The bot keeps reporting
  and reasoning about `TARGET_SYMBOL` while `mt5_broker` selects the active
  WTI or Brent broker symbol.
- Maintains a local per-entry ledger (lots) because the bot still needs per-lot
  bookkeeping even when the broker reports one aggregate position.
- When MT5 returns multiple same-symbol positions in hedging mode, refresh now
  builds one broker-authoritative lot per live position ticket instead of
  collapsing the symbol to the first returned position.
- Each lot stores broker-linked protective metadata
  (`risk_order_group_id`, `tp_order_id`, `sl_order_id`, etc.) so the bot can
  keep local risk, broker risk, and position reconciliation aligned.
- Lots now also persist `broker_position_ticket` so discretionary closes,
  watchdog exits, and rule-driven exits can target the exact MT5 position that
  the lot represents.
- During every broker refresh, the ledger also absorbs the broker aggregate
  cost basis as the final authority. Legacy/manual lots are rebuilt
  from average-entry snapshots first; if a residual few-cent delta still
  remains, the newest reconcilable lot is adjusted so total ledger P&L stays
  aligned with the broker.
- Fresh entries are submitted to MT5 as market orders with inline SL/TP.
- Existing lots use MT5 position-level protection updates, exposed through the
  compatibility layer as bracket/OCO-style metadata.
- Broker refresh produces both:
  - a broker-authoritative ledger that mirrors the live MT5 tickets
  - an aggregate broker position snapshot used for account-level P&L reporting
  - per-position PnL snapshots (`positions` / `positions_by_ticket`) when the
    broker returns multiple tickets; the ledger builder will attach
    `broker_unrealized_pl` to lots derived from those tickets so reporting and
    fast-loop decisions can prefer the broker's per-ticket PnL. The bot treats
    broker-provided P&L as authoritative and no longer performs local PnL
    sanity checks that could raise noisy warnings.
- `safe_submit_order` lazily imports `telegram_interface.send_telegram_error`
  to avoid circular imports.

Usage example
```
from src.mt5_trader import safe_submit_order
from src.mt5_broker import MarketOrderRequest

order = await safe_submit_order(app, MarketOrderRequest(...), 'OIL', price)
```

TODO
- Add a broker-facing health check command that reports MT5 terminal/login state.

Recent Fixes
------------
- 2026-04-16: Fixed live broker-state drift for hedging accounts.
  - Reconciles all live MT5 positions for the active symbol instead of only the
    first returned ticket.
  - Persists `broker_position_ticket` on ledger lots and reuses synthetic
    `entry:<ticket>` / `risk:<ticket>` ids for protection sync and fills.
  - Close submissions can now target the intended MT5 position ticket.
  - Telegram position counts and broker-authoritative ledger refreshes now
    reflect the actual number of live broker positions.
- 2026-04-15: Migrated the legacy broker backend to MetaTrader5.
  - Added `src/mt5_broker.py` to expose compatibility request/enums/client
    objects over the MT5 Python package.
  - Renamed the broker facade to `src/mt5_trader.py`.
  - Added session-aware WTI/Brent oil symbol routing for Lisbon-time 24/5
    coverage.
  - Re-ran the full unit-test suite: `321 passed`.
Tests added
-----------
- `unittests/test_mt5_trader_orders.py` covers open-order lookup fallbacks.
- `unittests/test_mt5_trader_protection_and_order_helpers.py` covers
  protection sync, replacement, and bracket-entry request construction.
- `unittests/test_ledger_math.py` covers broker-side cost-basis reconciliation.
- `unittests/test_mocked_apis.py` covers Telegram/reporting glue and broker
  rejection handling.

Synced with source: 2026-04-17.

- 2026-04-17: Broker protection sync improvements (tradebot-0060)
  - Broker responses indicating "No changes" (code 10025) during TP/SL
     - 2026-04-17: Watchdog/SL update flow clarified (tradebot-0062)
       - The watchdog loop now writes `watchdog_suggested_sl` suggestions instead
         of directly overwriting a lot's authoritative `sl` value. The main
         trading loop is the authoritative writer for SL updates and will apply
         suggestions under deterministic ratchet rules and then sync those
         changes to the broker. The watchdog is still allowed to adjust TP
         nudges directly when the fast tendency favors a lot.
       - Unit tests were run to validate protection sync and suggestion handling.
    replacement are now treated as informational and logged at INFO level.
    These benign responses no longer produce repeated Telegram warnings.
  - Genuine broker protection sync failures are still propagated to the
    action logs and recorded as warnings in the application log.
  - Unit tests added to validate no-change handling in
    `unittests/test_mt5_trader_protection_and_order_helpers.py`.
