# alpaca_trader.py — Alpaca SDK wrappers

Purpose
-------
Lightweight wrappers around the Alpaca Trading and Data SDKs. Handles order
submission, position/ledger reconciliation, broker-managed per-lot protection,
and price/quote lookups while providing helpers to convert broker objects into
the bot's internal ledger model.

Key functions
- **is_shortable_symbol**: Check whether the target symbol can open a new
  short on Alpaca. This now considers account shorting permission, the
  asset's `shortable` flag, and `easy_to_borrow` when Alpaca exposes it.
- **get_open_orders_for_symbol**: Return a list of open orders for a symbol.
- **summarize_open_orders**: One-line summary for Telegram messages.
- **normalize_stock_order_price / prepare_broker_protective_prices**: Round
  stock prices to Alpaca-safe increments and enforce the stop-gap rules needed
  for bracket/OCO protective legs.
- **split_open_orders_by_role**: Separate true blocking orders from standing
  protective bracket/OCO exit legs so the trading loop can keep running.
- **get_position_qty / get_position_entry_price**: Broker position helpers.
- **get_position_current_price**: Derive a broker-consistent mark price.
- **get_position_pnl_snapshot**: Aggregate P&L snapshot from Alpaca position.
- **build_internal_lot**: Create an internal ledger lot from an execution fill.
- **get_latest_market_price** (async): Fetch the latest bar close from Alpaca.
- **get_latest_quote_snapshot** (async): Fetch the latest bid/ask quote.
- **get_order_fill_price** (async): Poll for an order's filled average price.
- **sync_ledger_with_alpaca_position**: Reconcile local ledger with Alpaca.
- **refresh_broker_state** (async): Fetch positions + open orders and reconcile.
- **sync_lot_broker_protection / sync_ledger_broker_protection** (async):
  ensure every lot has broker-side bracket/OCO protection that matches the
  local SL/TP values.
- **cancel_lot_broker_protection** (async): Cancel a lot's broker-side exit
  group before a discretionary/manual close.
- **safe_submit_order** (async): Submit order with robust error handling & resync.

Important notes
- Uses module-level `trading_client` and `data_client` initialised from env
  vars at import time.
- Alpaca supports short selling generally, but a new short still requires a
  margin-enabled/short-enabled account and a borrowable symbol. This helper is
  the broker-facing gate used by the cycle snapshot before the bot allows a
  fresh SELL entry, so prompt guidance and execution should agree on whether a
  short is currently permitted.
- Maintains a local per-entry ledger (lots) because Alpaca aggregates positions
  by symbol. Each lot now stores broker-linked protective-order metadata
  (`risk_order_group_id`, `tp_order_id`, `sl_order_id`, etc.) so the bot can
  keep local risk, broker risk, and position reconciliation aligned.
- During every broker refresh, the ledger also absorbs Alpaca's aggregate
  position cost basis as the final authority. Legacy/manual lots are rebuilt
  from average-entry snapshots first; if a residual few-cent delta still
  remains, the newest reconcilable lot is adjusted so total ledger P&L stays
  aligned with Alpaca.
- New entries are submitted as Alpaca **bracket** orders when the bot opens a
  fresh lot. Legacy or manually reconstructed lots receive broker-side **OCO**
  protection on the next sync cycle.
- `safe_submit_order` lazily imports `telegram_interface.send_telegram_error`
  to avoid circular imports.

Usage example
```
from src.alpaca_trader import safe_submit_order, MarketOrderRequest
order = await safe_submit_order(app, MarketOrderRequest(...), 'USO', price)
```

TODO
- Add unit tests for fill-hint queueing and ledger reconstruction.
- Consider deferring client init to a factory for easier testing.

Recent Fixes
------------
- 2026-04-15: Made cycle-start reconciliation broker-authoritative for cost basis.
  - `get_position_pnl_snapshot` now exposes a cost-basis-derived aggregate P&L
    reference so sanity checks are not driven by a rounded broker field alone.
  - `sync_ledger_with_alpaca_position` now applies any residual Alpaca
    cost-basis delta back into the ledger after normal lot reconstruction.
- 2026-04-14: Added broker-managed per-lot Alpaca protection.
  - Fresh entries now use bracket orders with TP/SL legs.
  - Existing lots are synchronized to broker-side OCO protection each cycle.
  - Protective bracket/OCO legs are now treated as non-blocking open orders.
- 2026-04-12: Made `get_open_orders_for_symbol` resilient to Alpaca SDK
  signature changes. The function now falls back from a `GetOrdersRequest`
  construction to calling `trading_client.get_orders` with kwargs, and as a
  last resort fetches all orders and filters locally. This prevents noisy
  exceptions when different versions of the Alpaca client expose a
- Unit tests added to `unittests/test_alpaca_trader_protection_and_order_helpers.py` to cover broker-managed
  per-lot protection:
Tests added
-----------
- Unit tests added to `unittests/test_alpaca_trader_orders.py` to exercise the
  different fallback paths for `get_open_orders_for_symbol`:
  - `GetOrdersRequest` + `get_orders(filter=...)`
  - `get_orders(status=..., symbols=...)` fallback
  - `get_all_orders()` fallback returning list
  - `get_all_orders()` returning dict mapping symbol->orders
- Unit tests added to `unittests/test_alpaca_trader_protection_and_order_helpers.py` to cover broker-managed
  per-lot protection:
  - stock price normalization and stop-gap enforcement
  - bracket-leg hydration from a filled entry order
  - OCO replacement for an already-protected lot
  - OCO creation for a legacy/unprotected lot
- Unit tests added to `unittests/test_ledger_math.py` to cover broker-side
  cost-basis reconciliation:
  - residual few-cent Alpaca cost-basis deltas are pushed back into the local ledger
  - sanity checks prefer explicit Alpaca cost basis over a rounded aggregate P&L field
