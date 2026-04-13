# alpaca_trader.py — Alpaca SDK wrappers

Purpose
-------
Lightweight wrappers around the Alpaca Trading and Data SDKs. Handles order
submission, position/ledger reconciliation, and price/quote lookups while
providing helpers to convert broker objects into the bot's internal ledger
model.

Key functions
- **is_shortable_symbol**: Check whether the target symbol can open a new
  short on Alpaca. This now considers account shorting permission, the
  asset's `shortable` flag, and `easy_to_borrow` when Alpaca exposes it.
- **get_open_orders_for_symbol**: Return a list of open orders for a symbol.
- **summarize_open_orders**: One-line summary for Telegram messages.
- **get_position_qty / get_position_entry_price**: Broker position helpers.
- **get_position_current_price**: Derive a broker-consistent mark price.
- **get_position_pnl_snapshot**: Aggregate P&L snapshot from Alpaca position.
- **build_internal_lot**: Create an internal ledger lot from an execution fill.
- **get_latest_market_price** (async): Fetch the latest bar close from Alpaca.
- **get_latest_quote_snapshot** (async): Fetch the latest bid/ask quote.
- **get_order_fill_price** (async): Poll for an order's filled average price.
- **sync_ledger_with_alpaca_position**: Reconcile local ledger with Alpaca.
- **refresh_broker_state** (async): Fetch positions + open orders and reconcile.
- **safe_submit_order** (async): Submit order with robust error handling & resync.

Important notes
- Uses module-level `trading_client` and `data_client` initialised from env
  vars at import time.
- Alpaca supports short selling generally, but a new short still requires a
  margin-enabled/short-enabled account and a borrowable symbol. This helper is
  the broker-facing gate used by the cycle snapshot before the bot allows a
  fresh SELL entry, so prompt guidance and execution should agree on whether a
  short is currently permitted.
- Maintains local per-entry ledger (lots) because Alpaca aggregates positions
  by symbol. Ledger ↔ broker reconciliation is non-trivial and uses fill hints.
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
- 2026-04-12: Made `get_open_orders_for_symbol` resilient to Alpaca SDK
  signature changes. The function now falls back from a `GetOrdersRequest`
  construction to calling `trading_client.get_orders` with kwargs, and as a
  last resort fetches all orders and filters locally. This prevents noisy
  exceptions when different versions of the Alpaca client expose a
  different API surface.

Tests added
-----------
- Unit tests added to `unittests/test_alpaca_trader_orders.py` to exercise the
  different fallback paths for `get_open_orders_for_symbol`:
  - `GetOrdersRequest` + `get_orders(filter=...)`
  - `get_orders(status=..., symbols=...)` fallback
  - `get_all_orders()` fallback returning list
  - `get_all_orders()` returning dict mapping symbol->orders
