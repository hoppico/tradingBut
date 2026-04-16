
# Bot Map — Module relationships and data flow

Overview
--------
This document maps the runtime responsibilities and data flow between the
top-level entrypoint (`bot.py`) and the package modules under `src/`.

Top-level entry
- `bot.py`: process entry. Starts the Telegram `Application` when a token
  and network are available; otherwise runs the headless trading loop. The
  headless mode provides a `DummyApp`/`DummyBot` so the same `trading_loop`
  API is used for both modes.

Core orchestration
- `trading_engine.py`: conductor of each trading cycle. Responsibilities:
  - Collect market data and sentiment (`_fetch_technical_market_data`,
    `_fetch_sentiment_market_data`).
  - Build the cycle `decision_context` and invoke `route_trade_decision`.
  - Enforce deterministic rules and submit BUY/SELL/CLOSE orders via
    `mt5_trader.safe_submit_order`.
  - Persist reports and schedule super-verbose diagnostics.
  - Run a parallel `watchdog_loop` that keeps tightening profitable stops and
    fires immediate SL closes while the main cycle may be blocked on LLM work.
  - Always route trade decisions through the configured LLM, even in volatile
    scalp conditions, while passing a deterministic scalp advisory into the
    prompt for context.

- `technical_analysis.py`: compute indicators and assemble `rule_inputs` used
  by decision logic (RSI, MACD, ATR, Bollinger bands, VWAP, etc.).

 - `sentiment_analyzer.py`: fetch headlines and run FinBERT-only
   sentiment analysis (legacy LLM providers removed in tradebot-0026).

- `decision_maker.py`: deterministic rulebook. Computes the scorecard,
  per-lot snapshots, risk levels, scalp fast-path, and enforces AI
  recommendations (including short-entry gating and strict SL ratchet).

- `llm_prompter.py`: build structured prompts, call the selected LLM provider,
  parse and sanitise JSON responses (robust repair heuristics included).

- `mt5_broker.py`: low-level MetaTrader5 adapter — exposes compatibility
  request/enums/client objects, resolves broker symbols, normalizes MT5 data,
  and translates market/protection requests into MT5 API calls.

- `mt5_trader.py`: broker facade built on top of `mt5_broker` for order
  submission, quotes/bars, ledger reconciliation, protection sync, and broker
  cost-basis alignment.

- `telegram_interface.py`: Telegram handlers, reporting, and error notices.

Decision & execution flow (high level)
1. `trading_engine` fetches 1-minute+HTF technicals and recent headlines.
2. `technical_analysis` → `rule_inputs` and `tech` summary; `sentiment_analyzer` → `sentiment_snapshot`.
3. `trading_engine` builds `decision_context` via `decision_maker.build_cycle_decision_context`.
4. `route_trade_decision` chooses between the scalp fast-path (deterministic)
   when the market is volatile and the normal LLM path otherwise.
5. The AI payload is sanitised and then passed to
  `decision_maker.enforce_ai_trade_decision` which enforces ledger-authoritative
  snapshots, SL/TP ratchets, and the cycle's short-entry gate. Note: as a
  narrow and intentional exception, AI-initiated `CLOSE` actions that target
  legacy/manual lots (IDs starting with `manual_`) are honoured even when the
  per-lot snapshot does not explicitly recommend `CLOSE`. This allows AI or
  manual reconciliation actions to clean up migrated or externally-created
  positions.
6. Orders are submitted through `mt5_trader.safe_submit_order`; fresh
  entries are sent to MT5 as market orders with inline SL/TP, while existing
  lots are synchronized to broker-side position protection each cycle. Close
  submissions now carry the lot's explicit MT5 position ticket when available.
7. The trading loop treats standing protective exit legs as non-blocking,
  cancels them before discretionary closes, and re-syncs the local ledger with
  the broker after fills, replacements, or rejections.
8. In parallel, the watchdog loop polls the latest broker price at a much higher
  cadence, manages profitable local stops, and persists emergency stop-based
  closes through the same shared in-process ledger state. When a long lot is
  up at least `$0.08` and the watchdog's fast technical tendency is not bullish,
  it submits an immediate discretionary exit. Otherwise, profitable long lots
  with bullish tendency are protected by trailing the SL to
  `current_price - $0.04`.
9. The configured decision model is warmed during startup so local Ollama
  deployments can keep the selected model resident in memory before the first
  trading cycle.

Key runtime features and safety guards
- Market-data resiliency: `trading_engine` caches the last successful
  1-minute DataFrame and computed `rule_inputs`/`tech`. When the broker returns
  too few minute bars, the engine will reuse cached inputs; if no cache
  exists it builds a conservative fallback `rule_inputs` from the latest
  market price so the loop never stalls.
- Symbol mapping: the bot reasons about a logical oil symbol
  (`TARGET_SYMBOL`, default `OIL`), while live MT5 requests are routed to the
  active WTI or Brent broker symbol for the current Lisbon session window.
- Shorting gates: configuration includes a runtime toggle `enable_shorts`
  (in `config_manager.bot_state`) and static flags (`ENABLE_SHORTS`,
  `ENABLE_SHORTS_ON_STRONG_SELL`). By default the bot runs long-only
  (`enable_shorts` defaults to False); to enable short entries set
  `enable_shorts: true` in `config.json` and ensure your broker permits
  shorting. `decision_maker` resolves broker borrowability into
  `short_entries_available` and `short_entries_status_reason` before
  allowing new short entries. Both the LLM prompt and the execution branch
  consume those same fields.
- LLM resilience: `llm_prompter` includes robust json extraction and numeric
  expression evaluation, plus a fallback field-extraction parser when JSON
  parsing fails.
- Broker protection sync: each lot now carries broker-order metadata so the
  engine can replace TP/SL legs in place without confusing them for pending
  manual orders.
- Broker position sync: in MT5 hedging mode the bot no longer collapses
  same-symbol exposure to the first returned position. It now rebuilds one lot
  per live broker ticket and keeps an aggregate broker snapshot alongside that
  per-ticket ledger.
- Broker-authoritative ledger totals: every broker refresh re-syncs the shared
  ledger from the broker and applies any residual aggregate cost-basis delta back
  into the newest reconcilable lot. This prevents repeating few-cent P&L sanity
  mismatches from a stale local ledger.
- Logging & test isolation: `src/logger.configure_file_logging` lets tests
  rebind file handlers so test-generated errors do not pollute workspace logs.

- Automated sanity checks: the application schedules a periodic test runner
  which runs the full unit-test suite every 30 minutes and reports a concise
  summary to the admin via Telegram. The report includes the numbers of
  passed/failed/errored tests and lists only the names of failed/error tests
  in the Telegram message; the same summary is also written to the
  `logs/system.log` file. An admin can also invoke the same check on-demand
  with the `/test` command.

Recommended mental model
- `trading_engine` = conductor
- `technical_analysis` + `sentiment_analyzer` = sensors
- `decision_maker` = deterministic rulebook / safety layer
- `llm_prompter` = optional advisory engine
- `mt5_trader` = broker facade (submit orders, reconcile ledger)
- `mt5_broker` = MetaTrader5 transport and normalization layer

Notes
- The repository is single-strategy by default around one logical oil symbol
  (`OIL`), with broker-side routing across WTI and Brent sessions.
