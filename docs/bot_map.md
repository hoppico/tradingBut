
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
    `alpaca_trader.safe_submit_order`.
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

- `alpaca_trader.py`: Alpaca SDK wrappers — submit orders, fetch bars/quotes,
  sync the local ledger with broker positions, keep per-lot bracket/OCO
  protection aligned with the ledger, check symbol shortability, and force the
  ledger cost basis back into line with Alpaca's aggregate position snapshot on
  every broker refresh.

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
6. Orders are submitted through `alpaca_trader.safe_submit_order`; fresh
  entries now use Alpaca bracket orders, while existing lots are synchronized
  to broker-side OCO/bracket protection each cycle.
7. The trading loop treats standing protective exit legs as non-blocking,
  cancels them before discretionary closes, and re-syncs the local ledger with
  Alpaca after fills, replacements, or rejections.
8. In parallel, the watchdog loop polls Alpaca's latest price at a much higher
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
  1-minute DataFrame and computed `rule_inputs`/`tech`. When Alpaca returns
  too few minute bars, the engine will reuse cached inputs; if no cache
  exists it builds a conservative fallback `rule_inputs` from the latest
  market price so the loop never stalls.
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
- Broker-authoritative ledger totals: every broker refresh re-syncs the shared
  ledger from Alpaca and applies any residual aggregate cost-basis delta back
  into the newest reconcilable lot. This prevents repeating few-cent P&L sanity
  mismatches from a stale local ledger.
- Logging & test isolation: `src/logger.configure_file_logging` lets tests
  rebind file handlers so test-generated errors do not pollute workspace logs.

Recommended mental model
- `trading_engine` = conductor
- `technical_analysis` + `sentiment_analyzer` = sensors
- `decision_maker` = deterministic rulebook / safety layer
- `llm_prompter` = optional advisory engine
- `alpaca_trader` = actuators (submit orders, reconcile ledger)

Notes
- The repository is single-symbol by default (`USO`) but modules are written
  to be easily adapted to multi-symbol operation with modest changes.
