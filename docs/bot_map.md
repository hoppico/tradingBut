# Bot Map — Module relationships and data flow

Overview
This file summarises how the main modules in the repo relate and where
responsibility boundaries sit.

Top-level entry
  handlers or runs `trading_loop` headless.

Core orchestration
  - `technical_analysis` for indicators and `rule_inputs`.
  - `sentiment_analyzer` for news + LLM sentiment.
  - `alpaca_trader` to refresh broker state and submit orders.
  - `decision_maker` for deterministic lot rules and to build snapshots.
  - `llm_prompter` for the structured LLM prompt and parsing AI responses.
  - `telegram_interface` to report summaries and errors.

Decision & execution flow
1. Market data → `technical_analysis` produces `tech` and `rule_inputs`.
2. News → `sentiment_analyzer` produces `sentiment_snapshot`.
3. `trading_engine` builds a `decision_context` via
   `decision_maker.build_cycle_decision_context` (contains ledger snapshots,
   scorecard, entry-filter, lot-level recommendations).
4. `trading_engine` calls `route_trade_decision`:
   - If volatile fast-path → `decision_maker.execute_scalp_strategy` (deterministic)
   - Else → `llm_prompter.get_ai_decision` (LLM path)
5. The resulting payload is enforced by `decision_maker.enforce_ai_trade_decision`.
6. Orders are submitted through `alpaca_trader.safe_submit_order`.
 - Trailing-stop application: `evaluate_lot_management_snapshot` returns
   `trail_sl`/`trail_tp` values for profitable lots; `trading_engine` applies
   those trailing updates to the ledger each cycle to lock gains (strict
   ratchet: once raised, SLs are never loosened).

LLM provider selection
  - `local` / `ollama` selectors resolve to the model named by `OLLAMA_MODEL`
  - explicit Gemini selectors use `google.genai` when available
  - all other named models route through a single `ollama.chat` call

Persistence & config
  read/write helpers for `config.json` and `ledger.json`.

Utilities & instrumentation

Recommended mental model

Recent changes
  - Tests live in `unittests/test_alpaca_trader_orders.py` and the ticket has been
    moved to `dev/done/` with a changelog entry.
  - tradebot-0007: Slightly increased the scalp spread threshold (SCALP_MAX_SPREAD_PCT
    bumped to 0.12) to make the scalp fast-path easier to enter. Clarified and
    strengthened the profit-lock SL ratchet: profitable lots receive a breakeven-plus
    stop that ratchets higher as profits increase and is never loosened while in
    the profit zone.
  - tradebot-0008: Allow the bot to open new BUY entries even when an existing
    lot is in the LOSS ZONE when either the SIGNAL SCORECARD is `STRONG BUY`
    or when the volatile scalp fast-path actively signals a BUY (`execution_mode = SCALP_FAST_PATH`).
    This adds a deterministic scalp override to the loss-zone layering guard
    and documents the behaviour in LLM prompt rules.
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

- `technical_analysis.py`: compute indicators and assemble `rule_inputs` used
  by decision logic (RSI, MACD, ATR, Bollinger bands, VWAP, etc.).

- `sentiment_analyzer.py`: fetch headlines and run FinBERT + local/remote
  LLM-based sentiment analysis (now typically using an Ollama-based local LLM).

- `decision_maker.py`: deterministic rulebook. Computes the scorecard,
  per-lot snapshots, risk levels, scalp fast-path, and enforces AI
  recommendations (including short-entry gating and strict SL ratchet).

- `llm_prompter.py`: build structured prompts, call the selected LLM provider,
  parse and sanitise JSON responses (robust repair heuristics included).

- `alpaca_trader.py`: Alpaca SDK wrappers — submit orders, fetch bars/quotes,
  sync the local ledger with broker positions, and check symbol shortability.

- `telegram_interface.py`: Telegram handlers, reporting, and error notices.

Decision & execution flow (high level)
1. `trading_engine` fetches 1-minute+HTF technicals and recent headlines.
2. `technical_analysis` → `rule_inputs` and `tech` summary; `sentiment_analyzer` → `sentiment_snapshot`.
3. `trading_engine` builds `decision_context` via `decision_maker.build_cycle_decision_context`.
4. `route_trade_decision` chooses between the scalp fast-path (deterministic)
   when the market is volatile and the normal LLM path otherwise.
5. The AI payload is sanitised and then passed to
  `decision_maker.enforce_ai_trade_decision` which enforces ledger-authoritative
  snapshots, SL/TP ratchets, and the cycle's short-entry gate.
6. Orders are submitted through `alpaca_trader.safe_submit_order`; the
  trading loop can now submit both BUY and SELL entries when the cycle's
  authoritative entry snapshot clears the corresponding hard block, and the
  local ledger is re-synced with Alpaca after fills or rejections.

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
