# Bot Map — Module relationships and data flow

Overview
--------
This file summarises how the main modules in the repo relate and where
responsibility boundaries sit.

Top-level entry
- **bot.py**: starts the process. Either spins up Telegram `Application` and
  handlers or runs `trading_loop` headless.

Core orchestration
- **trading_engine.py**: the main orchestrator. It calls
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
- Centralised in `llm_prompter.call_llm`.
  - `local` / `ollama` selectors resolve to the model named by `OLLAMA_MODEL`
  - explicit Gemini selectors use `google.genai` when available
  - all other named models route through a single `ollama.chat` call

Persistence & config
- **config_manager**: holds `bot_state`, constants, and provides atomic
  read/write helpers for `config.json` and `ledger.json`.

Utilities & instrumentation
- **logger**: file logging, CSV trade reports, and super-verbose cycle dumps.
- **utilities**: `coerce_float` and `escape_telegram_html` used widely.

Recommended mental model
- `trading_engine` = conductor
- `technical_analysis` + `sentiment_analyzer` = sensors
- `decision_maker` = deterministic rulebook / safety layer
- `llm_prompter` = optional advisory engine (subject to the resolved LLM target)
- `alpaca_trader` = actuators (submit orders, reconcile ledger)

Recent changes
--------------
- tardebot-0002: unit tests added/verified for `src.alpaca_trader.get_open_orders_for_symbol`.
  Tests live in `unittests/test_alpaca_trader_orders.py` and the ticket has been
  moved to `dev/done/` with a changelog entry.
