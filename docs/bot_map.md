
# Bot Map — Module relationships and data flow

Overview
--------
This document maps the runtime responsibilities and data flow between the
top-level entrypoint (`bot.py`) and the package modules under `src/`.

Top-level entry
- `bot.py`: process entry. Starts the Telegram `Application` when a token
  and network are available; otherwise runs the headless trading loop. The
  headless mode now provides a local `HeadlessApp` chat bridge that mirrors
  Telegram-bound messages into a desktop chat window, archives the
  transcript under `chats/`, and reuses the same slash-command handlers.

Core orchestration
- `trading_engine.py`: conductor of each trading cycle. Responsibilities:
  - Collect market data and sentiment (`_fetch_technical_market_data`,
    `_fetch_sentiment_market_data`).
  - Resolve generic oil routing to Finnhub-compatible company-news tickers
    (`USO` / `BNO`) before requesting the headline batch for sentiment.
  - When Finnhub is unavailable or not configured, load `rsssource.txt`,
    fetch each configured RSS feed sequentially, normalize RSS/Atom entries
    into the same headline/summary/timestamp structure, sort by recency, and
    feed the most recent 15 headlines into the existing sentiment pipeline.
  - Build the cycle `decision_context` and invoke `route_trade_decision`.
  - Enforce deterministic rules and submit BUY/SELL/CLOSE orders via
    `mt5_trader.safe_submit_order`.
  - Persist reports and schedule super-verbose diagnostics.
  - Run a parallel `watchdog_loop` that suggests tightening profitable stops
    (the main loop applies authoritative SL updates) and fires immediate SL
    closes while the main cycle may be blocked on LLM work. The watchdog may
    also nudge TP values directly when the fast tendency favors a position.
  - Always route trade decisions through the configured LLM, even in volatile
    scalp conditions, while passing a deterministic scalp advisory into the
    prompt for context.
  - Volatile scalp advisories are side-aware: BUY requires an oversold
    lower-band touch plus deterministic long approval, while SELL requires an
    overbought upper-band touch plus deterministic short approval.

- `technical_analysis.py`: compute indicators and assemble `rule_inputs` used
  by decision logic (RSI, MACD, ATR, Bollinger bands, VWAP, etc.). The rule
  snapshot now exposes both lower-band and upper-band touch flags for the
  volatile scalp advisory path, uses stricter RSI exhaustion thresholds
  (`30/70`), and marks the 1-minute tape as `RANGING` whenever ADX is below
  `25.0` so downstream decision layers suppress fresh directional trades.

 - `sentiment_analyzer.py`: fetch headlines, build an oil-specific news batch,
   run the local `0xroyce/plutus:latest` sentiment model, and derive the
   structured sentiment snapshot used by the rest of the bot.
  The sentiment layer stays source-agnostic: it accepts Finnhub batches and
  the new RSS fallback batches through the same `news_items` structure. The
  raw parser stays technical-agnostic; once the trading loop has the live
  `price_vs_vwap` snapshot, the decision layer annotates the sentiment dict
  with a `technical_trend_conflict` guard and neutralized `effective_*`
  sentiment fields.

- `decision_maker.py`: deterministic rulebook. Computes the scorecard,
  per-lot snapshots, risk levels, scalp fast-path, and enforces AI
  recommendations (including short-entry gating and strict SL ratchet).
  Final BUY/SELL outputs now require same-side 15-minute EMA alignment; if the
  higher timeframe disagrees, the scorecard and entry snapshot degrade to
  `HOLD/NEUTRAL` instead of allowing a counter-HTF entry. The same
  deterministic layer also neutralizes sentiment that contradicts the current
  VWAP side so the bot does not open a fresh counter-VWAP trade purely on
  bearish/bullish news bias.

- `llm_prompter.py`: build structured prompts, call the selected LLM provider,
  parse and sanitise JSON responses (robust repair heuristics included).
  The LLM prompt now includes an explicit `OUTPUT FORMAT` section that
  mandates the model return a single JSON object (no markdown/code fences),
  requires all numeric fields to be evaluated decimals (no formulas), and
  instructs that `manage_open_positions` must include every open lot id or be
  exactly {{}} when no open positions exist.
  - The prompt explicitly allows the model to recommend opening positions on
    the opposite side (BUY while SELL lots exist, and vice versa) when the
    provided cycle snapshot shows capacity is available; the deterministic
    enforcement layer will only block fresh entries when capacity is
    exhausted.

- `mt5_broker.py`: low-level MetaTrader5 adapter — exposes compatibility
  request/enums/client objects, resolves broker symbols, normalizes MT5 data,
  and translates market/protection requests into MT5 API calls.

- `mt5_trader.py`: broker facade built on top of `mt5_broker` for order
  submission, quotes/bars, ledger reconciliation, protection sync, and broker
  cost-basis alignment.

- `telegram_interface.py`: Telegram handlers, reporting, and error notices.
  - Status reporting: trading-engine status updates now use compact per-lot
    summaries and concise action lines instead of large preformatted blocks
    (tradebot-0048).
  - Sentiment reporting: cycle updates now surface the Plutus sentiment bias
    and confidence percentage in the quick Telegram summary.
  - Lot P&L reporting now prefers the broker's own per-ticket / per-lot
    unrealized profit values when the broker refresh has attached them to the
    ledger, so Telegram no longer shows tiny synthetic deltas in place of the
    MT5 `profit` field.

- `headless_chat_ui.py`: local desktop chat bridge used when Telegram is
  unavailable. It records outbound bot messages and local user commands,
  appends them to `chats/chat_YYYY-MM-DD.txt`, and dispatches local slash
  commands through the same handlers exported by `telegram_interface.py`.

Decision & execution flow (high level)
1. `trading_engine` fetches 1-minute+HTF technicals and recent headlines.
2. `technical_analysis` → `rule_inputs` and `tech` summary; `sentiment_analyzer` → `sentiment_snapshot`.
3. `trading_engine` builds `decision_context` via `decision_maker.build_cycle_decision_context`.
  Before that context is assembled, the live `price_vs_vwap` reading is
  applied to the sentiment snapshot so all downstream summaries, prompts, and
  rule checks share the same guarded sentiment view.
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
8. In parallel, the watchdog loop refreshes the in-process ledger directly from
  the broker at the start of every pass, then polls the latest broker mark plus
  the live close-side quote. Each pass also captures the broker aggregate
  unrealized P&L snapshot before any fast-rule decisions are made. It classifies
  each lot from the executable close price, not just the bar close: favorable
  trailing starts only when at least `$0.03` of executable profit is available,
  while a trend-reversal close requires at least `$0.08` of executable profit at
  the actual close-side bid/ask. Loss-zone and breakeven lots are left alone
  unless their existing stop is hit. Profitable BUY lots stay open only while
  the fast tendency remains bullish; profitable SELL lots stay open only while
  the fast tendency remains bearish. In those favorable cases the watchdog
  tightens the SL to lock the current executable profit minus `$0.03`; otherwise
  it arms an immediate discretionary exit.
9. The configured decision model is warmed during startup so local Ollama
  deployments can keep the selected model resident in memory before the first
  trading cycle.

Key runtime features and safety guards
- Market-data resiliency: `trading_engine` caches the last successful
  1-minute DataFrame and computed `rule_inputs`/`tech`. When the broker returns
  too few minute bars, the engine will reuse cached inputs; if no cache
  exists it builds a conservative fallback `rule_inputs` from the latest
  market price so the loop never stalls. That fallback is now explicitly
  marked `RANGING`, which keeps the bot flat until valid minute-bar trend data
  returns.
- Symbol mapping: the bot reasons about a logical oil symbol
  (`TARGET_SYMBOL`, default `OIL`), while live MT5 requests are routed to the
  active WTI or Brent broker symbol for the current Lisbon session window.
  The Finnhub news path also uses that oil-market routing context so the
  company-news request targets `USO` or `BNO` instead of the raw logical
  symbol `OIL`. If Finnhub is unavailable, the news stage falls back to the
  RSS URLs listed in `rsssource.txt`, normalizes them into the same item
  shape, and continues without changing the downstream prompt/sentiment flow.
 - Shorting gates: configuration includes a runtime toggle `enable_shorts`
  (in `config_manager.bot_state`) which is the authoritative control for
  whether new short entries are permitted. A static fallback flag
  `ENABLE_SHORTS` exists for backwards-compatible test gating when the
  runtime key is absent. To enable short entries at runtime set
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
 - Broker-authoritative ledger totals: both the main trading loop and the fast
  watchdog loop now start from a broker-refreshed ledger snapshot. Refreshes are
  serialized through the runtime ledger lock/generation model so the watchdog
  does not race the main loop on the same in-memory lot list. The system now
  treats broker-provided P&L (including per-ticket unrealized P&L when
  available) as authoritative for reporting and decisions; local PnL sanity
  checks have been removed.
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

Telegram resilience
-------------------
The top-level entrypoint now runs the Telegram `Application` with simple
network-retry semantics to avoid immediately falling back to headless mode
on transient network errors (e.g., `httpx.ReadError` / `telegram.error.NetworkError`).
This keeps the admin-facing interface available during short connectivity blips.
If startup still fails or Telegram is unreachable, the process now transitions
into the local headless chat mode instead of stopping after the fallback log.

Notes
- The repository is single-strategy by default around one logical oil symbol
  (`OIL`), with broker-side routing across WTI and Brent sessions.

Updates
-------
- tradebot-0041: Side-aware volatile scalp advisory alignment completed on
  2026-04-17. Volatile scalp context now supports both BUY and SELL setups,
  but only when the deterministic entry snapshot approves the same side. The
  LLM prompt, short-entry submission path, alerts, and tests were updated so
  volatile SELL setups behave consistently with long setups.

- tradebot-0055: Documentation pass completed on 2026-04-17. Reviewed all
  Python modules under `src/` and verified module docstrings and inline
  comments. Added this note to record the doc-sync and minor clarifying
  comment added to `src/trading_engine.py` around Finnhub news ticker
  resolution. No behavioural changes were made to trading logic.

- tradebot-0057: Watchdog SL/TP consideration updated on 2026-04-17. The
  watchdog now considers Take-Profit (`TP`) adjustments whenever it tightens
  a profit-lock Stop-Loss (`SL`). When the fast tendency favors a position
  and an ATR-meaningful move is observed, the TP is nudged greedily (up for
  BUY, down for SELL) while preserving side-specific bounds (BUY TP > price,
  SELL TP < price). See `src/trading_engine.py` `_evaluate_watchdog_positions`
  for implementation details.

- tradebot-0033: SL reference price alignment (2026-04-17). When computing
  per-lot SL/TP and applying profit-lock updates, the engine now prefers the
  executable close-side quote: the bid (sell) price for BUY lots and the ask
  (buy) price for SELL lots. This resolves edge cases where stop calculations
  used an undifferentiated mid/close price instead of the actual executable
  exit price. See `src/trading_engine.py` trading loop and `apply_lot_risk_levels`
  for details.

- tradebot-0032: Daily P&L in Admin Telegram summary (2026-04-17). Quick
  cycle summaries and the `/status` command now include a Daily P&L value
  computed from today's `report/trade_decisions_YYYY-MM-DD.csv` and displayed
  immediately after Equity so the admin sees realized profit/loss for the
  calendar day at a glance.

- tradebot-0067: Headless local chat UI fallback completed on 2026-04-20.
  When Telegram is unavailable, the bot now opens a simple desktop chat UI,
  mirrors Telegram-bound messages there, archives all local chat traffic under
  `chats/`, and dispatches local slash commands through the existing
  `telegram_interface` handlers.

- tradebot-0068: RSS news fallback completed on 2026-04-20. When Finnhub is
  unavailable or not configured, the trading engine now reads `rsssource.txt`,
  fetches and parses each RSS/Atom feed, sorts the most recent headlines, and
  passes the newest 15 items into the unchanged Plutus sentiment and prompt
  pipeline.

- tradebot-0065: Anti-chop rule tightening completed on 2026-04-20. The
  technical-analysis layer now uses stricter RSI `30/70` exhaustion thresholds,
  marks sub-25 ADX conditions as `RANGING`, and the decision layer now refuses
  fresh BUY/SELL outputs unless the 15-minute EMA aligns with the same side.

- tradebot-0066: VWAP sentiment contradiction guard completed on 2026-04-20.
  The raw sentiment parser now exposes default guard fields, and the
  deterministic decision layer neutralizes bearish sentiment above VWAP and
  bullish sentiment below VWAP so contradictory news bias cannot force a fresh
  counter-VWAP entry.

- tradebot-0069: Headless UI close triggers shutdown (2026-04-20). When the
  local headless chat window is closed by the admin the trading engine now
  detects the closed UI and exits cleanly so the entire process terminates
  rather than continuing background tasks. See `src/trading_engine.py` for the
  detection and `src/headless_chat_ui.py` for the headless window behaviour.

- tradebot-0070: Sticky RSS fallback selection (2026-04-20). If the bot
  falls back to RSS during initial sentiment loading (for example when
  Finnhub is unreachable during startup), the runtime will persist the RSS
  preference for the remainder of the process so subsequent cycles do not
  flip back to Finnhub mid-run. This reduces source-flapping when
  connectivity is intermittent. See `src/trading_engine.py` `_fetch_sentiment_market_data`
  for the selection and persistence behaviour.

Synced with source: 2026-04-20.
