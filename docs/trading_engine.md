# trading_engine.py — Main trading loop and orchestration

Purpose
-------
Top-level orchestrator that gathers market data, computes technicals and
sentiment, runs deterministic rule checks and SL/TP logic, queries the LLM
(or scalp fast-path), synchronises broker-side lot protection, submits orders
via `mt5_trader`, and posts Telegram reports.

Key functions & concepts
- **get_market_data** (async): collect 1-min / 15-min technicals and news
  sentiment every cycle, including volatile regimes. The sentiment stage now
  sends the full oil-news batch to the local Plutus model and returns both a
  compact summary and a structured detail block. For generic oil routing, the
  Finnhub fetch maps the logical strategy symbol to company-news tickers such
  as `USO` (WTI-first) or `BNO` (Brent-first) before requesting headlines.
  If Finnhub is unavailable or not configured, the same stage falls back to
  the RSS URLs listed in `rsssource.txt`, normalizes RSS/Atom items into the
  same `headline` / `summary` / `datetime` batch shape, sorts by recency, and
  forwards the most recent 15 items to the unchanged sentiment path.
- **route_trade_decision** (async): choose between the volatile scalp fast-path
  and the normal LLM decision path.
- **trading_loop** (async): the main loop that executes every cycle:
  - fetch data, refresh broker state
  - sync broker-side bracket/OCO protection for every lot
  - run local SL/TP closes only when broker protection is unavailable
  - apply trailing-risk updates
  - call LLM or scalp router for decision payload
  - submit close orders and bracket BUY/SELL entries via `safe_submit_order`
  - save ledger and log reports
- **watchdog_loop** (async): a fast parallel risk loop that runs every
  `bot_state['watchdog_frequency_ms']` milliseconds (default `500ms`) to:
  - refresh the in-process ledger directly from the broker at the start of each
    watchdog pass so local lots do not drift away from MT5 state between the
    slower main-cycle refreshes
  - read the broker aggregate unrealized P&L snapshot at the start of each
    watchdog pass so fast rule checks are based on fresh broker profit data,
    not only stale local ledger state
  - fetch the latest broker market price plus the live close-side quote while
    the main loop may be waiting on slower LLM or network work
  - classify each lot from the executable close price, not just the bar close:
    favorable trailing starts once at least `$0.03` of executable profit is
    available, while an immediate reversal close requires at least `$0.08` of
    executable profit at the actual close-side bid/ask
  - do nothing to loss-zone or breakeven lots except keep their local snapshot
    current and immediately submit a close if the stored SL is hit
  - keep profitable BUY lots open only while the watchdog tendency is bullish,
    and profitable SELL lots open only while the tendency is bearish; in those
    favorable cases it tightens the SL to lock the current executable profit
    minus `$0.03` without loosening an existing stop
  - immediately close a profit-zone lot when the fast tendency flips against its
    side (bearish for BUY, bullish for SELL) once the executable profit is at
    least `$0.08`
  - persist revised lot data through the runtime ledger lock/generation model so
    the watchdog and the main loop do not race on the same in-memory ledger

Important notes
- The loop respects `config_manager.bot_state` flags (is_paused, is_trading,
  max_positions, frequency, research_frequency, watchdog_frequency_ms).
  - **LLM usage in every regime:** even when the 1-minute regime is
    `VOLATILE`, the engine still calls the configured LLM. The old scalp
    fast-path is now reduced to a deterministic advisory snapshot that is fed
    into the prompt rather than bypassing the model. That advisory is now
    side-aware: BUY advisories require oversold/lower-band extremes plus
    deterministic long approval; SELL advisories require overbought/upper-band
    extremes plus deterministic short approval.
  - **Broker-managed lot protection:** new entries are submitted to MT5 as
    market orders with inline SL/TP, and existing lots are synchronised to
    broker-side position protection every cycle. Protective exit state is
    treated as non-blocking, while true pending entries/closes still block
    further submissions.
  - **Shorting toggle:** runtime `bot_state['enable_shorts']` (default True) controls
    whether the engine will allow new short entries. `build_cycle_decision_context`
    now resolves broker borrowability once per cycle and stores the result in
    `entry_rule_snapshot`; the prompt, enforcement layer, and the execution
    branch that submits SELL entries all consume that same snapshot.
- Multiple broker resyncs occur in-cycle after submissions to re-evaluate
  state before further actions.
  - Broker refresh is hedging-aware: if MT5 exposes many live tickets for the
    active symbol, the shared ledger is rebuilt as one lot per live broker
    position so Telegram summaries and close decisions reason about the real
    broker exposure. The system now treats broker-provided P&L (including
    per-ticket unrealized P&L when available) as authoritative for reporting
    and decision-making; the former local PnL sanity-checks have been removed.
  - When the broker exposes per-ticket unrealized P&L, the refresh path now
    exposes those per-position snapshots (ticket-level) and the ledger builder
    attaches a `broker_unrealized_pl` value to the corresponding lot. The
    trading engine and the watchdog will prefer the broker's per-ticket PnL
    for reporting and fast decisions while still preserving per-lot SL/TP
    protection metadata.
- The watchdog and the main loop still share one runtime ledger, but they now
  exchange cloned snapshots and serialize broker refreshes/writes through the
  runtime ledger lock plus a generation counter. This prevents direct in-place
  list mutation races while either task is iterating over its own local view.
- Volatile scalp submissions now remain symmetric through execution and
  reporting: SELL scalp entries use the same alert/report path as BUY scalp
  entries, with side-aware wording in the broker submission and Telegram alert.
- Discretionary closes now defer submission until broker protection has been
  cleared for the affected lot, and they pass that lot's explicit
  `broker_position_ticket` back down to MT5 so the intended hedge-ticket is the
  one that closes.
  - Cycle-start broker refresh, plus the new watchdog-start broker refresh, keep
  the local lots broker-authoritative and surface broker-provided per-ticket
  P&L for reporting and fast decisions. Local PnL sanity-checks that previously
  raised noisy warnings have been removed; callers should rely on broker P&L.
- Telegram update summaries fetch account equity directly from MT5 each cycle,
  while position counts come from the freshly reconciled broker-authoritative
  ledger.
  - When the `verbose` flag is disabled, periodic Telegram updates are now
    sent only when the number of open lots changes. This reduces noise for
    quiet monitoring while preserving immediate action logs and important
    alerts.
- The `📰 Sentiment` line in the cycle report now shows the Plutus provider
  bias plus its confidence percentage so the admin sees a directional view,
  not just a generic label.
- The `📍 Lot Eval` section now prefers broker-attached per-lot unrealized P&L
  from the refreshed ledger / ticket snapshots instead of reconstructing small
  local price deltas from the bar close. This keeps Telegram updates aligned
  with MT5's own `profit` field for open positions.
- MT5 deployments can use `MT5_SYMBOL` when the live broker ticker differs
  from the strategy/reporting symbol `TARGET_SYMBOL`.

Testing tips
- Unit-test smaller pieces (e.g., route_trade_decision, _fetch_technical_market_data)
  with mocked broker clients and deterministic price frames.
 - `unittests/test_mt5_trader_protection_and_order_helpers.py` covers the broker-protection sync path and
  the bracket entry request construction used by `_submit_new_entry_order`.

- Note: Empty placeholder test modules should be removed. tradebot-0043 removed
  an empty `unittests/__init__.py` file to avoid stray empty test modules in
  the repository; run the full test suite after such cleanup to confirm no
  regressions.

- Status message formatting: tradebot-0048 compacts Telegram status updates
  delivered by the trading engine. The `📣 Actions` block no longer uses
  preformatted `<pre>` monospace blocks; instead each action is reduced to a
  single short line. `📍 Lot Eval` entries are now compact one-line summaries
  per lot (id, side, qty, concise P&L) to keep messages readable when many
  lots are present.

Resiliency note
- **Minute-bar fallback:** `_fetch_technical_market_data` caches the last-successful
  1-minute DataFrame and its computed `rule_inputs`/`tech` summary. When the broker
  returns insufficient minute bars, the trading engine will reuse cached inputs;
  if no cache exists it will build a conservative fallback `rule_inputs` from
  the latest market price so the loop continues instead of returning `None`.
- **News-source fallback:** `_fetch_sentiment_market_data` still prefers
  Finnhub company-news, including the existing WTI/Brent ticker mapping, but
  it now falls back to `rsssource.txt` when Finnhub is unavailable. RSS/Atom
  entries are normalized into Finnhub-like dicts so the sentiment analyzer,
  prompt builder, and reporting code remain source-agnostic.

Synced with source: 2026-04-20.
