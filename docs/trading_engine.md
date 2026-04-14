# trading_engine.py — Main trading loop and orchestration

Purpose
-------
Top-level orchestrator that gathers market data, computes technicals and
sentiment, runs deterministic rule checks and SL/TP logic, queries the LLM
(or scalp fast-path), synchronises broker-side lot protection, submits orders
via `alpaca_trader`, and posts Telegram reports.

Key functions & concepts
- **get_market_data** (async): collect 1-min / 15-min technicals and news
  sentiment (skips heavy sentiment work when volatile fast-path is active).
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

Important notes
- The loop respects `config_manager.bot_state` flags (is_paused, is_trading,
  max_positions, frequency, research_frequency).
  - **Broker-managed lot protection:** new entries open with Alpaca bracket
    orders, and existing lots are synchronised to broker-side OCO/bracket exit
    legs every cycle. Protective exit groups are treated as non-blocking open
    orders, while true pending entries/closes still block further submissions.
  - **Shorting toggle:** runtime `bot_state['enable_shorts']` (default False) controls
    whether the engine will allow new short entries. `build_cycle_decision_context`
    now resolves broker borrowability once per cycle and stores the result in
    `entry_rule_snapshot`; the prompt, enforcement layer, and the execution
    branch that submits SELL entries all consume that same snapshot.
- Multiple resyncs with Alpaca occur in-cycle after submissions to re-evaluate
  state before further actions.

Testing tips
- Unit-test smaller pieces (e.g., route_trade_decision, _fetch_technical_market_data)
  with mocked Alpaca clients and deterministic price frames.
- `unittests/test_tradebot_0025.py` covers the broker-protection sync path and
  the bracket entry request construction used by `_submit_new_entry_order`.

Resiliency note
- **Minute-bar fallback:** `_fetch_technical_market_data` caches the last-successful
  1-minute DataFrame and its computed `rule_inputs`/`tech` summary. When Alpaca
  returns insufficient minute bars, the trading engine will reuse cached inputs;
  if no cache exists it will build a conservative fallback `rule_inputs` from
  the latest market price so the loop continues instead of returning `None`.
