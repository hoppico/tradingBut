# decision_maker.py — Trading rules, lot management, and scorecard

Purpose
-------
Contains the deterministic trading rules used by the bot: lot-level calculations,
profit/stop logic, signal scoring and confluence, entry-filter evaluation, and
the deterministic enforcement layer that reconciles AI payloads with
authoritative snapshots.

Key functions
- **get_lot_qty / get_ledger_net_qty / get_position_side**: core ledger helpers.
- **get_lot_entry_price / calculate_lot_profit(_value/_pct)**: P&L math.
- **get_unrealized_pnl_snapshot**: open-lot P&L helper that now prefers
  broker-attached per-lot/per-ticket unrealized profit when available, and
  only falls back to local fill-vs-price math when no authoritative broker
  profit is present on the lot or ticket snapshot.
- **compute_peak_profit_snapshot**: track per-lot peak P&L and drawdown.
- **should_force_profit_close**: detect force-close scenarios for winners.
- **build_weighted_confluence_snapshot**: compute weighted vote-based bias.
  The final directional bias is now hard-gated by two shared filters:
  sub-25 ADX `RANGING` conditions force `HOLD/NEUTRAL`, and any BUY/SELL bias
  is suppressed unless the 15-minute EMA aligns with that same side. In
  addition, a VWAP contradiction guard neutralizes bullish sentiment when
  price is below VWAP and bearish sentiment when price is above VWAP.
- **Indicators used**: the rulebook combines several indicators to reach
  a weighted confluence — each plays a distinct role:
  - `RSI (14)`: oscillator, oversold/overbought and divergence detection.
  - `Stochastic (K/D)`: secondary oscillator for short-term pullbacks.
  - `EMA9 / EMA21`: short-term momentum crossover and cross-flip detection.
  - `MACD` (histogram + slope): momentum confirmation and momentum weakening.
  - `ADX` / `+DI` `-DI`: trend strength and directional confirmation.
  - `VWAP`: institutional price acceptance (price vs VWAP used as an entry filter).
  - `SMA50`: higher-level price acceptance for trend alignment.
  - `Bollinger Bands` (width & lower/upper tests): volatility squeeze/touches used for scalping triggers.
  - `ATR`: volatility sizing used to compute SL/TP and scalp buffers.
  - `OBV`: volume confirmation for trend strength.

  These indicators are combined using a weighted scheme so that momentum
  and institutional indicators (EMA/MACD/VWAP) have slightly more influence
  than oscillators to avoid contradictory outputs.
- **build_signal_score_state / compute_signal_scorecard**: build the human
  readable scorecard used in prompts.
- **evaluate_lot_management_snapshot**: per-lot recommended action + diagnostics.
- **build_entry_rule_snapshot**: entry gates (hard blocks and warnings).
- **execute_scalp_strategy**: deterministic fast-path for volatile regimes.

Scalping rules (fast-path)
--------------------------
- Only activates in the `MARKET_REGIME_VOLATILE` regime (detected by ATR,
  Bollinger Band Width, and volume spike).
- Requires a tight bid/ask spread relative to ATR and price (`evaluate_scalp_spread_guard`).
- Entry conditions are now side-aware and must agree with the deterministic
  entry snapshot so volatile setups do not contradict the scorecard:
  - BUY scalp: 1-minute RSI is oversold, price is touching the lower
    Bollinger band, spread is inside the computed scalp threshold, and the
    entry snapshot approves a fresh BUY.
  - SELL scalp: 1-minute RSI is overbought, price is touching the upper
    Bollinger band, spread is inside the computed scalp threshold, shorting is
    available, and the entry snapshot approves a fresh SELL.
  - If the broader weighted/reversal entry snapshot does not approve the side,
    the scalp path returns HOLD instead of fighting the deterministic rulebook.
  - If the 1-minute snapshot is marked `RANGING` because ADX is below `25.0`,
    the scalp fast-path stays inactive even when bands are stretched.
- SL/TP remain ultra-tight and ATR-derived to preserve a positive reward-to-
  risk profile for these short-horizon entries.

Design goals
------------
- Minimise contradictory signals by using a weighted confluence snapshot and
  an explicit reversal override (strong sentiment + 3-of-3 major alignment).
- Enforce strict per-lot rules: loss-zone lots are not auto-sold unless
  several confirmation criteria are met (trend reversal, ATR follow-through,
  and scorecard reversal).
- **build_cycle_decision_context** (async): gather history, snapshots and
  everything the LLM prompt requires.
- **enforce_ai_trade_decision**: enforce authoritative lot-level decisions on
  AI payloads and broker-gated short-entry rules.

Important notes
- This module implements many of the safety checks (loss-zone hold rules,
  strict SL ratchet, forced closes) that keep the bot deterministic even when
  the LLM output is noisy.
- Volatile scalp signals are intentionally filtered through the same entry
  approvals used by the main loop so the bot trades more selectively in fast
  markets instead of reacting to raw RSI/Bollinger extremes in isolation.
- Fresh directional BUY/SELL outputs now require both a trend-ready 1-minute
  ADX reading (`>= 25.0`) and same-side 15-minute EMA alignment. If either
  filter fails, the scorecard and entry snapshot degrade to HOLD even if the
  raw oscillator/momentum votes lean one way.
- Sentiment is also filtered through price acceptance: when the sentiment bias
  conflicts with `price_vs_vwap`, the module annotates the snapshot with
  `technical_trend_conflict`, neutralizes the sentiment contribution via the
  `effective_*` fields, and blocks the contradictory fresh entry side.
  - Note: AI-initiated CLOSE requests that target legacy/manual lots (lot
    ids beginning with `manual_`) are honoured even when the per-lot
    snapshot does not explicitly recommend `CLOSE`. This exception exists to
    allow AI or manual reconciliation actions to clean up migrated or
    externally-created positions where human/AI intent should take
    precedence.
- The local ledger remains the authoritative per-lot risk snapshot even though
  broker-side bracket/OCO orders are now synchronized from those same SL/TP
  values. The trading engine mirrors this module's outputs to the broker after
  normalisation and trailing updates.
- Shorting policy is configurable and authoritative at the cycle level:
  `build_cycle_decision_context` resolves short-entry availability once per
  cycle and stores `short_entries_available`, `short_entries_status_reason`,
  and related fields inside `entry_rule_snapshot`. New `SELL` entries are hard
  blocked when configuration disables shorts or MT5 reports the active oil
  symbol cannot currently open a new short. `enforce_ai_trade_decision` consumes that same snapshot so
  the prompt, rulebook, and execution path stay aligned.
- Public functions are designed to be called from the trading loop; many
  helpers expect ledger objects to conform to the internal lot shape.
 - Trailing profit protection: when a lot moves into the profit zone, the
   module computes a `profit_lock_sl` that sits above the original entry
   price (a breakeven-plus buffer). The trading engine applies the
   snapshot's `trail_sl` to the local ledger each cycle and then synchronises
   the resulting level to the broker-side protective state. Once a
   profitable stop is raised, the ratchet is strict — the stop will never be
   loosened by subsequent automation or AI suggestions.

Profit-taking safety
--------------------
- To avoid closing tiny winners where regulatory fees and slippage would
  consume gains, discretionary profit-taking is blocked unless the gross
  profit exceeds the estimated sell-side regulatory fees by at least 1.1x
  (i.e. gross_profit >= 1.1 * estimated_fees). This is applied in the
  deterministic lot-evaluation path so both forced and discretionary closes
  respect a minimal net-profit margin.
- The configurable `MIN_NET_PROFIT_BUFFER_PCT` default has been tightened
  to `0.25%` to require a larger gross buffer above fees before voluntary
  exits are allowed.

Synced with source: 2026-04-20.

Tiered profit-lock and force-close updates
------------------------------------------
- `MIN_PROFIT_PCT_TO_TAKE` has been lowered to `0.25%` to allow timely
  profit collection for scalp and intraday trades.
- A tiered profit-lock stop is now used (locks a fraction of open profit):
  - < 0.5 ATR → lock ~30% of open profit
  - 0.5–1.0 ATR → lock ~45%
  - 1.0–1.5 ATR → lock ~55%
  - ≥ 1.5 ATR → lock ~65%
  The ratchet remains strict: once a profitable stop is raised it is never
  loosened.
- Force-close logic expanded with higher-priority paths:
  1. Hard reversal (STRONG opposite scorecard) at ~0.15% profit.
  2. Scorecard reversal + weakening indicators → CLOSE.
  3. Diminishing-profit (peak erosion ≥ 40%) → CLOSE.
  4. Classic peak pullback (ATR multiple threshold lowered to 0.4).

Testing tips
- Unit-test `evaluate_lot_management_snapshot` and `enforce_ai_trade_decision`
  using small synthetic ledgers and crafted signal snapshots.
- Add coverage for `apply_sentiment_technical_guard` and for entry snapshots
  where sentiment and VWAP disagree on direction.

Recent tweaks (tradebot-0009)
-----------------------------
- 2026-04-13: Allow fresh entries during STRONG BUY moments even when
  existing lots are in the LOSS ZONE. The deterministic enforcement layer
  will permit opening a new BUY when the SIGNAL SCORECARD is `STRONG BUY`.
  Losing lots continue to be evaluated per-lot and will be held until they
  become profitable, or closed when an authoritative lot snapshot or the
  LLM recommends a least-loss exit. See `enforce_ai_trade_decision` and
  `execute_scalp_strategy` for implementation details.

Feature flags and shorting policy
---------------------------------
- `ENABLE_SHORTS` (default True): single static fallback flag used when the
  runtime configuration key `enable_shorts` is not present in
  `config_manager.bot_state`. The authoritative control for whether the bot
  may open new short entries is the runtime `bot_state['enable_shorts']` key
  (present in `DEFAULT_CONFIG`). Deployments can toggle short-enabled
  behaviour at runtime via `config.json`; the static `ENABLE_SHORTS` exists
  only for backwards-compatible gating in tests and legacy environments.

- `ALLOW_STRONG_BUY_OVERRIDE_HARD_BLOCKS` (default False): when enabled,
  a `STRONG BUY` scorecard can optionally override deterministic buy hard
  blocks (capacity/cooldown). This is an explicit, opt-in safety toggle
  and is disabled by default.
