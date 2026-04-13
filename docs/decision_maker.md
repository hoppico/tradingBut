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
- **compute_peak_profit_snapshot**: track per-lot peak P&L and drawdown.
- **should_force_profit_close**: detect force-close scenarios for winners.
- **build_weighted_confluence_snapshot**: compute weighted vote-based bias.
- **build_signal_score_state / compute_signal_scorecard**: build the human
  readable scorecard used in prompts.
- **evaluate_lot_management_snapshot**: per-lot recommended action + diagnostics.
- **build_entry_rule_snapshot**: entry gates (hard blocks and warnings).
- **execute_scalp_strategy**: deterministic fast-path for volatile regimes.
- **build_cycle_decision_context** (async): gather history, snapshots and
  everything the LLM prompt requires.
- **enforce_ai_trade_decision**: enforce the current `USO` long-only policy
  and authoritative lot-level decisions on AI payloads.

Important notes
- This module implements many of the safety checks (loss-zone hold rules,
  strict SL ratchet, forced closes) that keep the bot deterministic even when
  the LLM output is noisy.
- Shorting policy is configurable: the runtime `bot_state['enable_shorts']`
  toggle and the static `ENABLE_SHORTS`/`ENABLE_SHORTS_ON_STRONG_SELL` flags
  control whether new `SELL` entries are permitted. `enforce_ai_trade_decision`
  will still perform a broker-level `alpaca_trader.is_shortable_symbol()` check
  before allowing a short entry to proceed. By default the bot remains
  conservative for `USO`, but deployments can opt in to short-enabled behavior.
- Public functions are designed to be called from the trading loop; many
  helpers expect ledger objects to conform to the internal lot shape.
 - Trailing profit protection: when a lot moves into the profit zone, the
   module computes a `profit_lock_sl` that sits above the original entry
   price (a breakeven-plus buffer). The trading engine applies the
   snapshot's `trail_sl` to the local ledger each cycle so winners are
   protected. Once a profitable stop is raised, the ratchet is strict — the
   stop will never be loosened by subsequent automation or AI suggestions.

Testing tips
- Unit-test `evaluate_lot_management_snapshot` and `enforce_ai_trade_decision`
  using small synthetic ledgers and crafted signal snapshots.

Recent tweaks (tradebot-0009)
-----------------------------
- 2026-04-13: Allow fresh entries during STRONG BUY moments even when
  existing lots are in the LOSS ZONE. The deterministic enforcement layer
  will permit opening a new BUY when the SIGNAL SCORECARD is `STRONG BUY`.
  Losing lots continue to be evaluated per-lot and will be held until they
  become profitable, or closed when an authoritative lot snapshot or the
  LLM recommends a least-loss exit. See `enforce_ai_trade_decision` and
  `execute_scalp_strategy` for implementation details.

Feature flags and symmetric SELL handling
-----------------------------------------
- `ENABLE_SHORTS_ON_STRONG_SELL` (default False): when enabled, the
  enforcement layer will allow forced `SELL` entries when the SIGNAL
  SCORECARD is `STRONG SELL`, but only after verifying the asset is
  borrowable via the broker. SELL entries remain converted to `HOLD` by
  default to preserve long-only behaviour for USO.

- `ALLOW_STRONG_BUY_OVERRIDE_HARD_BLOCKS` (default False): when enabled,
  a `STRONG BUY` scorecard can optionally override deterministic buy hard
  blocks (capacity/cooldown). This is an explicit, opt-in safety toggle
  and is disabled by default.
