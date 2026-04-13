# Changelog

## Unreleased

- 2026-04-13: Resilient minute-bar handling (tradebot-0020).
  - `src/trading_engine._fetch_technical_market_data` now caches the last-successful
    1-minute DataFrame plus the computed `rule_inputs` and `tech` summary. When Alpaca
    returns too few minute bars (or none), the trading loop prefers the cached inputs
    to avoid stalling.
  - If no cache exists, the function builds a conservative, best-effort `rule_inputs`
    structure derived from the latest market price so deterministic logic and
    enforcement layers can continue operating.
  - Added unit tests: `unittests/test_tradebot_0020.py`.
  - Prevents transient data gaps (e.g. 10/50 or 0/50 bars) from blocking cycles.

 - 2026-04-13: Simplified local LLM selection in `llm_prompter`.

- 2026-04-13: Enable configurable short entries (tradebot-0021).
  - Add runtime config `enable_shorts` (default: True) to allow opening new
    short entries when the deployment chooses to permit shorting.
  - Add static feature flag `ENABLE_SHORTS` and preserve
    `ENABLE_SHORTS_ON_STRONG_SELL` for backwards-compatible behaviour.
  - `llm_prompter` now accepts `SELL` in the AI response schema and only
    coerces SELL→HOLD when shorting is disabled at runtime or the broker
    reports the symbol as non-shortable.
  - `decision_maker.enforce_ai_trade_decision` respects runtime/static
    shorting toggles and performs a broker-level `is_shortable_symbol()` check
    before permitting forced SELL entries.
  - Updated unit tests for sanitize/enforce paths and added shorting tests.
  - `call_llm` now resolves `local` / `ollama` to `OLLAMA_MODEL`, so local
    deployments no longer need `LLM_MODEL=local` just to reach the configured
    Ollama model.
  - Local decision calls now go through a single `ollama.chat` invocation in
    `src/llm_prompter.py` while preserving `model=name`, `messages=[{'role': 'user', 'content': prompt}]`,
    `format=DECISION_RESPONSE_SCHEMA`, and `options={"temperature": 0.1}`.
  - Added tests covering `OLLAMA_MODEL` resolution, backwards-compatible
    `LLM_MODEL=local`, and object-style Ollama responses.

- 2026-04-13: Clarified Alpaca shorting eligibility vs the bot's current `USO` long-only policy.
  - Tightened `src/alpaca_trader.is_shortable_symbol()` so new-short eligibility now checks
    account shorting permission, the asset's `shortable` flag, and `easy_to_borrow` when present.
  - Updated strategy wording in `src/decision_maker.py` and `src/llm_prompter.py` so the code and
    prompt no longer imply Alpaca lacks short support globally; the restriction is specific to the
    current `USO` bot configuration.
  - Added regression coverage in `unittests/test_mocked_apis.py` for non-borrowable assets.

- 2026-04-12: Added `LLM_MODEL` support and unified LLM selection logic.
  - New helper `call_llm` in `src/llm_prompter.py` reads `LLM_MODEL` (or
    legacy `LLM model`) from the environment and uses it as the model
    identifier. Supports local Ollama client, direct Ollama model names,
    and GenAI/Gemini when available.
  - Preserves `messages=[{{'role':'user','content': prompt}}]`, `format=DECISION_RESPONSE_SCHEMA`,
    and `options={{"temperature": 0.1}}` for Ollama-style calls.
  - Simplified `get_ai_decision` to call `call_llm` and centralized error
    handling and super-verbose logging.
  - Added unit tests: `unittests/test_llm_prompter.py`.
 - 2026-04-13: Improve Gemini news LLM quota handling.
   - Normalise non-positive retry delays (e.g. `0s`) to a default 10s cooldown
     to avoid confusing "backing off for 0s" warnings.
   - Include a short provider exception summary in the warning log.
   - Add unit tests for Gemini quota/backoff behaviour: `unittests/test_sentiment.py`.
 
- 2026-04-13: Replace Gemini news-sentiment provider with local Ollama model
  - `src/sentiment_analyzer.get_gemini_news_llm_sentiment` now calls `ollama.chat`
    using the model specified by `OLLAMA_MODEL` (for example `gemma4:e4b`).
  - The module no longer invokes the Gemini/GenAI client for news sentiment
    analysis; the legacy function name is preserved for compatibility.
  - Updated unit tests and documentation to reflect the Ollama-based path.

- 2026-04-13: Trailing profit-lock and SL ratchet behaviour
  - `decision_maker.get_profit_lock_stop_loss` computes an elevated stop
    that sits above a lot's entry once the lot is profitable; this protects
    winners by guaranteeing a breakeven-plus exit on sudden reversals.
  - `trading_engine` applies `trail_sl` returned in the lot snapshot each
    cycle, and `apply_lot_risk_levels` enforces a strict ratchet so raised
    SLs are never loosened by later automation or AI suggestions.
  - Added unit tests validating trailing SL application and ratcheting
    behaviour: `unittests/test_ledger_math.py`.

- 2026-04-13: Allow fresh BUY entries during STRONG BUY even with loss-zone lots
  - `decision_maker.enforce_ai_trade_decision` no longer automatically blocks
    new BUY layering when the SIGNAL SCORECARD equals `STRONG BUY` and an
    existing lot is underwater (tradebot-0009).
  - `execute_scalp_strategy` accepts `signal_score_state` and the scalp
    fast-path respects the `STRONG BUY` exception when considering loss-zone
    open lots.
  - Updated prompt guidance in `src/llm_prompter.py` to document the
    `STRONG BUY` exception for adding entries while loss-zone lots exist.
  - Added unit test: `TestEnforceAiTradeDecision::test_open_loss_zone_allows_new_buy_on_strong_buy`.

- 2026-04-13: Short/sell symmetry and STRONG BUY override flags
  - Added configuration flags in `src/config_manager.py`:
    - `ENABLE_SHORTS_ON_STRONG_SELL` (default False) to opt-in to allowing
      new short entries during `STRONG SELL` when the asset is borrowable.
    - `ALLOW_STRONG_BUY_OVERRIDE_HARD_BLOCKS` (default False) to optionally
      permit a `STRONG BUY` scorecard to override deterministic buy hard
      blocks (capacity/cooldown) when explicitly enabled.
  - `src/decision_maker.py` now performs a broker shortability check before
    permitting forced SELLs; SELLs remain converted to HOLD by default.
  - Added unit tests covering both the shortable-SELL path and the
    STRONG BUY hard-block override behaviour.
