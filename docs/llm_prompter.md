# llm_prompter.py — LLM prompt construction and parsing

Purpose
-------
Builds the full structured prompt inserted into the LLM, invokes the
configured LLM engine, and parses the JSON response robustly. It contains
helpers for extracting/repairing JSON from model text and sanitising the
returned decision payload.

Key elements
- **DECISION_RESPONSE_SCHEMA**: JSON schema passed to Ollama `format=` to
  request structured output.
- **call_llm(prompt, model_name=None)** (async): centralised LLM selector.
  - Resolves the active target from `LLM_MODEL` (or legacy `LLM model`) and
    `config_manager.bot_state['llm_engine']`.
  - `local` / `ollama` resolve to `OLLAMA_MODEL`, so local deployments no
    longer need `LLM_MODEL=local` in the environment.
  - Explicit Gemini engine/model names use `google.genai` when available.
  - All other explicit model names are treated as Ollama model identifiers.
  - Preserves the Ollama-style call shape: `messages=[{'role':'user','content':prompt}]`,
    `format=DECISION_RESPONSE_SCHEMA`, `options={'temperature':0.1}`.
  - Local Ollama calls now pass `keep_alive` (default `-1`, configurable via
    `OLLAMA_KEEP_ALIVE`) so the selected model remains resident after warmup
    and subsequent decision cycles.
- **warmup_llm_model(model_name=None)** (async): resolves the active provider,
  warms the local Ollama model with a tiny generation request, and confirms
  residency with `ollama.ps()` when possible. For Gemini it logs that the
  provider is remote and therefore cannot occupy local GPU memory.

Parsing helpers
- **extract_json_object**: code-fence aware JSON extractor.
- **normalize_numeric_fields / safe_eval_numeric_expression**: evaluate simple
  numeric expressions (e.g. "115.0 + 0.1") into decimals.
- **insert_missing_commas**: best-effort JSON comma repair.
- **parse_ai_payload / fallback_parse_ai_payload**: primary and fallback
  parsing paths, returning a sanitized dict.
- **sanitize_ai_payload / ensure_all_open_lots_are_evaluated**: normalise
  actions, keep SELL recommendations only when shorting is enabled by config,
  and guarantee every open lot is present in `manage_open_positions`. Final
  broker gating happens later in deterministic enforcement.

get_ai_decision (async)
- Builds the large prompt (market context, ledger, scorecard, LOT snapshots),
  calls `call_llm`, attempts robust JSON parsing with retries, and returns
  a fully enforced payload. If parsing fails after retries, it returns a safe
  HOLD payload.
- The prompt includes the upstream Plutus sentiment summary, the structured
  Plutus detail block, and the pre-computed `sentiment_snapshot`, so the main
  decision model sees both the raw news interpretation and the deterministic
  sentiment fields that were already derived from it.
- Volatile/scalp conditions no longer bypass the LLM. Instead, the trading
  engine computes a deterministic scalp advisory and injects it into the
  prompt so the model still participates in every cycle. That advisory is now
  side-aware: it may signal either BUY or SELL when volatility, Bollinger-band
  extremes, and the deterministic entry snapshot all align for that side.

Important notes
- The module preserves the exact Ollama call arguments so deployments that
  depend on `format=` structured output remain compatible.
- Local Ollama calls are centralized into one `ollama.chat` path inside
  `call_llm`.
- `bot.py` and `telegram_interface.post_init()` now call `warmup_llm_model()` at
  startup so the configured local model is loaded before the first decision.
- `OLLAMA_MODEL` is the canonical local-model setting; `LLM_MODEL=local` is
  retained only as a backwards-compatible alias.
- The AI decision schema accepts `SELL` as a valid `new_trade_decision`.
  The base prompt is now side-aware for MT5 oil trading and keeps the same
  scorecard/lot-management strategy for both long and short lots. Fresh SELL
  recommendations are tied to the authoritative `sell_hard_blocked` and
  `short_entries_available` fields from the cycle snapshot. Parsed SELL
  recommendations are still downgraded to `HOLD` when shorting is disabled by
  configuration before enforcement runs.
  - The LLM is explicitly instructed that it may recommend opening a BUY
    even when there are existing SELL lots currently in the loss zone
    (and vice versa) provided the cycle snapshot indicates capacity is
    available (`at_or_over_capacity` is False). Deterministic enforcement
    will only block fresh opposite-side or same-side layering when the bot
    is at/over capacity.
- The prompt now explicitly treats volatile scalp advisories as deterministic,
  side-aware context. A SELL scalp advisory is valid only when short entries
  are available and the same-side deterministic entry snapshot agrees.

Testing tips
- Mock `ollama.chat` and `genai.Client.models.generate_content` to verify
  `call_llm` selection behaviour.

Recent prompt updates
---------------------
- 2026-04-13 (tardebot-0005): Revised the base LLM prompt to remove ambiguous
  and emotional phrasing and to make profit/loss management purely
  mechanical. Key changes:
  - Winners: prefer trailing the stop loss via `UPDATE` to secure gains; only
    `CLOSE` when momentum breaks or the scorecard flips to SELL.
  - Losers: if thesis invalidates or HTF/scorecard confirms a reversal,
    `CLOSE` to preserve capital; otherwise rely on ATR stop losses.
  - TP handling: explicitly respect ATR-based TP for new entries; trail SL
    for held profitable lots.
  - HTF guidance: explicitly use 15-minute context to filter 1-minute noise.
  - Tone: removed words like "panic-close", "greedy", and similar emotive
    language so the LLM follows deterministic rules.

Synced with source: 2026-04-17.

