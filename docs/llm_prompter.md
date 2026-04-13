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
  - Reads `LLM_MODEL` (or legacy `LLM model`) env var or `config_manager.bot_state['llm_engine']`.
  - `local` → use a local Ollama client with `OLLAMA_MODEL` fallback.
  - `gemini`/`gemma` → use `google.genai` when available.
  - Default: try Ollama chat with the provided model identifier.
  - Preserves the Ollama-style call shape: `messages=[{'role':'user','content':prompt}]`,
    `format=DECISION_RESPONSE_SCHEMA`, `options={'temperature':0.1}`.

Parsing helpers
- **extract_json_object**: code-fence aware JSON extractor.
- **normalize_numeric_fields / safe_eval_numeric_expression**: evaluate simple
  numeric expressions (e.g. "115.0 + 0.1") into decimals.
- **insert_missing_commas**: best-effort JSON comma repair.
- **parse_ai_payload / fallback_parse_ai_payload**: primary and fallback
  parsing paths, returning a sanitized dict.
- **sanitize_ai_payload / ensure_all_open_lots_are_evaluated**: normalise
  actions, enforce long-only conversions, and guarantee every open lot is
  present in `manage_open_positions`.

get_ai_decision (async)
- Builds the large prompt (market context, ledger, scorecard, LOT snapshots),
  calls `call_llm`, attempts robust JSON parsing with retries, and returns
  a fully enforced payload. If parsing fails after retries, it returns a safe
  HOLD payload.

Important notes
- The module preserves the exact Ollama call arguments so deployments that
  depend on `format=` structured output remain compatible.
- `LLM_MODEL` env var is the single canonical override for model selection.

Testing tips
- Mock `ollama.chat`/`ollama.Client.chat` and `genai.Client.models.generate_content`
  to verify `call_llm` selection behaviour.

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

