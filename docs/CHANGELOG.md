# Changelog

## Unreleased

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
