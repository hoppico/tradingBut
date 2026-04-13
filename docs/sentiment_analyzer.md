# sentiment_analyzer.py — News & LLM sentiment analysis

Purpose
-------
Run FinBERT (when available) and local/remote LLMs to summarize headlines and
produce a compact sentiment snapshot used by the decision logic and LLM
prompt.

Key functions
- **initialize_finbert**: lazy-load FinBERT from local cache (no download).
- **get_sentiment_score**: score headlines via FinBERT pipeline.
- **get_local_news_llm_sentiment**: query a local Ollama model for a 4-line
  sentiment summary.
- **get_gemini_news_llm_sentiment**: optional Gemini provider path with
- **get_gemini_news_llm_sentiment**: optional Gemini provider path with
  quota/backoff handling. Non-positive retry delays reported by the
  provider (for example `0s`) are normalised to the module's configured
  fallback cooldown to avoid confusing "backing off for 0s" log messages.
  The module also includes rate-limited warning logs to avoid noisy
  repeated messages when Gemini is temporarily exhausted.
- **analyze_news_sentiment_async**: orchestrate FinBERT + LLM calls
  concurrently and select best results.
- **parse_sentiment_score**: merge FinBERT, LLM, and raw-headline keyword
  signals into a structured `sentiment_snapshot` dict.

Important notes
- FinBERT is optional; the module falls back gracefully when `transformers`
  or local cache are unavailable.
- Gemini quota exhaustion is handled with a cooldown window to avoid
  repeated noisy logs and requests.

Testing tips
- Mock `ollama.chat`, `gemini_client`, and `transformers` pipeline to
  simulate provider outputs and errors.
