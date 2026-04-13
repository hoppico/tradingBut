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
- **get_gemini_news_llm_sentiment**: legacy-named provider path retained for
  compatibility. Per tradebot-0014, this path now uses the local Ollama
  client (model configured via the `OLLAMA_MODEL` environment variable)
  instead of calling the remote Gemini service.
- **analyze_news_sentiment_async**: orchestrate FinBERT + LLM calls
  concurrently and select best results.
- **parse_sentiment_score**: merge FinBERT, LLM, and raw-headline keyword
  signals into a structured `sentiment_snapshot` dict.

Important notes
- FinBERT is optional; the module falls back gracefully when `transformers`
  or local cache are unavailable.
- The news-LLM provider implemented in this module uses the local Ollama
  client; Gemini is no longer used here. Configure the model via
  `OLLAMA_MODEL` (for example `gemma4:e4b`).

Testing tips
- Mock `ollama.chat` and `transformers` pipeline to simulate provider
  outputs and errors. The legacy `get_gemini_news_llm_sentiment` path is
  implemented on top of `ollama.chat` and should be tested accordingly.
