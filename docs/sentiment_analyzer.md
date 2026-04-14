# sentiment_analyzer.py — News & LLM sentiment analysis

Purpose
-------
Run FinBERT (when available) to summarize headlines and produce a compact
sentiment snapshot used by the decision logic and LLM prompt. Legacy
local/remote LLM-based news sentiment providers have been removed (see
tradebot-0026).

Key functions
- **initialize_finbert**: lazy-load FinBERT from local cache (no download).
- **get_sentiment_score**: score headlines via FinBERT pipeline.
- **analyze_news_sentiment_async**: run FinBERT (in a worker thread) and
  return a standardized two-tuple (FinBERT result, placeholder LLM string).
- **parse_sentiment_score**: merge FinBERT, LLM, and raw-headline keyword
  signals into a structured `sentiment_snapshot` dict.

Important notes
- FinBERT is optional; the module falls back gracefully when `transformers`
  or local cache are unavailable.
- The previous local/Gemma LLM news-sentiment providers were removed in
  tradebot-0026; FinBERT remains the single news-sentiment source.

Testing tips
- Mock `ollama.chat` and `transformers` pipeline to simulate provider
  outputs and errors. The legacy `get_gemini_news_llm_sentiment` path is
  implemented on top of `ollama.chat` and should be tested accordingly.
