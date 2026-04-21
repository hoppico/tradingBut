# sentiment_analyzer.py — Plutus oil-news sentiment analysis

Purpose
-------
Run the local Ollama sentiment model `0xroyce/plutus:latest` against a batch
of recent oil-market headlines and produce a structured sentiment snapshot used
by the deterministic rule layer, the main LLM prompt, and Telegram reporting.
The upstream headline batch can now come from Finnhub company-news or the RSS
fallback configured in `rsssource.txt`; the sentiment layer consumes the same
normalized `news_items` shape either way.

Key functions
- **initialize_sentiment_model**: warm the local Plutus model on startup so
  the first live cycle is not delayed by cold model loading.
- **get_sentiment_score**: run Plutus and return a concise one-line summary.
- **analyze_news_sentiment_async**: execute the Plutus sentiment stage in a
  worker thread and return a standardized two-tuple: summary string plus a
  multi-line structured detail block.
- **parse_sentiment_score**: merge Plutus bias/confidence/probabilities and
  raw-headline oil keyword signals into a structured `sentiment_snapshot` dict.
  The parser now also seeds default `technical_trend_conflict` and
  `effective_*` fields so downstream decision code can annotate the snapshot
  once VWAP context becomes available.

Important notes
- The prompt fed to Plutus is oil-specific and batch-oriented. It asks for a
  strict JSON response with:
  - `market_bias`
  - `confidence_pct`
  - `bullish_pct`, `bearish_pct`, `neutral_pct`
  - `summary`, `key_drivers`, `trading_impact`, and `risk_flags`
- `parse_sentiment_score` keeps compatibility fields such as
  `llm_bias`, `llm_confidence`, and `finbert_bias` so the rest of the bot can
  migrate without breaking older consumers, but the authoritative provider is
  now `PLUTUS`.
- `parse_sentiment_score` deliberately remains technical-data agnostic.
  The VWAP contradiction guard is applied later in
  `decision_maker.apply_sentiment_technical_guard`, which annotates the same
  snapshot with `technical_trend_conflict`, `technical_trend_conflict_side`,
  and neutralized `effective_score` / `effective_bias` values whenever the
  sentiment bias fights price acceptance around VWAP.
- Raw oil-news keyword scanning is still applied after the model output so
  inventory surprises, sanctions, OPEC moves, outages, and roll-date clues can
  tilt the final score or raise `macro_shock`.
- `_build_news_batch` expects a provider-agnostic list of dicts containing
  `headline`, optional `summary`, and optional Unix `datetime`. The new RSS
  fallback in `trading_engine.py` preserves that contract so no sentiment-side
  branching is required.

Testing tips
- Mock `ollama.chat` or `_request_plutus_sentiment_payload` to simulate model
  outputs and failures.
- Verify the default snapshot contract includes the guard-related fields even
  before the decision layer applies the live VWAP check.
- Unit-test the prompt builder to confirm the batch contains timestamps,
  headlines, summaries, and the strict JSON requirements.

Synced with source: 2026-04-20.
