# technical_analysis.py — Indicator calculations (pandas_ta)

Purpose
-------
Compute the technical indicators (VWAP, RSI, EMA, MACD, ATR, Bollinger Bands,
OBV) and produce both a human-readable multi-line summary and a structured
`rule_inputs` dict consumed by the decision engine.

Key functions
- **compute_technical_signals(df)**: return a detailed multi-line technical
  summary used in the LLM prompt.
- **build_market_rule_inputs(df)**: produce the flat `rule_inputs` dict used by
  `decision_maker`.
- **compute_vwap_value(df)**: compute the latest VWAP from an OHLCV DataFrame.
- **compute_higher_tf_context(df_htf)**: higher-timeframe (15-min) indicators.
- **classify_rsi_state / classify_stochastic_state**: stable regime labels.

Important notes
- This module depends on `pandas` and `pandas_ta_classic`. For tests, prefer
  providing small deterministic DataFrames or mocking the `ta` functions.
- Functions return `None` or human-friendly fallback strings when input data
  is insufficient.

Testing tips
- Test `build_market_rule_inputs` with small synthetic DataFrames to assert
  numeric keys and expected boundaries (e.g., ADX thresholds).

Synced with source: 2026-04-17.
