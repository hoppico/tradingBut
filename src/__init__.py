"""
src — Modular trading bot package.

This package contains the refactored components of the monolithic bot.py.
Each module has a single responsibility:

- utilities:           Cross-cutting pure-utility functions (coerce_float, HTML escaping).
- config_manager:      Configuration, ledger I/O, constants, thread locks.
- logger:              Logging setup, trade report I/O, daily history retrieval.
- technical_analysis:  Indicator calculations via pandas_ta (RSI, MACD, ADX, VWAP, etc.).
- sentiment_analyzer:  Plutus news sentiment stage, oil-news batch prompting, sentiment score parsing.
- decision_maker:      Core trading rules — lot management, signal scorecard, entry filters.
- llm_prompter:        LLM prompt building, AI response JSON extraction / sanitisation.
- mt5_broker:          MetaTrader5 adapter — request compatibility, symbol mapping, data transport.
- mt5_trader:          MT5 trading facade — order submission, position sync, broker state.
- telegram_interface:  Telegram bot commands & error messaging.
- trading_engine:      Main async trading loop and market-data orchestration.
"""
