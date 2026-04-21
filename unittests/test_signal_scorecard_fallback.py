import re
from src.decision_maker import build_signal_score_state


def test_fallback_uses_classify_rsi_state_oversold():
    tech_summary = (
        "- RSI (14): 30.00 (Oversold)\n"
        "- ADX (Trend Strength): 12.00 (Weak/No Trend)\n"
        "- EMA Crossover: Bullish (EMA9 > EMA21)"
    )
    result = build_signal_score_state(tech_summary=tech_summary)
    assert 'RSI oversold' in result.get('bullish_signals', [])


def test_fallback_uses_classify_rsi_state_overbought():
    tech_summary = (
        "- RSI (14): 70.00 (Overbought)\n"
        "- ADX (Trend Strength): 30.00 (Strong Trend)\n"
        "- EMA Crossover: Bearish (EMA9 < EMA21)"
    )
    result = build_signal_score_state(tech_summary=tech_summary)
    assert 'RSI overbought' in result.get('bearish_signals', [])
