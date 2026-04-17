import inspect

import pytest

from src import llm_prompter


def test_llm_prompt_contains_trailing_stop_guidance():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "prioritize using the 'UPDATE' action to trail the Stop Loss" in src


def test_llm_prompt_contains_loss_zone_close_rule():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "If a BUY lot is in the LOSS ZONE, do not blindly hold if the thesis is invalidated" in src
    assert "If a SELL lot is in the LOSS ZONE, do not blindly hold if the thesis is invalidated" in src


def test_llm_prompt_contains_atr_tp_sentence():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "Strictly respect the calculated ATR-based TP for new entries" in src
    assert "For new BUY: sl = price -" in src


def test_llm_prompt_contains_htf_filtering():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "Use Higher Timeframe (15m) context to filter out 1-minute noise" in src


def test_llm_prompt_contains_scorecard_close_instruction():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "bidirectional MT5 oil trading" in src
    assert 'Only output "SELL" when short_entries_available=true and sell_hard_blocked=false.' in src


def test_llm_prompt_contains_sell_gate_instruction():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert 'For new SELL: sl = price +' in src
    assert 'new_trade_decision = "SELL" when sell_hard_blocked is false and short_entries_available is true, otherwise "HOLD".' in src


def test_llm_prompt_contains_side_aware_volatile_scalp_rules():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "volatile scalp advisory is explicitly signalling BUY" in src
    assert "volatile scalp advisory is explicitly signalling SELL" in src
    assert "actively signalling an immediate BUY or SELL" in src


def test_llm_prompt_contains_plutus_sentiment_section():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "Plutus Summary:" in src
    assert "Plutus Detail:" in src
