import inspect

import pytest

from src import llm_prompter


def test_llm_prompt_contains_trailing_stop_guidance():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "prioritize using the 'UPDATE' action to trail the Stop Loss" in src


def test_llm_prompt_contains_loss_zone_close_rule():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "If a lot is in the LOSS ZONE, do not blindly hold if the thesis is invalidated" in src
    assert "If the Scorecard shifts to STRONG SELL or the Higher Timeframe (HTF) trend breaks, CLOSE the losing position to preserve capital" in src


def test_llm_prompt_contains_atr_tp_sentence():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "Strictly respect the calculated ATR-based TP for new entries" in src


def test_llm_prompt_contains_htf_filtering():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "Use Higher Timeframe (15m) context to filter out 1-minute noise" in src


def test_llm_prompt_contains_scorecard_close_instruction():
    src = inspect.getsource(llm_prompter.get_ai_decision)
    assert "primary signal to cut losses or take profits early" in src
    assert "Use 'CLOSE' on open lots" in src
