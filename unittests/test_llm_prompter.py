import asyncio
from unittest.mock import MagicMock

import pytest

from src import llm_prompter
from src import config_manager


def _sync_to_thread(fn, *args, **kwargs):
    async def _inner():
        return fn(*args, **kwargs)
    return _inner()


def test_call_llm_local(monkeypatch):
    monkeypatch.delenv('LLM_MODEL', raising=False)
    monkeypatch.delenv('LLM model', raising=False)
    monkeypatch.setenv('OLLAMA_MODEL', 'gemma4:e4b')
    monkeypatch.setitem(config_manager.bot_state, 'llm_engine', 'local')

    fake_gemini_client = MagicMock()
    monkeypatch.setattr(llm_prompter, 'gemini_client', fake_gemini_client)

    captured = {}

    def fake_chat(model=None, messages=None, format=None, options=None, keep_alive=None):
        captured['model'] = model
        captured['messages'] = messages
        captured['format'] = format
        captured['options'] = options
        captured['keep_alive'] = keep_alive
        return {
            'message': {
                'content': '{"new_trade_decision":"HOLD","new_trade_sl":0.0,"new_trade_tp":0.0,"manage_open_positions":{},"reason":"ok","detailed_reasoning":"ok"}'
            }
        }

    monkeypatch.setattr(llm_prompter.ollama, 'chat', fake_chat)
    monkeypatch.setattr(asyncio, 'to_thread', _sync_to_thread)

    res = asyncio.run(llm_prompter.call_llm("prompt text", None))
    assert 'new_trade_decision' in res
    assert captured['model'] == 'gemma4:e4b'
    assert captured['messages'] == [{'role': 'user', 'content': 'prompt text'}]
    assert captured['format'] == llm_prompter.DECISION_RESPONSE_SCHEMA
    assert captured['options'] == {"temperature": 0.1}
    assert captured['keep_alive'] == llm_prompter.get_ollama_keep_alive()
    assert fake_gemini_client.models.generate_content.call_count == 0


def test_call_llm_local_alias_uses_ollama_model(monkeypatch):
    monkeypatch.setenv('LLM_MODEL', 'local')
    monkeypatch.setenv('OLLAMA_MODEL', 'gemma4:e4b')

    captured = {}

    def fake_chat(model=None, messages=None, format=None, options=None, keep_alive=None):
        captured['model'] = model
        captured['keep_alive'] = keep_alive
        return {
            'message': {
                'content': '{"new_trade_decision":"HOLD","new_trade_sl":0.0,"new_trade_tp":0.0,"manage_open_positions":{},"reason":"ok","detailed_reasoning":"ok"}'
            }
        }

    monkeypatch.setattr(llm_prompter.ollama, 'chat', fake_chat)
    monkeypatch.setattr(asyncio, 'to_thread', _sync_to_thread)

    res = asyncio.run(llm_prompter.call_llm("prompt text", None))
    assert 'new_trade_decision' in res
    assert captured['model'] == 'gemma4:e4b'
    assert captured['keep_alive'] == llm_prompter.get_ollama_keep_alive()


def test_call_llm_with_named_model(monkeypatch):
    # Explicit named models still route through Ollama chat.
    monkeypatch.setenv('LLM_MODEL', 'pshohel/gemini-3-pro-preview')

    captured = {}

    def fake_chat(model, messages=None, format=None, options=None, keep_alive=None):
        captured['model'] = model
        captured['keep_alive'] = keep_alive
        return {
            'message': {
                'content': '{"new_trade_decision":"BUY","new_trade_sl":1.23,"new_trade_tp":4.56,"manage_open_positions":{},"reason":"ok","detailed_reasoning":"ok"}'
            }
        }

    monkeypatch.setattr(llm_prompter.ollama, 'chat', fake_chat)
    monkeypatch.setattr(asyncio, 'to_thread', _sync_to_thread)

    res = asyncio.run(llm_prompter.call_llm("prompt text", None))
    assert 'BUY' in res
    assert captured['model'] == 'pshohel/gemini-3-pro-preview'
    assert captured['keep_alive'] == llm_prompter.get_ollama_keep_alive()


def test_call_llm_accepts_object_style_ollama_response(monkeypatch):
    class DummyMessage:
        content = '{"new_trade_decision":"HOLD","new_trade_sl":0.0,"new_trade_tp":0.0,"manage_open_positions":{},"reason":"ok","detailed_reasoning":"ok"}'

    class DummyResponse:
        message = DummyMessage()

    monkeypatch.setattr(llm_prompter.ollama, 'chat', lambda **kwargs: DummyResponse())
    monkeypatch.setattr(asyncio, 'to_thread', _sync_to_thread)

    res = asyncio.run(llm_prompter.call_llm("prompt text", 'local'))
    assert 'new_trade_decision' in res


def test_warmup_llm_model_uses_ollama_generate_and_ps(monkeypatch):
    monkeypatch.setenv('OLLAMA_MODEL', 'gemma4:e4b')
    monkeypatch.setitem(config_manager.bot_state, 'llm_engine', 'local')

    captured = {}

    def fake_generate(model=None, prompt=None, options=None, keep_alive=None):
        captured['model'] = model
        captured['prompt'] = prompt
        captured['options'] = options
        captured['keep_alive'] = keep_alive
        return {'response': 'OK'}

    def fake_ps():
        return {'models': [{'name': 'gemma4:e4b'}]}

    monkeypatch.setattr(llm_prompter.ollama, 'generate', fake_generate)
    monkeypatch.setattr(llm_prompter.ollama, 'ps', fake_ps)
    monkeypatch.setattr(asyncio, 'to_thread', _sync_to_thread)

    result = asyncio.run(llm_prompter.warmup_llm_model())

    assert result['ready'] is True
    assert result['resident'] is True
    assert captured['model'] == 'gemma4:e4b'
    assert captured['keep_alive'] == llm_prompter.get_ollama_keep_alive()


def test_get_ai_decision_marks_sell_scalp_as_llm_assisted(monkeypatch):
    async def fake_call_llm(prompt, model_name=None):
        return (
            '{"new_trade_decision":"SELL","new_trade_sl":70.4,'
            '"new_trade_tp":69.4,"manage_open_positions":{},'
            '"reason":"sell scalp","detailed_reasoning":"sell scalp confirmed"}'
        )

    monkeypatch.setattr(llm_prompter, 'call_llm', fake_call_llm)
    monkeypatch.setattr(llm_prompter, 'enforce_ai_trade_decision', lambda parsed, *args, **kwargs: parsed)
    monkeypatch.setattr(llm_prompter, 'schedule_super_verbose', lambda *args, **kwargs: None)

    decision_context = {
        'history': '',
        'history_stats': {},
        'rule_inputs': {'price': 70.0, 'atr': 0.4, 'htf': {}},
        'sentiment_snapshot': {},
        'signal_scorecard': 'scorecard',
        'entry_rule_snapshot': {
            'at_or_over_capacity': False,
            'market_direction': 'FLAT',
            'short_entries_status_reason': 'Shorts available.',
            'short_entries_config_enabled': True,
            'short_entries_available': True,
            'buy_hard_blocked': False,
            'sell_hard_blocked': False,
        },
        'lot_management_snapshots': {},
        'signal_score_state': {'overall': 'SELL'},
        'scalp_advisory': {
            'new_trade_decision': 'SELL',
            'new_trade_sl': 70.4,
            'new_trade_tp': 69.4,
            'scalp_quote_spread': 0.02,
            'scalp_spread_threshold': 0.05,
            'reason': 'SCALP SELL',
            'detailed_reasoning': 'Side-aware scalp sell.',
        },
    }

    result = asyncio.run(
        llm_prompter.get_ai_decision(
            MagicMock(),
            70.0,
            'tech',
            '',
            [],
            'Plutus sentiment',
            'Plutus detail',
            True,
            [],
            decision_context,
        )
    )

    assert result['new_trade_decision'] == 'SELL'
    assert result['execution_mode'] == 'SCALP_LLM_ASSISTED'
    assert result['scalp_quote_spread'] == pytest.approx(0.02)


def test_get_ollama_keep_alive_strips_wrapped_numeric_strings(monkeypatch):
    monkeypatch.setenv('OLLAMA_KEEP_ALIVE', '"-1"')

    assert llm_prompter.get_ollama_keep_alive() == -1
