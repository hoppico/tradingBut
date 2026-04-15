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


def test_get_ollama_keep_alive_strips_wrapped_numeric_strings(monkeypatch):
    monkeypatch.setenv('OLLAMA_KEEP_ALIVE', '"-1"')

    assert llm_prompter.get_ollama_keep_alive() == -1
