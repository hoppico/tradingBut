import asyncio

import pytest

from src import llm_prompter


class DummyOllamaClient:
    def chat(self, model=None, messages=None, format=None, options=None):
        return {
            'message': {
                'content': '{"new_trade_decision":"HOLD","new_trade_sl":0.0,"new_trade_tp":0.0,"manage_open_positions":{},"reason":"ok","detailed_reasoning":"ok"}'
            }
        }


def _sync_to_thread(fn, *args, **kwargs):
    async def _inner():
        return fn(*args, **kwargs)
    return _inner()


def test_call_llm_local(monkeypatch):
    monkeypatch.setenv('LLM_MODEL', 'local')
    monkeypatch.setattr(llm_prompter.ollama, 'Client', lambda host=None: DummyOllamaClient())
    monkeypatch.setattr(asyncio, 'to_thread', _sync_to_thread)

    res = asyncio.run(llm_prompter.call_llm("prompt text", None))
    assert 'new_trade_decision' in res


def test_call_llm_with_named_model(monkeypatch):
    # Simulate a direct Ollama chat call when a model name is provided
    monkeypatch.setenv('LLM_MODEL', 'pshohel/gemini-3-pro-preview')

    def fake_chat(model, messages=None, format=None, options=None):
        return {
            'message': {
                'content': '{"new_trade_decision":"BUY","new_trade_sl":1.23,"new_trade_tp":4.56,"manage_open_positions":{},"reason":"ok","detailed_reasoning":"ok"}'
            }
        }

    monkeypatch.setattr(llm_prompter.ollama, 'chat', fake_chat)
    monkeypatch.setattr(asyncio, 'to_thread', _sync_to_thread)

    res = asyncio.run(llm_prompter.call_llm("prompt text", None))
    assert 'BUY' in res
