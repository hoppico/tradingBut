import time
import pytest

import bot


class DummyApp:
    def __init__(self, fail_times=1, exc=None):
        self._calls = 0
        self._fail_times = fail_times
        self._exc = exc

    def run_polling(self):
        self._calls += 1
        if self._calls <= self._fail_times:
            raise self._exc
        return None


def test_run_telegram_with_retries_success_after_network_error(monkeypatch):
    calls = []

    class FakeNetworkError(Exception):
        pass

    dummy = DummyApp(fail_times=1, exc=FakeNetworkError("transient"))

    # Patch the telegram.error.NetworkError to our fake so the function treats
    # the raised exception as a network error.
    import types
    fake_module = types.SimpleNamespace(NetworkError=FakeNetworkError)
    monkeypatch.setitem(bot.__dict__, "telegram", fake_module)

    # Patch time.sleep to avoid delays
    slept = []

    def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr(bot, "time", types.SimpleNamespace(sleep=fake_sleep))

    # Call helper with small initial_delay to exercise backoff logic
    result = bot._run_telegram_with_retries(dummy, initial_delay=0.01, max_delay=0.02)
    assert result is True
    assert len(slept) >= 1


def test_run_telegram_with_retries_non_network_error_falls_back(monkeypatch):
    class DummyError(Exception):
        pass

    dummy = DummyApp(fail_times=1, exc=DummyError("boom"))

    # Ensure telegram.error.NetworkError is something else so DummyError is not treated
    import types
    fake_module = types.SimpleNamespace(NetworkError=ValueError)
    monkeypatch.setitem(bot.__dict__, "telegram", fake_module)

    # Patch time.sleep so it would be a no-op if called
    monkeypatch.setattr(bot, "time", types.SimpleNamespace(sleep=lambda s: None))

    result = bot._run_telegram_with_retries(dummy, initial_delay=0.01, max_delay=0.02)
    assert result is False


def test_build_headless_command_handlers_includes_local_chat_commands():
    handlers = bot._build_headless_command_handlers()

    assert set(
        [
            "help",
            "start",
            "stop",
            "kill",
            "status",
            "setllm",
            "setmax",
            "setfreq",
            "setresfreq",
            "wdfreq",
            "verbose",
            "superverbose",
            "test",
        ]
    ).issubset(set(handlers))
