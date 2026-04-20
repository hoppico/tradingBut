import asyncio

import pytest

from src.headless_chat_ui import HeadlessApp
import threading
from types import SimpleNamespace
from src.trading_engine import trading_loop


class DummyWindow:
    def __init__(self, command_callback):
        self.command_callback = command_callback
        self.entries = []
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True
        return True

    def stop(self):
        self.stopped = True

    def post_entry(self, entry):
        self.entries.append(entry)


def _build_app(tmp_path, command_handlers):
    state = {}

    def factory(callback):
        window = DummyWindow(callback)
        state["window"] = window
        return window

    app = HeadlessApp(
        admin_user_id=123456,
        base_dir=str(tmp_path),
        command_handlers=command_handlers,
        window_factory=factory,
    )
    return app, state


@pytest.mark.asyncio
async def test_headless_bot_records_transcript_and_renders_html(tmp_path):
    app, state = _build_app(tmp_path, {})

    assert app.start() is True

    await app.bot.send_message(
        chat_id=123456,
        text="⚠️ <b>ERROR</b>\nSource: <code>watchdog</code>",
        parse_mode="HTML",
    )

    window = state["window"]
    assert window.entries[-1].sender == "BOT"
    assert window.entries[-1].display_text == "⚠️ ERROR\nSource: watchdog"

    chat_files = list((tmp_path / "chats").iterdir())
    assert len(chat_files) == 1
    transcript = chat_files[0].read_text(encoding="utf-8")
    assert "[HTML]" in transcript
    assert "<b>ERROR</b>" in transcript
    assert "Source: <code>watchdog</code>" in transcript


@pytest.mark.asyncio
async def test_headless_app_reuses_command_handlers_for_local_commands(tmp_path):
    observed = {}

    async def fake_handler(update, context):
        observed["text"] = update.message.text
        observed["args"] = list(context.args)
        await update.message.reply_text("*Command OK*", parse_mode="Markdown")

    app, state = _build_app(tmp_path, {"echo": fake_handler})
    app.attach_loop(asyncio.get_running_loop())
    app.start()

    future = app.submit_user_message("/echo alpha beta")
    await asyncio.wrap_future(future)

    assert observed == {
        "text": "/echo alpha beta",
        "args": ["alpha", "beta"],
    }

    window = state["window"]
    assert window.entries[0].sender == "YOU"
    assert window.entries[0].raw_text == "/echo alpha beta"
    assert window.entries[-1].sender == "BOT"
    assert window.entries[-1].display_text == "Command OK"

    transcript = next((tmp_path / "chats").iterdir()).read_text(encoding="utf-8")
    assert "/echo alpha beta" in transcript
    assert "*Command OK*" in transcript


@pytest.mark.asyncio
async def test_headless_app_rejects_non_command_text(tmp_path):
    app, state = _build_app(tmp_path, {})
    app.attach_loop(asyncio.get_running_loop())
    app.start()

    future = app.submit_user_message("status please")
    await asyncio.wrap_future(future)

    window = state["window"]
    assert window.entries[0].sender == "YOU"
    assert window.entries[-1].sender == "BOT"
    assert "Telegram-style commands only" in window.entries[-1].display_text


@pytest.mark.asyncio
async def test_trading_loop_exits_when_headless_window_closed(tmp_path):
    app, state = _build_app(tmp_path, {})
    # Mark the fake window as closed before starting the loop so the
    # trading loop should detect the closed flag and return immediately.
    window = state["window"]
    window._closed = threading.Event()
    window._closed.set()

    # Attach an event loop and ensure the trading loop returns quickly.
    app.attach_loop(asyncio.get_running_loop())

    # Run trading_loop with a short timeout to ensure it exits.
    await asyncio.wait_for(trading_loop(app), timeout=2)