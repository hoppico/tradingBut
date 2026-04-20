"""
bot.py — Lightweight entry point for the MT5 oil trading bot.

This file initialises the Telegram application (or a local headless chat
fallback), wires up command handlers, and starts the async trading services.

All business logic lives under the ``src/`` package.
"""

import os
import socket
import asyncio
import time

from src import config_manager
from src.headless_chat_ui import HeadlessApp
from src.logger import logger
from src.llm_prompter import warmup_llm_model
from src.mt5_broker import get_live_oil_market_snapshot
from src.sentiment_analyzer import initialize_sentiment_model
from src.telegram_interface import (
    MY_ID,
    post_init,
    cmd_help, cmd_start, cmd_stop, cmd_kill, cmd_status,
    cmd_setllm, cmd_setmax, cmd_setfreq, cmd_setresfreq, cmd_setwdfreq,
    cmd_verbose, cmd_superverbose,
)
from src.telegram_interface import cmd_test
from src.test_runner import schedule_periodic_test_runner
from src.trading_engine import trading_loop, watchdog_loop


def _build_headless_command_handlers():
    """Return the Telegram command mapping reused by the local headless chat."""
    return {
        "help": cmd_help,
        "start": cmd_start,
        "stop": cmd_stop,
        "kill": cmd_kill,
        "status": cmd_status,
        "setllm": cmd_setllm,
        "setmax": cmd_setmax,
        "setfreq": cmd_setfreq,
        "setresfreq": cmd_setresfreq,
        "wdfreq": cmd_setwdfreq,
        "verbose": cmd_verbose,
        "superverbose": cmd_superverbose,
        "test": cmd_test,
    }


def _run_telegram_with_retries(app, initial_delay=5, max_delay=300):
    """Run Application.run_polling() with simple network-retry semantics.

    This helper is intentionally resilient to allow tests to monkeypatch the
    local `telegram` symbol. It attempts to detect the library's
    `NetworkError` class either from the module available in globals() or via
    direct import; on transient network-like errors it will sleep with
    exponential backoff and retry. Non-network exceptions abort and return
    False to signal a fallback to headless mode.
    """
    delay = initial_delay
    while True:
        try:
            app.run_polling()
            return True
        except Exception as exc:
            # Prefer a NetworkError class provided via a monkeypatched
            # `telegram` symbol on the bot module (useful in tests). Fall
            # back to importing the real class when available.
            net_err_cls = None
            telegram_mod = globals().get('telegram')
            if telegram_mod is not None:
                net_err_cls = getattr(telegram_mod, 'NetworkError', None) or (
                    getattr(getattr(telegram_mod, 'error', None), 'NetworkError', None)
                )
            if net_err_cls is None:
                try:
                    from telegram.error import NetworkError as net_err_cls  # type: ignore
                except Exception:
                    net_err_cls = None

            is_network = False
            if net_err_cls is not None and isinstance(exc, net_err_cls):
                is_network = True
            else:
                # Heuristic: treat httpx.ReadError / NetworkError-like names
                # as transient network issues.
                exc_name = getattr(exc.__class__, '__name__', '')
                if exc_name in ('NetworkError', 'ReadError') or 'httpx.ReadError' in repr(exc):
                    is_network = True

            if is_network:
                logger.warning(
                    "Telegram network error during polling; retrying in %ss: %s",
                    delay,
                    exc,
                )
                try:
                    time.sleep(delay)
                except Exception:
                    pass
                delay = min(max_delay, delay * 2)
                continue

            logger.exception(
                "Telegram polling failed with unexpected error; falling back to headless mode."
            )
            return False


if __name__ == "__main__":

    def log_startup_context(mode_label: str):
        try:
            oil_snapshot = get_live_oil_market_snapshot()
        except Exception as exc:
            logger.warning(f"Startup oil-session snapshot failed: {exc}")
            oil_snapshot = {}

        logger.info(
            "TradeBot startup | mode=%s | base_dir=%s | target_symbol=%s | timezone=%s | broker_symbol=%s | market=%s | active_markets=%s",
            mode_label,
            config_manager.BASE_DIR,
            config_manager.TARGET_SYMBOL,
            config_manager.TRADING_TIMEZONE,
            oil_snapshot.get("broker_symbol") or "UNKNOWN",
            oil_snapshot.get("selected_market") or "UNKNOWN",
            ",".join(oil_snapshot.get("active_markets") or []) or "NONE",
        )

    def is_telegram_reachable(timeout_seconds: int = 3) -> bool:
        host = os.getenv('TELEGRAM_API_HOST', 'api.telegram.org')
        try:
            with socket.create_connection((host, 443), timeout_seconds):
                return True
        except Exception:
            return False

    async def _run_headless(app_obj):
        app_obj.attach_loop(asyncio.get_running_loop())
        ui_started = app_obj.start()
        startup_message = (
            "Telegram unavailable or network error.\n"
            "Local headless chat is active. Type /help, /status, /start, /stop, or /test below."
        )
        if not ui_started:
            startup_message += "\nLocal UI could not start; messages will still be archived under chats/."
        await app_obj.bot.send_message(chat_id=MY_ID, text=startup_message)

        try:
            asyncio.create_task(asyncio.to_thread(initialize_sentiment_model))
            asyncio.create_task(warmup_llm_model())
            asyncio.create_task(watchdog_loop(app_obj))
            # Keep the periodic unit-test runner available in headless mode too.
            asyncio.create_task(schedule_periodic_test_runner(app_obj, interval_seconds=1800))
        except Exception:
            logger.exception("Headless background service startup failed.")
        await trading_loop(app_obj)

    def _start_headless_mode(startup_notice, *, log_warning=True):
        if log_warning:
            logger.warning(startup_notice)
        log_startup_context("headless")
        print(f"{startup_notice} Starting headless mode (no Telegram).")
        headless_app = HeadlessApp(
            admin_user_id=MY_ID,
            base_dir=config_manager.BASE_DIR,
            command_handlers=_build_headless_command_handlers(),
        )
        try:
            asyncio.run(_run_headless(headless_app))
        except KeyboardInterrupt:
            logger.info("Headless mode interrupted by user.")
        except Exception:
            logger.exception("Headless mode failed unexpectedly.")
        finally:
            headless_app.stop()

    TELE_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')

    if TELE_TOKEN and is_telegram_reachable():
        try:
            from telegram.ext import Application, CommandHandler
            log_startup_context("telegram")
            app = Application.builder().token(TELE_TOKEN).post_init(post_init).build()
            app.add_handler(CommandHandler("help", cmd_help))
            app.add_handler(CommandHandler("start", cmd_start))
            app.add_handler(CommandHandler("stop", cmd_stop))
            app.add_handler(CommandHandler("kill", cmd_kill))
            app.add_handler(CommandHandler("status", cmd_status))
            app.add_handler(CommandHandler("setllm", cmd_setllm))
            app.add_handler(CommandHandler("setmax", cmd_setmax))
            app.add_handler(CommandHandler("setfreq", cmd_setfreq))
            app.add_handler(CommandHandler("setresfreq", cmd_setresfreq))
            app.add_handler(CommandHandler("wdfreq", cmd_setwdfreq))
            app.add_handler(CommandHandler("verbose", cmd_verbose))
            app.add_handler(CommandHandler("superverbose", cmd_superverbose))
            app.add_handler(CommandHandler("test", cmd_test))
            # Run polling with network-resilience so transient httpx.ReadError
            # / NetworkError events do not immediately force a headless fallback.
            should_continue = _run_telegram_with_retries(app)
            if not should_continue:
                raise RuntimeError("Telegram polling aborted; switching to headless mode.")
        except Exception:
            logger.exception(
                "Telegram polling failed during startup; falling back to headless mode."
            )
            _start_headless_mode(
                "Telegram unavailable or network error;",
                log_warning=False,
            )
    else:
        _start_headless_mode(
            "Telegram token missing or Telegram host unreachable; "
            "starting headless mode.",
        )
