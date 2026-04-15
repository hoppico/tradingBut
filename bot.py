"""
bot.py — Lightweight entry point for the USO oil trading bot.

This file initialises the Telegram application (or a headless fallback),
wires up command handlers, and starts the async trading services.

All business logic lives under the ``src/`` package.
"""

import os
import socket
import asyncio

from src.logger import logger
from src.llm_prompter import warmup_llm_model
from src.sentiment_analyzer import initialize_finbert
from src.telegram_interface import (
    post_init,
    cmd_help, cmd_start, cmd_stop, cmd_kill, cmd_status,
    cmd_setllm, cmd_setmax, cmd_setfreq, cmd_setresfreq, cmd_setwdfreq,
    cmd_verbose, cmd_superverbose,
)
from src.trading_engine import trading_loop, watchdog_loop


if __name__ == "__main__":

    def is_telegram_reachable(timeout_seconds: int = 3) -> bool:
        host = os.getenv('TELEGRAM_API_HOST', 'api.telegram.org')
        try:
            with socket.create_connection((host, 443), timeout_seconds):
                return True
        except Exception:
            return False

    TELE_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')

    if TELE_TOKEN and is_telegram_reachable():
        try:
            from telegram.ext import Application, CommandHandler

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
            app.run_polling()
        except Exception:
            logger.exception(
                "Telegram polling failed during startup; falling back to headless mode."
            )
            print(
                "Telegram unavailable or network error; starting headless mode "
                "(no Telegram)."
            )
    else:
        logger.warning(
            "Telegram token missing or Telegram host unreachable; "
            "starting headless mode."
        )
        print(
            "Telegram token missing or Telegram host unreachable; "
            "starting headless mode (no Telegram)."
        )

        class DummyBot:
            async def send_message(self, chat_id, text, parse_mode=None):
                try:
                    logger.info(
                        f"[HEADLESS] send_message to {chat_id}: {str(text)[:800]}"
                    )
                except Exception:
                    logger.info("[HEADLESS] send_message (unable to format message)")

        class DummyApp:
            def __init__(self):
                self.bot = DummyBot()
            def add_handler(self, *args, **kwargs):
                return None

        dummy_app = DummyApp()

        async def _run_headless(app_obj):
            try:
                asyncio.create_task(asyncio.to_thread(initialize_finbert))
                asyncio.create_task(warmup_llm_model())
                asyncio.create_task(watchdog_loop(app_obj))
            except Exception:
                pass
            await trading_loop(app_obj)

        try:
            asyncio.run(_run_headless(dummy_app))
        except KeyboardInterrupt:
            logger.info("Headless mode interrupted by user.")
        except Exception:
            logger.exception("Headless mode failed unexpectedly.")
