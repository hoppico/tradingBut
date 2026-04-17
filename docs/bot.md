# bot.py — Entry point and headless fallback

Purpose
-------
Lightweight entry script that initialises the Telegram `Application` when a
token and network access are available, wires command handlers, or falls back
to a headless `DummyApp` that runs the `trading_loop` directly.

Important points
- Checks for `TELEGRAM_BOT_TOKEN` and network reachability before attempting
  to import the Telegram SDK and run polling.
- In headless mode, a `DummyApp` is provided where `bot.send_message` writes
  to the logger instead of posting to Telegram.
- Starts the fast `watchdog_loop` alongside the slower `trading_loop` so open
  lots keep receiving rapid SL protection even when the main decision cycle is
  waiting on LLM work.

Usage
Run the script directly: `python bot.py`. The script will pick Telegram or
headless mode depending on environment and network.

Synced with source: 2026-04-17.
