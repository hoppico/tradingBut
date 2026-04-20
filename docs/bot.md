# bot.py — Entry point and headless fallback

Purpose
-------
Lightweight entry script that initialises the Telegram `Application` when a
token and network access are available, wires command handlers, or falls back
to a local headless chat UI that runs the `trading_loop` directly.

Important points
- Checks for `TELEGRAM_BOT_TOKEN` and network reachability before attempting
  to import the Telegram SDK and run polling.
- In headless mode, a `HeadlessApp` mirrors bot messages into a local desktop
  chat window, accepts the same Telegram-style slash commands, and archives
  both user and bot messages under `chats/` with timestamps.
- Startup failures after Telegram initialisation now really transition into
  headless mode instead of only logging that they did.
- Starts the fast `watchdog_loop` alongside the slower `trading_loop` so open
  lots keep receiving rapid SL protection even when the main decision cycle is
  waiting on LLM work.

Usage
Run the script directly: `python bot.py`. The script will pick Telegram or
headless mode depending on environment and network. In headless mode a local
chat window is opened when the UI toolkit is available; outbound messages are
still archived to `chats/` even if the window cannot be created.

Synced with source: 2026-04-20.
