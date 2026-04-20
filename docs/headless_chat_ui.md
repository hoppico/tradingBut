# headless_chat_ui.py — Local headless chat bridge

Purpose
-------
Provide a simple local desktop chat surface when Telegram is unavailable.
The module mirrors outbound bot messages into a desktop transcript view,
accepts Telegram-style slash commands from a small input box, and archives
the entire exchange under `chats/`.

Key pieces
----------
- `ChatTranscriptStore`: appends timestamped bot/user messages to
  `chats/chat_YYYY-MM-DD.txt`.
- `ThreadedHeadlessChatWindow`: Tk-based chat form with a large transcript
  list and a small command-entry box.
- `HeadlessBot`: async `send_message` facade used by the trading engine and
  command handlers.
- `HeadlessApp`: application-like wrapper that attaches to the asyncio loop,
  starts the local window, and dispatches local slash commands through the
  existing Telegram handlers.

Behavior notes
--------------
- Bot messages are saved exactly as sent, including parse-mode markup, in the
  transcript file.
- The local UI renders HTML/Markdown payloads into readable plain text so the
  window resembles Telegram more closely.
- If the desktop UI cannot be started, the bot still archives headless chat
  traffic to `chats/` and continues running the trading services.
 - When the local headless chat window is closed by the user the application
   now terminates: the trading engine detects the closed UI and exits so the
   process stops cleanly. This prevents background trading tasks from
   continuing after the admin dismisses the headless interface.

Testing tips
------------
- Use a fake window factory in unit tests so no real Tk window is created.
- Verify both transcript persistence and local command dispatch behavior.

Synced with source: 2026-04-20.