# telegram_interface.py — Telegram commands and error messaging

Purpose
-------
Expose admin-facing Telegram command handlers and provide throttled error
alerts and human-friendly formatting helpers used for cycle summaries.

Key functions
- **send_telegram_error** (async): send a throttled admin error message.
- **send_scalp_execution_alert** (async): concise scalp execution alert.
- **format_lot_action_message**: format a single-line lot message.
- **format_reasoning_message**: format short + expanded reasoning for Telegram.
- **cmd_*** handlers (async): `/help`, `/start`, `/stop`, `/status`, `/setllm`,
  `/setmax`, `/setfreq`, `/setresfreq`, `/verbose`, `/superverbose`, `/kill`.
- **post_init** (async): post-init callback that starts FinBERT and trading loop.

Important notes
- `MY_ID` is read from `MY_TELEGRAM_ID` env var; commands only respond to that
  admin id.
- `cmd_status` performs lazy imports (e.g., `alpaca_trader`) to avoid circular
  dependency at import time.
- `/setllm local` and `/setllm ollama` both use the model configured in
  `OLLAMA_MODEL` for decision calls.

Testing tips
- Simulate `Application` and a dummy `app.bot.send_message` to verify the
  formatting helpers and error throttling behavior.
