# telegram_interface.py — Telegram commands and error messaging

Purpose
-------
Expose admin-facing Telegram command handlers and provide throttled error
alerts and human-friendly formatting helpers used for cycle summaries.
The same command handlers are also reused by the local headless chat fallback
through lightweight update/context shims, so the slash-command behavior stays
consistent with or without Telegram.

Key functions
- **send_telegram_error** (async): send a throttled admin error message.
- **send_scalp_execution_alert** (async): concise scalp execution alert.
- **format_lot_action_message**: format a single-line lot message.
- **format_reasoning_message**: format short + expanded reasoning for Telegram.
- **cmd_*** handlers (async): `/help`, `/start`, `/stop`, `/status`, `/setllm`,
  `/setmax`, `/setfreq`, `/setresfreq`, `/wdfreq`, `/verbose`, `/superverbose`, `/kill`.
 - **Cycle report formatting**: Recent updates make cycle summaries more
   compact and readable. Action logs are shown as a bulleted monospace
   block (`<pre>`) and the Lot Eval section is a concise preformatted list.
   The sentiment line now reports the local Plutus model's bias and
   confidence percentage so the admin sees an immediately actionable oil-news
   read in the quick cycle summary.
  - The cycle summary and `/status` now include a concise **Daily P&L** value
    immediately after the reported Equity so the admin can see the day's
    realized profit or loss at a glance.
 - **Broker-authoritative lot P&L**: `/status` and the trading-cycle Lot Eval
   summaries now prefer the broker-provided per-lot / per-ticket unrealized
   profit when it is available on the refreshed ledger snapshot. This avoids
   MT5 oil positions being shown as tiny local price deltas that ignore the
   broker's real `profit` valuation.
 - Admin controls: `/help`, `/status`, `/verbose`, and `/superverbose` are
   presented as a small reply-keyboard to the configured admin (`MY_TELEGRAM_ID`) so
   common operations are accessible via buttons.

- Note: When `verbose` is turned off, periodic cycle updates to the admin
  are suppressed unless the number of open lots changes. This reduces
  Telegram noise during quiet periods while still surfacing important
  execution logs and error alerts.

Testing tips
- Simulate `Application` and a dummy `app.bot.send_message` to verify the
  formatting helpers and error throttling behavior.
- The local headless chat bridge can call these handlers directly with a fake
  update/context pair; this is the preferred path for headless-mode tests.

Synced with source: 2026-04-20.
Admin controls
- `/wdfreq <milliseconds>` updates the watchdog risk-loop interval. The
  watchdog is independent from the slower decision loop and is intended to
  keep tightening stops / firing emergency closes even while the main cycle is
  waiting on LLM work.
- `/status` now shows the active watchdog interval alongside the normal cycle
  and research frequencies.
