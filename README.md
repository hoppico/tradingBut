MT5 Oil Trading Bot
===================

Lightweight algorithmic trading bot for the 24/5 oil market. Designed to run headless or
with a Telegram front-end for monitoring and control. The bot combines
technical indicators, headline sentiment, a deterministic rulebook, and an
optional LLM advisory path to produce cycle-by-cycle trade recommendations.

Highlights
---------
- Headless or Telegram-driven operation (`bot.py`).
- When Telegram is unavailable, the bot opens a simple local desktop chat
  window that mirrors Telegram-bound messages, accepts the same slash
  commands, and archives the conversation under `chats/`.
- Deterministic safety layer in `src/decision_maker.py` to enforce ledger
  authority and side-aware MT5 entry protections.
- VWAP contradiction guard: when the modeled/news sentiment leans BEARISH
  while price is above VWAP, or BULLISH while price is below VWAP, the
  deterministic layer neutralizes that sentiment input and suppresses the
  conflicting fresh entry side.
- Side-aware volatile scalp advisories: extreme lower-band/oversold setups can
  arm fast BUY context, while upper-band/overbought setups can arm fast SELL
  context, but only when the deterministic entry filters approve that side.
- Hedging-aware MT5 broker sync: the bot can mirror one lot per live MT5
  position ticket for the active oil symbol instead of flattening the broker
  state to the first returned position.
- Sensor modules: `technical_analysis` (indicators) and
  `sentiment_analyzer` (FinBERT + LLM-assisted headlines).
- Actuators: `mt5_trader` broker facade plus `mt5_broker` for
  MetaTrader5 order/data transport.

Project layout
--------------
- `bot.py` — entrypoint; runs Telegram `Application` when `TELEGRAM_BOT_TOKEN`
  and network are available, otherwise starts a local headless chat UI plus
  the headless `trading_loop`.
- `src/` — implementation modules (see **Bot Map** below).
- `docs/` — human-oriented documentation for each module.
- `dev/todo`, `dev/done` — lightweight ticketing used by the project.
- `ledger.json`, `config.json` — runtime state and configuration (persisted).
- `chats/` — runtime-created local chat transcripts for headless mode.

Bot Map (quick)
----------------
- `trading_engine.py`: conductor; builds the cycle `decision_context`, selects
  route (scalp deterministic fast-path or LLM path), and submits orders.
- `technical_analysis.py`: compute indicators and assemble `rule_inputs`.
- `sentiment_analyzer.py`: fetch headlines and produce `sentiment_snapshot`.
- `decision_maker.py`: deterministic rulebook, scorecard, lot-level enforcement,
  short-entry gating, and the VWAP-based sentiment contradiction guard.
- `llm_prompter.py`: builds structured prompts and parses LLM responses.
- `mt5_trader.py`: broker facade for order submission,
  protection sync, and position reconciliation.
- `mt5_broker.py`: MetaTrader5 adapter that translates the bot's broker
  requests into MT5 terminal calls.
- `telegram_interface.py`: Telegram handlers for commands and reporting.
- `headless_chat_ui.py`: local chat bridge that mirrors Telegram output and
  reuses the same slash-command handlers when Telegram is unavailable.
- `watchdog_loop` inside `trading_engine.py`: a fast risk loop that tightens
  profitable stops and submits emergency closes independently from the slower
  AI decision cycle.

Getting started
---------------
Prerequisites
- Python 3.10+ (virtualenv recommended).
- MetaTrader5 desktop terminal installed, logged in, and running when the bot
  is expected to trade live.

Quick setup

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # if you have one; otherwise install deps manually

Configuration
- Copy and edit `config.json` to set run-time options. Key items:
  - `TELEGRAM_BOT_TOKEN` environment variable (optional) — enables Telegram mode.
  - `TELEGRAM_API_HOST` (optional) — hostname used to test Telegram reachability.
  - `TARGET_SYMBOL` (optional env var) — logical strategy/reporting symbol.
    Default: `OIL`.
  - `TRADING_TIMEZONE` (optional env var) — market-session timezone used for
    oil routing. Default: `Europe/Lisbon`.
  - `MT5_WTI_SYMBOL` / `MT5_BRENT_SYMBOL` (optional env vars) — preferred
    broker-facing symbols for the WTI and Brent sessions.
  - `MT5_WTI_SYMBOLS` / `MT5_BRENT_SYMBOLS` (optional env vars) —
    comma-separated candidate symbol lists used when broker naming differs.
  - `enable_shorts` (in `config_manager.bot_state`) — runtime shorting toggle.
    Default: `true` for bidirectional MT5 oil trading. Set it to `false` to
    force long-only mode.
  - `watchdog_frequency_ms` — fast risk-loop cadence used for stop-lock and
    emergency close checks (default `500`).

  Runtime behavior notes
  - Telegram status and cycle summaries fetch account equity directly from MT5 on
    each update.
  - When MT5 exposes multiple live positions for `TARGET_SYMBOL`, the bot keeps a
    broker-authoritative ledger with one lot per live position ticket and uses
    those tickets for broker close requests.
  - New MT5 entries default to the broker symbol's minimum tradable volume, and
    insufficient-margin errors now log the requested volume alongside the broker's
    required and free margin values.

Run
- Headless mode (no Telegram):

python bot.py

  When Telegram is unavailable, the bot opens a local desktop chat window.
  That window mirrors bot messages, accepts the same slash commands used in
  Telegram, and writes a timestamped transcript under `chats/`.

- With Telegram (set `TELEGRAM_BOT_TOKEN` and have network access):

export TELEGRAM_BOT_TOKEN=xxxx
python bot.py

Testing
-------
Run the unit tests with `pytest` from the project root:

pytest -q

- A small unit test that verifies the logger handles Unicode output is
  available at `unittests/test_logging.py`.

Documentation
-------------
The `docs/` folder contains per-module documentation. See
[Bot Map](docs/bot_map.md) for a longer description of module relationships
and data flow.

Contributing and development notes
----------------------------------
- The deterministic `decision_maker` is the authoritative safety layer.
- When adding models or providers, prefer making provider selection local to
  the active runtime copy to avoid stale prompt helper references.

License
-------
This repository includes a `LICENSE` file. By default this project is
distributed under a closed/all-rights-reserved license (see `LICENSE`).

Support
-------
Open an issue under `dev/todo` or contact the maintainers.
