USO Oil Trading Bot
===================

Lightweight algorithmic trading bot for the USO ETF. Designed to run headless or
with a Telegram front-end for monitoring and control. The bot combines
technical indicators, headline sentiment, a deterministic rulebook, and an
optional LLM advisory path to produce cycle-by-cycle trade recommendations.

Highlights
---------
- Headless or Telegram-driven operation (`bot.py`).
- Deterministic safety layer in `src/decision_maker.py` to enforce ledger
  authority and shorting protections.
- Sensor modules: `technical_analysis` (indicators) and
  `sentiment_analyzer` (FinBERT + LLM-assisted headlines).
- Actuators: `alpaca_trader` — safe order submission and position reconciliation.

Project layout
--------------
- `bot.py` — entrypoint; runs Telegram `Application` when `TELEGRAM_BOT_TOKEN`
  and network are available, otherwise starts the headless `trading_loop`.
- `src/` — implementation modules (see **Bot Map** below).
- `docs/` — human-oriented documentation for each module.
- `dev/todo`, `dev/done` — lightweight ticketing used by the project.
- `ledger.json`, `config.json` — runtime state and configuration (persisted).

Bot Map (quick)
----------------
- `trading_engine.py`: conductor; builds the cycle `decision_context`, selects
  route (scalp deterministic fast-path or LLM path), and submits orders.
- `technical_analysis.py`: compute indicators and assemble `rule_inputs`.
- `sentiment_analyzer.py`: fetch headlines and produce `sentiment_snapshot`.
- `decision_maker.py`: deterministic rulebook, scorecard, lot-level enforcement,
  and short-entry gating.
- `llm_prompter.py`: builds structured prompts and parses LLM responses.
- `alpaca_trader.py`: broker wrappers to submit orders, fetch bars and sync
  positions with Alpaca.
- `telegram_interface.py`: Telegram handlers for commands and reporting.
- `watchdog_loop` inside `trading_engine.py`: a fast risk loop that tightens
  profitable stops and submits emergency closes independently from the slower
  AI decision cycle.

Getting started
---------------
Prerequisites
- Python 3.10+ (virtualenv recommended).

Quick setup

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # if you have one; otherwise install deps manually

Configuration
- Copy and edit `config.json` to set run-time options. Key items:
  - `TELEGRAM_BOT_TOKEN` environment variable (optional) — enables Telegram mode.
  - `TELEGRAM_API_HOST` (optional) — hostname used to test Telegram reachability.
  - `enable_shorts` (in `config_manager.bot_state`) — runtime shorting toggle.
  - `watchdog_frequency_ms` — fast risk-loop cadence used for stop-lock and
    emergency close checks (default `500`).

Run
- Headless mode (no Telegram):

python bot.py

- With Telegram (set `TELEGRAM_BOT_TOKEN` and have network access):

export TELEGRAM_BOT_TOKEN=xxxx
python bot.py

Testing
-------
Run the unit tests with `pytest` from the project root:

pytest -q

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
