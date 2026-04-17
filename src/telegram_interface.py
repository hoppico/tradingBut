"""
telegram_interface — Telegram bot commands and error messaging.

Responsibilities
~~~~~~~~~~~~~~~~
* Send throttled error alerts to the admin via Telegram.
* Handle all ``/command`` interactions (start, stop, status, etc.).
* Provide the ``post_init`` callback that starts background tasks.
* Provide an admin-only reply keyboard for quick access to common admin
    commands (`/help`, `/status`, `/verbose`, `/superverbose`).
* Expose watchdog controls (`/wdfreq`) for the fast risk loop.

Dependencies: ``config_manager``, ``utilities``, ``logger``,
              ``sentiment_analyzer`` (for ``initialize_sentiment_model``).
Uses **lazy imports** for ``mt5_trader`` functions inside
``cmd_status`` to avoid a circular dependency.
"""

import os
import re
import asyncio
from datetime import datetime

from telegram import Update
from telegram.ext import Application, ContextTypes
from telegram import KeyboardButton, ReplyKeyboardMarkup

from src import config_manager
from src.utilities import coerce_float, escape_telegram_html
from src.logger import logger, schedule_background_logging, get_daily_pnl, format_profit_label
from src.test_runner import schedule_periodic_test_runner, run_and_report_once

# ------------------------------------------------------------------ #
#  Admin Telegram ID
# ------------------------------------------------------------------ #

MY_ID = int(os.getenv('MY_TELEGRAM_ID'))

# ------------------------------------------------------------------ #
#  Error-cooldown state
# ------------------------------------------------------------------ #

error_cooldowns = {}

# ------------------------------------------------------------------ #
#  Error messaging
# ------------------------------------------------------------------ #

async def send_telegram_error(app, source, error_msg, *, log_error=True):
    """Send a throttled error message to the admin (cooldown: 900 s)."""
    if log_error:
        logger.error(f"SOURCE: {source} | {error_msg}")
    now = datetime.now()
    if source not in error_cooldowns or (now - error_cooldowns[source]).total_seconds() > 900:
        try:
            safe_source = escape_telegram_html(source)
            safe_error = escape_telegram_html(error_msg[:200])
            await app.bot.send_message(
                chat_id=MY_ID,
                text=f"⚠️ <b>ERROR</b>\nSource: {safe_source}\n<code>{safe_error}</code>",
                parse_mode='HTML',
            )
            error_cooldowns[source] = now
        except Exception:
            pass


async def send_scalp_execution_alert(app, side, fill_price, sl, tp,
                                     atr_value, spread=0.0, regime_reason=None):
    """Send a concise scalp execution alert for a volatile LLM-assisted scalp."""
    if not app or not getattr(app, "bot", None):
        return

    safe_side = escape_telegram_html(str(side or "BUY").upper())
    fill_price = coerce_float(fill_price, 0.0)
    sl = coerce_float(sl, 0.0)
    tp = coerce_float(tp, 0.0)
    atr_value = coerce_float(atr_value, 0.0)
    spread = coerce_float(spread, 0.0)
    reason_text = str(regime_reason or "").strip()
    safe_reason = escape_telegram_html(reason_text[:220]) if reason_text else ""

    fill_str = f"${fill_price:.2f}" if fill_price > 0 else "N/A"
    sl_str = f"${sl:.2f}" if sl > 0 else "N/A"
    tp_str = f"${tp:.2f}" if tp > 0 else "N/A"
    atr_str = f"${atr_value:.4f}" if atr_value > 0 else "N/A"
    spread_str = f"${spread:.4f}" if spread > 0 else "N/A"

    message = (
        f"⚡ <b>SCALP {safe_side}</b>\n"
        f"Fill: {fill_str} | SL: {sl_str} | TP: {tp_str}\n"
        f"ATR: {atr_str} | Spread: {spread_str}\n"
        f"<i>LLM-confirmed volatile scalp entry.</i>"
    )
    if safe_reason:
        message += f"\nWhy: {safe_reason}"

    try:
        await app.bot.send_message(
            chat_id=MY_ID,
            text=message,
            parse_mode='HTML',
        )
    except Exception as e:
        logger.warning(f"Scalp execution alert failed: {e}")


def format_lot_action_message(lot, action_label, pnl_value, pnl_pct,
                              market_price=None, sl=None, tp=None,
                              fill_price=None, realized=False, note=None,
                              expectation=None,
                              price_label=None, pnl_label=None):
    """Return a plain-text Telegram line describing one lot decision.

    ``realized=False`` is used for open-lot HOLD / UPDATE lines. When a close
    order succeeds we switch to ``realized=True`` and display the broker fill
    price instead of the live mark.
    """
    lot_id = str(lot.get('id', 'unknown'))
    side = str(lot.get('side', 'BUY')).upper()
    reference_price = coerce_float(fill_price if realized else market_price, 0.0)
    price_label = price_label or ("Fill" if realized else "Mark")
    pnl_label = pnl_label or ("Realized P&L" if realized else "Unrealized P&L")
    if pnl_value is None or pnl_pct is None:
        pnl_display = f"{pnl_label}: awaiting broker position snapshot"
    else:
        pnl_display = f"{pnl_label}: {pnl_value:+.2f} ({pnl_pct:+.2f}%)"
    line = (
        f"Lot {lot_id} {side} {action_label.upper()} | "
        f"{price_label}: ${reference_price:.2f} | "
        f"{pnl_display}"
    )
    if not realized:
        line += (
            f" | SL: ${coerce_float(sl, 0.0):.2f}"
            f" | TP: ${coerce_float(tp, 0.0):.2f}"
        )
    if note:
        line += f" | {note}"
    if expectation:
        # Strip any redundant 'Expectation:' prefixes to avoid duplication
        exp_str = str(expectation).strip()
        exp_str = re.sub(r'^(Expectation:\s*)+', '', exp_str, flags=re.IGNORECASE).strip()
        if exp_str:
            line += f" | Expectation: {exp_str}"
    return line


def format_compact_lot_summary(lot, lot_pnl_snapshot):
    """Return a compact single-line summary for a lot used in status reports.

    Designed to be short and readable when multiple lots are present. Shows
    only the lot id, side, quantity, and a concise P&L value/percentage.
    """
    lot_id = str(lot.get('id', 'unknown'))
    side = str(lot.get('side', 'BUY')).upper()
    qty = int(coerce_float(lot.get('qty', 1), 1))
    pnl_value = lot_pnl_snapshot.get('pnl_value') if isinstance(lot_pnl_snapshot, dict) else None
    pnl_pct = lot_pnl_snapshot.get('pnl_pct') if isinstance(lot_pnl_snapshot, dict) else None
    if pnl_value is None or pnl_pct is None:
        pnl_str = "P&L: N/A"
    else:
        pnl_str = f"P&L:{pnl_value:+.2f} ({pnl_pct:+.1f}%)"
    return f"Lot {lot_id} {side} x{qty} | {pnl_str}"


def format_reasoning_message(reason, detailed_reasoning=None):
    """Format short and expanded AI reasoning for Telegram HTML messages."""
    short_reason = str(reason or '').strip() or 'No explanation provided.'
    detailed = str(detailed_reasoning or '').strip()
    safe_reason = escape_telegram_html(short_reason)

    if not detailed or detailed == short_reason:
        return f"📝 <b>Reason:</b> <i>{safe_reason}</i>"

    sentences = [
        escape_telegram_html(sentence.strip())
        for sentence in re.split(r'(?<=[.!?])\s+', detailed)
        if sentence.strip()
    ]
    if not sentences:
        return f"📝 <b>Reason:</b> <i>{safe_reason}</i>"
    # Keep Telegram messages compact: show up to 3 detail sentences
    preview = sentences[:5]
    if len(sentences) > 5:
        preview.append("...")
    detailed_block = "\n".join(f"• {sentence}" for sentence in preview)
    return (
        f"📝 <b>Reason:</b> <i>{safe_reason}</i>\n"
        f"📚 <b>Detail:</b>\n{detailed_block}"
    )

# ------------------------------------------------------------------ #
#  Telegram command handlers
# ------------------------------------------------------------------ #

async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    help_text = """
    🛠 *Oil Trading Hub - Commands*
    /start - Resume bot operations
    /stop - Pause bot (stops LLM queries to save quota)
    /status - Check portfolio, open lots, and settings
    /setmax <num> - Set max open positions
    /setfreq <seconds> - Set active market interval
    /setresfreq <seconds> - Set closed market interval
    /wdfreq <milliseconds> - Set watchdog risk-loop interval
    /setllm <local/gemini/ollama> - Switch AI engine
    /verbose - Toggle basic Telegram reports
    /superverbose - Toggle deep local TXT logging
    /kill - Safely terminate the bot script entirely
    /help - Show this message
    """
    await update.message.reply_text(
        help_text,
        parse_mode='Markdown',
        reply_markup=ReplyKeyboardMarkup([
            [KeyboardButton('/help'), KeyboardButton('/status')],
            [KeyboardButton('/verbose'), KeyboardButton('/superverbose')],
        ], resize_keyboard=True, one_time_keyboard=False),
    )


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    config_manager.bot_state["is_paused"] = False
    await config_manager.save_config(config_manager.bot_state)
    await update.message.reply_text(
        "▶️ *Bot Started*\nResuming market data fetching and LLM analysis.",
        parse_mode='Markdown',
        reply_markup=ReplyKeyboardMarkup([
            [KeyboardButton('/help'), KeyboardButton('/status')],
            [KeyboardButton('/verbose'), KeyboardButton('/superverbose')],
        ], resize_keyboard=True, one_time_keyboard=False),
    )


async def cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    config_manager.bot_state["is_paused"] = True
    await config_manager.save_config(config_manager.bot_state)
    await update.message.reply_text(
        "⏸ *Bot Paused*\nLLM queries and trades are suspended until you send /start.",
        parse_mode='Markdown',
        reply_markup=ReplyKeyboardMarkup([
            [KeyboardButton('/help'), KeyboardButton('/status')],
            [KeyboardButton('/verbose'), KeyboardButton('/superverbose')],
        ], resize_keyboard=True, one_time_keyboard=False),
    )


async def cmd_kill(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    await update.message.reply_text(
        "💀 *Kill Switch Activated*\nShutting down the trading script safely...",
        parse_mode='Markdown',
    )
    logger.warning("Kill switch activated via Telegram.")
    os._exit(0)


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    try:
        # Lazy import to break circular dependency with mt5_trader
        from src.mt5_trader import (
            trading_client,
            refresh_broker_state,
            summarize_open_orders,
            get_latest_market_price,
        )
        from src.mt5_broker import get_live_oil_market_snapshot
        from src.decision_maker import (
            get_unrealized_pnl_snapshot,
            validate_position_pnl_alignment,
        )

        acc = await asyncio.to_thread(trading_client.get_account)
        live_market_snapshot = await asyncio.to_thread(get_live_oil_market_snapshot)
        mark_price = await get_latest_market_price(config_manager.TARGET_SYMBOL, 0.0)
        _, ledger, open_orders, broker_position_snapshot = await refresh_broker_state(
            config_manager.TARGET_SYMBOL, mark_price,
        )
        pnl_sanity = validate_position_pnl_alignment(
            ledger,
            mark_price,
            broker_position_snapshot,
            log_on_mismatch=False,
        )
        if pnl_sanity.get("checked") and not pnl_sanity.get("is_valid"):
            logger.warning(pnl_sanity.get("message"))
        state_str = "PAUSED ⏸" if config_manager.bot_state.get("is_paused") else "ACTIVE ▶️"
        open_orders_summary = summarize_open_orders(open_orders)

        # Compute today's realized P&L for display next to Equity.
        try:
            daily_pnl_value = await get_daily_pnl()
            daily_pnl_label = format_profit_label(daily_pnl_value)
        except Exception:
            daily_pnl_label = format_profit_label(0.0)

        msg = (
            f"📈 <b>Hub Status</b> [{escape_telegram_html(state_str)}]\n"
            f"Logical Symbol: {escape_telegram_html(config_manager.TARGET_SYMBOL)} | "
            f"Session: {escape_telegram_html(str(live_market_snapshot.get('selected_market') or 'CLOSED'))} | "
            f"Broker Symbol: {escape_telegram_html(str(live_market_snapshot.get('broker_symbol') or 'N/A'))}\n"
            f"Equity: ${float(acc.equity):.2f} | Daily: {escape_telegram_html(daily_pnl_label)}\n"
            f"Pos: {len(ledger)}/{config_manager.bot_state['max_positions']}\n"
            f"Freq: {config_manager.bot_state['frequency']}s | "
            f"ResFreq: {config_manager.bot_state['research_frequency']}s | "
            f"WDFreq: {config_manager.bot_state.get('watchdog_frequency_ms', 500)}ms\n"
            f"Engine: <b>{escape_telegram_html(config_manager.bot_state['llm_engine'].upper())}</b>\n"
            f"Open Orders: {escape_telegram_html(open_orders_summary if open_orders_summary else 'None')}\n\n"
            f"<b>Open Lots:</b>\n"
        )
        if pnl_sanity.get("checked") and not pnl_sanity.get("is_valid"):
            msg += (
                f"⚠️ {escape_telegram_html(pnl_sanity.get('message'))}\n"
                f"<i>Using broker aggregate position P&amp;L as the total reference while the lot ledger is reconciled.</i>\n"
            )
        if not ledger:
            msg += "None"
        else:
            for lot in ledger:
                lot_pnl_snapshot = get_unrealized_pnl_snapshot(
                    lot,
                    mark_price,
                    broker_position_snapshot,
                )
                status_line = format_lot_action_message(
                    lot,
                    action_label="OPEN",
                    pnl_value=lot_pnl_snapshot.get("pnl_value"),
                    pnl_pct=lot_pnl_snapshot.get("pnl_pct"),
                    market_price=lot_pnl_snapshot.get("market_price", mark_price),
                    sl=lot.get('sl', 0.0),
                    tp=lot.get('tp', 0.0),
                    price_label="Broker Px",
                    pnl_label="Per-LOT Unrealized P&L",
                    note=f"EntryFill: ${coerce_float(lot_pnl_snapshot.get('entry_price', 0.0), 0.0):.2f}",
                )
                msg += f"- {escape_telegram_html(status_line)}\n"
        msg += f"\nV: {config_manager.bot_state['verbose']} | SV: {config_manager.bot_state['superverbose']}"
        await update.message.reply_text(
            msg,
            parse_mode='HTML',
            reply_markup=ReplyKeyboardMarkup([
                [KeyboardButton('/help'), KeyboardButton('/status')],
                [KeyboardButton('/verbose'), KeyboardButton('/superverbose')],
            ], resize_keyboard=True, one_time_keyboard=False),
        )
    except Exception:
        pass


async def cmd_setllm(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    try:
        engine = context.args[0].lower()
        if engine not in ["local", "ollama", "gemini"]:
            raise ValueError()
        config_manager.bot_state["llm_engine"] = engine
        await config_manager.save_config(config_manager.bot_state)
        await update.message.reply_text(
            f"🧠 AI Engine successfully swapped to: *{engine.upper()}*",
            parse_mode='Markdown',
        )
    except Exception:
        await update.message.reply_text(
            "Usage: `/setllm local`, `/setllm ollama` or `/setllm gemini`",
            parse_mode='Markdown',
        )


async def cmd_setmax(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    try:
        config_manager.bot_state["max_positions"] = int(context.args[0])
        await config_manager.save_config(config_manager.bot_state)
        await update.message.reply_text(f"✅ Max: {config_manager.bot_state['max_positions']}")
    except Exception:
        pass


async def cmd_setfreq(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    try:
        config_manager.bot_state["frequency"] = int(context.args[0])
        await config_manager.save_config(config_manager.bot_state)
        await update.message.reply_text(f"✅ Trading cycle: {config_manager.bot_state['frequency']}s")
    except Exception:
        pass


async def cmd_setresfreq(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    try:
        config_manager.bot_state["research_frequency"] = int(context.args[0])
        await config_manager.save_config(config_manager.bot_state)
        await update.message.reply_text(
            f"✅ Research cycle: {config_manager.bot_state['research_frequency']}s",
        )
    except Exception:
        pass


async def cmd_setwdfreq(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    try:
        watchdog_frequency_ms = max(int(context.args[0]), 100)
        config_manager.bot_state["watchdog_frequency_ms"] = watchdog_frequency_ms
        await config_manager.save_config(config_manager.bot_state)
        await update.message.reply_text(
            f"✅ Watchdog cycle: {config_manager.bot_state['watchdog_frequency_ms']}ms",
        )
    except Exception:
        await update.message.reply_text(
            "Usage: /wdfreq <milliseconds>",
        )


async def cmd_verbose(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    config_manager.bot_state["verbose"] = not config_manager.bot_state["verbose"]
    await config_manager.save_config(config_manager.bot_state)
    await update.message.reply_text(
        f"Verbose: {config_manager.bot_state['verbose']}",
        reply_markup=ReplyKeyboardMarkup([
            [KeyboardButton('/help'), KeyboardButton('/status')],
            [KeyboardButton('/verbose'), KeyboardButton('/superverbose')],
        ], resize_keyboard=True, one_time_keyboard=False),
    )


async def cmd_superverbose(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.effective_user.id != MY_ID:
        return
    config_manager.bot_state["superverbose"] = not config_manager.bot_state["superverbose"]
    await config_manager.save_config(config_manager.bot_state)
    await update.message.reply_text(
        f"Superverbose: {config_manager.bot_state['superverbose']}",
        reply_markup=ReplyKeyboardMarkup([
            [KeyboardButton('/help'), KeyboardButton('/status')],
            [KeyboardButton('/verbose'), KeyboardButton('/superverbose')],
        ], resize_keyboard=True, one_time_keyboard=False),
    )


async def cmd_test(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Admin command to run the full unit test suite on demand.

    The actual test run is scheduled as a background coroutine so the
    Telegram handler returns immediately.
    """
    if update.effective_user.id != MY_ID:
        return
    try:
        await update.message.reply_text(
            "🧪 Running unit tests; results will be reported to the admin.",
            parse_mode='Markdown',
        )
        # Schedule the test run in background (non-blocking)
        schedule_background_logging(run_and_report_once(update.message.bot), "manual_test_runner")
    except Exception:
        pass


# ------------------------------------------------------------------ #
#  Application post-init callback
# ------------------------------------------------------------------ #

async def post_init(application: Application):
    """Called once after the Telegram Application is built.

    Starts sentiment-model warmup, the main trading loop, and the fast
    watchdog risk loop as
    background tasks.
    """
    from src.sentiment_analyzer import initialize_sentiment_model
    from src.llm_prompter import warmup_llm_model
    from src.trading_engine import trading_loop, watchdog_loop

    asyncio.create_task(asyncio.to_thread(initialize_sentiment_model))
    asyncio.create_task(warmup_llm_model())
    asyncio.create_task(watchdog_loop(application))
    # Periodic sanity-check runner: run tests every 30 minutes and report
    asyncio.create_task(schedule_periodic_test_runner(application, interval_seconds=1800))
    asyncio.create_task(trading_loop(application))
