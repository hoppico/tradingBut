"""
logger — Application logging, trade-report I/O, and daily history.

Responsibilities
~~~~~~~~~~~~~~~~
* Create and configure the rotating file logger (``TradeBot``).
* Write per-cycle super-verbose diagnostic files.
* Manage the daily CSV trade-report (schema migration, append, read).
* Retrieve and format executed-trade history for LLM prompt context.

Dependencies: ``config_manager``, ``utilities``.
"""

import os
import csv
import json
import uuid
import atexit
import asyncio
import logging
import re
from datetime import datetime
from queue import SimpleQueue
from logging.handlers import TimedRotatingFileHandler, QueueHandler, QueueListener

from src import config_manager
from src.utilities import coerce_float

# ------------------------------------------------------------------ #
#  Logger instance
# ------------------------------------------------------------------ #

formatter = logging.Formatter(
    '[%(asctime)s] - [%(levelname)s] - [%(name)s] - %(message)s',
)

# QueueHandler keeps the async event loop from blocking on file I/O. The main
# thread only enqueues LogRecords; a dedicated listener thread owns the actual
# TimedRotatingFileHandler and performs the disk writes.
log_queue = SimpleQueue()
queue_handler = QueueHandler(log_queue)
log_file_handler = None
queue_listener = None

logger = logging.getLogger("TradeBot")
logger.setLevel(logging.INFO)
logger.handlers.clear()
logger.addHandler(queue_handler)
logger.propagate = False


class TradeLogFilter(logging.Filter):
    """Filter routine trade/info messages from the file logger.

    The system log should focus on warnings and errors. This filter
    excludes specific informational or routine trade messages that are
    noisy (for example: advanced-order retry diagnostics and similar
    non-actionable lines).
    """
    EXCLUDE_PATTERNS = [
        r"Retrying advanced order",
        r"Advanced order retry succeeded",
    ]

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage() or ""
        except Exception:
            return True
        for pat in self.EXCLUDE_PATTERNS:
            if re.search(pat, msg, flags=re.IGNORECASE):
                return False

        # Suppress routine headless-mode informational chatter from the
        # system log. Allow warnings/errors through even when they include
        # a headless prefix so actual problems remain visible.
        try:
            level = getattr(record, "levelno", logging.INFO)
        except Exception:
            level = logging.INFO
        if level <= logging.INFO and re.search(r"\[HEADLESS", msg, flags=re.IGNORECASE):
            return False

        return True


def _build_log_file_handler(base_dir=None):
    """Create a timed rotating handler rooted at *base_dir*."""
    root_dir = base_dir or config_manager.BASE_DIR
    log_dir = os.path.join(root_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    handler = TimedRotatingFileHandler(
        os.path.join(log_dir, "system.log"),
        when="midnight", interval=1, backupCount=30, encoding="utf-8",
    )
    handler.suffix = "%Y-%m-%d"
    handler.setFormatter(formatter)
    return handler


def _stop_queue_listener():
    """Stop the active queue listener if one is running."""
    global queue_listener
    if queue_listener is not None:
        queue_listener.stop()
        queue_listener = None


def configure_file_logging(base_dir=None):
    """Rebind the file logger to *base_dir*.

    Tests patch ``config_manager.BASE_DIR`` after imports, so the logger needs
    an explicit reconfigure step to avoid writing mocked failures into the
    real workspace log file.
    """
    global log_file_handler, queue_listener

    new_handler = _build_log_file_handler(base_dir)
    file_log_level_name = str(os.getenv("TRADEBOT_FILE_LOG_LEVEL", "INFO") or "INFO").upper()
    file_log_level = getattr(logging, file_log_level_name, logging.INFO)
    new_handler.setLevel(file_log_level)
    new_handler.addFilter(TradeLogFilter())
    old_handler = log_file_handler

    _stop_queue_listener()
    log_file_handler = new_handler
    queue_listener = QueueListener(log_queue, log_file_handler, respect_handler_level=True)
    queue_listener.start()

    if old_handler is not None:
        old_handler.close()


configure_file_logging()
atexit.register(_stop_queue_listener)


def _attach_background_exception_logger(task, task_name):
    """Surface fire-and-forget task failures through the non-blocking logger."""
    def _done_callback(completed_task):
        try:
            completed_task.result()
        except Exception as exc:
            logger.error(f"Background logging task failed ({task_name}): {exc}")

    task.add_done_callback(_done_callback)
    return task


def schedule_background_logging(coro, task_name):
    """Schedule *coro* without awaiting it, preserving event-loop responsiveness."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.warning(f"No running loop available for background logging task: {task_name}")
        return None
    return _attach_background_exception_logger(loop.create_task(coro), task_name)

# ------------------------------------------------------------------ #
#  Profit formatting
# ------------------------------------------------------------------ #

def format_profit_label(profit):
    """Return a human-readable gain/loss/flat label."""
    if profit > 0:
        return f"GAIN +${profit:.2f}"
    if profit < 0:
        return f"LOSS -${abs(profit):.2f}"
    return "FLAT $0.00"

# ------------------------------------------------------------------ #
#  Report-row helpers
# ------------------------------------------------------------------ #

def is_executed_trade_report_decision(decision):
    """Return True if *decision* represents a submitted order."""
    normalized = str(decision or '').upper()
    return any(marker in normalized for marker in (
        "BUY SUBMIT", "CLOSE SUBMIT", "SHORT SUBMIT",
    ))


def format_executed_trade_history_row(row):
    """Format a CSV row dict into a single-line history string."""
    timestamp = str(row.get('Timestamp', '')).strip() or 'UNKNOWN TIME'
    decision = str(row.get('Decision', '')).strip() or 'UNKNOWN'
    price_text = str(row.get('Price', '')).strip()
    market_status = str(row.get('MarketStatus', '')).strip()
    price_value = coerce_float(price_text, 0.0)

    parts = [f"[{timestamp}] {decision}"]
    if price_text:
        parts.append(f"@ ${price_value:.2f}" if price_value > 0 else f"@ {price_text}")
    if market_status:
        parts.append(f"market={market_status}")
    if "CLOSE" in decision.upper():
        parts.append(format_profit_label(coerce_float(row.get('Profit', 0.0), 0.0)))
    return " | ".join(parts)


def _normalize_report_row(row):
    """Ensure a report row dict contains exactly the expected fieldnames."""
    return {
        'Timestamp': row.get('Timestamp', ''),
        'Symbol': row.get('Symbol', config_manager.TARGET_SYMBOL),
        'Price': row.get('Price', ''),
        'Decision': row.get('Decision', ''),
        'Profit': row.get('Profit', '0.00'),
        'Reason': row.get('Reason', ''),
        'MarketStatus': row.get('MarketStatus', ''),
    }


def _write_report_rows(report_file, rows):
    """Atomically rewrite the full CSV report file."""
    temp_path = f"{report_file}.{uuid.uuid4().hex}.tmp"
    with config_manager.REPORT_WRITE_LOCK:
        try:
            with open(temp_path, mode='w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=config_manager.REPORT_FIELDNAMES)
                writer.writeheader()
                for row in rows:
                    writer.writerow(_normalize_report_row(row))
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, report_file)
        finally:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass


def ensure_report_schema(report_file):
    """Migrate the CSV to the current schema if the columns changed."""
    if not os.path.exists(report_file):
        return
    try:
        with open(report_file, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            rows = list(reader)
            fieldnames = reader.fieldnames or []
        if fieldnames == config_manager.REPORT_FIELDNAMES:
            return
        _write_report_rows(report_file, rows)
    except Exception as e:
        logger.error(f"Report schema migration failed: {e}")

# ------------------------------------------------------------------ #
#  Daily history
# ------------------------------------------------------------------ #

def _get_daily_history_sync():
    """Return the last 5 executed-trade rows from today's report CSV."""
    date_str = datetime.now().strftime('%Y-%m-%d')
    report_file = f'{config_manager.BASE_DIR}/report/trade_decisions_{date_str}.csv'
    history = []
    if os.path.exists(report_file):
        try:
            ensure_report_schema(report_file)
            with open(report_file, mode='r', newline='', encoding='utf-8') as f:
                reader = list(csv.DictReader(f))
                executed_rows = [
                    row for row in reader
                    if is_executed_trade_report_decision(row.get('Decision', ''))
                ]
                for row in executed_rows[-5:]:
                    history.append(format_executed_trade_history_row(row))
        except Exception:
            pass
    return "\n".join(history) if history else "No executed trades today."


async def get_daily_history():
    """Async wrapper for :func:`_get_daily_history_sync`."""
    return await asyncio.to_thread(_get_daily_history_sync)


def _get_daily_pnl_sync():
    """Return the total realized P&L for today by summing the report CSV.

    Only rows that represent executed trade submissions are included so the
    reported value reflects realized P&L rather than pending submissions.
    """
    date_str = datetime.now().strftime('%Y-%m-%d')
    report_file = f'{config_manager.BASE_DIR}/report/trade_decisions_{date_str}.csv'
    total = 0.0
    if os.path.exists(report_file):
        try:
            ensure_report_schema(report_file)
            with open(report_file, mode='r', newline='', encoding='utf-8') as f:
                reader = list(csv.DictReader(f))
                executed_rows = [
                    row for row in reader
                    if is_executed_trade_report_decision(row.get('Decision', ''))
                ]
                for row in executed_rows:
                    raw = row.get('Profit', 0.0)
                    # Be resilient to formatted profit strings (e.g. "$12.50", "12,50")
                    try:
                        # Prefer a straightforward float conversion first
                        value = float(raw)
                    except Exception:
                        try:
                            text = str(raw or '')
                            # Extract the first numeric token (handles $ / commas / surrounding text)
                            import re
                            m = re.search(r'[-+]?[0-9]+(?:\.[0-9]+)?', text.replace(',', ''))
                            if m:
                                value = float(m.group(0))
                            else:
                                value = coerce_float(raw, 0.0)
                        except Exception:
                            value = coerce_float(raw, 0.0)
                    total += float(value)
        except Exception:
            # Non-fatal: return zero on any read/parse failure.
            return 0.0
    return round(float(total), 2)


async def get_daily_pnl():
    """Async wrapper for :func:`_get_daily_pnl_sync`."""
    return await asyncio.to_thread(_get_daily_pnl_sync)

# ------------------------------------------------------------------ #
#  Trade-report logging
# ------------------------------------------------------------------ #

def _log_trade_report_sync(decision, price, reason, market_status, profit=0.0):
    """Append one decision row to today's CSV report."""
    date_str = datetime.now().strftime('%Y-%m-%d')
    report_file = f'{config_manager.BASE_DIR}/report/trade_decisions_{date_str}.csv'
    ensure_report_schema(report_file)
    rows = []
    if os.path.isfile(report_file):
        with open(report_file, mode='r', newline='', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
    rows.append({
        'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'Symbol': config_manager.TARGET_SYMBOL,
        'Price': price,
        'Decision': decision,
        'Profit': f"{profit:.2f}",
        'Reason': reason,
        'MarketStatus': market_status,
    })
    _write_report_rows(report_file, rows)


async def log_trade_report(decision, price, reason, market_status, profit=0.0):
    """Async wrapper for :func:`_log_trade_report_sync`."""
    await asyncio.to_thread(
        _log_trade_report_sync, decision, price, reason, market_status, profit,
    )


def schedule_trade_report(decision, price, reason, market_status, profit=0.0):
    """Queue the CSV report write in the background and return immediately."""
    return schedule_background_logging(
        log_trade_report(decision, price, reason, market_status, profit),
        task_name="trade_report",
    )

# ------------------------------------------------------------------ #
#  Super-verbose cycle logs
# ------------------------------------------------------------------ #

def _log_super_verbose_sync(timestamp, engine, news_raw, news_sentiment,
                            news_llm_sentiment, tech, prompt, response_raw,
                            decision_payload):
    """Write a detailed diagnostic file for a single trading cycle."""
    filename = (
        f"{config_manager.BASE_DIR}/superverbose/"
        f"cycle_{timestamp.strftime('%Y-%m-%d_%H-%M-%S')}.txt"
    )
    contents = (
        f"TIMESTAMP: {timestamp}\n"
        f"LLM ENGINE USED: {engine.upper()}\n{'-'*20}\n"
        f"TECHNICAL SIGNALS:\n{tech}\n{'-'*20}\n"
        f"NEWS SENTIMENT SUMMARY:\n{news_sentiment}\n{'-'*20}\n"
        f"NEWS SENTIMENT DETAIL:\n{news_llm_sentiment}\n{'-'*20}\n"
        f"NEWS RAW:\n{json.dumps(news_raw, indent=2, default=str)}\n{'-'*20}\n"
        f"PROMPT:\n{prompt}\n{'-'*20}\n"
        f"LLM RESPONSE RAW:\n{response_raw}\n{'-'*20}\n"
        f"PARSED PAYLOAD:\n{json.dumps(decision_payload, indent=2, default=str)}"
    )
    config_manager._atomic_write_text(filename, contents)


async def log_super_verbose(timestamp, engine, news_raw, news_sentiment,
                            news_llm_sentiment, tech, prompt, response_raw,
                            decision_payload):
    """Async wrapper — only writes when ``superverbose`` is enabled."""
    if not config_manager.bot_state["superverbose"]:
        return
    await asyncio.to_thread(
        _log_super_verbose_sync,
        timestamp, engine, news_raw, news_sentiment,
        news_llm_sentiment, tech, prompt, response_raw, decision_payload,
    )


def schedule_super_verbose(timestamp, engine, news_raw, news_sentiment,
                           news_llm_sentiment, tech, prompt, response_raw,
                           decision_payload):
    """Queue the heavy super-verbose file write without stalling the cycle."""
    # Prefer an immediate background thread write for superverbose output.
    # This avoids depending on the caller's asyncio loop context (some LLM
    # clients or integrations may execute in worker threads), and it also
    # captures the current `superverbose` state at schedule time so a later
    # toggle does not silently cancel an already-intended diagnostic file.
    if not config_manager.bot_state.get("superverbose"):
        return None
    try:
        from threading import Thread

        Thread(
            target=_log_super_verbose_sync,
            args=(
                timestamp, engine, news_raw, news_sentiment,
                news_llm_sentiment, tech, prompt, response_raw, decision_payload,
            ),
            daemon=True,
        ).start()
        return True
    except Exception as e:
        logger.error(f"Superverbose scheduling failed: {e}")
        return None


# ------------------------------------------------------------------ #
#  Convenience logging wrappers
# ------------------------------------------------------------------ #
def debug(msg, *args, **kwargs):
    """Convenience wrapper: module.debug(...) forwards to the internal logger."""
    try:
        logger.debug(msg, *args, **kwargs)
    except Exception:
        pass


def info(msg, *args, **kwargs):
    """Convenience wrapper: module.info(...) forwards to the internal logger."""
    try:
        logger.info(msg, *args, **kwargs)
    except Exception:
        pass


def warning(msg, *args, **kwargs):
    try:
        logger.warning(msg, *args, **kwargs)
    except Exception:
        pass


def error(msg, *args, **kwargs):
    try:
        logger.error(msg, *args, **kwargs)
    except Exception:
        pass


def exception(msg, *args, **kwargs):
    try:
        logger.exception(msg, *args, **kwargs)
    except Exception:
        pass


def critical(msg, *args, **kwargs):
    try:
        logger.critical(msg, *args, **kwargs)
    except Exception:
        pass
    return None
