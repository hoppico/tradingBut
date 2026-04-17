"""
test_runner — Run the unit test suite on a schedule and report results.

Responsibilities
~~~~~~~~~~~~~~~~
- Run the project's pytest suite in a subprocess (so the running process is
  not interfered with by test imports).
- Parse the pytest output for counts and failed/error test names.
- Send a concise Telegram report to the admin and write the same line to the
  system logs in `logs/` using the shared logger.

This module is intentionally lightweight and avoids importing `telegram` or
`telegram_interface` to prevent circular imports; the caller provides the
`bot` object (which must implement `send_message(chat_id, text, ...)`).
"""

import asyncio
import os
import re
import sys
from datetime import datetime

from src import config_manager
from src.logger import logger
from src.utilities import escape_telegram_html


def parse_pytest_output(output: str):
    """Parse pytest textual output and return counts + failing test names.

    Returns a dict: {passed, failed, errors, failed_names, raw}
    """
    out = output or ""
    passed = 0
    failed = 0
    errors = 0
    failed_names = []

    m = re.search(r"(\d+)\s+passed", out)
    if m:
        passed = int(m.group(1))
    m = re.search(r"(\d+)\s+failed", out)
    if m:
        failed = int(m.group(1))
    m = re.search(r"(\d+)\s+errors?", out)
    if m:
        errors = int(m.group(1))

    # Collect lines such as: "FAILED tests/foo.py::test_bar - AssertionError"
    for kind, rest in re.findall(r'^(FAILED|ERROR)\s+(.+)$', out, flags=re.MULTILINE):
        name = rest.split(' - ')[0].strip()
        if name and name not in failed_names:
            failed_names.append(name)

    return {
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "failed_names": failed_names,
        "raw": out,
    }


async def _run_pytest_subprocess():
    """Run pytest in a subprocess and return combined stdout+stderr.

    Uses the same Python interpreter as the running process to avoid venv
    mismatches.
    """
    cmd = [sys.executable, "-m", "pytest"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=config_manager.BASE_DIR,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=os.environ,
        )
        out, err = await proc.communicate()
        # Decode pytest output defensively: some test output may contain
        # non-UTF-8 bytes (e.g. windows cp1252 dashes). Use replacement to
        # avoid raising an exception here and to preserve the run result.
        text_out = (
            out.decode("utf-8", errors="replace") if isinstance(out, (bytes, bytearray)) else str(out)
        )
        text_err = (
            err.decode("utf-8", errors="replace") if isinstance(err, (bytes, bytearray)) else str(err)
        )
        return text_out + "\n" + text_err
    except Exception as e:
        logger.error(f"Test runner failed to spawn pytest: {e}")
        return f"ERROR: {e}"


async def run_and_report_once(bot):
    """Run the tests once, report to Telegram admin and write to system logs.

    *bot* may be either an Application-like object with a `.bot` attribute or a
    bare bot object implementing `send_message(chat_id, text, ...)`.
    """
    # Resolve bot object (accept Application or bot directly)
    bot_obj = getattr(bot, "bot", bot)
    admin_id = os.getenv("MY_TELEGRAM_ID")
    try:
        output = await _run_pytest_subprocess()
        parsed = parse_pytest_output(output)
        passed = parsed["passed"]
        failed = parsed["failed"]
        errors = parsed["errors"]
        failed_names = parsed["failed_names"]

        # Compose concise report message
        msg = (
            f"🧪 <b>Sanity Tests</b>\n"
            f"Passed: {passed} | Failed: {failed} | Errors: {errors}"
        )
        if failed_names:
            msg += "\n\n<b>Failed/Error tests:</b>\n"
            for name in failed_names:
                msg += f"- {escape_telegram_html(name)}\n"

        # Send to Telegram admin when available
        if admin_id and bot_obj is not None:
            try:
                await bot_obj.send_message(chat_id=int(admin_id), text=msg, parse_mode='HTML')
            except Exception as e:
                logger.error(f"Failed to send test report to Telegram: {e}")

        # Write same line to system logs (single-line for readability)
        logger.info(msg.replace('\n', ' | '))
        return parsed
    except Exception as e:
        logger.error(f"Test run/report failed: {e}")
        return {"passed": 0, "failed": 0, "errors": 1, "failed_names": [], "raw": str(e)}


async def schedule_periodic_test_runner(bot, interval_seconds: int = 1800):
    """Schedule continuous test runs every *interval_seconds* seconds.

    This coroutine never returns (it loops forever) and should be scheduled
    with ``asyncio.create_task`` by the application `post_init` or headless
    startup path.
    """
    while True:
        try:
            await run_and_report_once(bot)
        except Exception as e:
            logger.error(f"Periodic test runner exception: {e}")
        await asyncio.sleep(interval_seconds)
