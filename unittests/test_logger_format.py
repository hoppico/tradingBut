import logging
from datetime import datetime

from src import logger as logger_module


def test_formatter_wraps_timestamp_and_level_in_brackets():
    record = logging.LogRecord(
        name="TradeBot",
        level=logging.WARNING,
        pathname=__file__,
        lineno=10,
        msg="formatted message",
        args=(),
        exc_info=None,
    )
    record.created = datetime(2026, 4, 16, 13, 18, 19, 291000).timestamp()
    record.msecs = 291.0

    formatted = logger_module.formatter.format(record)

    assert formatted == "[2026-04-16 13:18:19,291] - [WARNING] - [TradeBot] - formatted message"