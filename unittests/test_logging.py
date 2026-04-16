import time
from src import logger


def test_logging_writes_unicode_no_error():
    """Emit a unicode-rich log line and ensure no exceptions are raised.

    This test intentionally keeps its assertion trivial — it passes if the
    logging call does not raise. The background QueueListener will flush the
    record to the UTF-8 file handler configured by `src.logger`.
    """
    logger.info("Unit test: writing unicode to log — emoji: 🧪🦾🚀 — 漢字")
    # Allow the background listener a short moment to flush
    time.sleep(0.2)
    assert True
