import os
import time
from datetime import datetime

from src import logger
from src import config_manager


def test_schedule_super_verbose_writes_file(tmp_path, monkeypatch):
    # Redirect BASE_DIR to the pytest tmp_path (conftest does this globally,
    # but be explicit here to make the test self-contained if run in
    # isolation).
    monkeypatch.setattr(config_manager, "BASE_DIR", str(tmp_path))
    os.makedirs(tmp_path / "superverbose", exist_ok=True)

    monkeypatch.setitem(config_manager.bot_state, "superverbose", True)

    before = set(os.listdir(tmp_path / "superverbose"))

    logger.schedule_super_verbose(
        datetime.now(),
        "test-engine",
        {"headline": "test"},
        "POSITIVE",
        "LLM_POSITIVE",
        "TECH_SUMMARY",
        "PROMPT",
        "RAW_RESPONSE",
        {"parsed": True},
    )

    # Allow background thread to complete the write
    time.sleep(0.2)

    after = set(os.listdir(tmp_path / "superverbose"))
    new = after - before
    assert any(name.startswith("cycle_") for name in new), "No superverbose cycle file was written"
