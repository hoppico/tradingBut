import json

from src import config_manager


def test_load_config_backfills_enable_shorts(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "frequency": 5,
                "research_frequency": 20,
                "watchdog_frequency_ms": 500,
                "max_positions": 3,
                "verbose": True,
                "superverbose": True,
                "is_trading": True,
                "is_paused": False,
                "llm_engine": "local",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(config_manager, "CONFIG_PATH", str(config_path))

    loaded = config_manager.load_config()

    assert loaded["enable_shorts"] is True