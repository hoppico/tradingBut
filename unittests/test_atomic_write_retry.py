import os

from src import config_manager


def test_atomic_write_retries_on_permission_error(tmp_path, monkeypatch):
    # Ensure BASE_DIR is isolated for the test
    monkeypatch.setattr(config_manager, "BASE_DIR", str(tmp_path))

    target = tmp_path / "ledger.json"
    content = '{"k": 1}'

    # Patch the module-local os.replace to simulate a transient PermissionError
    real_replace = config_manager.os.replace
    calls = {"n": 0}

    def fake_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(5, "Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr(config_manager.os, 'replace', fake_replace)

    # Call the atomic writer directly (unlocked) and assert the file is written
    config_manager._atomic_write_text_unlocked(str(target), content)

    assert target.exists()
    with open(target, 'r', encoding='utf-8') as f:
        assert f.read() == content
