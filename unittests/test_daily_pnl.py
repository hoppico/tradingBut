import csv
from datetime import datetime

from src import logger
from src import config_manager


def test_get_daily_pnl(tmp_path, monkeypatch):
    # Point the report base to a temporary directory
    monkeypatch.setattr(config_manager, 'BASE_DIR', str(tmp_path))
    report_dir = tmp_path / 'report'
    # Ensure the report directory exists; if a file with the same name
    # is present (possible on Windows CI leftover), remove it and create
    # the directory to avoid FileExistsError.
    if report_dir.exists():
        if report_dir.is_file():
            report_dir.unlink()
    else:
        report_dir.mkdir()

    date_str = datetime.now().strftime('%Y-%m-%d')
    report_file = report_dir / f"trade_decisions_{date_str}.csv"

    rows = [
        {'Timestamp': 't', 'Symbol': 'OIL', 'Price': '80', 'Decision': 'BUY SUBMIT', 'Profit': '0.00', 'Reason': '', 'MarketStatus': ''},
        {'Timestamp': 't', 'Symbol': 'OIL', 'Price': '85', 'Decision': 'CLOSE SUBMIT', 'Profit': '12.50', 'Reason': '', 'MarketStatus': ''},
        {'Timestamp': 't', 'Symbol': 'OIL', 'Price': '82', 'Decision': 'CLOSE SUBMIT', 'Profit': '-3.25', 'Reason': '', 'MarketStatus': ''},
        {'Timestamp': 't', 'Symbol': 'OIL', 'Price': '83', 'Decision': 'HOLD', 'Profit': '0.00', 'Reason': '', 'MarketStatus': ''},
    ]

    with open(report_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=config_manager.REPORT_FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    total = logger._get_daily_pnl_sync()
    assert total == round(12.50 - 3.25, 2)
