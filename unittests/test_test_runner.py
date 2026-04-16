import pytest

from src.test_runner import parse_pytest_output


def test_parse_passed_only():
    out = "316 passed in 5.41s"
    parsed = parse_pytest_output(out)
    assert parsed["passed"] == 316
    assert parsed["failed"] == 0
    assert parsed["errors"] == 0
    assert parsed["failed_names"] == []


def test_parse_failed_and_error_names():
    out = """
============================= test session starts ==============================
FAILED tests/test_alpha.py::test_one - AssertionError
ERROR tests/test_beta.py::test_two - Exception
====================== short test summary info =======================
FAILED tests/test_alpha.py::test_one - assert 1 == 2
ERROR tests/test_beta.py::test_two - Exception: boom
==================== 1 failed, 1 error, 1 passed in 0.12s ====================
"""
    parsed = parse_pytest_output(out)
    assert parsed["passed"] == 1
    assert parsed["failed"] == 1
    assert parsed["errors"] == 1
    assert 'tests/test_alpha.py::test_one' in parsed["failed_names"]
    assert 'tests/test_beta.py::test_two' in parsed["failed_names"]
