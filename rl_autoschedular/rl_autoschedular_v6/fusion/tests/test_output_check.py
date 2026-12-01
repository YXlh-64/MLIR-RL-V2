"""Output check of evaluated programs (fusion/output_check.py): off by default, right / wrong / weak verdicts."""

import json

from mlir.ir import Context, Module

from conftest import fixture_text
from rl_autoschedular_v6.fusion import output_check

BENCH = 'diamond_ew'   # fixture file diamond_ew.mlir in the test config's benchmarks_folder_path


def _module(text):
    with Context():
        return Module.parse(text)


def test_off_without_env(tmp_path, monkeypatch):
    monkeypatch.delenv(output_check.ENV_DIR, raising=False)
    output_check.check_after_eval(BENCH, _module(fixture_text(BENCH)), 123)
    assert list(tmp_path.iterdir()) == []


def test_same_program_is_right(tmp_path, monkeypatch):
    monkeypatch.setenv(output_check.ENV_DIR, str(tmp_path))
    output_check.check_after_eval(BENCH, _module(fixture_text(BENCH)), 123)
    record = json.loads((tmp_path / f'{BENCH}.json').read_text())
    assert record['allclose'] is True and record['max_abs_err'] == 0.0
    assert record['strength'] == 'full' and record['elided_weights'] == 0 and record['error'] is None
    assert record['exec_time_ns'] == 123
    assert [p.name for p in tmp_path.iterdir()] == [f'{BENCH}.json']        # temporary program removed


def test_wrong_program_is_flagged(tmp_path, monkeypatch):
    monkeypatch.setenv(output_check.ENV_DIR, str(tmp_path))
    wrong = fixture_text(BENCH).replace('arith.addf %x, %y', 'arith.subf %x, %y')   # c = p1 - p2 instead of p1 + p2
    assert wrong != fixture_text(BENCH)
    output_check.check_after_eval(BENCH, _module(wrong), 123)
    record = json.loads((tmp_path / f'{BENCH}.json').read_text())
    assert record['allclose'] is False and record['max_abs_err'] > 0


def test_missing_raw_model_is_an_error_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setenv(output_check.ENV_DIR, str(tmp_path))
    output_check.check_after_eval('no_such_model', _module(fixture_text(BENCH)), 1)
    record = json.loads((tmp_path / 'no_such_model.json').read_text())
    assert record['allclose'] is None and record['error']
