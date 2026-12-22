import os
import sys
from pathlib import Path

import pytest

import replay


def test_guard_rejects_other_jobs_and_low_ram(monkeypatch):
    with pytest.raises(RuntimeError):
        replay.check([1], None, 10)
    with pytest.raises(RuntimeError):
        replay.check([], None, 7)
    with pytest.raises(RuntimeError):
        replay.check([1, 2], 1, 8)
    monkeypatch.setattr(os, "getpgid", lambda _: 19)
    replay.check([23], 19, 20)
    with pytest.raises(RuntimeError):
        replay.check([23], 10, 20)


def test_run_single_command(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "sample", lambda: ([], 10.5))
    dest = tmp_path / "test"
    replay.launch(dest, [sys.executable, "-c", "print(42)"])
    assert dest.read_text().strip() == "42"
    with pytest.raises(FileExistsError):
        replay.launch(dest, [sys.executable, "-c", "print(555)"])
    with pytest.raises(RuntimeError):
        replay.launch(tmp_path / "bad", [sys.executable, "-c", "exit(1)"])
    assert not (tmp_path / "bad").exists()


def test_busy_guard_aborts_child(tmp_path, monkeypatch):
    readings = iter([([], 32), ([1, 2], 32)])
    monkeypatch.setattr(replay, "sample", lambda: next(readings))
    dest = tmp_path / "busy"
    with pytest.raises(RuntimeError):
        replay.launch(dest, [sys.executable, "-c", "import time; time.sleep(30)"])
    assert not dest.exists()


def test_published_results(capsys):
    replay.verify(Path(__file__).parent / "results")
    out = capsys.readouterr().out
    assert "382/408" in out and "213/231" in out and "invoice_processing" in out
    with pytest.raises(ValueError):
        replay.read_rows([], "intern", "index")


def test_sample(monkeypatch):
    monkeypatch.setattr(replay.subprocess, "check_output", lambda *a, **kw: "123\n")
    assert replay.sample()[0] == [123]


def test_reference_digests_are_checked(tmp_path):
    (tmp_path / "bad.csv").write_text("changed")
    with pytest.raises(ValueError, match="Checksum"):
        replay.check_digests(tmp_path, {"bad.csv": {"sha256": "0" * 64}})


def test_reject_modified_workflow_metrics():
    import json

    path = replay.REFERENCE / "clef-evals/intern-workflows.jsonl"
    lines = path.read_text().splitlines()
    row = json.loads(lines[0])
    row["metrics"]["exact_actions"] = 0.999
    with pytest.raises(ValueError, match="score"):
        replay.read_rows([json.dumps(row), *lines[1:]], "intern", "workflows")
