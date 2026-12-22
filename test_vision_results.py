import hashlib
import json
from pathlib import Path

import pytest

import vision_report as report


def sample(i, correct=True):
    return {
        "task": "mm",
        "id": i,
        "group": "math",
        "kind": "choice",
        "sha256": f"{i:064x}",
        "picks": [0],
        "correct": correct,
        "covered": True,
        "tokens": 100,
        "ms": 1000.0,
    }


def test_image_delta():
    a, b, c, d = [sample(1), sample(2), sample(3, False), sample(4, False)]
    blind = [
        dict(row, task="mm_blind", correct=hit)
        for row, hit in zip([a, b, c, d], [True, False, True, False])
    ]
    assert report.delta([a, b, c, d], blind) == (1, 1, 0.0)
    with pytest.raises(ValueError):
        report.delta([a, b, c, d], blind[::-1])


def test_reject_inconsistent_records():
    row = sample(1)
    report.validate([row], "mm", 1)
    assert "1/1" in report.line("test", [row])
    for bad in (
        {"ms": float("nan")},
        {"covered": False},
        {"sha256": "x"},
        {"picks": [4]},
        {"text": "prompt"},
        {"tokens": 0},
    ):
        with pytest.raises(ValueError):
            report.validate([{**row, **bad}], "mm", 1)
    with pytest.raises(ValueError):
        report.validate([row, row], "mm", 2)
    with pytest.raises(ValueError):
        report.validate([row], "mm", 2)


def test_published_vision(capsys):
    root = Path(__file__).parent
    folder = root / "results/vision"
    meta = json.loads((folder / "runtime.json").read_text())
    assert len(meta["files"]) == 10
    for filename, expected in meta["files"].items():
        assert hashlib.sha256((folder / filename).read_bytes()).hexdigest() == expected
    report.show(folder)
    output = capsys.readouterr().out
    doc = (root / "VISION.md").read_text()
    assert "1243/1272" in output and "324/327" in output
    for line in output.splitlines():
        if line.startswith("| "):
            assert line in doc


def test_grading_against_original(tmp_path, monkeypatch):
    import vision_bench as bench

    row = {
        "id": 1,
        "task": "mm",
        "group": "math",
        "image": "0" * 64,
        "text": "Q",
        "gold": "a",
    }
    monkeypatch.setitem(bench.COUNTS, "mm", 1)
    (tmp_path / "mm.jsonl").write_text(json.dumps(row))
    result = bench.observe(
        row, tmp_path, lambda _: ({"answer": "A"}, 121), lambda: None
    )
    report.regrade([result], tmp_path, "mm")
    for diff in (
        {"picks": [1]},
        {"picks": [-1]},
        {"picks": [4]},
        {"correct": False},
        {"sha256": "a" * 64},
    ):
        with pytest.raises(ValueError):
            report.regrade([{**result, **diff}], tmp_path, "mm")
