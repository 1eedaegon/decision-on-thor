"""Recheck the published table cells against every pass of the public CSVs."""

from pathlib import Path
from statistics import median

from bench import IMAGE, TEXT, TOO_LONG
from report import latency, load

ROOT = Path(__file__).parent


def test_published_tables_match_measurements():
    table = (ROOT / "README.md").read_text()
    for name in TEXT + IMAGE + ("gpt2",):
        runs = load(ROOT / "results" / (name + ".csv"), 200 if name in IMAGE else 231)
        for group in zip(*runs, strict=True):
            assert len({r["pick"] for r in group}) == 1
        if name != "gpt2":
            check_cells(table, runs, name)
        if name not in IMAGE:
            shared = [[r for r in run if int(r["item"]) not in TOO_LONG] for run in runs]
            assert len(shared[0]) == 194
            check_cells(table.split("## All six models")[1], shared, name)


def check_cells(table, runs, name):
    hits = sum(int(r["correct"]) for r in runs[0])
    times = [median(float(x["ms"]) for x in group) for group in zip(*runs, strict=True)]
    p50, p95 = latency(times)
    fraction = f"| {hits} | {100 * hits / len(times):.2f}% |"
    cells = f"| {p50:.2f} | {p95:.2f} |"
    assert any(fraction in row and cells in row for row in table.splitlines()), name


def test_runtime_and_file_integrity():
    import hashlib
    import json

    manifest = json.loads((ROOT / "results/runtime.json").read_text())
    checks = manifest["checkpoints"]
    assert checks.keys() == set(TEXT + IMAGE + ("gpt2",))
    assert {c["runtime"] for c in checks.values()} == {"2.9.0 13.0 5.27.1 NVIDIA Thor"}
    for name, check in checks.items():
        data = (ROOT / "results" / (name + ".csv")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == check["sha256"]
        assert len(data.splitlines()) == check["observations"] + 1
