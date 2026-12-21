"""Check the standalone pilot against the public item indices and both reports."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import pytest

ROOT = Path(__file__).parent
DATA = ROOT / "results" / "mistral5"
REPORT = (ROOT / "MISTRAL5.md").read_text()
OVERVIEW = (ROOT / "README.md").read_text().split("## Results by deadline")[0]
RUNS = ("nano", "balanced4096", "balanced8000", "smallest4096", "smallest8000")
ITEMS = [34, 94, 216, 22, 59, 223, 41, 64, 212, 37, 75, 179]


def read(name):
    return json.loads((DATA / f"{name}.json").read_text())


def first_pass(name):
    with (ROOT / "results" / f"{name}.csv").open() as f:
        return {int(r["item"]): r for r in csv.DictReader(f) if r["run"] == "1"}


@pytest.mark.parametrize("name", RUNS)
def test_forced_choice_observations(name):
    rows = read(name)
    reference = first_pass("q4")
    assert [r["item"] for r in rows] == ITEMS
    assert len({r["sha256"] for r in rows}) == 12
    for r, nano in zip(rows, read("nano"), strict=True):
        original = reference[r["item"]]
        assert r["tier"] == original["tier"] and r["kind"] == original["kind"]
        assert r["gold"] == int(original["gold"])
        assert r["sha256"] == nano["sha256"] and len(bytes.fromhex(r["sha256"])) == 32
        assert 0 < r["tokens"] == nano["tokens"] < 2048
        assert math.isfinite(r["ms"]) and r["ms"] > 0 and r["read_bytes"] >= 0
        values = r["log_probs"]
        assert len(values) == int(original["options"])
        assert all(math.isfinite(v) and v <= 0 for v in values)
        assert r["pick"] == values.index(max(values))
        assert r["correct"] == int(r["pick"] == r["gold"])


@pytest.mark.parametrize("name", RUNS)
def test_report_and_startup(name):
    path = DATA / f"{name}.json"
    rows = read(name)
    metadata = read("runs")[name]
    assert metadata["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert metadata["model_sha256"] in REPORT
    hits = sum(r["correct"] for r in rows)
    timely = sum(r["correct"] for r in rows if r["ms"] <= 1000)
    times = [r["ms"] for r in rows]
    reads = sum(r["read_bytes"] for r in rows) / len(rows) / 2**30
    link = f"(results/mistral5/{name}.json)"
    cells = f"| {hits}/12 | {median(times):.2f} | {max(times):.2f} | {timely}/12 |"
    for doc in (REPORT, OVERVIEW):
        assert any(link in line and cells in line for line in doc.splitlines())
    assert f"{cells} {reads:.2f} |" in REPORT
    startup = (
        f"| {metadata['plan_gib']:.2f} | {metadata['startup_ms']:.2f} | "
        f"{metadata['warmup_ms']:.2f} | {metadata['warmup_read_bytes'] / 2**30:.2f} |"
    )
    assert startup in REPORT


@pytest.mark.parametrize(
    "name", ("nemotron", "q4", "muse", "clef", "intern", "jevstral")
)
def test_matching_item_baselines(name):
    reference = first_pass(name)
    hits = sum(int(reference[i]["correct"]) for i in ITEMS)
    assert f"(results/{name}.csv) | {hits}/12 |" in REPORT


@pytest.mark.parametrize("profile", ("balanced", "smallest"))
def test_only_cache_budget_changes_within_file(profile):
    metadata = read("runs")
    left, right = profile + "4096", profile + "8000"
    assert metadata[left]["model_sha256"] == metadata[right]["model_sha256"]
    assert metadata[left]["slots"] == 4096 and metadata[right]["slots"] == 8000
    for a, b in zip(read(left), read(right), strict=True):
        assert a["log_probs"] == b["log_probs"]
        assert a["ms"] > b["ms"]


def test_letters_have_low_unconstrained_probability():
    for name in RUNS:
        for row in read(name):
            assert sum(math.exp(v) for v in row["log_probs"]) < 1e-6
