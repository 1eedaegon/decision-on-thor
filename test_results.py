"""Recheck the published table cells against every pass of the public CSVs."""

import hashlib
import json
from pathlib import Path
from statistics import median

from bench import CLEF_IMAGE, IMAGE, INTERN_IMAGE, TEXT, TOO_LONG
from report import latency, load, user_metrics

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "results/runtime.json").read_text())
TABLE = (ROOT / "README.md").read_text()


def test_published_tables_match_measurements():
    for name in TEXT + IMAGE + ("gpt2",):
        runs = load(ROOT / "results" / (name + ".csv"), 200 if name in IMAGE else 231)
        for group in zip(*runs, strict=True):
            assert len({r["pick"] for r in group}) == 1
        if name != "gpt2":
            check_cells(TABLE.split("## All eleven models")[0], runs, name)
        if name not in IMAGE:
            shared = [[r for r in run if int(r["item"]) not in TOO_LONG] for run in runs]
            assert len(shared[0]) == 194
            check_cells(TABLE.split("## All eleven models")[1], shared, name)


def check_cells(table, runs, name):
    hits = sum(int(r["correct"]) for r in runs[0])
    times = [median(float(x["ms"]) for x in group) for group in zip(*runs, strict=True)]
    p50, p95 = latency(times)
    fraction = f"| {hits} | {100 * hits / len(times):.2f}% |"
    cells = f"| {p50:.2f} | {p95:.2f} |"
    link = f"(results/{name}.csv)"
    assert any(link in row and fraction in row and cells in row for row in table.splitlines()), name


def test_user_metrics_and_weight_sizes():
    weights = MANIFEST["weight_bytes"]
    assert set(weights) == set(TEXT + ("gpt2",))
    for name in TEXT + IMAGE + ("gpt2",):
        runs = load(ROOT / "results" / (name + ".csv"), 200 if name in IMAGE else 231)
        fast, timely, cost = user_metrics(runs)
        model = "intern" if name in INTERN_IMAGE else "clef" if name in CLEF_IMAGE else name
        size = sum(weights[model].values()) / 1e9
        rows = [row for row in TABLE.splitlines() if f"(results/{name}.csv)" in row]
        assert any(f"| {size:.2f} GB |" in row for row in rows)
        assert any(f"| {fast:.2f}% | {timely:.2f}% | {cost:.2f} |" in row for row in rows)
        if name in TEXT + ("photo", "clef_photo"):
            summary = TABLE.split("## Results by deadline")[0]
            assert any(f"| {timely:.2f}% |" in row and row in summary for row in rows)


def test_runtime_and_file_integrity():
    checks = MANIFEST["checkpoints"]
    assert checks.keys() == set(TEXT + IMAGE + ("gpt2",))
    assert {c["runtime"] for c in checks.values()} == {"2.9.0 13.0 5.27.1 NVIDIA Thor"}
    for name, check in checks.items():
        data = (ROOT / "results" / (name + ".csv")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == check["sha256"]
        assert len(data.splitlines()) == check["observations"] + 1
    for model, name in (("intern", "photo"), ("clef", "clef_photo")):
        checks = MANIFEST["vision_projection_checks"][model]
        assert [r["item"] for r in checks] == [1, 2, 3, 4, 50, 100, 150, 200]
        measured = load(ROOT / "results" / (name + ".csv"), 200)[0]
        for row in checks:
            assert row["linear"] == int(measured[row["item"] - 1]["pick"])


def test_reference_is_distinct_from_local_runs():
    flash = MANIFEST["mistral_5_flash"]
    assert flash["measured"] is False
    assert flash["weight_bytes"] == 258266030870
    assert "Mistral 5 Flash" in TABLE and "258.27 GB" in TABLE
    assert len(MANIFEST["checkpoints"]) == 15
    assert sum(c["observations"] for c in MANIFEST["checkpoints"].values()) == 9912


def test_glimmer_and_nemotron_pair():
    from report import paired

    def answers(name):
        run = load(ROOT / "results" / (name + ".csv"), 231)[0]
        return [int(r["correct"]) for r in run]

    assert paired(answers("muse"), answers("nemotron")) == (10, 10, 0.0, -3.9, 3.9)
    assert "10 questions" in TABLE
    for name in ("muse", "mgraz", "jevstral", "nemotron"):
        assert MANIFEST["checkpoints"][name]["other_model_resident"] is False


def test_isolated_remeasurement():
    audit = json.loads((ROOT / "results/isolation.json").read_text())
    assert audit["power_mode"] == MANIFEST["power_mode"]
    assert audit["date_kst"] == "2026-12-22"
    assert set(audit["runner_sha256"]) == {
        "bench.py",
        "adapters.py",
        "ministral.py",
        "local_checkpoint.py",
        "clef_evals.py",
        "workflow_eval.py",
    }
    for name, digest in audit["runner_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    paths = {"nemotron.csv", "jevstral.csv"} | {
        f"clef-evals/{model}-{task}.jsonl"
        for model in ("intern", "nemotron")
        for task in ("index", "workflows")
    }
    assert set(audit["runs"]) == paths
    for path in paths:
        run = audit["runs"][path]
        assert (
            run["sha256"]
            == hashlib.sha256((ROOT / "results" / path).read_bytes()).hexdigest()
        )
        assert run["external_compute_samples"] == run["compute_pids_before"] == 0
        assert run["max_compute_pids"] == 1
        assert run["samples"] > 50 and run["min_available_gib"] > 8
        assert 0 < run["peak_gpu_util_pct"] <= 100
        assert run["peak_gpu_temp_c"] > 0 and run["peak_vin_w"] > 0
        if path.endswith(".csv"):
            record = MANIFEST["checkpoints"][Path(path).stem]
            assert record["date_kst"] == audit["date_kst"]
            assert record["sha256"] == run["sha256"]
