"""Audit all released Clef benchmark cases without distributing source datasets."""

import json
from pathlib import Path

import pytest

from clef_evals import QUOTAS
from report import latency
from workflow_eval import REVISIONS

ROOT = Path(__file__).parent
DATA = ROOT / "results/clef-evals"
DOC = (ROOT / "CLEF_EVALS.md").read_text()


def paired(track, field, keys):
    def read(model):
        with (DATA / f"{model}-{track}.jsonl").open() as f:
            rows = list(map(json.loads, f))
        assert [r[field] for r in rows] == list(keys)
        assert all(r["model"] == model for r in rows)
        return rows

    for a, b in zip(read("intern"), read("nemotron"), strict=True):
        assert [i["sha256"] for i in a["items"]] == [i["sha256"] for i in b["items"]]
        yield a, b


def verify_time(row, count):
    items = row["items"]
    times = [i["ms"] for i in items]
    assert count == len(items) == row["cases"]
    assert min(times) > 0
    assert latency(times) == (row["p50_ms"], row["p95_ms"])
    assert f"| {row['p50_ms']:.2f} | {row['p95_ms']:.2f} |" in DOC


def test_decision_index_pilot():
    for pair in paired("index", "catalog_id", QUOTAS):
        for row in pair:
            verify_time(row, QUOTAS[row["catalog_id"]])
            items = row["items"]
            assert all(i["tokens"] > 0 and 0 <= i["hits"] <= i["fields"] for i in items)
            assert row["fields"] == sum(i["fields"] for i in items)
            exact = [i for i in items if i["hits"] == i["fields"]]
            assert row["correct_by_1s"] == sum(i["ms"] <= 1000 for i in exact)
            assert row["field_accuracy"] == pytest.approx(
                sum(i["hits"] for i in items) / row["fields"]
            )
            if row["catalog_id"] != 41:
                assert row["score"] == pytest.approx(len(exact) / len(items))
            assert f"| {100 * row['score']:.2f}% |" in DOC


def test_workflow_pilot():
    for a, b in paired("workflows", "workflow", REVISIONS):
        assert a["consensus_cohort"] == b["consensus_cohort"] and a["n"] == b["n"]
        for row in (a, b):
            verify_time(row, 24)
            for key, n in row["n"].items():
                matches = [v for i in row["items"] for v in i["matches"][key]]
                assert len(matches) == n and n > 0
                assert row["metrics"][key] == pytest.approx(sum(matches) / n)
                assert f"{sum(matches)}/{n} ({100 * sum(matches) / n:.2f}%)" in DOC


def test_readme_deadlines_and_whole_task_accuracy():
    overview = (ROOT / "README.md").read_text().split("## Results by deadline")[0]
    for model in ("intern", "nemotron"):
        path = DATA / f"{model}-index.jsonl"
        rows = [
            item for row in map(json.loads, path.read_text().splitlines()) for item in row["items"]
        ]
        assert len({i["sha256"] for i in rows}) == len(rows) == 408
        exact = [i for i in rows if i["hits"] == i["fields"]]
        fast = sum(i["ms"] <= 1000 for i in exact)
        p50, p95 = latency([i["ms"] for i in rows])
        assert (
            f"| {len(exact)}/408 ({100 * len(exact) / 408:.2f}%) | {p50:.2f} | {p95:.2f} | {fast}/408 ({100 * fast / 408:.2f}%) |"
            in overview
        )
