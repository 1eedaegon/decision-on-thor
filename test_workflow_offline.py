"""Optional integration checks in the pinned WorkflowEvals interpreter."""

import io
import json
import sys

import pytest

import workflow_eval as wf


def answer(q):
    kind = q["type"]
    if kind == "noul":
        return {"type": kind, "noul": 0.6}
    choices = (
        q["criteria"] if kind == "choice" else {str(i): v for i, v in enumerate(q["criteria"])}
    )
    probs = {v: int(i == 0) for i, v in enumerate(choices)}
    extra = {"choice": next(iter(probs))} if kind == "choice" else {"score": 0, "legend": choices}
    return {"type": kind, "probabilities": probs, "confidence": 1, **extra}


class Worker:
    def __init__(self):
        self.stdin = io.StringIO()
        self.stdout = self

    def readline(self):
        message = json.loads(self.stdin.getvalue().splitlines()[-1])
        assert set(message) == {"state", "questions"}
        answers = {k: answer(q) for k, q in message["questions"].items()}
        return json.dumps({"answers": answers, "usage": {"input_tokens": 15, "output_tokens": 0}})


@pytest.mark.skipif(sys.version_info < (3, 13), reason="WorkflowEvals requires Python 3.13")
@pytest.mark.parametrize("name", wf.REVISIONS)
def test_offline_workflow_and_consensus(name, tmp_path):
    pytest.importorskip("core.question_types")
    summary = wf.evaluate(name, wf.LocalClient(Worker()), "synthetic", 2, tmp_path)
    assert summary["cases"] == len(summary["items"]) == 2
    assert summary["calls"] > 0
    assert all(n > 0 for n in summary["n"].values())
    assert "state" not in json.dumps(summary)
    for key, n in summary["n"].items():
        vals = [v for i in summary["items"] for v in i["matches"][key]]
        assert len(vals) == n
        assert sum(vals) / n == pytest.approx(summary["metrics"][key])
    from core.io import load_results

    replay = wf.summarize(load_results(tmp_path / name))
    assert replay["items"] == summary["items"]
