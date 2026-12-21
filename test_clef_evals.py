import io
import json

import pytest

import clef_evals as ev
import workflow_eval as wf


def case(i):
    return {
        "state": "private",
        "questions": {
            k: {"type": "choice", "criteria": {"a": "left", "b": "right"}} for k in ("x", "y")
        },
        "expected": {"x": "a", "y": "a"},
        "_evaluation": {"catalog_id": 1, "group_id": str(i), "run_id": str(i)},
    }


def infer(body):
    assert set(body) == {"state", "questions"}
    return {"answers": {"x": {"choice": "a"}, "y": {"choice": "b"}}, "usage": {"input_tokens": 123}}


def test_group_sampling_and_exclusions():
    pytest.importorskip("decision_index")
    rows = [case(i) for i in range(6)]

    def select(data):
        return ev.select(data, {"0"}, {1: {"0", "1", "2", "3"}}, {1: 3})

    assert select(rows) == select(reversed(rows))
    assert {r["_evaluation"]["run_id"] for r in select(rows)[1]} == {"1", "2", "3"}
    with pytest.raises(ValueError):
        select(rows[:2])
    with pytest.raises(ValueError):
        select(rows + [case(1)])


def test_joint_field_exact_is_not_field_mean():
    pytest.importorskip("decision_index")
    result = ev.evaluate([case(1)], infer, lambda: None)
    assert result["score"] == 0 and result["field_accuracy"] == 0.5
    assert result["correct_by_1s"] == 0 and result["fields"] == 2
    assert "private" not in json.dumps(result)
    with pytest.raises(ValueError):
        ev.evaluate(
            [case(1)], lambda _: {"answers": {}, "usage": {"input_tokens": 12}}, lambda: None
        )


def test_workflow_protocol_is_local():
    src = io.StringIO(json.dumps({"state": "private", "questions": case(1)["questions"]}) + "\n")
    out = io.StringIO()
    ev.serve(infer, src, out)
    assert json.loads(out.getvalue())["answers"]["x"]["choice"] == "a"
    assert wf.sample(["z", "y", "x"], 2) == wf.sample(["x", "y", "z"], 2)
    with pytest.raises(ValueError):
        wf.sample(["x"], 2)


def test_split_preserves_all_keys_and_repeats_state():
    req = {"state": "shared", "questions": {str(i): {} for i in range(19)}}

    def predict(body):
        assert len(body["questions"]) <= 16 and body["state"] == "shared"
        return {"answers": body["questions"], "usage": {"input_tokens": 10, "output_tokens": 1}}

    result = ev.chunked(predict, req)
    assert result["usage"] == {"input_tokens": 20, "output_tokens": 2}
    assert list(result["answers"]) == list(req["questions"])


def test_nemotron_reports_sum_of_independent_question_lengths():
    body = ev.payload(case(1))

    def predict(_):
        return {"usage": {"input_tokens": 17000, "output_tokens": 0}, "answers": {"x": {}, "y": {}}}

    assert ev.chunked(predict, body)["usage"]["input_tokens"] == 17000
    with pytest.raises(ValueError):
        ev.chunked(predict, body, limit=16384)


def test_pilot_validates_frozen_row_and_runs_locally(monkeypatch, tmp_path):
    pytest.importorskip("decision_index")
    from types import SimpleNamespace

    import torch
    from decision_index.suite.build.layout import REFERENCE_MODEL

    monkeypatch.setattr(ev, "QUOTAS", {1: 1})
    record = case(1)
    digest = ev.digest({"model": REFERENCE_MODEL, **ev.payload(record)})
    row = {**record, "_evaluation": {**record["_evaluation"], "payload_sha256": digest}}
    monkeypatch.setattr(ev, "PILOT_SHA256", ev.digest({1: [row]}))
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row) + "\n")

    def local(body):
        return {**infer(body), "usage": {"input_tokens": 10, "output_tokens": 0}}

    monkeypatch.setattr(ev, "load_model", lambda _: local)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    out = io.StringIO()
    ev.run(SimpleNamespace(model="intern", rows=path, worker=False), out)
    assert json.loads(out.getvalue())["cases"] == 1
    path.write_text(json.dumps({**row, "expected": {"x": "b", "y": "a"}}) + "\n")
    with pytest.raises(ValueError, match="Pilot"):
        ev.pilot(path)
    path.write_text(json.dumps({**row, "state": "changed"}) + "\n")
    with pytest.raises(ValueError, match="Payload"):
        ev.pilot(path)


def test_model_interfaces(monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    import clef_adapter
    import ministral

    monkeypatch.setattr(ministral, "load_nemotron", lambda: NS(system_one=lambda **kw: kw))
    assert ev.load_model("nemotron")({})["decision_attention_layout"] == "state_sees_no_questions"
    monkeypatch.setitem(
        sys.modules, "intern.inference", NS(DecisionEngine=lambda **kw: NS(predict=kw))
    )
    assert ev.load_model("intern")["max_length"] >= 20576
    api = NS(systemone=lambda model, proc, body, max_length: body)
    monkeypatch.setattr(
        clef_adapter, "load", lambda factory: (factory(None, None, api), None, None)
    )
    assert ev.load_model("clef")({"state": 3}) == {"state": 3, "model": "clef-2"}


def test_workflow_worker_handles_exit_and_emits_only_metrics(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS

    monkeypatch.setenv("THOR_PYTHON", "python")
    monkeypatch.setenv("THOR_PATH", "local")
    worker = NS(stdin=io.StringIO(), stdout=io.StringIO("ready\n"), wait=lambda: 0)
    monkeypatch.setattr(wf.subprocess, "Popen", lambda *args, **kwargs: nullcontext(worker))
    monkeypatch.setattr(wf, "evaluate", lambda name, *args: {"workflow": name})
    args = NS(model="intern", rows="rows.jsonl", output=tmp_path / "private", limit=1)
    wf.run(args)
    assert worker.stdin.closed
    assert [json.loads(line)["workflow"] for line in capsys.readouterr().out.splitlines()] == list(
        wf.REVISIONS
    )
    with pytest.raises(FileExistsError):
        wf.run(args)
