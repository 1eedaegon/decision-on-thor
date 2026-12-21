"""Use the WorkflowEvals runner with a single offline local GPU worker."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Literal

from report import latency

REVISIONS = {
    "invoice_processing": "6beeb2d2acd65c086c835022f5f4d7434114cafc",
    "customer_service": "b1342f5a704587dbc465867c38c2694348ff86e4",
    "agent_trace_observability": "8635540973910a92465fe2bc53e195375aa6e1a8",
    "security_incidents": "fbe1ea5c69cf494157fd23f2002a0d9d9a418443",
}


def sample(ids, limit):
    if not 0 < limit <= len(set(ids)):
        raise ValueError("Invalid sample size")
    return sorted(set(ids), key=lambda x: hashlib.sha256(f"20260919:{x}".encode()).digest())[:limit]


class LocalClient:
    def __init__(self, worker):
        self.worker = worker

    def system_one(self, *, model, state, questions):
        from core.question_types import SystemOneResponse, question_record

        wire = {
            k: question_record(q) if hasattr(q, "model_dump") else q for k, q in questions.items()
        }
        print(
            json.dumps({"state": state, "questions": wire}, allow_nan=False),
            file=self.worker.stdin,
            flush=True,
        )
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError("Local worker stopped")
        raw = json.loads(line)
        answers = {
            k: {
                field: v
                for field, v in a.items()
                if field
                in {"type", "choice", "noul", "score", "confidence", "probabilities", "legend"}
            }
            for k, a in raw["answers"].items()
        }
        usage = {k: raw["usage"][k] for k in ("input_tokens", "output_tokens")}
        return SystemOneResponse.model_validate_json(
            json.dumps({"model": model, "answers": answers, "usage": usage})
        )


def configuration(name):
    from core.contract import ModelIdentity
    from core.providers import ModelConfig

    class LocalConfig(ModelConfig):
        provider: Literal["local"] = "local"

        @property
        def identity(self):
            return ModelIdentity(name=f"local:{self.model}", lab="other")

    return LocalConfig(model=name, question_mode="all")


def audit(case, scores, metrics):
    selected = [
        s for s in scores if s.case_id == case.case_id and s.label_set_id == "labels-consensus"
    ]
    return {
        "sha256": hashlib.sha256(case.case_id.encode()).hexdigest(),
        "ms": 1000 * case.execution.wall_time_s,
        "matches": {
            key: [s.metrics[key] for s in selected if s.metrics.get(key) is not None]
            for key in metrics
        },
    }


def summarize(bundle):
    from core.scoring import build_score_data

    scores = build_score_data(bundle)
    (series,) = [s for s in scores.series if s.label_set_id == "labels-consensus"]
    cases = sorted(bundle.runs[0].cases, key=lambda case: case.case_id)
    failed = [c for c in cases if c.execution.status != "ok"]
    if failed:
        raise ValueError(f"{len(failed)} unsuccessful cases: {failed[0].execution.reason}")
    p50, p95 = latency([1000 * c.execution.wall_time_s for c in cases])
    return {
        "items": [audit(c, scores.scores, series.metrics) for c in cases],
        "cases": len(cases),
        "calls": sum(len(c.calls) for c in cases),
        "consensus_cohort": scores.cohort_ids["labels-consensus"],
        "n": series.metric_denominators,
        "metrics": series.metrics,
        "p50_ms": p50,
        "p95_ms": p95,
    }


def evaluate(name, client, model, limit, output):
    from core.runner import execute, plan
    from core.workflow import load

    flow = load(name, REVISIONS[name])
    ids = sample([c.case_id for c in flow.bundle.cases], limit)
    job = plan(flow, configuration(model), case_ids=ids)
    bundle = execute(
        flow,
        job,
        output / name,
        progress=lambda _: None,
        prices={},
        workers=1,
        question_workers=1,
        run_id=model,
        client_factory=lambda _: client,
        model_factory=lambda c: c.model,
    )
    return {"model": model, "workflow": name, **summarize(bundle)}


def run(args):
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    cmd = [os.environ["THOR_PYTHON"], "-m", "clef_evals", args.model, str(args.rows), "--worker"]
    env = {**os.environ, "PYTHONPATH": os.environ["THOR_PATH"], "HF_HUB_OFFLINE": "1"}
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
    ) as worker:
        try:
            if worker.stdout.readline().strip() != "ready":
                raise RuntimeError("Local worker did not warm up")
            for name in REVISIONS:
                result = evaluate(name, LocalClient(worker), args.model, args.limit, args.output)
                print(json.dumps(result, allow_nan=False), flush=True)
        finally:
            worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError("Local worker failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["intern", "clef", "nemotron"])
    parser.add_argument("rows", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=24)
    run(parser.parse_args())
