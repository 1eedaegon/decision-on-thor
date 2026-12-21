"""Local Decision Index pilot and stdin worker for WorkflowEvals. No model APIs."""

import argparse
import hashlib
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

from report import latency

QUOTAS = {1: 64, 3: 64, 9: 88, 32: 64, 41: 64, 44: 64}
MAX_LENGTH = 32768
PILOT_SHA256 = "befd3835ab76254a507bb6e484a75321fc2dcd891b9bbaaf0f905b9f61b6806a"


def select(rows, excluded, subsets, quotas):
    from decision_index.suite.build.freeze import priority

    pools = {n: {} for n in quotas}
    for row in rows:
        e = row["_evaluation"]
        n, uid, group = e["catalog_id"], e["run_id"], e["group_id"]
        if n not in quotas or uid in excluded or (n in subsets and uid not in subsets[n]):
            continue
        if group in pools[n]:
            raise ValueError("Pilot requires one complete request per group")
        pools[n][group] = row
    if any(len(pools[n]) < count for n, count in quotas.items()):
        raise ValueError("Incomplete pilot input")
    return {
        n: [pool[k] for k in sorted(pool, key=lambda g: priority(n, g))[: quotas[n]]]
        for n, pool in pools.items()
    }


def payload(row):
    return {"state": row["state"], "questions": row["questions"]}


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def pilot(path):
    from decision_index import editions
    from decision_index.suite.build.layout import REFERENCE_MODEL
    from decision_index.suite.download import hub_file
    from decision_index.suite.io import read_jsonl, sha256_file

    excluded = hub_file("0.3", editions.EXCLUSIONS_FILE)
    if sha256_file(excluded) != editions.get("0.3")["exclusions_sha256"]:
        raise ValueError("Wrong exclusion list")
    pools = select(
        read_jsonl(path),
        set(json.loads(excluded.read_text())["rows"]),
        editions.scoring_subsets("0.3"),
        QUOTAS,
    )
    for rows in pools.values():
        for row in rows:
            if (
                digest({"model": REFERENCE_MODEL, **payload(row)})
                != row["_evaluation"]["payload_sha256"]
            ):
                raise ValueError("Payload differs from frozen row")
    if digest(pools) != PILOT_SHA256:
        raise ValueError("Pilot inputs, labels or order differ from the published selection")
    return pools


def measure(row, infer, sync):
    body = payload(row)
    sync()
    start = perf_counter()
    reply = infer(body)
    sync()
    elapsed = 1000 * (perf_counter() - start)
    answers = reply["answers"]
    if set(answers) != set(row["expected"]) or set(answers) != set(row["questions"]):
        raise ValueError("Incomplete answers")
    for key, q in row["questions"].items():
        if q["type"] != "choice" or answers[key]["choice"] not in q["criteria"]:
            raise ValueError("Invalid pilot choice")
    return {
        "status": "ok",
        "total_wall_ms": elapsed,
        "model_request_wall_ms": elapsed,
        "response": reply,
    }


def audit(row, result):
    answers = result["response"]["answers"]
    hits = sum(answers[k]["choice"] == v for k, v in row["expected"].items())
    return {
        "sha256": digest(payload(row)),
        "hits": hits,
        "fields": len(answers),
        "ms": round(result["total_wall_ms"], 4),
        "tokens": result["response"]["usage"]["input_tokens"],
    }


def evaluate(rows, infer, sync):
    from decision_index.scoring.report import score

    results = {row["_evaluation"]["run_id"]: measure(row, infer, sync) for row in rows}
    if len(results) != len(rows):
        raise ValueError("Duplicate run ID")
    report = score(rows, results)
    items = [audit(row, results[row["_evaluation"]["run_id"]]) for row in rows]
    p50, p95 = latency([i["ms"] for i in items])
    fast = sum(i["hits"] == i["fields"] and i["ms"] <= 1000 for i in items)
    return {
        "metric": report["primary_metric"],
        "score": report["primary_value"],
        "field_accuracy": report["field_accuracy"],
        "fields": report["fields_scored"],
        "cases": len(rows),
        "p50_ms": p50,
        "p95_ms": p95,
        "correct_by_1s": fast,
        "items": items,
    }


def serve(infer, src, dst):
    for line in src:
        body = payload(json.loads(line))
        print(json.dumps(infer(body), allow_nan=False), file=dst, flush=True)


def chunked(predict, body, limit=None):
    from itertools import batched

    chunks = batched(body["questions"].items(), 16)

    def call(chunk):
        questions = dict(chunk)
        result = predict({"state": body["state"], "questions": questions})
        tokens = result["usage"]["input_tokens"]
        if set(result["answers"]) != set(questions) or tokens <= 0 or (limit and tokens >= limit):
            raise ValueError("Invalid response keys or possible truncation")
        return result

    replies = [call(chunk) for chunk in chunks]
    return {
        "answers": {k: v for r in replies for k, v in r["answers"].items()},
        "usage": {
            k: sum(r["usage"][k] for r in replies) for k in ("input_tokens", "output_tokens")
        },
    }


def load_model(name):
    if name == "nemotron":
        from ministral import load_nemotron

        model = load_nemotron()
        return lambda body: model.system_one(
            **body, decision_attention_layout="state_sees_no_questions"
        )

    if name == "intern":
        from intern.inference import DecisionEngine

        return DecisionEngine(checkpoint="intern", max_length=MAX_LENGTH).predict
    import clef_adapter

    def factory(model, processor, api):
        return lambda body: api.systemone(
            model, processor, {"model": "clef-2", **body}, max_length=MAX_LENGTH
        )

    return clef_adapter.load(factory)[0]


def run(args, output):
    import torch

    rows = pilot(args.rows)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    predict = load_model(args.model)

    def infer(body):
        return chunked(predict, body, limit=MAX_LENGTH if args.model == "clef" else None)

    with torch.inference_mode():
        for row in rows[1][:3]:
            measure(row, infer, torch.cuda.synchronize)
        if args.worker:
            print("ready", file=output, flush=True)
            serve(infer, sys.stdin, output)
            return
        for n, group in rows.items():
            result = evaluate(group, infer, torch.cuda.synchronize)
            print(
                json.dumps({"model": args.model, "catalog_id": n, **result}, allow_nan=False),
                file=output,
                flush=True,
            )
            print(n, result["score"], file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["intern", "clef", "nemotron"])
    parser.add_argument("rows", type=Path)
    parser.add_argument("--worker", action="store_true")
    stdout = sys.stdout
    with redirect_stdout(sys.stderr):
        run(parser.parse_args(), stdout)
