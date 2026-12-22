"""Time one model on all prepared image decisions, with no generation or retries."""

import argparse
import json
import math
import random
import time
from pathlib import Path

from report import latency
from vision_data import COUNTS, digest, grade, image_path, request

SEED = 42


def intern_predictor():
    from intern.inference import DecisionEngine

    from adapters import patch_projection

    engine = DecisionEngine(checkpoint="intern")
    patch = engine.backend.model.model.visual.patch_embed
    patch.proj = patch_projection(patch.proj)

    def predict(body):
        out = engine.predict(body)
        return {k: v["choice"] for k, v in out["answers"].items()}, out["usage"][
            "input_tokens"
        ]

    return predict


def clef_predictor(model, processor, api):
    from PIL import Image

    def predict(body):
        record = body
        if "images" in body:
            with Image.open(body["images"][0]) as im:
                record = {**body, "images": [im.convert("RGB")]}
        encoded = api.encode_record(
            processor.tokenizer, record, max_length=16384, processor=processor
        )
        count = len(encoded.input_ids)
        if count >= 16384 or ("images" in body) != bool(
            encoded.media and "pixel_values" in encoded.media
        ):
            raise ValueError("Invalid media embedding or possible truncation")
        batch = api.collate_records(
            [encoded], processor.tokenizer.pad_token_id, "cuda:0"
        )
        (scores,) = model(batch)
        pairs = zip(encoded.questions, scores, strict=True)
        return {
            q.question_id: q.option_ids[values.argmax().item()] for q, values in pairs
        }, count

    return predict


def fingerprint(row, body):
    key = json.dumps(
        [row["id"], row["text"], row["image"], body["questions"]], sort_keys=True
    )
    return digest(key.encode())


def observe(row, folder, predict, sync):
    sync()
    start = time.perf_counter_ns()
    body = request(row)
    if row["task"] != "mm_blind":
        body = {**body, "images": [str(image_path(folder, row))]}
    selected, tokens = predict(body)
    if selected.keys() != body["questions"].keys() or tokens <= 0:
        raise ValueError("Invalid response fields or token count")
    picks = [
        list(q["criteria"]).index(selected[k]) for k, q in body["questions"].items()
    ]
    sync()
    ms = (time.perf_counter_ns() - start) / 1e6
    hit, covered = grade(row, picks)
    return {
        "task": row["task"],
        "group": row["group"],
        "id": row["id"],
        "kind": row.get("kind", "choice"),
        "sha256": fingerprint(row, body),
        "picks": picks,
        "correct": hit,
        "covered": covered,
        "tokens": tokens,
        "ms": ms,
    }


def summary(rows):
    times = [r["ms"] for r in rows]
    if not times or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("Missing or invalid timings")
    p50, p95 = latency(times)
    return {
        "n": len(rows),
        "hits": sum(r["correct"] for r in rows),
        "covered": sum(r["covered"] for r in rows),
        "median_ms": p50,
        "p95_ms": p95,
        "by_1s": sum(r["correct"] and r["ms"] <= 1000 for r in rows),
    }


def inputs(folder, task):
    path = folder / f"{task}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != COUNTS[task] or any(r["task"] != task for r in rows):
        raise ValueError("Incomplete input file")
    return random.Random(SEED).sample(rows, len(rows))


def measure(task, folder, dest, predict, sync):
    rows = inputs(folder, task)
    for warm in rows[:3]:
        observe(warm, folder, predict, sync)
    results = []
    with dest.open("x") as stream:
        for row in rows:
            result = observe(row, folder, predict, sync)
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
            results.append(result)
    print(task, summary(results), flush=True)


def run(model, folder, out):
    import numpy as np
    import torch
    import transformers

    from clef_adapter import load

    out.mkdir(mode=0o700)
    print(
        torch.__version__,
        torch.version.cuda,
        transformers.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    predict = intern_predictor() if model == "intern" else load(clef_predictor)[0]
    with torch.inference_mode():
        for task in COUNTS:
            dest = out / f"{task}.partial"
            measure(task, folder, dest, predict, torch.cuda.synchronize)
            dest.rename(dest.with_suffix(".jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["intern", "clef"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.folder.resolve(), args.output)
