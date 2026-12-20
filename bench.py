"""Run one local checkpoint per process from the data directory."""

import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

GLIMMER = ("muse", "mgraz")
MINISTRAL = ("nemotron", "jevstral")
TEXT = ("q4", "clef", "jez", "kev", "intern", "phi") + GLIMMER + MINISTRAL
TOO_LONG = frozenset(
    (
        121,
        122,
        123,
        124,
        125,
        126,
        127,
        128,
        145,
        146,
        147,
        148,
        149,
        150,
        161,
        162,
        163,
        164,
        165,
        166,
        167,
        181,
        182,
        183,
        184,
        185,
        186,
        187,
        188,
        205,
        206,
        207,
        208,
        227,
        228,
        229,
        231,
    )
)
INTERN_IMAGE = ("photo", "blind")
CLEF_IMAGE = ("clef_photo", "clef_blind")
IMAGE = INTERN_IMAGE + CLEF_IMAGE
FIELDS = ["run", "item", "tier", "kind", "pick", "gold", "options", "correct", "tokens", "ms"]


HASHES = {
    "easy": "231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b",
    "original": "5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180",
    "hard": "89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb",
    "box": "be3b782a6fac9d414e64dd50adc1d5a3353d408cfc45bf06f6536c9be181954e",
}


def verify_inputs(name):
    for key in ["box"] if name in IMAGE else ["easy", "original", "hard"]:
        raw = Path(key + ".jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != HASHES[key]:
            raise ValueError("Source checksum mismatch: " + key)


def clean(row):
    q = row["question"]
    labels = row["labels"]
    if q["type"] == "choice":
        q = {**q, "criteria": {k: q["criteria"][k] for k in labels}}
    return {"id": row["id"], "question": q, "labels": labels, "state": row["state"]}


def source(name):
    return map(json.loads, Path(name + ".jsonl").read_text().splitlines())


def photos(show):
    for row in source("box"):
        if row["family"] != "coco":
            continue
        path = Path(row["image"])
        if (
            path != Path("images") / (row["id"] + ".jpg")
            or path.parent != Path("images")
            or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError("Invalid image or checksum")
        box = row["gold"]
        label = "left" if box["left"] + box["right"] < 1 else "right"
        q = {
            "type": "choice",
            "criteria": {"left": "Left half", "right": "Right half"},
            "instructions": "Which half of the photo contains the center of the bounding box for the target?",
        }
        item = {
            "state": {"target": row["instructions"]},
            "id": row["id"],
            "question": q,
            "labels": ["left", "right"],
        }
        yield "coco", row["kind"], {**item, **({"images": [str(path)]} if show else {})}, label


def dataset(name):
    if name in IMAGE:
        data = list(photos(name in ("photo", "clef_photo")))
        size = 200
    else:
        data = [
            (tier, r["question"]["type"], clean(r), str(r["expected"]))
            for tier in ("easy", "original", "hard")
            for r in source(tier)
        ]
        size = 231
    if len(data) != size or len({x[2]["id"] for x in data}) != size:
        raise ValueError("Wrong dataset or duplicate items")
    return data


def order(size, run):
    return random.Random(42 + run).sample(range(size), size)


def sequence(name, size, run):
    return [i for i in order(size, run) if name != "gpt2" or i + 1 not in TOO_LONG]


def choose(labels, probs):
    if (
        set(labels) != probs.keys()
        or len(labels) != len(probs)
        or not all(0 <= p <= 1 for p in probs.values())
        or not math.isclose(sum(probs.values()), 1, abs_tol=0.01)
    ):
        raise ValueError("Invalid distribution")
    return min(labels, key=lambda k: (-probs[k], k))


def trial(predict, item, sync):
    sync()
    start = time.perf_counter_ns()
    probs, tokens = predict(item)
    answer = choose(item["labels"], probs)
    sync()
    return answer, tokens, (time.perf_counter_ns() - start) / 1e6


def measure(name, data, predict, sync, dest):
    for i in [0, 1, 2] if name in IMAGE else [0, 48, 128]:
        trial(predict, data[i][2], sync)
    print("warm", name, flush=True)
    partial = dest.with_suffix(".partial")
    with partial.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for run in range(3):
            for i in sequence(name, len(data), run):
                tier, kind, item, label = data[i]
                answer, tokens, ms = trial(predict, item, sync)
                labels = item["labels"]
                writer.writerow(
                    [
                        run + 1,
                        i + 1,
                        tier,
                        kind,
                        labels.index(answer),
                        labels.index(label),
                        len(labels),
                        int(answer == label),
                        tokens,
                        ms,
                    ]
                )
            f.flush()
            print("complete", name, run + 1, flush=True)
    partial.rename(dest)


def workloads(name):
    if name == "clef_all":
        return ("clef",) + CLEF_IMAGE
    if name not in TEXT + IMAGE + ("gpt2",):
        raise ValueError(name)
    return (name,)


def check_projection(data, predict, patch, native):
    """Compare the two vision kernels after all timed work."""
    linear = patch.proj

    def score(layer, item):
        patch.proj = layer
        probs, _ = predict(item)
        labels = item["labels"]
        return labels.index(choose(labels, probs)), probs["left"]

    try:
        for number in (1, 2, 3, 4, 50, 100, 150, 200):
            item = data[number - 1][2]
            a, p = score(native, item)
            b, q = score(linear, item)
            row = {"item": number, "native": a, "linear": b, "left_delta": abs(p - q)}
            print(json.dumps(row), flush=True)
    finally:
        patch.proj = linear


def main(name, output):
    import numpy as np
    import torch
    import transformers

    import adapters

    tasks = workloads(name)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print(
        torch.__version__,
        torch.version.cuda,
        transformers.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )
    for task in tasks:
        verify_inputs(task)
        dest = Path(output) / (task + ".csv")
        if dest.exists() or dest.with_suffix(".partial").exists():
            raise FileExistsError(dest)
    if tasks[0] in ("clef",) + CLEF_IMAGE:
        import clef_adapter

        predict, patch, native = clef_adapter.load()
    elif name in MINISTRAL:
        import ministral

        predict = getattr(ministral, name)()
    elif name in GLIMMER:
        import glimmer

        predict = getattr(glimmer, name)()
    else:
        predict = getattr(adapters, "intern" if name in INTERN_IMAGE else name)()
    with torch.inference_mode():
        for task in tasks:
            measure(
                task, dataset(task), predict, torch.cuda.synchronize, Path(output) / (task + ".csv")
            )
        if name == "clef_all":
            check_projection(dataset("clef_photo"), predict, patch, native)


if __name__ == "__main__":
    main(*sys.argv[1:])
