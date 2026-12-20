"""Validate every paired observation before reducing the three runs."""

import csv
import math
import random
import statistics as stats
from pathlib import Path

from bench import CLEF_IMAGE, FIELDS, INTERN_IMAGE, TEXT, TOO_LONG, sequence


def validate(rows, n, name=None):
    expected = [(r + 1, i + 1) for r in range(3) for i in sequence(name, n, r)]
    if [(int(x["run"]), int(x["item"])) for x in rows] != expected:
        raise ValueError("Wrong item, run or order")
    for row in rows:
        ms = float(row["ms"])
        if not (
            math.isfinite(ms)
            and ms > 0
            and int(row["tokens"]) > 0
            and 0 <= int(row["pick"]) < int(row["options"]) <= 255
            and 0 <= int(row["gold"]) < int(row["options"])
            and int(row["correct"]) == (int(row["pick"]) == int(row["gold"]))
        ):
            raise ValueError("Invalid measurement")
    return rows


def load(path, n):
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected header")
        rows = validate(list(reader), n, path.stem)
    n = len(rows) // 3
    return [sorted(rows[r * n : (r + 1) * n], key=lambda x: int(x["item"])) for r in range(3)]


def latency(times):
    return tuple(
        round(x, 2) for x in (stats.median(times), sorted(times)[math.ceil(0.95 * len(times)) - 1])
    )


def paired(a, b):
    differences = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(42)
    n = len(a)
    samples = sorted(sum(rng.choices(differences, k=n)) * 100 / n for _ in range(10000))
    return (
        differences.count(1),
        differences.count(-1),
        round(sum(differences) * 100 / n, 2),
        round(samples[249], 2),
        round(samples[9749], 2),
    )


def user_metrics(runs):
    """Percent of all attempts correct by each deadline, then total ms per hit."""
    rows = [(float(x["ms"]), int(x["correct"])) for run in runs for x in run]
    hits = sum(hit for _, hit in rows)

    def on_time(limit):
        return round(100 * sum(hit for ms, hit in rows if ms <= limit) / len(rows), 2)

    cost = round(sum(ms for ms, _ in rows) / hits, 2) if hits else None
    return on_time(250), on_time(1000), cost


def summarize(name, runs):
    times = [[float(x["ms"]) for x in r] for r in runs]
    picks = [len({x["pick"] for x in group}) for group in zip(*runs, strict=True)]
    hits = [[int(x["correct"]) for x in r] for r in runs]
    groups = {
        k: sum(int(x["correct"]) for x in runs[0] if k in (x["tier"], x["kind"]))
        for k in sorted({x[k] for x in runs[0] for k in ("tier", "kind")})
    }
    print(
        name,
        "hits",
        list(map(sum, hits)),
        "unstable",
        sum(p > 1 for p in picks),
        "p50/p95",
        latency(list(map(stats.median, zip(*times, strict=True)))),
        groups,
    )
    print("per pass", list(map(latency, times)))
    print("correct by 250 ms / 1 s (%), total ms per hit", user_metrics(runs))
    return hits[0]


def compare(folder, names, n, shared=False):
    results = {name: load(folder / (name + ".csv"), n) for name in names}
    if shared:
        results = {
            name: [[x for x in r if int(x["item"]) not in TOO_LONG] for r in runs]
            for name, runs in results.items()
        }
    metadata = {
        tuple(tuple(x[k] for k in ("item", "tier", "kind", "options", "gold")) for x in r)
        for runs in results.values()
        for r in runs
    }
    if len(metadata) != 1:
        raise ValueError("Inconsistent items or keys")
    hits = {name: summarize(name, runs) for name, runs in results.items()}
    for other in names[1:]:
        print(names[0], other, paired(hits[names[0]], hits[other]))


if __name__ == "__main__":
    compare(Path("results"), TEXT, 231)
    compare(Path("results"), ("muse", "nemotron"), 231)
    compare(Path("results"), TEXT + ("gpt2",), 231, shared=True)
    compare(Path("results"), INTERN_IMAGE, 200)
    compare(Path("results"), CLEF_IMAGE, 200)
    compare(Path("results"), ("clef_photo", "photo"), 200)
