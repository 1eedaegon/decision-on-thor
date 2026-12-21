"""Prepare a fixed JevBench sample and check local DwarfStar decision scores."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from string import ascii_uppercase

from bench import dataset, verify_inputs

TIERS = ("easy", "original", "hard")
MAX_BYTES = 1600


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def select(data):
    def pool(tier, kind):
        rows = [
            (i, row)
            for i, row in enumerate(data, 1)
            if row[:2] == (tier, kind)
            and len(row[2]["labels"]) <= 10
            and len(json.dumps(row[2], ensure_ascii=False).encode()) <= MAX_BYTES
        ]
        return sorted(rows, key=lambda p: digest(f"20261221:{p[1][2]['id']}"))

    def tier_rows(tier):
        kinds = ["choice", "noul", "choice", "choice" if tier == "easy" else "score"]
        return [pool(tier, k)[kinds[:i].count(k)] for i, k in enumerate(kinds)]

    try:
        warmup = pool("easy", "choice")[3]
        return [warmup] + [
            p
            for group in zip(*(tier_rows(t) for t in TIERS), strict=True)
            for p in group
        ]
    except IndexError as exc:
        raise ValueError("Insufficient eligible items") from exc


def prompt(item):
    q = item["question"]
    criteria = q.get("criteria") or {}
    labels = item["labels"]
    if q["type"] == "choice":
        options = [f"{k}: {criteria[k]}" for k in labels]
    elif q["type"] == "score":
        options = [criteria[int(k)] for k in labels]
    else:
        options = [criteria.get("true" if k == "yes" else "false") or k for k in labels]
    payload = {
        "state": item["state"],
        "question": q["instructions"],
        "options": dict(zip(ascii_uppercase[: len(labels)], options, strict=True)),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def check(item, record, line):
    tier, kind, data, gold = record
    labels = data["labels"]
    if len(line.split()) != len(labels) + 4:
        raise ValueError("Incomplete candidate scores")
    pick, tokens, ms, read, *raw = line.split()
    scores = list(map(float, raw))
    if not all(math.isfinite(x) and x <= 0 for x in scores):
        raise ValueError("Invalid log probability")
    if int(pick) != scores.index(max(scores)) or not 0 < int(tokens) < 2048:
        raise ValueError("Mismatch in prediction or prompt length")
    if (
        not math.isfinite(float(ms))
        or float(ms) <= 0
        or int(read) < 0
        or gold not in labels
    ):
        raise ValueError("Invalid observation")
    return {
        "item": item,
        "tier": tier,
        "kind": kind,
        "sha256": digest(prompt(data)),
        "pick": int(pick),
        "gold": labels.index(gold),
        "correct": int(labels[int(pick)] == gold),
        "ms": float(ms),
        "read_bytes": int(read),
        "tokens": int(tokens),
        "log_probs": scores,
    }


def reduce_run(data, lines):
    if len(data) != 13:
        raise ValueError("Expected warmup and 12 measurements")
    return [check(i, row, line) for (i, row), line in zip(data, lines, strict=True)][1:]


def main(raw):
    verify_inputs("q4")
    data = select(dataset("q4"))
    if raw is None:
        for _, (_, _, item, _) in data:
            print(len(item["labels"]), prompt(item), sep="\t")
    else:
        print(json.dumps(reduce_run(data, raw.read_text().splitlines()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)
