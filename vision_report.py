"""Validate paired decisions and print the Thor vision tables using the standard library."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

from vision_bench import COUNTS, fingerprint, inputs, summary
from vision_data import grade, request

FIELDS = {
    "task",
    "group",
    "id",
    "kind",
    "sha256",
    "picks",
    "correct",
    "covered",
    "tokens",
    "ms",
}
LABELS = {
    "mm": "MMStar",
    "mm_blind": "MMStar without image",
    "real_mc": "RealWorldQA letters",
    "real_menu": "RealWorldQA adapted menus",
    "screen": "ScreenSpot-v2 grid",
}
MODELS = {"intern": "Intern", "clef": "Clef-2"}


def validate(rows, task, expected):
    keys = {(r["group"], r["id"]) for r in rows}
    if len(keys) != expected or len(rows) != expected:
        raise ValueError("Missing or duplicate cases")
    width = 2 if task == "screen" else 1
    limit = {"screen": 32, "real_menu": 62}.get(task, 4)
    for r in rows:
        if not (
            r.keys() == FIELDS
            and r["task"] == task
            and type(r["id"]) is int
            and r["id"] > 0
            and type(r["tokens"]) is int
            and r["tokens"] > 0
            and type(r["correct"]) is bool
            and type(r["covered"]) is bool
            and (r["covered"] or not r["correct"])
            and re.fullmatch("[a-f0-9]{64}", r["sha256"])
            and len(r["picks"]) == width
            and all(type(i) is int and 0 <= i < limit for i in r["picks"])
        ):
            raise ValueError("Invalid decision record")
    summary(rows)


def paired(a, b):
    keys = ("group", "id", "sha256", "kind", "covered")
    if any(x[k] != y[k] for x, y in zip(a, b, strict=True) for k in keys):
        raise ValueError("Different item order, content, or coverage")


def delta(visible, blind):
    paired(visible, blind)

    def wins(a, b):
        return sum(x["correct"] and not y["correct"] for x, y in zip(a, b, strict=True))

    gains, losses = wins(visible, blind), wins(blind, visible)
    return gains, losses, round(100 * (gains - losses) / len(visible), 2)


def line(label, rows):
    s = summary(rows)
    n = s["n"]
    return (
        f"| {label} | {s['hits']}/{n} ({s['hits'] / n:.2%}) | {s['median_ms']:.2f} | "
        f"{s['p95_ms']:.2f} | {s['by_1s']}/{n} ({s['by_1s'] / n:.2%}) | "
        f"{s['covered']}/{n} | {median(r['tokens'] for r in rows):g} |"
    )


def regrade(rows, prepared, task):
    for result, row in zip(rows, inputs(prepared, task), strict=True):
        body = request(row)
        picks = result["picks"]
        for choice, q in zip(picks, body["questions"].values(), strict=True):
            if not 0 <= choice < len(q["criteria"]):
                raise ValueError("Unavailable choice")
        if (
            fingerprint(row, body) != result["sha256"]
            or row["id"] != result["id"]
            or row["group"] != result["group"]
            or row.get("kind", "choice") != result["kind"]
            or grade(row, picks) != (result["correct"], result["covered"])
        ):
            raise ValueError("Input or grade mismatch")


def load(folder, prepared=None):
    def read(model, task):
        path = folder / model / (task + ".jsonl")
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        validate(rows, task, COUNTS[task])
        if prepared:
            regrade(rows, prepared, task)
        return rows

    data = {m: {t: read(m, t) for t in COUNTS} for m in MODELS}
    for task in COUNTS:
        paired(*(data[m][task] for m in MODELS))
    for d in data.values():
        paired(d["mm"], d["mm_blind"])
        ids = [r["id"] for k in ("real_mc", "real_menu") for r in d[k]]
        if sorted(ids) != list(range(1, 766)):
            raise ValueError("Invalid RealWorldQA split")
    return data


def breakdown(data, task, field):
    for name in sorted({r[field] for r in data["intern"][task]}):
        parts = [[r for r in data[m][task] if r[field] == name] for m in MODELS]

        def score(rows):
            hits = sum(r["correct"] for r in rows)
            return f"{hits}/{len(rows)} ({hits / len(rows):.2%})"

        possible = sum(r["covered"] for r in parts[0])
        print(
            f"| {name} | {score(parts[0])} | {score(parts[1])} | {possible}/{len(parts[0])} |"
        )


def show(folder, prepared=None):
    data = load(folder, prepared)
    for task in COUNTS:
        for m, label in MODELS.items():
            print(line(f"{LABELS[task]} · {label}", data[m][task]))
    print()
    for m, label in MODELS.items():
        gains, losses, pp = delta(data[m]["mm"], data[m]["mm_blind"])
        print(f"| {label} | {gains} | {losses} | {pp:+.2f} |")
    for task, field in (("mm", "group"), ("screen", "group"), ("screen", "kind")):
        print()
        breakdown(data, task, field)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=Path(__file__).parent / "results/vision"
    )
    parser.add_argument(
        "--prepared",
        type=Path,
        help="Check every pick against the original prepared labels",
    )
    args = parser.parse_args()
    show(args.folder, args.prepared)
