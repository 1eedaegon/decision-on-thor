"""Run one local command with a GPU ownership check, or inspect six result files."""

import argparse
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
from pathlib import Path

from report import latency, load, user_metrics

REFERENCE = Path(__file__).resolve().parent / "results"
MIN_GIB = 8


def sample():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=8,
    )
    memory = Path("/proc/meminfo").read_text().splitlines()
    available = next(line for line in memory if line.startswith("MemAvailable:"))
    return [int(pid) for pid in raw.split()], int(available.split()[1]) / 2**20


def check(pids, group, gib):
    if gib < MIN_GIB or len(pids) > 1 or (pids and group is None):
        raise RuntimeError("GPU busy or less than 8 GiB of system memory available")
    for pid in pids:
        try:
            if os.getpgid(pid) != group:
                raise RuntimeError("External GPU process detected")
        except ProcessLookupError as exc:
            raise RuntimeError("Could not verify GPU process ownership") from exc


def launch(dest, command):
    """Publish stdout only after a clean exit. Keep interrupted logs as partials."""
    if not command:
        raise ValueError("Expected a command")
    if dest.exists():
        raise FileExistsError(dest)
    pids, gib = sample()
    check(pids, None, gib)
    pending = dest.with_name(dest.name + ".partial")
    with pending.open("x") as stream:
        proc = subprocess.Popen(command, stdout=stream, start_new_session=True)
        try:
            while proc.poll() is None:
                pids, gib = sample()
                if proc.poll() is not None:
                    break
                check(pids, proc.pid, gib)
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    continue
            if proc.wait() != 0:
                raise RuntimeError(f"Job exited with status {proc.returncode}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    os.link(pending, dest)
    pending.unlink()


def check_digests(folder, runs):
    for name, record in runs.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Invalid results path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")


def check_scores(track, row, base):
    items = row["items"]
    if track == "index":
        if any(not 0 <= i["hits"] <= i["fields"] for i in items):
            raise ValueError("Invalid field counts")
        timely = sum(i["hits"] == i["fields"] and i["ms"] <= 1000 for i in items)
        if timely != row["correct_by_1s"]:
            raise ValueError("Inconsistent deadline count")
        return
    if row["n"] != base["n"] or row["consensus_cohort"] != base["consensus_cohort"]:
        raise ValueError("Different workflow cohort")
    for key, count in row["n"].items():
        hits = [v for i in items for v in i["matches"][key]]
        if len(hits) != count or not math.isclose(
            sum(hits) / count, row["metrics"][key]
        ):
            raise ValueError("Inconsistent workflow score")


def read_rows(lines, model, track):
    rows = [json.loads(line) for line in lines]
    ref = REFERENCE / "clef-evals" / f"{model}-{track}.jsonl"
    expected = [json.loads(line) for line in ref.read_text().splitlines()]
    key = "catalog_id" if track == "index" else "workflow"
    for row, base in zip(rows, expected, strict=True):
        items = row["items"]
        if row["model"] != model or row[key] != base[key] or row["cases"] != len(items):
            raise ValueError("Wrong model, task or case count")
        if [i["sha256"] for i in items] != [i["sha256"] for i in base["items"]]:
            raise ValueError("Case IDs or order changed")
        check_scores(track, row, base)
        times = [i["ms"] for i in items]
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError("Invalid latency")
        if latency(times) != (row["p50_ms"], row["p95_ms"]):
            raise ValueError("Inconsistent latency summary")
    return rows


def verify(folder):
    audit = json.loads((REFERENCE / "isolation.json").read_text())
    check_digests(REFERENCE, audit["runs"])
    for model in ("nemotron", "jevstral"):
        runs = load(folder / f"{model}.csv", 231)
        ref = load(REFERENCE / f"{model}.csv", 231)
        for run in runs:
            for item, original in zip(run, ref[0], strict=True):
                if any(
                    item[k] != original[k] for k in ("tier", "kind", "gold", "options")
                ):
                    raise ValueError("Different JevBench questions or labels")
        hits = sum(int(r["correct"]) for r in runs[0])
        times = [
            statistics.median(float(i["ms"]) for i in group)
            for group in zip(*runs, strict=True)
        ]
        print(
            model,
            f"{hits}/231",
            "median/p95 ms",
            latency(times),
            "correct by 1s %",
            user_metrics(runs)[1],
        )
    for model in ("intern", "nemotron"):

        def read(track, model=model):
            path = folder / "clef-evals" / f"{model}-{track}.jsonl"
            return read_rows(path.read_text().splitlines(), model, track)

        cases = [i for row in read("index") for i in row["items"]]
        hits = [i for i in cases if i["fields"] == i["hits"]]
        print(
            model,
            f"{len(hits)}/408",
            "median/p95 ms",
            latency([i["ms"] for i in cases]),
            "correct by 1s",
            sum(i["ms"] <= 1000 for i in hits),
        )
        for row in read("workflows"):
            print(model, row["workflow"], "median ms", row["p50_ms"], row["metrics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "verify"])
    parser.add_argument("path", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.path)
    else:
        launch(args.path, args.command)
