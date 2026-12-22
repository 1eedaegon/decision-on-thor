"""Prepare the pinned image inputs. Only request() builds the model-facing schema."""

import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from io import BytesIO
from pathlib import Path

SOURCES = Path(__file__).parent / "results/vision-sources.json"
BINS = 32
MAX_SIDE = 896
COUNTS = {
    "mm": 1500,
    "mm_blind": 1500,
    "real_mc": 438,
    "real_menu": 327,
    "screen": 1272,
}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def verify(folder):
    for source in json.loads(SOURCES.read_text()):
        for name, info in source["files"].items():
            path = folder / Path(source["dataset"]).name / Path(name).name
            if (
                not path.resolve().is_relative_to(folder.resolve())
                or path.stat().st_size != info["bytes"]
            ):
                raise ValueError(f"Unexpected input {name}")
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                    raise ValueError(f"Wrong checksum for {name}")


def image_path(out, row):
    key = row["image"]
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid image digest")
    path = out / (key + ".png")
    if path.is_symlink():
        raise ValueError("Unexpected image symlink")
    return path


def save_image(out, raw):
    from PIL import Image

    with Image.open(BytesIO(raw)) as im:
        original = list(im.size)
        rgb = im.convert("RGB")
    rgb.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    encoded = BytesIO()
    rgb.save(encoded, format="PNG", compress_level=1)
    payload = encoded.getvalue()
    item = {"size": original, "image": digest(payload)}
    with image_path(out, item).open("wb") as f:
        f.write(payload)
    return item


def direct(text, words):
    q = text.lower().split("please answer")[0].strip()
    if "text on" in q:
        return (
            tuple(dict.fromkeys([*words[:30], "unreadable"]))
            if words
            else ("unreadable", "no text")
        )
    if "speed limit" in q:
        return tuple(map(str, range(5, 101, 5)))
    if "how many" in q or "number of" in q:
        return tuple(map(str, range(21)))
    if "color" in q:
        return (
            "black",
            "white",
            "gray",
            "red",
            "orange",
            "yellow",
            "green",
            "blue",
            "purple",
            "brown",
            "pink",
        )
    if "uphill" in q:
        return ("uphill", "downhill", "flat")
    if "left" in q and "right" in q and " or " in q:
        return ("left", "right", "straight") if "straight" in q else ("left", "right")
    if q.startswith("which "):
        a, b = q.rsplit(", ", 1)[1].rstrip("?").split(" or ")
        return tuple(
            s.removeprefix("the ").removesuffix(" car").removesuffix(" truck")
            for s in (a, b)
        )
    return ("no", "yes")


def options(row):
    if row["task"] == "real_menu":
        return direct(row["text"], row.get("ocr", []))
    if row["task"] == "real_mc":
        letters = re.findall(r"(?m)^[ \t]*([A-D])(?:[.:]|(?=\s))", row["text"])
        if "".join(letters) not in ("AB", "ABC", "ABCD"):
            raise ValueError(f"Ambiguous option lettering at row {row.get('id')}")
        return tuple(letters)
    if row["task"] in ("mm", "mm_blind"):
        text = row["text"]
        if "(C)" in text and "(D)" not in text and "D:" not in text:
            return tuple("ABC")
        return tuple("ABCD")
    raise ValueError("Unknown task")


def choice(instructions, criteria):
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def request(row):
    if row["task"] == "screen":

        def axis(direction):
            labels = {str(i): f"{100 * (i + 0.5) / BINS:.1f}%" for i in range(BINS)}
            return choice(
                f"Where is the center of the target, as a percentage from the {direction}?",
                labels,
            )

        return {
            "state": {"target": row["text"]},
            "questions": {"x": axis("left edge"), "y": axis("top edge")},
        }
    labels = options(row)
    prompt = row["text"].split("Please answer directly")[0].strip()
    return {
        "state": {"question": prompt},
        "questions": {
            "answer": choice(
                "Select the best answer to the question.", {v: v for v in labels}
            )
        },
    }


def grade(row, picks):
    if row["task"] != "screen":
        labels = [x.casefold() for x in options(row)]
        return labels[picks[0]] == row["gold"], row["gold"] in labels
    x, y, w, h = row["box"]

    def axis(lo, extent, dim, pick):
        if not (0 <= lo < dim and extent > 0 and 0 <= pick < BINS):
            raise ValueError("Bad screen coordinate")

        def hit(i):
            return lo <= (i + 0.5) * dim / BINS <= min(dim, lo + extent)

        return hit(pick), any(hit(i) for i in range(BINS))

    a, b = axis(x, w, row["size"][0], picks[0])
    c, d = axis(y, h, row["size"][1], picks[1])
    return a and c, b and d


def questions(folder, out):
    import pyarrow.parquet as pq

    for source in ("MMStar", "RealworldQA"):
        number = 0
        for path in sorted((folder / source).glob("*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(32):
                for item in batch.to_pylist():
                    number += 1
                    text = item["question"]
                    kind = "real_mc" if "only the letter" in text else "real_menu"
                    task = "mm" if source == "MMStar" else kind
                    image = item["image"] if task == "mm" else item["image"]["bytes"]
                    info = save_image(out, image)
                    row = {
                        **info,
                        "id": number,
                        "task": task,
                        "group": item.get("category", task),
                        "text": text,
                        "gold": item["answer"].casefold(),
                    }
                    if task == "real_menu" and "text on" in text.lower():
                        row = {**row, "ocr": read_sign(image_path(out, row))}
                    yield row


def read_sign(path):
    output = subprocess.check_output(
        ["tesseract", str(path), "stdout", "-l", "eng", "--psm", "11"],
        text=True,
        timeout=45,
    )
    return sorted(
        set(re.findall("[a-z]{2,}", output.lower())) - {"unreadable", "no text"}
    )


def screens(folder, out):
    base = folder / "ScreenSpot-v2"
    with zipfile.ZipFile(base / "screenspotv2_image.zip") as z:
        for group in ("mobile", "desktop", "web"):
            rows = json.loads((base / f"screenspot_{group}_v2.json").read_text())
            for i, r in enumerate(rows, 1):
                info = save_image(
                    out, z.read("screenspotv2_image/" + r["img_filename"])
                )
                yield {
                    **info,
                    "id": i,
                    "task": "screen",
                    "group": group,
                    "text": r["instruction"],
                    "kind": r["data_type"],
                    "box": r["bbox"],
                }


def prepare(folder, out):
    verify(folder)
    out.mkdir(mode=0o700)
    rows = [*questions(folder, out), *screens(folder, out)]
    for task, n in COUNTS.items():
        subset = [r for r in rows if r["task"] == task.removesuffix("_blind")]
        if len(subset) != n:
            raise ValueError("Incomplete input")
        with (out / f"{task}.jsonl").open("x") as f:
            for item in subset:
                row = {**item, "task": task}
                body = request(row)
                if any(
                    not 2 <= len(q["criteria"]) <= 62
                    for q in body["questions"].values()
                ):
                    raise ValueError("Option count outside supported range")
                grade(row, [0, 0])
                print(json.dumps(row, ensure_ascii=False), file=f)
        print(task, len(subset), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    prepare(a.source, a.output)
