import json
from io import BytesIO

import pytest
from PIL import Image

import vision_bench as bench
import vision_data as data


def test_no_gold_or_box_in_model_input():
    sample = {
        "task": "screen",
        "text": "pick a control",
        "image": "a" * 64,
        "size": [320, 640],
        "box": [0, 0, 11, 21],
    }
    body = data.request(sample)
    assert set(body) == {"questions", "state"}
    assert list(body["questions"]) == ["x", "y"]
    assert body == data.request({**sample, "box": [33, 50, 70, 80]})
    assert data.grade(sample, [0, 0]) == (True, True)
    assert data.grade(sample, [1, 0]) == (False, True)
    assert data.grade({**sample, "box": [1, 1, 1, 1]}, [0, 0]) == (False, False)


def test_choices_from_instructions_only():
    item = {"task": "real_mc", "text": "Turn?\nA. left\nB right\nC. stop", "gold": "c"}
    assert list(data.request(item)["questions"]["answer"]["criteria"]) == [
        "A",
        "B",
        "C",
    ]
    assert data.request(item) == data.request({**item, "gold": "d"})
    assert data.grade(item, [2]) == (True, True)
    assert data.grade({**item, "gold": "d"}, [2]) == (False, False)
    assert data.direct("How many cars?", []) == tuple(map(str, range(21)))
    assert data.direct("Is it left or right?", []) == ("left", "right")
    assert data.direct("Is it wet?", []) == ("no", "yes")
    assert data.direct("What is the text on the road?", ["X"]) == ("X", "unreadable")
    with pytest.raises(ValueError):
        data.request({**item, "text": "bad"})


def test_serialize_and_validate(tmp_path):
    image = BytesIO()
    Image.new("RGB", (1200, 600)).save(image, format="PNG")
    item = data.save_image(tmp_path, image.getvalue())
    assert item["size"] == [1200, 600]
    with Image.open(data.image_path(tmp_path, item)) as im:
        assert im.size == (896, 448)
    with pytest.raises(ValueError):
        data.image_path(tmp_path, {"image": "../escape"})


def test_scoring_times_and_schema(tmp_path):
    item = {
        "task": "mm_blind",
        "text": "Question with options",
        "image": "0" * 64,
        "group": "math",
        "id": 42,
        "gold": "a",
    }

    def predict(body):
        assert "images" not in body
        return {"answer": "A"}, 99

    result = bench.observe(item, tmp_path, predict, lambda: None)
    assert result["correct"] and result["ms"] > 0 and result["tokens"] == 99
    assert not any(k in result for k in ("gold", "box", "text", "image"))
    assert (
        bench.summary([result, {**result, "correct": False, "ms": 4000}])["hits"] == 1
    )
    assert "Question" not in json.dumps(result)
    with pytest.raises(ValueError):
        bench.observe(item, tmp_path, lambda body: ({"answer": "Z"}, 33), lambda: None)


def test_tiny_archive_through_prepare_and_measure(tmp_path, monkeypatch):
    import zipfile

    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = BytesIO()
    Image.new("RGB", (256, 256)).save(raw, format="PNG")
    base = tmp_path / "input"
    mm, real, gui = [base / p for p in ("MMStar", "RealworldQA", "ScreenSpot-v2")]
    for folder in mm, real, gui:
        folder.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "image": [raw.getvalue()],
                "question": ["A: cat B: moon"],
                "answer": ["A"],
                "category": ["math"],
            }
        ),
        mm / "tiny.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "image": [{"bytes": raw.getvalue()}] * 2,
                "question": [
                    "which?\nA. cat\nB. moon\nPlease answer only the letter",
                    "Is it wet?",
                ],
                "answer": ["A", "No"],
            }
        ),
        real / "tiny.parquet",
    )
    for platform in ("mobile", "desktop", "web"):
        (gui / f"screenspot_{platform}_v2.json").write_text(
            json.dumps(
                [
                    {
                        "img_filename": "x.png",
                        "instruction": "press",
                        "bbox": [0, 0, 33, 33],
                        "data_type": "icon",
                    }
                ]
            )
        )
    with zipfile.ZipFile(gui / "screenspotv2_image.zip", "w") as z:
        z.writestr("screenspotv2_image/x.png", raw.getvalue())
    manifest = tmp_path / "manifest"
    manifest.write_text(
        json.dumps(
            [
                {
                    "dataset": p.name,
                    "files": {
                        f.name: {
                            "sha256": data.digest(f.read_bytes()),
                            "bytes": f.stat().st_size,
                        }
                        for f in p.iterdir()
                    },
                }
                for p in base.iterdir()
            ]
        )
    )
    monkeypatch.setattr(data, "SOURCES", manifest)
    for task in data.COUNTS:
        monkeypatch.setitem(data.COUNTS, task, 3 if task == "screen" else 1)
    out = tmp_path / "ready"
    data.prepare(base, out)

    def first(body):
        return {k: next(iter(q["criteria"])) for k, q in body["questions"].items()}, 32

    for task, n in data.COUNTS.items():
        dest = tmp_path / (task + ".out")
        bench.measure(task, out, dest, first, lambda: None)
        rows = [json.loads(line) for line in dest.read_text().splitlines()]
        assert bench.summary(rows)["hits"] == n
    (mm / "tiny.parquet").write_text("corrupted")
    with pytest.raises(ValueError):
        data.verify(base)


def test_direct_menus_and_invalid_data():
    assert data.direct("What is the speed limit?", [])[0] == "5"
    assert "green" in data.direct("What color?", [])
    assert "flat" in data.direct("Is it uphill?", [])
    assert data.direct("Which is closer, the bus or the sedan?", []) == ("bus", "sedan")
    with pytest.raises(ValueError):
        data.options({"task": "unknown"})
    with pytest.raises(ValueError):
        bench.summary([])


def test_clef_has_both_coordinates_and_image(tmp_path):
    from types import SimpleNamespace as Obj

    import numpy as np

    img = tmp_path / "a.png"
    Image.new("RGB", (64, 64)).save(img)
    encoded = Obj(
        input_ids=[1, 2],
        media={"pixel_values": object()},
        questions=[Obj(question_id=k, option_ids=["0", "1"]) for k in ("x", "y")],
    )
    api = Obj(encode_record=lambda *a, **kw: encoded, collate_records=lambda *a: None)
    model = lambda _: [[np.array([1, 0]), np.array([0, 1])]]
    predict = bench.clef_predictor(model, Obj(tokenizer=Obj(pad_token_id=0)), api)
    assert predict({"images": [str(img)]}) == ({"x": "0", "y": "1"}, 2)
    with pytest.raises(ValueError):
        predict({})


def test_intern_run_without_gpu(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace as Obj

    import torch

    import adapters

    patch = Obj(proj=object())
    engine = Obj(
        backend=Obj(model=Obj(model=Obj(visual=Obj(patch_embed=patch)))),
        predict=lambda body: {
            "answers": {"answer": {"choice": "B"}},
            "usage": {"input_tokens": 100},
        },
    )
    monkeypatch.setitem(
        sys.modules, "intern.inference", Obj(DecisionEngine=lambda checkpoint: engine)
    )
    monkeypatch.setattr(adapters, "patch_projection", lambda original: original)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(bench, "COUNTS", {"mm_blind": 1})
    row = {
        "task": "mm_blind",
        "id": 2,
        "group": "math",
        "image": "a" * 64,
        "gold": "b",
        "text": "pick one",
    }
    (tmp_path / "mm_blind.jsonl").write_text(json.dumps(row) + "\n")
    bench.run("intern", tmp_path, tmp_path / "out")
    assert json.loads((tmp_path / "out/mm_blind.jsonl").read_text())["correct"]


def test_tesseract_candidates_and_bounds(monkeypatch):
    monkeypatch.setattr(
        data.subprocess, "check_output", lambda *a, **kw: "east west EAST"
    )
    assert data.read_sign("test.png") == ["east", "west"]
    with pytest.raises(ValueError):
        data.grade({"task": "screen", "box": [2, 3, 4, 5], "size": [8, 9]}, [32, 1])
    with pytest.raises(ValueError):
        data.grade({"task": "screen", "box": [2, 3, -1, 5], "size": [8, 9]}, [0, 1])


def test_three_choice_mmstar_in_both_conditions():
    for task in ("mm", "mm_blind"):
        row = {"task": task, "text": "Choices:\n(A) A\n(B) B\n(C) C"}
        assert data.options(row) == ("A", "B", "C")
        assert data.options({**row, "text": row["text"] + "\n(D) D"}) == tuple("ABCD")
