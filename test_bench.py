import pytest

import bench as b
import report


def test_validates_probabilities_and_ties():
    assert b.choose(["b", "a"], {"b": 0.5, "a": 0.5}) == "a"
    for p in [{"a": 1}, {"a": 0.2, "b": 0.2}, {"a": float("nan"), "b": 0}, {"a": 2, "b": -1}]:
        with pytest.raises(ValueError):
            b.choose(["a", "b"], p)


def test_schedule():
    assert b.order(231, 0) == b.order(231, 0) != b.order(231, 1)
    assert sorted(b.order(231, 2)) == list(range(231))


def test_filter():
    row = {
        "id": "x",
        "question": {"type": "choice", "criteria": {"b": "B", "a": "A"}},
        "state": {},
        "labels": ["a", "b"],
        "expected": "b",
    }
    clean = b.clean(row)
    assert "expected" not in clean
    assert list(clean["question"]["criteria"]) == row["labels"]
    assert list(row["question"]["criteria"]) == ["b", "a"]


def test_rejects_incomplete_or_reordered():
    rows = [
        {
            "item": i + 1,
            "run": r + 1,
            "correct": 1,
            "ms": 5,
            "tokens": 7,
            "pick": 1,
            "gold": 1,
            "options": 2,
        }
        for r in range(3)
        for i in b.order(2, r)
    ]
    assert report.validate(rows, 2) == rows
    for bad in [rows[1:], rows + rows, rows[::-1], [{**rows[0], "ms": "nan"}] + rows[1:]]:
        with pytest.raises(ValueError):
            report.validate(bad, 2)


def test_ple_order(tmp_path):
    import torch
    from safetensors.torch import save_file

    from qwen_loader import PLE, pack

    names = [PLE + ".shard_" + str(i) + ".weight" for i in range(128)]
    weights = {key: torch.tensor([[i]], dtype=torch.bfloat16) for i, key in enumerate(names)}
    save_file(weights, tmp_path / "piece")
    index = {key: "piece" for key in reversed(names)}
    pack(tmp_path, index, tmp_path / "result", (128, 1))
    actual = torch.from_file(str(tmp_path / "result"), size=128, dtype=torch.bfloat16)
    assert actual.tolist() == list(range(128))
    with pytest.raises(ValueError):
        pack(tmp_path, index, tmp_path / "bad", (129, 1))


def test_image_projection():
    import torch

    from adapters import patch_projection

    conv = torch.nn.Conv3d(3, 4, (2, 4, 4), stride=(2, 4, 4))
    value = torch.randn(5, 3, 2, 4, 4)
    torch.testing.assert_close(conv(value), patch_projection(conv)(value))
    with pytest.raises(ValueError):
        patch_projection(conv)(torch.randn(5, 3, 2, 8, 4))


def test_gpt_subset():
    assert len(b.TOO_LONG) == 37
    assert min(b.TOO_LONG) > 120 and max(b.TOO_LONG) == 231
    assert len([i for i in b.sequence("gpt2", 231, 1)]) == 194


def test_full_run_and_grader(tmp_path, monkeypatch, capsys):
    import json

    monkeypatch.chdir(tmp_path)
    for tier, count in [("easy", 48), ("original", 72), ("hard", 111)]:
        rows = [
            {
                "id": tier + str(i),
                "question": {"type": "choice", "criteria": {"a": "A", "b": "B"}},
                "state": {},
                "labels": ["a", "b"],
                "expected": "a",
            }
            for i in range(count)
        ]
        (tmp_path / (tier + ".jsonl")).write_text("".join(json.dumps(x) + "\n" for x in rows))
    calls = []

    def predict(item):
        assert "expected" not in item
        return {"a": 0.8, "b": 0.2}, 10

    for name in ("q4", "jez"):
        b.measure(
            name, b.dataset(name), predict, lambda: calls.append(1), tmp_path / (name + ".csv")
        )
    assert len(calls) == (231 * 3 + 3) * 2 * 2
    report.compare(tmp_path, ("q4", "jez"), 231)
    assert "hits [231, 231, 231]" in capsys.readouterr().out


def test_photo_never_discloses_gold(tmp_path, monkeypatch):
    import hashlib
    import json

    from adapters import request

    monkeypatch.chdir(tmp_path)
    (tmp_path / "images").mkdir()
    path = tmp_path / "images/t.jpg"
    path.write_bytes(b"sample")
    data = {
        "family": "coco",
        "image": "images/t.jpg",
        "id": "t",
        "kind": "large",
        "instructions": "mug",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "gold": {"left": 0.2, "right": 0.8},
    }
    (tmp_path / "box.jsonl").write_text(json.dumps(data))
    _, _, visible, gold = next(b.photos(True))
    _, _, hidden, _ = next(b.photos(False))
    assert gold == "right"
    assert request(visible) == dict(request(hidden), images=["images/t.jpg"])
    assert hidden["state"] == {"target": "mug"}
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        next(b.photos(True))


def test_subset_scoring(tmp_path, capsys):
    item = {"labels": ["a", "b"]}
    data = [("easy", "choice", item, "a")] * 231
    for name in ("q4", "gpt2"):
        b.measure(
            name,
            data,
            lambda _: ({"a": 0.6, "b": 0.4}, 1),
            lambda: None,
            tmp_path / (name + ".csv"),
        )
    report.compare(tmp_path, ("q4", "gpt2"), 231, shared=True)
    assert capsys.readouterr().out.count("hits [194, 194, 194]") == 2
    assert report.latency(list(range(1, 21))) == (10.5, 19)


def test_main_offline(monkeypatch, tmp_path):
    import sys
    import types

    import torch

    import adapters

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="fixture"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(adapters, "kev", lambda: lambda _: ({"a": 0.55, "b": 0.45}, 2))
    monkeypatch.setattr(b, "verify_inputs", lambda _: None)
    monkeypatch.setattr(
        b, "dataset", lambda _: [("hard", "choice", {"labels": ["a", "b"]}, "b")] * 231
    )
    b.main("kev", tmp_path)
    assert len(report.load(tmp_path / "kev.csv", 231)[0]) == 231
    with pytest.raises(FileExistsError):
        b.main("kev", tmp_path)
    with pytest.raises(ValueError):
        b.main("unknown", tmp_path)


def test_text_order_against_release(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "easy.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        b.verify_inputs("kev")


def test_gpt_subset_matches_lengths():
    import adapters

    adapters.verify_lengths([1025 if i in b.TOO_LONG else 1024 for i in range(1, 232)])
    with pytest.raises(ValueError):
        adapters.verify_lengths([1024] * 231)
