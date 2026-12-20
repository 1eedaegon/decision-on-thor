from types import SimpleNamespace as NS

import pytest
import torch

import bench
import clef_adapter as clef
import report


def test_native_label_map_and_media(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (8, 8)).save("input.jpg")
    item = {
        "state": "hello",
        "question": {"type": "noul"},
        "labels": ["no", "yes"],
        "images": ["input.jpg"],
    }
    request = clef.prepare(item)
    assert request["images"][0].size == (8, 8)
    assert "images" not in clef.prepare({"state": "a", "question": {}})
    ids = ("true", "false")
    result = clef.decode(ids, torch.tensor([0.0, 0.0]), "noul")
    assert result == {"yes": 0.5, "no": 0.5}
    assert clef.decode(ids, torch.tensor([0.0, 0.0]), "choice") == {"true": 0.5, "false": 0.5}
    with pytest.raises(ValueError):
        clef.decode(ids, torch.zeros(3), "choice")


def test_prediction_requires_complete_input():
    item = {"state": "a", "question": {"type": "choice"}}
    encoded = NS(input_ids=[1, 2], questions=[NS(option_ids=["b", "a"])], media=None)
    processor = NS(tokenizer=NS(pad_token_id=0))

    def predict(batch):
        return [[torch.tensor([0.0, 1.0])]]

    api = NS(encode_record=lambda *a, **kw: encoded, collate_records=lambda *a: "batch")
    probs, count = clef.predictor(predict, processor, api)(item)
    assert count == 2 and probs["a"] > probs["b"]
    oversized = NS(encode_record=lambda *a, **kw: NS(input_ids=range(16384)))
    with pytest.raises(ValueError):
        clef.predictor(predict, processor, oversized)(item)


def test_condition_selection():
    assert bench.workloads("clef_all") == ("clef", "clef_photo", "clef_blind")
    assert bench.workloads("photo") == ("photo",)
    assert bench.workloads("clef_blind") == ("clef_blind",)
    with pytest.raises(ValueError):
        bench.workloads("unknown")


def test_user_metrics_count_wrong_and_late():
    rows = [
        {"ms": 250, "correct": 1},
        {"ms": 1000, "correct": 1},
        {"ms": 1, "correct": 0},
        {"ms": 1001, "correct": 1},
    ]
    assert report.user_metrics([rows] * 3) == (25.0, 50.0, 750.67)
    assert report.user_metrics([[{"ms": 250, "correct": 0}]]) == (0.0, 0.0, None)


def test_load_pinned_clef(monkeypatch, tmp_path):
    import json
    import sys

    import qwen_loader

    class FakeModel(torch.nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.head = head

    class FakeHead(torch.nn.Module):
        def to(self, **kwargs):
            assert kwargs == {"device": "cuda:0", "dtype": torch.bfloat16}
            return self

    folder = tmp_path / "clef"
    folder.mkdir()
    monkeypatch.setenv("CLEF_DIR", str(folder))
    module = NS(
        __file__=str(folder / "joint_schema_model.py"),
        JointSchemaHead=lambda **options: FakeHead(),
        ClefModel=FakeModel,
    )
    monkeypatch.setitem(sys.modules, "joint_schema_model", module)
    tokenizer = NS(pad_token_id=None, eos_token="end")
    processor = NS(tokenizer=tokenizer)
    factory = NS(from_pretrained=lambda *a, **kw: processor)
    monkeypatch.setitem(sys.modules, "transformers", NS(AutoProcessor=factory))
    import safetensors.torch

    monkeypatch.setattr(safetensors.torch, "load_file", lambda _: {})
    patch = NS(proj=torch.nn.Conv3d(1, 2, (2, 2, 2), stride=(2, 2, 2)))
    model = NS(config=NS(text_config=NS(hidden_size=2)), model=NS(visual=NS(patch_embed=patch)))
    monkeypatch.setattr(qwen_loader, "build", lambda *a: model)
    config = folder / "joint_head_config.json"
    config.write_text(json.dumps({"hidden_size": 2}))
    predict, visual, native = clef.load()
    assert callable(predict) and visual is patch and native is not patch.proj
    assert not model.config.use_cache and tokenizer.pad_token == "end"
    monkeypatch.setenv("CLEF_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        clef.load()


def test_clef_runs_three_conditions_once(tmp_path, monkeypatch):
    import sys

    calls = []
    monkeypatch.setitem(sys.modules, "transformers", NS(__version__="fixture"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(clef, "load", lambda: (calls.append("load"), None, None))
    monkeypatch.setattr(bench, "check_projection", lambda *a: calls.append("check"))
    monkeypatch.setattr(bench, "verify_inputs", lambda _: None)
    monkeypatch.setattr(bench, "dataset", lambda _: [])
    monkeypatch.setattr(bench, "measure", lambda task, *a: calls.append(task))
    bench.main("clef_all", tmp_path)
    assert calls == ["load", "clef", "clef_photo", "clef_blind", "check"]


def test_ple_cache_is_separate_and_never_overwritten(tmp_path, monkeypatch):
    import sys
    from contextlib import nullcontext

    import qwen_loader as loader

    monkeypatch.chdir(tmp_path)
    model = NS(get_parameter=lambda name: torch.empty(1))
    monkeypatch.setitem(sys.modules, "accelerate", NS(init_empty_weights=nullcontext))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        NS(
            Qwen4MoeForConditionalGeneration=lambda _: model,
            AutoConfig=NS(from_pretrained=lambda path: None),
        ),
    )
    monkeypatch.setattr(loader, "index_for", lambda _: {})
    monkeypatch.setattr(loader, "pack", lambda base, index, path, shape: path.write_text(str(base)))
    (tmp_path / "clef").mkdir()
    loader.prepare_cache(False)
    loader.prepare_cache(True)
    assert (tmp_path / "ple.bin").read_text() == "base"
    assert (tmp_path / "clef/ple.bin").read_text() == "clef"
    with pytest.raises(FileExistsError):
        loader.prepare_cache(True)


def test_projection_check_reports_changes_and_restores(capsys):
    import json

    patch = NS(proj="linear")
    data = [(None, None, {"labels": ["left", "right"]}, None)] * 200

    def predict(item):
        left = 0.75 if patch.proj == "native" else 0.25
        return {"left": left, "right": 1 - left}, 2

    bench.check_projection(data, predict, patch, "native")
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 8
    assert rows[-1] == {"item": 200, "native": 0, "linear": 1, "left_delta": 0.5}
    assert patch.proj == "linear"
