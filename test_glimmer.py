import sys
from types import SimpleNamespace as NS

import pytest
import torch

import bench
import glimmer as models

ITEM = {
    "id": "t",
    "state": {"area": "북"},
    "question": {
        "instructions": "Open?",
        "type": "noul",
        "criteria": {"true": "go", "false": "stop"},
    },
    "labels": ["no", "yes"],
}


def test_all_full_length_models_registered():
    for key in ("muse", "mgraz"):
        assert key in bench.TEXT
        assert bench.workloads(key) == (key,)


def test_mgraz_choices_and_padding():
    assert models.prompts(ITEM, "B") == [
        'BRequest: {"area":"북"}\nOpen?\nChoice: stop',
        'BRequest: {"area":"북"}\nOpen?\nChoice: go',
    ]

    def tokenizer(rows, **kwargs):
        assert len(rows) == 2 and not kwargs["add_special_tokens"]
        return {
            "input_ids": torch.tensor([[4, 0], [5, 6]]),
            "attention_mask": torch.tensor([[1, 0], [1, 1]]),
        }

    tokenizer.bos_token = "B"

    def model(input_ids, attention_mask):
        assert input_ids.shape == attention_mask.shape == (1, 2, 2)
        return torch.tensor([[0.25, 0.75]])

    assert models.rank(model, tokenizer, ITEM, "cpu") == ({"no": 0.25, "yes": 0.75}, 4)
    assert models.prompts({**ITEM, "state": "abc"}, "B")[0].startswith("BRequest: abc\n")


def test_local_loader_rejects_partial_checkpoint(tmp_path):
    cls = NS(from_pretrained=lambda *args, **kwargs: (None, {"missing_keys": ["layer"]}))
    with pytest.raises(RuntimeError):
        models.load_cuda(cls, tmp_path)


def test_muse_uses_released_head(tmp_path, monkeypatch):
    monkeypatch.setenv("EXTRA_DIR", str(tmp_path))
    m = NS(
        __file__=str(tmp_path / "novyn/muse_decision.py"),
        load_tokenizer=lambda folder: 1,
        load_head=lambda model, folder: ("head", "slots"),
        encode_request=lambda row, tok, slots: {"input_ids": [1, 2]},
        forward_logits=lambda model, encoded: torch.tensor([1.0]),
        decode_logits=lambda scores, row: {"probabilities": {"yes": 1.0, "no": 0.0}},
    )
    monkeypatch.setitem(sys.modules, "muse_decision", m)
    monkeypatch.setitem(
        sys.modules, "decision_head", NS(__file__=str(tmp_path / "novyn/decision_head.py"))
    )
    monkeypatch.setitem(sys.modules, "transformers", NS(MuseGlimmerForConditionalGeneration=None))
    model = NS()
    monkeypatch.setattr(models, "load_cuda", lambda *args, **kwargs: model)
    assert models.muse()(ITEM) == ({"yes": 1.0, "no": 0.0}, 2)
    assert model.lm_head == "head"
    monkeypatch.setenv("EXTRA_DIR", str(tmp_path / "wrong"))
    with pytest.raises(ValueError):
        models.muse()


def test_mgraz_precision_and_module_origin(tmp_path, monkeypatch):
    monkeypatch.setenv("EXTRA_DIR", str(tmp_path))
    api = NS(__file__=str(tmp_path / "mgraz/modeling_decisions.py"), MuseGlimmerForDecisions=None)
    monkeypatch.setitem(sys.modules, "modeling_decisions", api)
    monkeypatch.setitem(
        sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=lambda *a, **kw: 1))
    )

    def fake(weight):
        monkeypatch.setattr(
            models, "load_cuda", lambda *args, **kwargs: NS(decision_head=NS(weight=weight))
        )

    fake(torch.tensor([1.0]))
    assert callable(models.mgraz())
    fake(torch.tensor([1.0], dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        models.mgraz()
    monkeypatch.setenv("EXTRA_DIR", str(tmp_path / "other"))
    with pytest.raises(ValueError):
        models.mgraz()


def test_load_cuda_validates_placement(tmp_path):
    class MockModel:
        def __init__(self, device):
            self.device = device

        def parameters(self):
            return [NS(device=NS(type=self.device))]

        def eval(self):
            return self

        def requires_grad_(self, value):
            assert not value
            return self

    def factory(device):
        return NS(from_pretrained=lambda *args, **kwargs: (MockModel(device), {}))

    with pytest.raises(RuntimeError):
        models.load_cuda(factory("cpu"), tmp_path)
    assert models.load_cuda(factory("cuda"), tmp_path).device == "cuda"


def test_cpu_staging_keeps_gpu_out_of_initial_load(tmp_path):
    calls = []

    def move(device):
        calls.append(device)
        return NS(parameters=list, eval=lambda: NS(requires_grad_=lambda flag: "model"))

    def load(*args, **kwargs):
        assert kwargs.get("device_map") is None
        return NS(to=move), {}

    assert models.load_cuda(NS(from_pretrained=load), tmp_path, stage_cpu=True) == "model"
    assert calls == ["cuda:0"]
