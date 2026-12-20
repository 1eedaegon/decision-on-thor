"""Exercise vendor API boundaries with tiny deterministic fixtures."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

import adapters

ITEM = {
    "id": "test",
    "labels": ["no", "yes"],
    "state": "s",
    "question": {"type": "noul", "instructions": "?", "criteria": {"false": "F", "true": "T"}},
}


def module(monkeypatch, name, **kwargs):
    monkeypatch.setitem(sys.modules, name, NS(**kwargs))


@pytest.mark.parametrize("name", ["phi", "gpt2"])
def test_luddite_render_and_length(monkeypatch, name):
    def score(model, tok, rows, **kwargs):
        assert rows == [{"state": "s", "question": "?", "options": ["F", "T"]}]
        assert kwargs["temperature"] == (1.1 if name == "phi" else 1.75)
        return [[0.2, 0.8]]

    import bench

    monkeypatch.setattr(bench, "dataset", lambda _: [(None, None, ITEM, None)] * 231)
    preflight = (
        [1025 if i in bench.TOO_LONG else 10 for i in range(1, 232)] if name == "gpt2" else []
    )
    lengths = iter([*preflight, 3, 8193])
    tok = NS(encode=lambda *a, **kw: range(next(lengths)))
    module(
        monkeypatch,
        "luddite_decisions.model",
        load=lambda path: (tok, NS(eval=lambda: None)),
        load_head=lambda *args: None,
        score=score,
    )
    module(monkeypatch, "luddite_decisions.format", render=lambda **kw: "input")
    predict = getattr(adapters, name)()
    assert predict(ITEM) == ({"no": 0.2, "yes": 0.8}, 3)
    with pytest.raises(ValueError):
        predict(ITEM)


def test_intern(monkeypatch):
    layer = NS(proj=torch.nn.Conv3d(1, 1, 1))
    model = NS(model=NS(visual=NS(patch_embed=layer)))
    output = {
        "answers": {"answer": {"probabilities": {"yes": 0.7, "no": 0.3}}},
        "usage": {"input_tokens": 23},
    }
    engine = NS(backend=NS(model=model), predict=lambda req: output)
    module(monkeypatch, "intern.inference", DecisionEngine=lambda **kw: engine)
    assert adapters.intern()(ITEM) == ({"yes": 0.7, "no": 0.3}, 23)


def test_jez(monkeypatch):
    responses = iter([{"noul": 0.75}, {"probabilities": {"yes": 0.75, "no": 0.25}}])
    decider = NS(decide=lambda r: NS(answers={"answer": next(responses)}, input_tokens=12))
    module(monkeypatch, "jez.engine.torch_backend", TorchBackend=lambda *a, **kw: None)
    module(monkeypatch, "jez.decider", Decider=lambda *a: decider)
    module(monkeypatch, "jez.calibration", Calibration=NS(load=lambda p: None))
    module(monkeypatch, "jez.schema", validate_request=lambda r: r)
    predict = adapters.jez()
    assert predict(ITEM) == predict(ITEM) == ({"yes": 0.75, "no": 0.25}, 12)


def test_kev(monkeypatch):
    model = NS(probs=lambda enc: torch.tensor([[0.25, 0.75]]))
    ck = NS(load=lambda *a: (None, model))
    module(
        monkeypatch, "kev.api", SystemOneRequest=dict, to_record=lambda r: (r, [{"type": "noul"}])
    )
    module(monkeypatch, "kev.checkpoint", Checkpoint=lambda *a: ck, LoadOptions=dict)
    module(monkeypatch, "kev.model", admit=lambda *a: {"ids": [1, 2]})
    assert adapters.kev()(ITEM) == ({"yes": 0.75, "no": 0.25}, 2)


def test_qwen_checkpoint_and_head(monkeypatch, tmp_path):
    import json

    from safetensors.torch import save_file

    import qwen_loader as q

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(2, 3, bias=False)
            self.register_buffer("count", torch.tensor(1), persistent=False)

        def forward(self, input_ids, **kw):
            return NS(logits=self.lm_head(torch.ones((1, 1, 2))))

    model = Tiny()
    table = torch.empty((128, 2), dtype=torch.bfloat16)
    weight = torch.arange(6).reshape(3, 2).bfloat16()
    monkeypatch.setattr(model, "get_parameter", lambda _: table)

    def place(model, name, device, value, **kw):
        if name == "lm_head.weight":
            model.lm_head.weight = torch.nn.Parameter(value, requires_grad=False)

    base, head = tmp_path / "base", tmp_path / "novyn"
    base.mkdir()
    head.mkdir()
    index = {f"{q.PLE}.shard_{i}.weight": "skip" for i in range(128)}
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {**index, "lm_head.weight": "piece"}})
    )
    (tmp_path / "ple.bin").write_bytes(bytes(512))
    save_file({"lm_head.weight": weight}, base / "piece")
    save_file({"weight": weight.float()}, head / "head-fp32.safetensors")
    (head / "slot-map.json").write_text(json.dumps({"slots": [{"token_id": i} for i in range(3)]}))
    module(monkeypatch, "accelerate.utils", set_module_tensor_to_device=place)
    q.load_weights(model, base, tmp_path / "ple.bin")
    monkeypatch.setenv("QWEN_DIR", str(tmp_path))
    monkeypatch.setattr(q, "build", lambda *a: model)
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda x, **kw: tensor(x))
    module(
        monkeypatch,
        "qwen4_decision",
        verify_files=lambda p: None,
        encode_request=lambda *a: {"input_ids": [1, 2, 3]},
        decode_logits=lambda z, row: {"probabilities": {"no": 0.2, "yes": 0.8}},
    )

    class Head(torch.nn.Linear):
        def to(self, *args):
            return self

    module(
        monkeypatch,
        "decision_head",
        head_class=lambda: lambda w: Head(2, 3),
        tokenizer_from_local=lambda *a: None,
    )
    assert adapters.q4()(ITEM) == ({"no": 0.2, "yes": 0.8}, 3)
