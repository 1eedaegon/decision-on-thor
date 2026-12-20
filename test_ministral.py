import sys
from types import SimpleNamespace as NS

import pytest
import torch

import bench
import ministral

ITEM = {"state": "a", "question": {"type": "noul"}, "labels": ["no", "yes"]}


def test_jevstral_preserves_labels():
    class Encoder:
        def rows(self, record, limits):
            return [NS(ids=[1, 2, 3])]

    model = NS(predict_scores=lambda rows: [torch.tensor([1.0, 2.0])])

    def record(state, questions):
        assert questions == {"answer": ITEM["question"]}
        return NS(questions=[NS(keys=("false", "true"), qtype="noul")])

    probs, n = ministral.jevs_predict(NS(encoder=Encoder(), model=model), record, None, ITEM)
    assert n == 3 and probs["yes"] > probs["no"]

    def choice(**kwargs):
        return NS(questions=[NS(keys=("x", "y"), qtype="choice")])

    assert list(
        ministral.jevs_predict(NS(encoder=Encoder(), model=model), choice, None, ITEM)[0]
    ) == ["x", "y"]


def test_nemotron_decisions(monkeypatch, tmp_path):
    monkeypatch.setenv("EXTRA_DIR", str(tmp_path))

    def answer(state, questions):
        assert state == "a"
        q = questions["answer"]
        result = {"noul": 0.75} if q["type"] == "noul" else {"probabilities": {"a": 0.6, "b": 0.4}}
        return {"answers": {"answer": result}, "usage": {"input_tokens": 42}}

    api = NS(
        __file__=str(tmp_path / "nemo/modeling_nemotron_decision.py"), NemotronForDecision=None
    )
    monkeypatch.setitem(sys.modules, "nemo", NS(modeling_nemotron_decision=api))
    monkeypatch.setattr(ministral, "load_cuda", lambda *a: NS(system_one=answer))
    predict = ministral.nemotron()
    assert predict(ITEM) == ({"no": 0.25, "yes": 0.75}, 42)
    assert predict({**ITEM, "question": {"type": "choice"}}) == ({"a": 0.6, "b": 0.4}, 42)
    monkeypatch.setenv("EXTRA_DIR", str(tmp_path / "other"))
    with pytest.raises(ValueError):
        ministral.nemotron()
    assert set(bench.MINISTRAL) <= set(bench.TEXT)


def test_jevstral_uses_published_fast_path(monkeypatch, tmp_path):
    monkeypatch.setenv("EXTRA_DIR", str(tmp_path))

    def predictor(folder, path, cache):
        assert folder == tmp_path / "jevs/stage4/final"
        assert path == "bf16-merged" and not cache
        return "engine"

    monkeypatch.setitem(sys.modules, "jevstral.encode", NS(SERVE="limits"))
    monkeypatch.setitem(sys.modules, "jevstral.inference", NS(Predictor=predictor))
    monkeypatch.setitem(sys.modules, "jevstral.records", NS(to_request="record"))
    monkeypatch.setattr(ministral, "jevs_predict", lambda *args: args)
    assert ministral.jevstral()(ITEM) == ("engine", "record", "limits", ITEM)
