"""Ministral 3 derivatives. Neither checkpoint uses Mistral 5 Flash."""

import os
from pathlib import Path

from adapters import request
from local_checkpoint import load_cuda


def jevs_predict(engine, to_request, limits, item):
    record = to_request(**request(item))
    (question,) = record.questions
    rows = engine.encoder.rows(record, limits)
    (scores,) = engine.model.predict_scores(rows)
    keys = ("no", "yes") if question.qtype == "noul" else question.keys
    return dict(zip(keys, scores.softmax(-1).tolist(), strict=True)), len(rows[0].ids)


def jevstral():
    from jevstral.encode import SERVE
    from jevstral.inference import Predictor
    from jevstral.records import to_request

    engine = Predictor(
        Path(os.environ["EXTRA_DIR"]) / "jevs/stage4/final", path="bf16-merged", cache=False
    )
    return lambda item: jevs_predict(engine, to_request, SERVE, item)


def load_nemotron():
    from nemo import modeling_nemotron_decision as api

    folder = Path(os.environ["EXTRA_DIR"]).resolve() / "nemo"
    if Path(api.__file__).resolve().parent != folder:
        raise ValueError("Use the pinned NVIDIA decision implementation")
    return load_cuda(api.NemotronForDecision, folder)


def nemotron():
    model = load_nemotron()

    def predict(item):
        out = model.system_one(**request(item))
        answer = out["answers"]["answer"]
        if "noul" in answer:
            prob = answer["noul"]
            return {"no": 1 - prob, "yes": prob}, out["usage"]["input_tokens"]
        return answer["probabilities"], out["usage"]["input_tokens"]

    return predict
