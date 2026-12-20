"""Keep released decision heads, label maps and calibration intact."""

from pathlib import Path


def request(item):
    media = {"images": item["images"]} if "images" in item else {}
    return dict(state=item["state"], questions={"answer": item["question"]}, **media)


def kev():
    import torch
    from kev.api import SystemOneRequest, to_record
    from kev.checkpoint import Checkpoint, LoadOptions
    from kev.model import admit

    ck = Checkpoint(
        "hub/models--jaredpalmer--kev-4b/snapshots/6cfce5c2fa4b4bd64026336ab649c5ca78857d52"
    )
    tok, model = ck.load(
        "cuda", LoadOptions(dtype=torch.bfloat16, attn="sdpa", fused=False, cuda_graphs=False)
    )

    def predict(item):
        rec, meta = to_record(SystemOneRequest(**request(item)))
        enc = admit(model, tok, rec)
        scores = model.probs(enc)[0].float().tolist()
        keys = ["no", "yes"] if meta[0]["type"] == "noul" else meta[0]["keys"]
        return dict(zip(keys, scores, strict=True)), len(enc["ids"])

    return predict


def patch_projection(conv):
    """One 3-D kernel per input patch, with no overlap or padding."""
    import torch

    class Project(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = conv.weight
            self.bias = conv.bias

        def forward(self, x):
            if x.shape[1:] != self.weight.shape[1:]:
                raise ValueError("Expected one complete patch")
            y = torch.nn.functional.linear(x.flatten(1), self.weight.flatten(1), self.bias)
            return y[:, :, None, None, None]

    if (
        conv.groups != 1
        or conv.padding != (0, 0, 0)
        or conv.dilation != (1, 1, 1)
        or conv.stride != conv.kernel_size
    ):
        raise ValueError("Unexpected patch projection")
    return Project()


def intern():
    from intern.inference import DecisionEngine

    engine = DecisionEngine(checkpoint="intern")
    patch = engine.backend.model.model.visual.patch_embed
    patch.proj = patch_projection(patch.proj)

    def predict(item):
        out = engine.predict(request(item))
        return out["answers"]["answer"]["probabilities"], out["usage"]["input_tokens"]

    return predict


def phi():
    return luddite("phi", 8192, 1.1)


def gpt2():
    return luddite("gpt2", 1024, 1.75)


def verify_lengths(lengths):
    from bench import TOO_LONG

    if len(lengths) != 231 or {i for i, n in enumerate(lengths, 1) if n > 1024} != TOO_LONG:
        raise ValueError("GPT-2 tokenizer does not match the published subset")


def options_for(item):
    q, labels = item["question"], item["labels"]
    keys = ["false", "true"] if q["type"] == "noul" else labels
    c = q["criteria"]
    options = c if q["type"] == "score" else [c[k] for k in keys]
    return {"state": item["state"], "question": q["instructions"], "options": options}


def luddite(path, limit, temperature):
    from luddite_decisions.format import render
    from luddite_decisions.model import load, load_head, score

    tok, model = load(path)
    head = load_head(path, model)
    model.eval()

    def length(row):
        return len(tok.encode(render(**row), add_special_tokens=True))

    if path == "gpt2":
        from bench import dataset

        verify_lengths([length(options_for(item)) for _, _, item, _ in dataset(path)])

    def predict(item):
        labels = item["labels"]
        row = options_for(item)
        count = length(row)
        if count > limit:
            raise ValueError("Prompt too long")
        scores = score(model, tok, [row], max_len=limit, temperature=temperature, head=head)[0]
        return dict(zip(labels, scores, strict=True)), count

    return predict


def jez():
    from jez.calibration import Calibration
    from jez.decider import Decider
    from jez.engine.torch_backend import TorchBackend
    from jez.schema import validate_request

    name = "jez-large-1.0.0"
    backend = TorchBackend("./jez", device="cuda", attn_implementation="sdpa", share_state=False)
    decider = Decider(backend, name, Calibration.load("jez/calibration.json"))

    def predict(item):
        ans = decider.decide(validate_request({**request(item), "model": name}))
        result = ans.answers["answer"]
        if "noul" in result:
            return {"no": 1 - result["noul"], "yes": result["noul"]}, ans.input_tokens
        return result["probabilities"], ans.input_tokens

    return predict


def q4():
    import os

    from qwen_loader import load

    return load(Path(os.environ["QWEN_DIR"]))
