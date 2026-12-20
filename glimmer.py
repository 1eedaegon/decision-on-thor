"""Use the two released text decision heads on the Muse Glimmer 1.5 backbone."""

import json
import os
from pathlib import Path

from adapters import options_for
from local_checkpoint import load_cuda


def muse():
    import decision_head
    import muse_decision as api
    from transformers import MuseGlimmerForConditionalGeneration

    root = Path(os.environ["EXTRA_DIR"]).resolve()
    folder = root / "novyn"
    if any(Path(mod.__file__).resolve().parent != folder for mod in (api, decision_head)):
        raise ValueError("Use the pinned Muse decision modules in a fresh process")
    tok = api.load_tokenizer(root / "meta")
    model = load_cuda(MuseGlimmerForConditionalGeneration, root / "meta", stage_cpu=True)
    head, slots = api.load_head(model, folder)
    model.lm_head = head

    def predict(item):
        row = api.encode_request(item, tok, slots)
        logits = api.forward_logits(model, row).cpu()
        return api.decode_logits(logits, item)["probabilities"], len(row["input_ids"])

    return predict


def prompts(item, bos):
    row = options_for(item)
    state = row["state"]
    if not isinstance(state, str):
        state = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    prefix = f"{bos}Request: {state}\n{row['question']}\nChoice: "
    return [prefix + option for option in row["options"]]


def rank(model, tokenizer, item, device):
    batch = tokenizer(
        prompts(item, tokenizer.bos_token),
        padding=True,
        add_special_tokens=False,
        truncation=False,
        return_tensors="pt",
    )
    inputs = {k: batch[k][None].to(device) for k in ("input_ids", "attention_mask")}
    scores = model(**inputs)[0].float().tolist()
    return dict(zip(item["labels"], scores, strict=True)), batch["input_ids"].numel()


def mgraz():
    import modeling_decisions as api
    import torch
    from transformers import AutoTokenizer

    folder = Path(os.environ["EXTRA_DIR"]).resolve() / "mgraz"
    if Path(api.__file__).resolve().parent != folder:
        raise ValueError("Use the pinned mgraz model implementation")
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    model = load_cuda(api.MuseGlimmerForDecisions, folder, stage_cpu=True)
    if model.decision_head.weight.dtype != torch.float32:
        raise ValueError("Expected FP32 decision head")
    return lambda item: rank(model, tokenizer, item, "cuda:0")
