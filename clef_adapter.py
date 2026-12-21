"""Cloudflare Clef-2 with the released joint head and the Thor BF16 loader."""

import json
import os
from pathlib import Path

from adapters import patch_projection, request

MAX_LENGTH = 16384


def prepare(item):
    from PIL import Image

    record = request(item)
    if "images" not in record:
        return record
    (path,) = record["images"]
    with Image.open(path) as image:
        return {**record, "images": [image.convert("RGB")]}


def decode(ids, logits, kind):
    if logits.shape != (len(ids),):
        raise ValueError("Expected one logit per option")
    aliases = {"true": "yes", "false": "no"} if kind == "noul" else {}
    scores = logits.float().softmax(-1).tolist()
    return {aliases.get(key, key): score for key, score in zip(ids, scores, strict=True)}


def predictor(model, processor, api):
    tokenizer = processor.tokenizer

    def predict(item):
        record = prepare(item)
        encoded = api.encode_record(tokenizer, record, processor=processor, max_length=MAX_LENGTH)
        count = len(encoded.input_ids)
        if count >= MAX_LENGTH:
            raise ValueError("Possible state truncation")
        if ("images" in record) != bool(encoded.media and "pixel_values" in encoded.media):
            raise ValueError("Image and processor output disagree")
        (question,) = encoded.questions
        batch = api.collate_records([encoded], tokenizer.pad_token_id, "cuda:0")
        ((logits,),) = model(batch)
        return decode(question.option_ids, logits, item["question"]["type"]), count

    return predict


def load(factory=predictor):
    import joint_schema_model as api
    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor

    from qwen_loader import build

    folder = Path(os.environ["CLEF_DIR"]).resolve()
    if Path(api.__file__).resolve().parent != folder:
        raise ValueError("Load joint_schema_model from the pinned Clef directory")
    processor = AutoProcessor.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    backbone = build(folder, folder / "ple.bin")
    backbone.config.use_cache = False
    patch = backbone.model.visual.patch_embed
    native = patch.proj
    patch.proj = patch_projection(native)
    options = json.loads((folder / "joint_head_config.json").read_text())
    if options["hidden_size"] != backbone.config.text_config.hidden_size:
        raise ValueError("Clef head does not match backbone")
    head = api.JointSchemaHead(**options)
    head.load_state_dict(load_file(folder / "joint_head.safetensors"), strict=True)
    model = api.ClefModel(backbone, head.to(device="cuda:0", dtype=torch.bfloat16))
    return factory(model.eval().requires_grad_(False), processor, api), patch, native
