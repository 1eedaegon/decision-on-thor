"""Load the full BF16 checkpoint with a file-backed CPU embedding on unified memory."""

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def pack(base, index, path, shape):
    """Stream the numeric shard concatenation without allocating two 41 GB copies."""
    with path.open("xb") as out:
        for i in range(128):
            key = f"{PLE}.shard_{i}.weight"
            with safe_open(base / index[key], framework="pt") as shard:
                value = shard.get_tensor(key)
                if value.dtype != torch.bfloat16 or value.shape[1:] != shape[1:]:
                    raise ValueError(key)
                value.view(torch.uint8).numpy().tofile(out)
        if out.tell() != math.prod(shape) * 2:
            raise ValueError("Incomplete PLE")


def index_for(base):
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    if any(Path(v).name != v for v in index.values()):
        raise ValueError("Invalid shard path")
    return index


def load_weights(model, base, cache):
    from accelerate.utils import set_module_tensor_to_device as place

    index = index_for(base)
    expected = model.state_dict().keys() - {PLE + ".weight"}
    names = {k for k in index if not k.startswith("mtp.")}
    pieces = {f"{PLE}.shard_{i}.weight" for i in range(128)}
    if names != expected | pieces:
        raise ValueError("Checkpoint keys do not match the model")
    for file in sorted({index[k] for k in expected}):
        with safe_open(base / file, framework="pt") as shard:
            for key in sorted(k for k in expected if index[k] == file):
                tensor = shard.get_tensor(key)
                place(model, key, "cuda:0", value=tensor, dtype=torch.bfloat16)
        print("loaded", file, flush=True)
    for name, value in list(model.named_buffers()):
        place(model, name, "cuda:0", value=value)
    shape = model.get_parameter(PLE + ".weight").shape
    if cache.stat().st_size != math.prod(shape) * 2:
        raise ValueError("Wrong embedding length")
    table = torch.from_file(str(cache), size=math.prod(shape), dtype=torch.bfloat16)
    place(model, PLE + ".weight", "cpu", value=table.view(shape), dtype=torch.bfloat16)
    if any(p.is_meta for p in model.parameters()):
        raise ValueError("Uninitialized weights")
    # Touch each page before the three model warmups.
    table[::2048].float().sum().item()


def build(base, cache):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    config = AutoConfig.from_pretrained(
        str(base), attn_implementation="sdpa", experts_implementation="grouped_mm"
    )
    with init_empty_weights():
        model = Qwen4MoeForConditionalGeneration(config)
    load_weights(model, base, cache)
    return model.eval().requires_grad_(False)


def load(root):
    from decision_head import head_class, tokenizer_from_local
    from qwen4_decision import decode_logits, encode_request, verify_files

    head = root / "novyn"
    verify_files(head)
    model = build(root / "base", root / "ple.bin")
    slots = json.loads((head / "slot-map.json").read_text())["slots"]
    saved = load_file(head / "head-fp32.safetensors")["weight"]
    ids = torch.tensor([s["token_id"] for s in slots], device="cuda")
    if not torch.equal(model.lm_head.weight.index_select(0, ids).float().cpu(), saved):
        raise ValueError("Head does not match checkpoint")
    model.lm_head = head_class()(saved).to("cuda")
    tokenizer = tokenizer_from_local(head / "reference-tokenizer")

    def predict(item):
        encoded = encode_request(item, tokenizer, slots)
        x = torch.tensor([encoded["input_ids"]], device="cuda")
        output = model(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            use_cache=False,
            logits_to_keep=1,
            output_router_logits=False,
            return_dict=True,
        )
        return decode_logits(output.logits[0, -1], item)["probabilities"], x.shape[-1]

    return predict


def prepare_cache(clef: bool):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    base = Path("clef" if clef else "base")
    dest = (base if clef else Path(".")) / "ple.bin"
    if dest.exists():
        raise FileExistsError(dest)
    temporary = dest.with_suffix(".partial")
    with init_empty_weights():
        empty = Qwen4MoeForConditionalGeneration(AutoConfig.from_pretrained(str(base)))
    pack(base, index_for(base), temporary, empty.get_parameter(PLE + ".weight").shape)
    dest.hardlink_to(temporary)
    temporary.unlink()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clef", action="store_true", help="Pack the Clef-2 snapshot")
    prepare_cache(parser.parse_args().clef)
