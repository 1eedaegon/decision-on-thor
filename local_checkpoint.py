"""Load a complete local BF16 checkpoint with SDPA on Thor."""


def load_cuda(cls, path, *, stage_cpu=False):
    import torch

    model, info = cls.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map=None if stage_cpu else {"": 0},
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs"):
        if info.get(key):
            raise RuntimeError(f"Incomplete checkpoint: {key}")
    if stage_cpu:
        model = model.to("cuda:0")
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("Incomplete CUDA placement")
    return model.eval().requires_grad_(False)
