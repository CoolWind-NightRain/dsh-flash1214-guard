#!/usr/bin/env python3
"""EXPERIMENTAL in-process layer-15 projection hook helper for vLLM / SGLang.

Status vs upstream evidence:
  - Upstream verified `inference/model.py` Transformer.forward layer-15 projection on CPU
    (chat 5/5, thinking 5/5, 265 word-boundary scan 0 collapses).
  - Upstream explicitly noted: "vLLM、SGLang 等框架需要在相同位置加等价的 hook，我们没有在这些框架上测试过。"
  - Therefore this file is an UNVERIFIED convenience wrapper (`register_forward_hook`) and is NEVER
    auto-installed into site-packages by the DSH plugin. Evaluate on your own model/engine build first.

Usage inside the SAME Python process that builds the PyTorch model (before serving requests):

    import sys
    sys.path.insert(0, "/path/to/dsh-flash1214-guard/runtime-patch")
    from vllm_sglang_hook_experimental import attach_layer15_subspace

    # `model` is the nn.Module root of the loaded model (locate it in your engine's model_runner):
    handles = attach_layer15_subspace(model, basis_path="/path/to/subspace_L15_1214.pt")
    # Keep `handles` referenced for the process lifetime; call h.remove() to detach cleanly.

For `inference/model.py` (official reference implementation), prefer `l15_official_patch.py` instead,
which matches the exact upstream-verified code path.
"""

from __future__ import annotations

import warnings
from pathlib import Path


def find_decoder_layers(model):
    """Locate the nn.ModuleList of decoder layers across common model wrappers."""
    candidates = [
        lambda m: getattr(getattr(m, "model", None), "layers", None),
        lambda m: getattr(m, "layers", None),
        lambda m: getattr(getattr(getattr(m, "model", None), "decoder", None), "layers", None),
    ]
    for get in candidates:
        layers = get(model)
        if layers is not None and hasattr(layers, "__len__") and len(layers) > 15:
            return layers
    raise ValueError("could not locate decoder layers (looked for model.layers / model.model.layers)")


def attach_layer15_subspace(model, basis_path: str | None = None, layer_index: int | None = None, strict: bool = False):
    import torch

    if basis_path is None:
        basis_path = str(Path(__file__).resolve().parent.parent / "assets" / "subspace_L15_1214.pt")

    fix = torch.load(basis_path, map_location="cpu")
    basis_cpu = fix["basis"].to(dtype=torch.float32)  # [2, 20480], orthonormal rows
    layer = int(fix["layer"]) if layer_index is None else int(layer_index)
    layers = find_decoder_layers(model)
    target_module = layers[layer]

    state: dict = {"basis_dev": None, "warned_shape": False}

    def _hook(_module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        is_list = isinstance(output, list)
        if is_tuple or is_list:
            h = output[0]
            rest = list(output[1:])
        else:
            h = output
            rest = None

        if not torch.is_tensor(h):
            return output

        # Must match upstream Hyper-Connection flattened layout [B, S, hc*dim] of width 20480
        # (e.g. [B, S, 4, 5120] -> reshape(*h.shape[:2], -1)). If engine uses a different HC layout,
        # do not guess: warn once and either leave untouched or raise when strict=True.
        flat_last = 1
        if h.ndim == 4:
            # [B, S, hc, dim] -> flatten dims 2..end
            v = h.reshape(*h.shape[:2], -1).float()
        elif h.ndim == 3 and h.shape[-1] == basis_cpu.shape[1]:
            v = h.float()
        else:
            if not state["warned_shape"]:
                state["warned_shape"] = True
                msg = (
                    f"[dsh-flash1214-guard EXPERIMENTAL] layer {layer} output shape {tuple(h.shape)} "
                    f"does not match expected HC [B,S,hc,dim] flatten width {basis_cpu.shape[1]}; hook skipped. "
                    "Inspect your engine's Hyper-Connection residual layout before enabling."
                )
                if strict:
                    raise RuntimeError(msg)
                warnings.warn(msg)
            return output

        b = state["basis_dev"]
        if b is None or b.device != h.device:
            b = basis_cpu.to(device=h.device)
            state["basis_dev"] = b

        v = v - (v @ b.T) @ b
        h_new = v.reshape(h.shape).to(h.dtype)
        if is_tuple:
            return (h_new, *rest)
        if is_list:
            return [h_new, *rest]
        return h_new

    handle = target_module.register_forward_hook(_hook)
    return [handle]
