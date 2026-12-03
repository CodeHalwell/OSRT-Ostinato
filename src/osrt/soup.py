"""Checkpoint soup: the fp32 mean of model weights (scripts/eval_trunk.py)."""

from __future__ import annotations

import torch


def average_state_dicts(
    sds: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Weighted fp32 mean of every floating tensor across `sds`; non-float tensors
    (buffers, counters) are taken from the last one. Keys must match."""
    if not sds:
        raise ValueError("nothing to soup")
    if weights is None:
        norm_w = [1.0 / len(sds)] * len(sds)
    else:
        if len(weights) != len(sds):
            raise ValueError(
                f"weights length ({len(weights)}) != checkpoints ({len(sds)})"
            )
        if any(w < 0.0 for w in weights):
            raise ValueError("soup weights must be non-negative")
        total = float(sum(weights))
        if total <= 0.0:
            raise ValueError("soup weights must sum to a positive value")
        norm_w = [float(w) / total for w in weights]
    keys = set(sds[-1])
    if any(set(sd) != keys for sd in sds):
        raise ValueError("state dicts differ in keys")
    out = {}
    for k, v in sds[-1].items():
        if v.is_floating_point():
            acc = torch.zeros_like(v, dtype=torch.float32)
            for w, sd in zip(norm_w, sds, strict=True):
                if w != 0.0:
                    acc.add_(sd[k].float(), alpha=w)
            out[k] = acc.to(v.dtype)
        else:
            out[k] = v.clone()
    return out
