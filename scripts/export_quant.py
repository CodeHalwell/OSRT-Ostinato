"""Export QAT-trained OSRT-Ostinato v7 weights to packed Q4 / Q2 deployment bundles.

Packs eligible 2D layers using the Track Q mixed-precision policy:
  - `q4` (~510 MB): routed experts -> packed int4 (`group_size=64`), attention +
    shared expert + embedding -> per-channel `int8`, routers & norms -> `bf16`.
  - `q2` (~320 MB): routed experts -> packed 2-bit ternary (`group_size=64`,
    4 values/byte), attention + shared expert -> packed int4 (`group_size=64`),
    embedding -> per-channel `int8`, routers & norms -> `bf16`.

Writes packed `safetensors` (when installed, else `.pt`) plus a JSON manifest
with exact byte/MB breakdown and mean reconstruction relative error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osrt.quant import (  # noqa: E402
    dequantize_weight_tensor,
    qat_scheme_for_module,
    quantize_weight_tensor,
)


def _scheme_for_state_key(key: str, mode: str) -> str | None:
    if not key.endswith(".weight"):
        return None
    mod_name = key.removesuffix(".weight")
    if mod_name.endswith(".embedding"):
        return "int8_ch"
    return qat_scheme_for_module(mod_name, mode)


def export_quantised_state_dict(
    state_dict: dict[str, Tensor],
    *,
    mode: str = "q4",
    group_size: int = 64,
    drop_training_only: bool = True,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Quantise and pack a model state dict into deployment tensors + manifest."""
    packed_tensors: dict[str, Tensor] = {}
    layer_meta: dict[str, Any] = {}
    bytes_by_scheme: dict[str, int] = {}
    rel_errors: list[float] = []

    for key, tensor in state_dict.items():
        if drop_training_only and (
            "mtp_heads" in key or key.endswith(("rope_cos", "rope_sin"))
        ):
            continue
        scheme = _scheme_for_state_key(key, mode) if tensor.ndim == 2 else None
        if scheme is None:
            out_t = (
                tensor.detach().cpu().to(torch.bfloat16)
                if tensor.is_floating_point()
                else tensor.detach().cpu()
            )
            packed_tensors[key] = out_t
            nbytes = out_t.numel() * out_t.element_size()
            bytes_by_scheme["bf16_or_buf"] = bytes_by_scheme.get("bf16_or_buf", 0) + nbytes
            continue

        entry = quantize_weight_tensor(tensor, scheme=scheme, group_size=group_size)
        data_t = entry["data"]
        scale_t = entry["scale"]
        packed_tensors[f"{key}.__qdata"] = data_t
        packed_tensors[f"{key}.__qscale"] = scale_t
        nbytes = (
            data_t.numel() * data_t.element_size()
            + scale_t.numel() * scale_t.element_size()
        )
        if "tensor_scale" in entry:
            tscale_t = entry["tensor_scale"]
            packed_tensors[f"{key}.__qtensor_scale"] = tscale_t
            nbytes += tscale_t.numel() * tscale_t.element_size()
        layer_meta[key] = {
            "scheme": scheme,
            "shape": list(entry["shape"]),
            "group_size": int(entry["group_size"]),
        }
        bytes_by_scheme[scheme] = bytes_by_scheme.get(scheme, 0) + nbytes

        recon = dequantize_weight_tensor(entry)
        err = (
            (tensor.detach().float().cpu() - recon).norm()
            / tensor.detach().float().cpu().norm().clamp_min(1e-12)
        ).item()
        rel_errors.append(err)

    total_bytes = sum(bytes_by_scheme.values())
    manifest = {
        "mode": mode,
        "group_size": group_size,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "mb_by_scheme": {
            k: round(v / (1024 * 1024), 2) for k, v in sorted(bytes_by_scheme.items())
        },
        "mean_rel_error": round(sum(rel_errors) / max(len(rel_errors), 1), 5),
        "quantised_layers": layer_meta,
    }
    return packed_tensors, manifest


def dequantise_exported_state_dict(
    packed_tensors: dict[str, Tensor],
    manifest: dict[str, Any],
) -> dict[str, Tensor]:
    """Reconstruct a standard float32 state dict from an exported bundle."""
    out: dict[str, Tensor] = {}
    q_layers = manifest["quantised_layers"]
    for key, meta in q_layers.items():
        entry = {
            "scheme": meta["scheme"],
            "shape": tuple(meta["shape"]),
            "group_size": meta["group_size"],
            "data": packed_tensors[f"{key}.__qdata"],
            "scale": packed_tensors[f"{key}.__qscale"],
        }
        ts_key = f"{key}.__qtensor_scale"
        if ts_key in packed_tensors:
            entry["tensor_scale"] = packed_tensors[ts_key]
        out[key] = dequantize_weight_tensor(entry)
    for key, val in packed_tensors.items():
        if key.endswith((".__qdata", ".__qscale", ".__qtensor_scale")):
            continue
        out[key] = val
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Export packed Q4/Q2 OSRT weights.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--mode", type=str, default="q4", choices=("q4", "q2", "nvfp4"))
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument(
        "--write-dequant-ckpt", type=str, default="",
        help="Optional path to save a dequantised checkpoint reconstructed directly "
             "from the exported safetensors+manifest for zero-gap downstream eval.",
    )
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    packed, manifest = export_quantised_state_dict(
        sd, mode=args.mode, group_size=args.group_size,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from safetensors.torch import load_file, save_file
        weight_path = out_dir / f"osrt_v7_{args.mode}.safetensors"
        save_file(packed, str(weight_path))
        reloaded = load_file(str(weight_path), device="cpu")
    except ImportError:
        weight_path = out_dir / f"osrt_v7_{args.mode}.pt"
        torch.save(packed, weight_path)
        reloaded = torch.load(weight_path, map_location="cpu", weights_only=False)

    manifest_path = out_dir / f"osrt_v7_{args.mode}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Exported {weight_path} ({manifest['total_mb']} MB, "
        f"mean_rel_error={manifest['mean_rel_error']}, "
        f"breakdown={manifest['mb_by_scheme']})",
        flush=True,
    )
    if args.write_dequant_ckpt:
        deq_sd = dequantise_exported_state_dict(reloaded, manifest)
        deq_cfg = dict(ckpt["config"]) if isinstance(ckpt.get("config"), dict) else None
        if deq_cfg is not None:
            # Export drops training-only `mtp_heads.*` tensors; zero
            # `num_mtp_heads` so strict inference loaders match cleanly.
            deq_cfg["num_mtp_heads"] = 0
        deq_payload = {
            "step": ckpt.get("step", 0),
            "mode": args.mode,
            "group_size": args.group_size,
            "config": deq_cfg,
            "model_state_dict": deq_sd,
        }
        torch.save(deq_payload, args.write_dequant_ckpt)
        print(f"Wrote dequantised eval checkpoint -> {args.write_dequant_ckpt}", flush=True)


if __name__ == "__main__":
    main()
