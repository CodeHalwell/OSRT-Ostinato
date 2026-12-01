"""Export an OSRT `.pt` training checkpoint to a vLLM/HF-ready model directory.

Produces a clean directory containing:
  - `model.safetensors` (deduplicated physical blocks in bf16/fp16/fp32;
    training-only `mtp_heads.*` and derived `rope_cos`/`rope_sin` stripped;
    `router_balance_bias` kept in fp32 for exact quantile-balance precision)
  - `config.json` (`architectures: ["OSRTForCausalLM"]`, `model_type: "osrt"`,
    plus standard HF/vLLM fields `hidden_size`, `num_hidden_layers =
    num_blocks * recursive_loops`, `num_attention_heads`, `num_key_value_heads`)
  - Tokenizer files copied from `--tokenizer-path`

Usage:
    PYTHONPATH=src .venv/bin/python scripts/export_hf.py \\
        --ckpt checkpoints/long_ctx_256k/osrt_final.pt \\
        --out-dir outputs/hf_export/osrt-v7
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osrt.config import OSRTConfig  # noqa: E402
from osrt.model import OSRTForCausalLM  # noqa: E402
from osrt.train import load_model_state_or_raise  # noqa: E402
from osrt.train_main import _build_model_config, _exp_loop_weights  # noqa: E402

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

# Buffers/scalars kept in fp32 so selective-precision routing stays exact.
_FP32_KEEP_SUFFIXES = (
    ".router_balance_bias",
    ".moe_gate",
)


def _strip_prefix(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        clean = k[10:] if k.startswith("_orig_mod.") else k
        out[clean] = v
    return out


def export_hf_checkpoint(
    ckpt_path: str | Path,
    out_dir: str | Path,
    *,
    tokenizer_path: str | Path = REPO_ROOT / "tokenizer",
    dtype_name: str = "bfloat16",
    max_pos: int | None = None,
    rope_theta: float | None = None,
    rope_scaling: dict[str, Any] | None = None,
    attn_mscale: float | None = None,
    loop_sliding_window: int | None = None,
    legacy_gates: bool = True,
) -> dict[str, Any]:
    """Export an OSRT `.pt` checkpoint into a self-contained HF/vLLM directory."""
    if dtype_name not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported dtype {dtype_name!r}; expected {sorted(_DTYPE_MAP)}"
        )
    target_dtype = _DTYPE_MAP[dtype_name]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    sd = _strip_prefix(raw_sd)

    if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
        cfg_dict = dict(ckpt["config"])
        if max_pos is not None:
            cfg_dict["max_position_embeddings"] = int(max_pos)
        if rope_theta is not None:
            cfg_dict["rope_theta"] = float(rope_theta)
        if rope_scaling is not None:
            cfg_dict["rope_scaling"] = rope_scaling
        if attn_mscale is not None:
            cfg_dict["attn_mscale"] = float(attn_mscale)
        if loop_sliding_window is not None:
            cfg_dict["loop_sliding_window"] = int(loop_sliding_window)
        cfg_dict["mtp_heads"] = 0
        cfg_dict["mtp_loss_weight"] = 0.0
        cfg = OSRTConfig(**cfg_dict)
    else:
        cfg = _build_model_config(
            str(tokenizer_path),
            legacy_gates=legacy_gates,
            mtp_loss_weight=0.0,
            per_loop_aux_weights=_exp_loop_weights(5, 3.0),
            max_position_embeddings=max_pos,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            attn_mscale=attn_mscale,
            loop_sliding_window=loop_sliding_window,
        )
        cfg.mtp_heads = 0

    # Validate checkpoint integrity against the instantiated model.
    model = OSRTForCausalLM(cfg)
    load_model_state_or_raise(
        model,
        {k: v for k, v in sd.items() if not k.startswith("mtp_heads.")},
        context=f"export_hf {ckpt_path}",
        allow_rope_recompute=True,
    )

    export_tensors: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for key, tensor in model.state_dict().items():
        if key.startswith("mtp_heads.") or key.endswith(
            ("rope_cos", "rope_sin", ".gumbel_tau")
        ):
            continue
        t = tensor.detach().cpu().contiguous()
        if t.is_floating_point():
            if key.endswith(_FP32_KEEP_SUFFIXES):
                t = t.to(torch.float32)
            else:
                t = t.to(target_dtype)
        export_tensors[key] = t
        total_bytes += t.numel() * t.element_size()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    weights_file = out_path / "model.safetensors"
    save_file(export_tensors, str(weights_file), metadata={"format": "pt"})

    cfg.architectures = ["OSRTForCausalLM"]
    dtype_str = str(target_dtype).replace("torch.", "")
    cfg_json = cfg.to_dict()
    cfg_json["architectures"] = ["OSRTForCausalLM"]
    cfg_json["model_type"] = "osrt"
    cfg_json["dtype"] = dtype_str
    cfg_json["torch_dtype"] = dtype_str
    cfg_json["hidden_size"] = cfg.dim
    cfg_json["num_attention_heads"] = cfg.heads
    cfg_json["num_key_value_heads"] = cfg.num_kv_heads
    cfg_json["num_hidden_layers"] = cfg.num_blocks * cfg.recursive_loops
    cfg_json["intermediate_size"] = cfg.shared_expert_hidden
    cfg_json["tie_word_embeddings"] = True
    (out_path / "config.json").write_text(
        json.dumps(cfg_json, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    tok_dir = Path(tokenizer_path)
    copied_tok: list[str] = []
    if tok_dir.is_dir():
        for fname in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
        ):
            src = tok_dir / fname
            if src.is_file():
                shutil.copy2(src, out_path / fname)
                copied_tok.append(fname)

    return {
        "out_dir": str(out_path),
        "weights_file": str(weights_file),
        "num_tensors": len(export_tensors),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "dtype": dtype_name,
        "copied_tokenizer_files": copied_tok,
        "num_hidden_layers": cfg.num_blocks * cfg.recursive_loops,
        "max_position_embeddings": cfg.max_position_embeddings,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export OSRT .pt checkpoint to HF/vLLM directory."
    )
    p.add_argument("--ckpt", required=True, help="Input OSRT .pt checkpoint")
    p.add_argument("--out-dir", required=True, help="Destination HF model directory")
    p.add_argument("--tokenizer-path", default=str(REPO_ROOT / "tokenizer"))
    p.add_argument("--dtype", default="bfloat16", choices=sorted(_DTYPE_MAP))
    p.add_argument("--max-pos", type=int, default=None)
    p.add_argument("--rope-theta", type=float, default=None)
    p.add_argument("--rope-scaling-json", type=str, default=None)
    p.add_argument("--attn-mscale", type=float, default=None)
    p.add_argument("--loop-sliding-window", type=int, default=None)
    p.add_argument(
        "--push-to-hub", type=str, default=None, help="Optional HF repo ID to upload"
    )
    p.add_argument("--private", action="store_true", default=False)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    rope_scaling = (
        json.loads(args.rope_scaling_json) if args.rope_scaling_json else None
    )
    summary = export_hf_checkpoint(
        args.ckpt,
        args.out_dir,
        tokenizer_path=args.tokenizer_path,
        dtype_name=args.dtype,
        max_pos=args.max_pos,
        rope_theta=args.rope_theta,
        rope_scaling=rope_scaling,
        attn_mscale=args.attn_mscale,
        loop_sliding_window=args.loop_sliding_window,
    )
    print(json.dumps(summary, indent=2), flush=True)
    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(
            args.push_to_hub, repo_type="model", private=args.private, exist_ok=True
        )
        api.upload_folder(
            folder_path=args.out_dir,
            repo_id=args.push_to_hub,
            repo_type="model",
        )
        print(f"Uploaded HF bundle -> {args.push_to_hub}", flush=True)


if __name__ == "__main__":
    main()
