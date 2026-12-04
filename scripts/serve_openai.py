#!/usr/bin/env python3
"""Launch the unified OSRT-Ostinato Single-Latent OpenAI-compatible server.

Auto-selects the fastest native single-latent backend:
  - Apple Silicon GPUs -> MLX (`mx.fast.metal_kernel` + `mx.gather_qmm` Q4/Q8)
  - NVIDIA GPUs        -> CUDA (`StaticLatentCache` + Triton Split-K + CUDA graphs)

Examples:
    # Apple Silicon (Q4 weights, single-latent KDV, ~165-200 tok/s)
    PYTHONPATH=src .venv/bin/python scripts/serve_openai.py \
        --ckpt checkpoints/full_sft_40k/osrt_full_sft_40k_bf16.pt \
        --quant-bits 4 --port 8000

    # NVIDIA GPU (BF16 + FP8 single-latent KDV + CUDA graphs)
    PYTHONPATH=src .venv/bin/python scripts/serve_openai.py \
        --ckpt /path/to/osrt_final.pt \
        --backend cuda --kv-quant fp8 --max-len 32768 --port 8000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OSRT-Ostinato Single-Latent OpenAI Server (NVIDIA & Apple Silicon)")
    p.add_argument("--ckpt", type=str, required=True, help="Local path to OSRT .pt checkpoint")
    p.add_argument("--tokenizer", type=str, default=str(REPO_ROOT / "tokenizer"))
    p.add_argument("--backend", type=str, default="auto", choices=("auto", "mlx", "cuda", "cpu"))
    p.add_argument("--quant-bits", type=int, default=4, choices=(0, 4, 8), help="MLX weight quantisation (0=bf16, 4=Q4, 8=Q8)")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--kv-quant", type=str, default="", choices=("", "none", "int8", "fp8"), help="Optional single-latent KV quantisation")
    p.add_argument("--max-len", type=int, default=16_384)
    p.add_argument("--num-loops", type=int, default=0, help="Default recursive loops (0 = model max, 1..6)")
    p.add_argument("--no-compile", action="store_true", help="Disable CUDA-graph / torch.compile on NVIDIA")
    p.add_argument("--model-id", type=str, default="osrt-ostinato-v7")
    p.add_argument(
        "--strict-tool-names",
        action="store_true",
        help="Interactive safety valve: downgrade tool calls outside the request tools allowlist to plain text (default: off)",
    )
    p.add_argument(
        "--max-repeat-tool-calls",
        type=int,
        default=0,
        help="Interactive safety valve: downgrade consecutive identical (name, arguments) tool calls beyond N to plain text (0 = disabled)",
    )
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_arg_parser()
    args = p.parse_args(argv)
    if args.max_repeat_tool_calls < 0:
        p.error("--max-repeat-tool-calls must be >= 0")

    import uvicorn

    from osrt.serving import OSRTUnifiedEngine, create_openai_app

    engine = OSRTUnifiedEngine(
        ckpt_path=args.ckpt,
        tokenizer_path=args.tokenizer,
        backend=args.backend,
        quant_bits=args.quant_bits,
        group_size=args.group_size,
        kv_quant=args.kv_quant or None,
        max_len=args.max_len,
        default_num_loops=args.num_loops or None,
        compile_cuda=not args.no_compile,
        model_id=args.model_id,
        strict_tool_names=args.strict_tool_names,
        max_repeat_tool_calls=args.max_repeat_tool_calls,
    )
    print(
        f"[osrt-serve] ready | backend={engine.backend} | kv_cache=single_latent_kdv "
        f"| quant_bits={engine.quant_bits} | kv_quant={engine.kv_quant or 'bf16'} "
        f"| strict_tool_names={engine.strict_tool_names} | max_repeat_tool_calls={engine.max_repeat_tool_calls} "
        f"| http://{args.host}:{args.port}/v1/chat/completions",
        flush=True,
    )
    app = create_openai_app(
        engine,
        strict_tool_names=args.strict_tool_names,
        max_repeat_tool_calls=args.max_repeat_tool_calls,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
