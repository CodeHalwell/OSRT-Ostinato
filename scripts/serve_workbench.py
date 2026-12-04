#!/usr/bin/env python3
"""Launch the local OSRT-Ostinato v7 Workbench server.

Starts FastAPI immediately on http://127.0.0.1:8000 (serving the React SPA from
`apps/workbench/dist/`, Workbench `/api/*` endpoints, and OpenAI `/v1/*`
passthrough) while loading the selected checkpoint asynchronously in a
background thread unless `--no-autoload` is passed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_CKPT_REL = "checkpoints/star_v1/r2_final.pt"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OSRT-Ostinato v7 Workbench (FastAPI + MLX/CUDA/CPU)"
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="",
        help=(
            "Checkpoint path or ID under checkpoints/ "
            "(defaults to checkpoints/star_v1/r2_final.pt if present)"
        ),
    )
    parser.add_argument(
        "--no-autoload",
        action="store_true",
        help="Start server without automatically loading a checkpoint",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=str(REPO_ROOT / "tokenizer"),
        help="Path to the OSRT tokenizer directory",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "mlx", "cuda", "cpu"),
    )
    parser.add_argument(
        "--quant-bits",
        type=int,
        default=0,
        choices=(0, 4, 8),
        help="MLX weight quantisation (0=BF16, 4=Q4, 8=Q8)",
    )
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument(
        "--kv-quant",
        type=str,
        default="",
        choices=("", "none", "bf16", "int8", "fp8"),
        help="Optional single-latent KV quantisation",
    )
    parser.add_argument("--max-len", type=int, default=262_144)
    parser.add_argument(
        "--num-loops",
        type=int,
        default=0,
        help="Default recursive loops (0 = model max, 1..6)",
    )
    parser.add_argument("--strict-tool-names", action="store_true")
    parser.add_argument("--max-repeat-tool-calls", type=int, default=0)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser


def resolve_initial_checkpoint(
    raw_ckpt: str,
    repo_root: Path,
    discovered: list[dict],
) -> tuple[Path, str] | None:
    ckpts_dir = (repo_root / "checkpoints").resolve()
    if raw_ckpt.strip():
        candidate = Path(raw_ckpt.strip()).expanduser()
        if not candidate.is_file():
            alt = ckpts_dir / raw_ckpt.strip()
            if alt.is_file():
                candidate = alt
        if not candidate.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {raw_ckpt}")
        resolved = candidate.resolve()
        if ckpts_dir in resolved.parents:
            ckpt_id = resolved.relative_to(ckpts_dir).as_posix()
        else:
            ckpt_id = resolved.name
        return resolved, ckpt_id

    preferred = (repo_root / DEFAULT_CKPT_REL).resolve()
    if preferred.is_file():
        return preferred, preferred.relative_to(ckpts_dir).as_posix()
    if discovered:
        first = discovered[0]
        return Path(first["path"]), str(first["id"])
    return None


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.max_repeat_tool_calls < 0:
        parser.error("--max-repeat-tool-calls must be >= 0")

    import uvicorn

    from osrt.workbench_api import WorkbenchEngineManager, create_workbench_app

    manager = WorkbenchEngineManager(
        repo_root=REPO_ROOT,
        tokenizer_path=Path(args.tokenizer),
        default_backend=args.backend,
        default_group_size=args.group_size,
    )
    app = create_workbench_app(repo_root=REPO_ROOT, manager=manager)

    if not args.no_autoload:
        discovered = manager.checkpoints.list_checkpoints()
        initial = resolve_initial_checkpoint(args.ckpt, REPO_ROOT, discovered)
        if initial is not None:
            ckpt_path, ckpt_id = initial
            quant_label = "BF16" if args.quant_bits == 0 else f"Q{args.quant_bits}"
            print(
                f"[osrt-workbench] background load queued -> {ckpt_id} "
                f"(backend={args.backend}, {quant_label}, "
                f"kv={args.kv_quant or 'bf16'}, max_len={args.max_len})",
                flush=True,
            )
            manager.load_model(
                ckpt_path=ckpt_path,
                ckpt_id=ckpt_id,
                quant_bits=args.quant_bits,
                kv_quant=args.kv_quant,
                max_len=args.max_len,
                num_loops=args.num_loops,
                strict_tool_names=args.strict_tool_names,
                max_repeat_tool_calls=args.max_repeat_tool_calls,
                wait=False,
            )
        else:
            print(
                "[osrt-workbench] no checkpoints discovered under checkpoints/; "
                "starting unloaded",
                flush=True,
            )

    print(
        f"[osrt-workbench] listening on http://{args.host}:{args.port} "
        f"(OpenAI API at /v1/chat/completions)",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
