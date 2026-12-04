#!/usr/bin/env python3
"""Run the 40-task coding-agent harness evaluation (`read`, `bash`, `edit`, `write`).

Examples:
    # Against a running OpenAI-compatible server (safety valves OFF)
    PYTHONPATH=src .venv/bin/python scripts/eval_agent_harness.py \
        --base-url http://127.0.0.1:8000/v1 --model osrt-ostinato-v7 \
        --out outputs/agent_harness_eval.json

    # Direct local checkpoint via OSRTUnifiedEngine (1-task smoke run)
    PYTHONPATH=src .venv/bin/python scripts/eval_agent_harness.py \
        --ckpt checkpoints/full_sft_40k/osrt_full_sft_40k_bf16.pt \
        --backend mlx --quant-bits 4 --bucket restraint --limit 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osrt.agent_harness_eval import (  # noqa: E402
    BUCKETS,
    AgentModelBackend,
    HarnessEvaluator,
    OpenAIHTTPBackend,
    OSRTLocalBackend,
    TaskResult,
    build_default_tasks,
    select_tasks,
)


def _parse_buckets(raw_buckets: list[str] | None) -> list[str] | None:
    if not raw_buckets:
        return None
    out: list[str] = []
    for item in raw_buckets:
        for part in item.split(","):
            name = part.strip()
            if name:
                out.append(name)
    return out or None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Deterministic 40-task coding-agent harness eval (pi/OpenCode/Pax 4-tool schema)",
    )
    target = p.add_argument_group("Target model (choose --base-url or --ckpt)")
    target.add_argument("--base-url", type=str, default="", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1)")
    target.add_argument("--model", type=str, default="osrt-ostinato-v7", help="Model ID for OpenAI HTTP endpoint")
    target.add_argument("--api-key", type=str, default="EMPTY", help="API key for OpenAI HTTP endpoint")
    target.add_argument("--http-timeout", type=float, default=120.0, help="HTTP request timeout in seconds")

    target.add_argument("--ckpt", type=str, default="", help="Local path to OSRT .pt checkpoint")
    target.add_argument("--tokenizer", type=str, default=str(REPO_ROOT / "tokenizer"))
    target.add_argument("--backend", type=str, default="auto", choices=("auto", "mlx", "cuda", "cpu"))
    target.add_argument("--quant-bits", type=int, default=4, choices=(0, 4, 8))
    target.add_argument("--group-size", type=int, default=64)
    target.add_argument("--kv-quant", type=str, default="", choices=("", "none", "int8", "fp8"))
    target.add_argument("--max-len", type=int, default=16_384)
    target.add_argument("--num-loops", type=int, default=0, help="Recursive loops override (0 = model max)")
    target.add_argument("--compile-cuda", action="store_true", help="Enable CUDA graph / torch.compile for local CUDA backend")

    run = p.add_argument_group("Evaluation settings")
    run.add_argument(
        "--bucket",
        action="append",
        default=None,
        help=f"Filter by bucket (repeatable or comma-separated). Valid: {', '.join(BUCKETS)}",
    )
    run.add_argument("--limit", type=int, default=0, help="Maximum tasks to run (0 = all selected tasks)")
    run.add_argument("--max-turns", type=int, default=6, help="Maximum assistant turns per task")
    run.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per turn")
    run.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature (default 0.0 greedy)")
    run.add_argument("--bash-timeout", type=float, default=10.0, help="Per-command sandbox bash timeout in seconds")
    run.add_argument("--out", type=str, default="", help="Optional path to write provenance-stamped JSON report")
    run.add_argument("--quiet", action="store_true", help="Suppress per-task progress lines")
    return p


def _build_backend(args: argparse.Namespace) -> tuple[AgentModelBackend, str | None, dict[str, Any]]:
    has_http = bool(args.base_url.strip())
    has_ckpt = bool(args.ckpt.strip())
    if has_http == has_ckpt:
        raise ValueError("Specify exactly one of --base-url or --ckpt")

    if has_http:
        backend: AgentModelBackend = OpenAIHTTPBackend(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            timeout_sec=args.http_timeout,
        )
        return backend, None, {
            "mode": "openai_http",
            "base_url": args.base_url,
            "model": args.model,
        }

    local_backend = OSRTLocalBackend(
        ckpt_path=args.ckpt,
        tokenizer_path=args.tokenizer,
        backend=args.backend,
        quant_bits=args.quant_bits,
        group_size=args.group_size,
        kv_quant=args.kv_quant or None,
        max_len=args.max_len,
        num_loops=args.num_loops or None,
        compile_cuda=args.compile_cuda,
    )
    return local_backend, args.ckpt, {
        "mode": "osrt_local",
        "backend": local_backend.engine.backend,
        "quant_bits": local_backend.engine.quant_bits,
        "kv_quant": local_backend.engine.kv_quant or "bf16",
        "max_len": args.max_len,
        "num_loops": args.num_loops or local_backend.engine.max_loops,
    }


def _print_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]
    print(
        f"\n[agent-harness-eval] {summary['passed_tasks']}/{summary['total_tasks']} passed "
        f"({summary['overall_pass_rate'] * 100:.1f}%) | git={report['git_sha'][:10]} "
        f"| eval_v={report['eval_version']}",
        flush=True,
    )
    for bucket, stats in summary["by_bucket"].items():
        print(
            f"  - {bucket:18s}: {stats['passed']:2d}/{stats['total']:2d} ({stats['pass_rate'] * 100:5.1f}%)",
            flush=True,
        )
    viol = summary["protocol_violations"]
    print(
        "  violations: "
        f"unknown={viol['unknown_tool_calls']} malformed={viol['malformed_tool_calls']} "
        f"repeat={viol['repeat_identical_calls']} dup_read={viol['duplicate_read_calls']} "
        f"repeat_fail={viol['repeat_failing_calls']} max_turns={viol['hit_max_turns']}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        backend, ckpt_path, target_settings = _build_backend(args)
        buckets = _parse_buckets(args.bucket)
        tasks = select_tasks(
            build_default_tasks(),
            buckets=buckets,
            limit=(args.limit if args.limit > 0 else None),
        )
    except ValueError as exc:
        parser.error(str(exc))

    def on_progress(idx: int, total: int, res: TaskResult) -> None:
        if args.quiet:
            return
        status = "PASS" if res.passed else "FAIL"
        reason = "" if res.passed else f" ({'; '.join(res.failure_reasons[:3])})"
        print(
            f"[{idx:2d}/{total:2d}] {status} {res.task_id} "
            f"(turns={res.turns_used}, tools={res.total_tool_calls}, {res.elapsed_sec:.2f}s){reason}",
            flush=True,
        )

    evaluator = HarnessEvaluator(
        backend,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        bash_timeout_sec=args.bash_timeout,
    )
    run_settings = {
        **target_settings,
        "buckets": buckets or list(BUCKETS),
        "limit": args.limit,
    }
    report = evaluator.run_suite(
        tasks,
        ckpt_path=ckpt_path,
        settings=run_settings,
        progress_cb=on_progress,
    )
    _print_summary(report)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[agent-harness-eval] wrote report to {out_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
