#!/usr/bin/env python3
"""Collect execution-verified scripted seeds and self-STaR rejection-sampled rollouts.

Runs strictly over the disjoint 210-task STaR training bank (`osrt.star_task_bank`)
using real `SandboxWorkspace` execution via `HarnessEvaluator` (with safety valves OFF)
and emits `scripts/train_star_agent.py`-compatible JSONL trajectories, general replay
records, and per-bucket keep-rate telemetry.

Examples:
    # Generate execution-verified scripted expert seeds + general replay pool
    PYTHONPATH=src .venv/bin/python scripts/collect_star_rollouts.py \
        --mode scripted --seed 42 \
        --out-trajectories outputs/star/scripted.jsonl \
        --out-replay outputs/star/replay.jsonl \
        --out-stats outputs/star/scripted_stats.json

    # Collect self-STaR rejection-sampled rollouts from a checkpoint
    PYTHONPATH=src .venv/bin/python scripts/collect_star_rollouts.py \
        --mode self_star --ckpt checkpoints/base.pt --backend cuda \
        --num-tasks 80 --samples-per-task 4 --temperature 0.6 --seed 100 \
        --out-trajectories outputs/star/r1_self_star.jsonl \
        --out-stats outputs/star/r1_self_star_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from osrt.agent_harness_eval import (  # noqa: E402
    BUCKETS,
    AgentModelBackend,
    HarnessEvaluator,
    ModelTurnResponse,
    OpenAIHTTPBackend,
    OSRTLocalBackend,
    TaskResult,
    collect_harness_provenance,
)
from osrt.star_task_bank import (  # noqa: E402
    StarTrainingTask,
    assert_disjoint_from_eval,
    build_general_replay_records,
    build_star_training_tasks,
    episode_dedup_key,
    generate_scripted_star_seeds,
    has_zero_protocol_violations,
    run_task_with_trace,
    trace_to_star_record,
)
from scripts.train_star_agent import TrajectoryValidator  # noqa: E402

COLLECTOR_VERSION = "1.0.0"


class RecordingBackend(AgentModelBackend):
    """Transparent wrapper around an `AgentModelBackend` capturing reasoning per turn."""

    def __init__(self, inner: AgentModelBackend) -> None:
        self.inner = inner
        self.reasoning_turns: list[str | None] = []

    def reset_episode(self) -> None:
        self.reasoning_turns = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> ModelTurnResponse:
        resp = self.inner.complete(
            messages,
            tools,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self.reasoning_turns.append(resp.reasoning_content)
        return resp


class SelfStarRolloutCollector:
    """Runs multi-sample rejection-sampling rollouts via `HarnessEvaluator`."""

    def __init__(
        self,
        backend: AgentModelBackend,
        *,
        samples_per_task: int = 4,
        temperature: float = 0.6,
        max_turns: int = 6,
        max_tokens: int = 512,
        bash_timeout_sec: float = 10.0,
        validator: TrajectoryValidator | None = None,
        quiet: bool = False,
    ) -> None:
        self.recording_backend = RecordingBackend(backend)
        self.evaluator = HarnessEvaluator(
            self.recording_backend,
            max_turns=max_turns,
            max_tokens=max_tokens,
            temperature=temperature,
            bash_timeout_sec=bash_timeout_sec,
        )
        self.samples_per_task = max(1, int(samples_per_task))
        self.validator = validator or TrajectoryValidator(max_consecutive_repeats=1)
        self.quiet = quiet

    @staticmethod
    def _rejection_reason(result: TaskResult) -> str | None:
        if result.unknown_tool_calls > 0:
            return "unknown_tool_calls"
        if result.malformed_tool_calls > 0:
            return "malformed_tool_calls"
        if result.repeat_identical_calls > 0 or result.repeat_failing_calls > 0:
            return "repeat_tool_calls"
        if result.duplicate_read_calls > 0:
            return "duplicate_read_calls"
        if result.hit_max_turns:
            return "hit_max_turns"
        if not result.passed:
            return "failed_verifier"
        if not has_zero_protocol_violations(result):
            return "protocol_violation"
        return None

    def _evaluate_sample(
        self,
        spec: StarTrainingTask,
        *,
        seed: int,
        sample_idx: int,
        seen_keys: set[str],
        rejections: dict[str, int],
    ) -> tuple[bool, bool, dict[str, Any] | None]:
        self.recording_backend.reset_episode()
        result, trace = run_task_with_trace(self.evaluator, spec)
        rej = self._rejection_reason(result)
        if rej is not None:
            rejections[rej] = rejections.get(rej, 0) + 1
            return result.passed, False, None

        dedup_key = episode_dedup_key(trace)
        if dedup_key in seen_keys:
            rejections["duplicate_trace"] = rejections.get("duplicate_trace", 0) + 1
            return result.passed, True, None

        rec = trace_to_star_record(
            trace,
            conversation_id=f"{spec.task_id}:self_star:s{seed}:k{sample_idx}",
            family_id=spec.family_id,
            source="self_star",
            reasoning_per_turn=list(self.recording_backend.reasoning_turns),
        )
        val_err = self.validator.reject_reason(rec)
        if val_err is not None:
            key = f"validator:{val_err}"
            rejections[key] = rejections.get(key, 0) + 1
            return result.passed, True, None

        seen_keys.add(dedup_key)
        return result.passed, True, rec

    def collect(
        self,
        tasks: list[StarTrainingTask],
        *,
        seed: int = 42,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        assert_disjoint_from_eval(tasks)
        t0 = time.perf_counter()
        kept_records: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        rejections: dict[str, int] = {}
        by_bucket: dict[str, dict[str, int]] = {}
        totals = {"attempted": 0, "passed": 0, "clean_passed": 0}

        for idx, spec in enumerate(tasks, start=1):
            slot = by_bucket.setdefault(spec.bucket, {"attempted": 0, "passed": 0, "kept": 0})
            task_kept = 0
            for sample_idx in range(self.samples_per_task):
                totals["attempted"] += 1
                slot["attempted"] += 1
                passed, clean, rec = self._evaluate_sample(
                    spec,
                    seed=seed,
                    sample_idx=sample_idx,
                    seen_keys=seen_keys,
                    rejections=rejections,
                )
                totals["passed"] += int(passed)
                slot["passed"] += int(passed)
                totals["clean_passed"] += int(clean)
                if rec is not None:
                    kept_records.append(rec)
                    slot["kept"] += 1
                    task_kept += 1

            if not self.quiet:
                print(
                    f"[self-star {idx:3d}/{len(tasks):3d}] {spec.task_id} ({spec.bucket}) "
                    f"kept={task_kept}/{self.samples_per_task}",
                    flush=True,
                )

        bucket_summary = {
            b: {
                **vals,
                "pass_rate": round(vals["passed"] / max(1, vals["attempted"]), 4),
                "keep_rate": round(vals["kept"] / max(1, vals["attempted"]), 4),
            }
            for b, vals in sorted(by_bucket.items())
        }
        stats = {
            "tasks_evaluated": len(tasks),
            "samples_per_task": self.samples_per_task,
            "attempted_episodes": totals["attempted"],
            "passed_episodes": totals["passed"],
            "zero_violation_passed": totals["clean_passed"],
            "kept_deduplicated": len(kept_records),
            "keep_rate": round(len(kept_records) / max(1, totals["attempted"]), 4),
            "rejection_reasons": rejections,
            "by_bucket": bucket_summary,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        return kept_records, stats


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
        description="Collect execution-verified scripted STaR seeds and self-STaR rollouts.",
    )
    p.add_argument("--mode", choices=("scripted", "self_star", "both"), default="scripted")

    target = p.add_argument_group("Target model (required for self_star / both; omitted for scripted)")
    target.add_argument("--ckpt", type=str, default="", help="Local OSRT .pt checkpoint path")
    target.add_argument("--base-url", type=str, default="", help="OpenAI-compatible /v1 endpoint URL")
    target.add_argument("--model", type=str, default="osrt-ostinato-v7", help="Model name for HTTP endpoint")
    target.add_argument("--api-key", type=str, default="EMPTY", help="API key for HTTP endpoint")
    target.add_argument("--http-timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    target.add_argument(
        "--tokenizer",
        "--tokenizer-path",
        dest="tokenizer",
        type=str,
        default=str(REPO_ROOT / "tokenizer"),
        help="Tokenizer path (supports both --tokenizer and --tokenizer-path)",
    )
    target.add_argument("--backend", type=str, default="auto", choices=("auto", "cuda", "mlx", "cpu"))
    target.add_argument("--quant-bits", type=int, default=4, choices=(0, 4, 8))
    target.add_argument("--group-size", type=int, default=64)
    target.add_argument("--kv-quant", type=str, default="", choices=("", "none", "int8", "fp8"))
    target.add_argument("--max-len", type=int, default=16_384)
    target.add_argument("--num-loops", type=int, default=0)
    target.add_argument("--compile-cuda", action="store_true", default=False)

    rollout = p.add_argument_group("Task bank and rollout settings")
    rollout.add_argument(
        "--bucket",
        action="append",
        default=None,
        help=f"Optional bucket filter (repeatable/comma). Valid: {', '.join(BUCKETS)}",
    )
    rollout.add_argument("--num-tasks", type=int, default=0, help="0 = full 210-task bank; >0 = stratified subset")
    rollout.add_argument("--samples-per-task", type=int, default=4)
    rollout.add_argument("--temperature", type=float, default=0.6)
    rollout.add_argument("--max-turns", type=int, default=6)
    rollout.add_argument("--max-tokens", type=int, default=512)
    rollout.add_argument("--bash-timeout", type=float, default=10.0)
    rollout.add_argument("--seed", type=int, default=42)
    rollout.add_argument("--replay-count", type=int, default=200)
    rollout.add_argument("--local-pack", action="append", default=None, help="Optional local JSONL replay pack")

    outputs = p.add_argument_group("Outputs")
    outputs.add_argument("--out-trajectories", type=str, default="", help="Output JSONL for verified trajectories")
    outputs.add_argument("--out-replay", type=str, default="", help="Output JSONL for general replay pool")
    outputs.add_argument("--out-stats", type=str, default="", help="Output JSON for keep-rate stats & provenance")
    outputs.add_argument("--quiet", action="store_true", default=False)
    return p


def _build_backend(args: argparse.Namespace) -> tuple[AgentModelBackend, str | None, dict[str, Any]]:
    has_http = bool(args.base_url.strip())
    has_ckpt = bool(args.ckpt.strip())
    if has_http == has_ckpt:
        raise ValueError("For --mode self_star|both, specify exactly one of --ckpt or --base-url")

    if has_http:
        backend: AgentModelBackend = OpenAIHTTPBackend(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            timeout_sec=args.http_timeout,
        )
        return backend, None, {"target_mode": "openai_http", "base_url": args.base_url, "model": args.model}

    local = OSRTLocalBackend(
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
    return local, args.ckpt, {
        "target_mode": "osrt_local",
        "backend": local.engine.backend,
        "quant_bits": local.engine.quant_bits,
        "kv_quant": local.engine.kv_quant or "bf16",
        "max_len": args.max_len,
    }


def _write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dest


def _collect_replay_if_requested(
    args: argparse.Namespace,
    validator: TrajectoryValidator,
) -> list[dict[str, Any]]:
    if not args.out_replay and args.mode not in ("scripted", "both"):
        return []
    local_packs = list(args.local_pack) if args.local_pack else None
    raw_replay = build_general_replay_records(
        seed=args.seed,
        local_pack_paths=local_packs,
        target_count=args.replay_count,
    )
    valid, _ = validator.filter_records(raw_replay)
    return valid


def _write_outputs(
    args: argparse.Namespace,
    trajectories: list[dict[str, Any]],
    replay_records: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    if args.out_trajectories:
        _write_jsonl(args.out_trajectories, trajectories)
    if args.out_replay:
        _write_jsonl(args.out_replay, replay_records)
    if args.out_stats:
        stats_p = Path(args.out_stats)
        stats_p.parent.mkdir(parents=True, exist_ok=True)
        stats_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_collection(
    args: argparse.Namespace,
    *,
    injected_backend: AgentModelBackend | None = None,
) -> dict[str, Any]:
    buckets = _parse_buckets(args.bucket)
    tasks = build_star_training_tasks(
        seed=args.seed,
        buckets=buckets,
        num_tasks=(args.num_tasks if args.num_tasks > 0 else None),
    )
    validator = TrajectoryValidator(max_consecutive_repeats=1)
    trajectories: list[dict[str, Any]] = []
    scripted_stats: dict[str, Any] | None = None
    self_star_stats: dict[str, Any] | None = None
    ckpt_path: str | None = None
    target_settings: dict[str, Any] = {}

    if args.mode in ("scripted", "both"):
        scripted_recs, scripted_stats = generate_scripted_star_seeds(
            tasks,
            seed=args.seed,
            max_turns=args.max_turns,
            bash_timeout_sec=args.bash_timeout,
        )
        valid_scripted, _ = validator.filter_records(scripted_recs)
        trajectories.extend(valid_scripted)

    if args.mode in ("self_star", "both"):
        backend, ckpt_path, target_settings = (
            (injected_backend, None, {"target_mode": "injected_backend"})
            if injected_backend is not None
            else _build_backend(args)
        )
        collector = SelfStarRolloutCollector(
            backend,
            samples_per_task=args.samples_per_task,
            temperature=args.temperature,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            bash_timeout_sec=args.bash_timeout,
            validator=validator,
            quiet=args.quiet,
        )
        self_recs, self_star_stats = collector.collect(tasks, seed=args.seed)
        trajectories.extend(self_recs)

    replay_records = _collect_replay_if_requested(args, validator)
    provenance = collect_harness_provenance(
        ckpt_path,
        eval_name="collect_star_rollouts",
        eval_version=COLLECTOR_VERSION,
        settings={
            "mode": args.mode,
            "seed": args.seed,
            "num_tasks": len(tasks),
            "buckets": buckets or list(BUCKETS),
            "samples_per_task": args.samples_per_task,
            "temperature": args.temperature,
            "max_turns": args.max_turns,
            "max_tokens": args.max_tokens,
            **target_settings,
        },
    )
    summary: dict[str, Any] = {
        "mode": args.mode,
        "seed": args.seed,
        "num_tasks": len(tasks),
        "total_trajectories_written": len(trajectories),
        "replay_records": len(replay_records),
        "scripted": scripted_stats,
        "self_star": self_star_stats,
        "out_trajectories": args.out_trajectories or None,
        "out_replay": args.out_replay or None,
        "provenance": provenance,
    }
    _write_outputs(args, trajectories, replay_records, summary)

    if not args.quiet:
        print(
            f"[collect-star] mode={args.mode} tasks={len(tasks)} "
            f"trajectories={len(trajectories)} replay={len(replay_records)}",
            flush=True,
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        run_collection(args)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
