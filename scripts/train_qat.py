"""Track Q: Quantisation-Aware Training + Self-Distillation (QAT-KD) for OSRT v7.

Trains a Fake-Quant STE student (`q4` ~510 MB or `q2` ~320 MB) against a frozen
`bf16` teacher from the same post-RL checkpoint with:
  1. Task CE (`alpha_ce = 0.2`)
  2. Temperature-scaled forward KL logit distillation (`alpha_kl = 0.7`, `T = 2.0`)
  3. Per-loop hidden-state trajectory alignment (`alpha_loop = 0.1`, MSE across
     all 6 recursive loops so quantisation noise does not compound across depth)

Usage:
    PYTHONPATH=src .venv/bin/python scripts/train_qat.py \\
        --ckpt checkpoints/rlvr/osrt_final.pt \\
        --mode q4 --steps 1000 --out-dir checkpoints/qat_q4
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osrt.config import OSRTConfig  # noqa: E402
from osrt.eval_provenance import sha256_file_head  # noqa: E402
from osrt.model import OSRTForCausalLM  # noqa: E402
from osrt.quant import attach_qat_wrappers  # noqa: E402
from osrt.train import load_model_state_or_raise  # noqa: E402
from osrt.train_config import FullSFTV2Config  # noqa: E402
from osrt.train_main import _build_model_config, _exp_loop_weights  # noqa: E402


def compute_qat_kd_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: Tensor,
    *,
    student_loop_hiddens: list[Tensor] | None = None,
    teacher_loop_hiddens: list[Tensor] | None = None,
    real_vocab_size: int | None = None,
    alpha_ce: float = 0.2,
    alpha_kl: float = 0.7,
    alpha_loop: float = 0.1,
    temperature: float = 2.0,
) -> tuple[Tensor, dict[str, float]]:
    """Composite QAT-KD + recursive loop-trajectory distillation loss."""
    v = real_vocab_size or student_logits.shape[-1]
    s_shift = student_logits[:, :-1, :v].float()
    t_shift = teacher_logits.detach()[:, :-1, :v].float()
    y_shift = labels[:, 1:].contiguous()

    valid_mask = y_shift != -100
    if not valid_mask.any():
        zero = student_logits.sum() * 0.0
        return zero, {"loss": 0.0, "ce": 0.0, "kl": 0.0, "loop_mse": 0.0}

    ce_loss = F.cross_entropy(
        s_shift.reshape(-1, v), y_shift.reshape(-1), ignore_index=-100,
    )

    s_valid = s_shift[valid_mask]
    t_valid = t_shift[valid_mask]
    inv_t = 1.0 / max(temperature, 1e-4)
    log_p_s = F.log_softmax(s_valid * inv_t, dim=-1)
    log_p_t = F.log_softmax(t_valid * inv_t, dim=-1)
    kl_loss = F.kl_div(log_p_s, log_p_t, log_target=True, reduction="batchmean") * (
        temperature ** 2
    )

    loop_mse = torch.zeros((), device=student_logits.device)
    if (
        alpha_loop > 0.0
        and student_loop_hiddens
        and teacher_loop_hiddens
    ):
        n_loops = min(len(student_loop_hiddens), len(teacher_loop_hiddens))
        if n_loops > 0:
            terms = [
                F.mse_loss(
                    student_loop_hiddens[i].float(),
                    teacher_loop_hiddens[i].detach().float(),
                )
                for i in range(n_loops)
            ]
            loop_mse = torch.stack(terms).mean()

    total = alpha_ce * ce_loss + alpha_kl * kl_loss + alpha_loop * loop_mse
    return total, {
        "loss": float(total.detach().item()),
        "ce": float(ce_loss.detach().item()),
        "kl": float(kl_loss.detach().item()),
        "loop_mse": float(loop_mse.detach().item()),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QAT-KD trainer for OSRT-Ostinato v7.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--tokenizer-path", type=str, default=str(REPO_ROOT / "tokenizer"))
    p.add_argument("--mode", type=str, default="q4", choices=("q4", "q2", "nvfp4"))
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--ckpt-interval", type=int, default=250)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--alpha-ce", type=float, default=0.2)
    p.add_argument("--alpha-kl", type=float, default=0.7)
    p.add_argument("--alpha-loop", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--max-pos", type=int, default=262_144)
    p.add_argument("--rope-theta", type=float, default=10_000.0)
    p.add_argument("--yarn-factor", type=float, default=32.0)
    p.add_argument("--loop-sliding-window", type=int, default=8192)
    p.add_argument("--local-jsonl", type=str, default="")
    p.add_argument("--hf-repo", type=str, default="")
    p.add_argument("--run-id", type=str, default="", help="Optional run identifier isolating checkpoint prefixes & resume checks")
    p.add_argument("--out-dir", type=str, required=True)
    return p.parse_args(argv)


def _qat_ckpt_prefix(mode: str, run_id: str = "") -> str:
    import re

    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", (run_id or "").strip()).strip("-")
    return f"osrt_qat_{mode}_{clean}" if clean else f"osrt_qat_{mode}"


def _latest_qat_ckpt(out_dir: Path, mode: str, run_id: str = "") -> Path | None:
    import re

    prefix = _qat_ckpt_prefix(mode, run_id)
    best_step = -1
    best_path: Path | None = None
    pat = re.compile(rf"^{re.escape(prefix)}_step_(\d+)\.pt$")
    for p in out_dir.glob(f"{prefix}_step_*.pt"):
        m = pat.match(p.name)
        if m and int(m.group(1)) > best_step:
            best_step = int(m.group(1))
            best_path = p
    return best_path


def _validate_qat_resume(
    rck: dict,
    *,
    expected_run_id: str,
    expected_base_sha: str | None,
    resume_path: Path,
) -> None:
    saved_run_id = str(rck.get("run_id") or "")
    if expected_run_id and saved_run_id and saved_run_id != expected_run_id:
        raise RuntimeError(
            f"QAT refusing cross-run resume: {resume_path} has run_id={saved_run_id!r}, "
            f"expected {expected_run_id!r}"
        )
    saved_base_sha = rck.get("base_ckpt_sha256_head")
    if expected_base_sha and saved_base_sha and saved_base_sha != expected_base_sha:
        raise RuntimeError(
            f"QAT refusing cross-base resume: {resume_path} started from base sha "
            f"{saved_base_sha[:12]} != current --ckpt sha {expected_base_sha[:12]} "
            "(teacher would disagree with resumed QAT student)"
        )


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)

    saved_cfg = ckpt.get("config")
    if isinstance(saved_cfg, dict) and saved_cfg:
        cfg = OSRTConfig.from_dict(saved_cfg)
        cfg.fused_cross_entropy_chunks = 0
    else:
        rope_scaling = (
            {
                "type": "yarn",
                "factor": args.yarn_factor,
                "original_max_position_embeddings": 8192,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
            }
            if args.yarn_factor > 1.0
            else None
        )
        cfg = _build_model_config(
            args.tokenizer_path,
            legacy_gates=True,
            mtp_loss_weight=0.0,
            per_loop_aux_weights=_exp_loop_weights(5, 3.0),
            max_position_embeddings=args.max_pos,
            rope_theta=args.rope_theta,
            rope_scaling=rope_scaling,
            loop_sliding_window=(
                args.loop_sliding_window if args.loop_sliding_window > 0 else None
            ),
            fused_cross_entropy_chunks=0,
        )

    teacher = OSRTForCausalLM(cfg)
    load_model_state_or_raise(
        teacher, sd, context="qat teacher", allow_rope_recompute=True,
    )
    t_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    teacher.to(device=device, dtype=t_dtype).eval()
    teacher.set_moe_telemetry(False)
    teacher.model.capture_loop_hiddens = True
    teacher.model.capture_loop_hiddens_with_grad = False
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = OSRTForCausalLM(copy.deepcopy(cfg))
    load_model_state_or_raise(
        student, sd, context="qat student", allow_rope_recompute=True,
    )
    wrapped = attach_qat_wrappers(student, mode=args.mode, group_size=args.group_size)
    print(
        f"Attached QAT wrappers ({args.mode}, g={args.group_size}): {wrapped}",
        flush=True,
    )
    student.to(device=device).train()
    student.model._osrt_grad_ckpt = device.type == "cuda"
    student.model.capture_loop_hiddens = True
    student.model.capture_loop_hiddens_with_grad = True
    student.set_moe_telemetry(False)

    opt = torch.optim.AdamW(
        student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_prefix = _qat_ckpt_prefix(args.mode, args.run_id)
    base_ckpt_sha, _ = sha256_file_head(args.ckpt)
    sync = None
    if args.hf_repo:
        from scripts import hf_ckpt_sync as sync
        sync.pull_latest(args.hf_repo, str(out_dir), ckpt_prefix)

    start_step = 0
    resume_data_state = None
    resume_path = _latest_qat_ckpt(out_dir, args.mode, args.run_id)
    if resume_path is not None:
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        _validate_qat_resume(
            rck,
            expected_run_id=args.run_id,
            expected_base_sha=base_ckpt_sha,
            resume_path=resume_path,
        )
        student.load_state_dict(rck["model_state_dict"], strict=True)
        if "optimizer_state_dict" in rck:
            opt.load_state_dict(rck["optimizer_state_dict"])
        start_step = int(rck.get("step", 0))
        resume_data_state = rck.get("data_state")
        print(f"QAT[{args.mode}] resumed from {resume_path} (step {start_step})", flush=True)

    from osrt.sft_data import make_sft_loader
    if args.local_jsonl:
        sft_ds = [
            dict(
                name="local-qat",
                hf_id="local",
                local_jsonl=args.local_jsonl,
                format="sft",
                weight=1.0,
                max_tokens=args.seq_len,
            )
        ]
    else:
        sft_ds = FullSFTV2Config().phases["sft"]["datasets"]
    loader = make_sft_loader(
        sft_ds,
        args.seq_len,
        args.tokenizer_path,
        args.batch_size,
        seed=42,
        resume_state=resume_data_state,
    )
    it = iter(loader)
    t0 = time.time()

    def _save_qat(path: Path, step_num: int) -> None:
        tmp = path.with_suffix(".pt.tmp")
        ds_obj = getattr(loader, "dataset", None)
        data_state = ds_obj.state_dict() if hasattr(ds_obj, "state_dict") else None
        torch.save({
            "step": step_num,
            "run_id": args.run_id,
            "base_ckpt": str(args.ckpt),
            "base_ckpt_sha256_head": base_ckpt_sha,
            "mode": args.mode,
            "group_size": args.group_size,
            "qat_args": vars(args),
            "config": cfg.to_dict(),
            "model_state_dict": student.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "data_state": data_state,
        }, tmp)
        os.replace(tmp, path)

    for step in range(start_step, args.steps):
        if step < args.warmup_steps:
            lr = args.lr * (step + 1) / max(args.warmup_steps, 1)
        else:
            prog = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "loop_mse": 0.0}
        for _ in range(args.grad_accum):
            input_ids, labels = next(it)
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda",
            ):
                t_out = teacher(input_ids, pack_eos_boundaries=True)
                t_loops = list(teacher.model.last_loop_normed_hiddens or [])
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda",
            ):
                s_out = student(
                    input_ids, return_logits=True, pack_eos_boundaries=True,
                )
                s_loops = list(student.model.last_loop_normed_hiddens or [])
                loss, stats = compute_qat_kd_loss(
                    s_out.logits,
                    t_out.logits,
                    labels,
                    student_loop_hiddens=s_loops,
                    teacher_loop_hiddens=t_loops,
                    real_vocab_size=cfg.real_vocab_size,
                    alpha_ce=args.alpha_ce,
                    alpha_kl=args.alpha_kl,
                    alpha_loop=args.alpha_loop,
                    temperature=args.temperature,
                )
            (loss / args.grad_accum).backward()
            for k in agg:
                agg[k] += stats[k] / args.grad_accum

        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
            print(
                f"QAT[{args.mode}] WARN step {step + 1}: non-finite grad_norm={float(gn)}; skipped opt.step()",
                flush=True,
            )
        done_step = step + 1
        if step % 25 == 0 or done_step == args.steps:
            print(
                f"QAT[{args.mode}] step {done_step:4d}/{args.steps} | "
                f"loss {agg['loss']:.4f} (ce {agg['ce']:.4f}, kl {agg['kl']:.4f}, "
                f"loop {agg['loop_mse']:.5f}) | lr {lr:.2e} | {time.time() - t0:.0f}s",
                flush=True,
            )
        if args.ckpt_interval > 0 and done_step % args.ckpt_interval == 0:
            step_path = out_dir / f"{ckpt_prefix}_step_{done_step}.pt"
            _save_qat(step_path, done_step)
            print(f"Saved periodic QAT checkpoint -> {step_path}", flush=True)
            if sync is not None:
                if not sync.flush(args.hf_repo, str(out_dir), ckpt_prefix, keep_remote=3):
                    raise RuntimeError(f"HF flush failed for {step_path}")

    final_path = out_dir / f"{ckpt_prefix}_final.pt"
    _save_qat(final_path, args.steps)
    print(f"Saved QAT checkpoint -> {final_path}", flush=True)
    if sync is not None:
        if not sync.flush(args.hf_repo, str(out_dir), ckpt_prefix, keep_remote=3):
            raise RuntimeError(f"HF flush failed for {final_path}")


if __name__ == "__main__":
    main()
    os._exit(0)
