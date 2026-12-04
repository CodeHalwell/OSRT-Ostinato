"""Exact-Vocab Dual-Teacher Knowledge Distillation (Track KD) for OSRT-Ostinato v7.

Closes parametric world/STEM/commonsense knowledge gaps without breaking
post-trained instruction following, tool calling, legal grounding, or 256K
long-context calibration:

  1. Knowledge microbatches (default 5/8 = 62.5%):
     High-density knowledge corpora (Cosmopedia-v2, FineWeb-Edu, Nemotron STEM
     SFT/RQA/Math Textbooks, Nemotron Code Synthetic QA, StackExchange) with
     exact full-vocab CE + temperature-scaled forward KL against frozen
     `HuggingFaceTB/SmolLM2-1.7B` (Apache 2.0, bit-exact 49,152 base vocab
     match — 0 diffs across IDs 0..49151).
  2. Replay anchor microbatches (default 3/8 = 37.5%):
     Packed SFT/tool/legal/finance/long-context/abstention replay
     (`FullSFTV2Config` streams, `pack_eos_boundaries=True`) with CE + KL
     against a frozen copy of the starting OSRT checkpoint across the full
     49,184-token OSRT vocabulary (including all 32 control/epistemic tokens).

Both teachers and the student avoid materialising full `(B, S, V)` fp32 logits
via a checkpointed chunked linear CE+KL kernel (~200 MB peak logit VRAM).

Usage:
    PYTHONPATH=src .venv/bin/python scripts/train_kd.py \
        --ckpt checkpoints/long_rag_refresh/osrt_final.pt \
        --steps 2500 --stop-step 500 --out-dir checkpoints/kd_v1
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osrt.config import OSRTConfig  # noqa: E402
from osrt.data import make_loader  # noqa: E402
from osrt.fused_ce import fused_linear_cross_entropy  # noqa: E402
from osrt.model import (  # noqa: E402
    OSRTForCausalLM,
)
from osrt.muon import HybridMuonAdamW, Muon, build_param_groups  # noqa: E402
from osrt.sft_data import make_sft_loader  # noqa: E402
from osrt.train import (  # noqa: E402
    _reset_router_balance_accumulators,
    apply_router_balance_updates,
    load_model_state_or_raise,
    run_eval,
    set_router_gumbel_tau,
)
from osrt.train_config import FullSFTV2Config  # noqa: E402
from osrt.train_main import _exp_loop_weights  # noqa: E402

SMOLLM2_BASE_VOCAB = 49_152


def default_knowledge_datasets() -> list[dict]:
    """Verified high-density world/STEM/CS knowledge streams."""
    return [
        dict(
            name="cosmopedia-v2",
            hf_id="HuggingFaceTB/smollm-corpus",
            hf_config="cosmopedia-v2",
            weight=0.30,
        ),
        dict(
            name="fineweb-edu",
            hf_id="HuggingFaceFW/fineweb-edu",
            weight=0.20,
        ),
        dict(
            name="nemotron-stem-sft",
            hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
            hf_config="Nemotron-Pretraining-STEM-SFT",
            weight=0.15,
        ),
        dict(
            name="nemotron-rqa",
            hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
            hf_config="Nemotron-Pretraining-RQA",
            weight=0.15,
        ),
        dict(
            name="nemotron-code-syn-qa",
            hf_id="nvidia/Nemotron-Pretraining-Code-v2",
            hf_config="Synthetic-Question-Answering",
            weight=0.10,
        ),
        dict(
            name="stackexchange",
            hf_id="common-pile/stackexchange_filtered",
            weight=0.05,
        ),
        dict(
            name="nemotron-math-textbooks",
            hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
            hf_config="Nemotron-Pretraining-Math-Textbooks",
            weight=0.05,
        ),
    ]


_FAST_REPLAY_NAMES = {
    "dolci-instruct": 0.14,
    "nemotron-if-chat-v4-len": 0.08,
    "nemotron-if-chat-v4-mt": 0.08,
    "opencodeinstruct": 0.14,
    "openmathinstruct-2": 0.12,
    "when2call-sft": 0.08,
    "nemotron-agentic-v4-tools": 0.10,
    "legal-rag-grounded": 0.07,
    "nemotron-finance-doc-grounded": 0.07,
    "nemotron-qa-abstention": 0.05,
    "anti-sycophancy": 0.04,
    "longwriter-6k": 0.03,
}


def default_replay_datasets(seq_len: int) -> list[dict]:
    """Curated 12-stream FullSFTV2 replay mix covering IF, code, math, tools,
    legal, finance, abstention, anti-sycophancy, and long writing."""
    out = []
    for d in FullSFTV2Config._phase_spec["sft"]["datasets"]:
        w = _FAST_REPLAY_NAMES.get(d["name"])
        if w is not None:
            out.append(
                {
                    **d,
                    "weight": w,
                    "max_tokens": min(int(d.get("max_tokens", seq_len)), seq_len),
                }
            )
    return out


class _AsyncPrefetch:
    """Background thread prefetcher overlapping HF streaming/BPE with GPU compute."""

    def __init__(self, loader, maxsize: int = 6) -> None:
        self.loader = loader
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            it = iter(self.loader)
            while not self._stop.is_set():
                item = next(it)
                while not self._stop.is_set():
                    try:
                        self._q.put(("ok", item), timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # noqa: BLE001
            self._q.put(("err", exc))

    def __next__(self):
        kind, payload = self._q.get()
        if kind == "err":
            raise payload
        return payload

    def close(self) -> None:
        self._stop.set()


def prepare_smol_teacher_inputs(
    input_ids: Tensor,
    labels: Tensor,
    *,
    base_vocab_size: int = SMOLLM2_BASE_VOCAB,
    smol_eos_id: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Map OSRT control tokens (>=49152) to SmolLM2's `<|endoftext|>` (0) and
    return `(teacher_input_ids, shift_labels, kl_mask)` where `kl_mask` selects
    only intra-document base-vocab tokens (`0..base_vocab_size-1`)."""
    t_input_ids = input_ids.masked_fill(input_ids >= base_vocab_size, smol_eos_id)
    shift_labels = labels[:, 1:].contiguous()
    prev_ids = input_ids[:, :-1]
    kl_mask = (
        (shift_labels != -100)
        & (shift_labels >= 0)
        & (shift_labels < base_vocab_size)
        & (prev_ids < base_vocab_size)
    )
    return t_input_ids, shift_labels, kl_mask


def chunked_linear_ce_kl(
    student_hidden: Tensor,
    student_lm_w: Tensor,
    teacher_hidden: Tensor,
    teacher_lm_w: Tensor,
    shift_labels: Tensor,
    kl_mask: Tensor,
    *,
    ce_vocab_size: int,
    kl_vocab_size: int,
    alpha_ce: float = 0.35,
    alpha_kl: float = 0.65,
    temperature: float = 2.0,
    chunk_size: int = 1024,
) -> tuple[Tensor, float, float]:
    """Memory-bounded exact full-vocabulary CE + temperature-scaled forward KL.

    Computes exact CE over `ce_vocab_size` and exact KL over `kl_vocab_size`
    using a checkpointed loop over token chunks of size `chunk_size`. Peak logit
    memory is `O(chunk_size * ce_vocab_size)` (~200 MB at chunk_size=1024).
    """
    s_flat = student_hidden.reshape(-1, student_hidden.shape[-1])
    t_flat = teacher_hidden.detach().reshape(-1, teacher_hidden.shape[-1])
    y_flat = shift_labels.reshape(-1)
    km_flat = kl_mask.reshape(-1)

    n_tokens = s_flat.shape[0]
    n_ce = int((y_flat != -100).sum().item())
    n_kl = int(km_flat.sum().item())
    if n_ce == 0 and n_kl == 0:
        zero = s_flat.sum() * 0.0
        return zero, 0.0, 0.0

    inv_t = 1.0 / max(temperature, 1e-4)
    t_sq = temperature * temperature
    s_w_ce = student_lm_w[:ce_vocab_size]
    t_w_kl = teacher_lm_w[:kl_vocab_size].detach()

    def _chunk_fn(
        sh: Tensor, sw: Tensor, th: Tensor, tw: Tensor, y: Tensor, km: Tensor,
    ) -> tuple[Tensor, Tensor]:
        s_logits = F.linear(sh, sw).float()
        ce_sum = F.cross_entropy(s_logits, y, ignore_index=-100, reduction="sum")
        if bool(km.any()):
            s_k = s_logits[km, :kl_vocab_size]
            with torch.no_grad():
                t_k = F.linear(th[km], tw).float()
                log_pt = F.log_softmax(t_k * inv_t, dim=-1)
            log_ps = F.log_softmax(s_k * inv_t, dim=-1)
            kl_sum = F.kl_div(log_ps, log_pt, log_target=True, reduction="sum") * t_sq
        else:
            kl_sum = s_logits.sum() * 0.0
        return ce_sum, kl_sum

    ce_total = s_flat.new_zeros((), dtype=torch.float32)
    kl_total = s_flat.new_zeros((), dtype=torch.float32)
    use_ckpt = s_flat.requires_grad or s_w_ce.requires_grad

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        args_chunk = (
            s_flat[start:end],
            s_w_ce,
            t_flat[start:end],
            t_w_kl,
            y_flat[start:end],
            km_flat[start:end],
        )
        if use_ckpt:
            ce_c, kl_c = grad_checkpoint(_chunk_fn, *args_chunk, use_reentrant=False)
        else:
            ce_c, kl_c = _chunk_fn(*args_chunk)
        ce_total = ce_total + ce_c
        kl_total = kl_total + kl_c

    ce_mean = ce_total / max(n_ce, 1) if n_ce > 0 else ce_total * 0.0
    kl_mean = kl_total / max(n_kl, 1) if n_kl > 0 else kl_total * 0.0
    total = alpha_ce * ce_mean + alpha_kl * kl_mean
    return total, float(ce_mean.detach().item()), float(kl_mean.detach().item())


def compute_kd_lr_factor(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    lr_schedule: str = "wsd",
    wsd_decay_frac: float = 0.15,
    min_ratio: float = 0.1,
) -> float:
    """LR multiplier in `[min_ratio, 1.0]` for WSD or cosine schedules."""
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    if lr_schedule == "wsd":
        decay_steps = max(1, int(round(total_steps * wsd_decay_frac)))
        decay_start = max(warmup_steps, total_steps - decay_steps)
        if step < decay_start:
            return 1.0
        prog = min(1.0, (step - decay_start) / max(decay_steps, 1))
        return 1.0 - (1.0 - min_ratio) * prog
    prog = min(1.0, (step - warmup_steps) / max(total_steps - warmup_steps, 1))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _latest_kd_ckpt(out_dir: Path, prefix: str = "osrt_kd") -> Path | None:
    best_step = -1
    best_path: Path | None = None
    pat = re.compile(rf"^{re.escape(prefix)}_(?:rescue_)?step_(\d+)\.pt$")
    for p in out_dir.glob(f"{prefix}_*step_*.pt"):
        m = pat.match(p.name)
        if m and int(m.group(1)) > best_step:
            best_step = int(m.group(1))
            best_path = p
    return best_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exact-vocab Dual-Teacher KD for OSRT v7.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--tokenizer-path", type=str, default=str(REPO_ROOT / "tokenizer"))
    p.add_argument("--teacher-model", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--no-anchor", action="store_true", help="disable frozen OSRT replay anchor")
    p.add_argument("--dummy-teacher", action="store_true", help="tiny self-teacher for CPU tests")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--stop-step", type=int, default=0, help="optional early stop on full schedule")
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=("wsd", "cosine"))
    p.add_argument("--wsd-decay-frac", type=float, default=0.15)
    p.add_argument("--peak-lr", type=float, default=2e-5)
    p.add_argument("--min-lr", type=float, default=2e-6)
    p.add_argument("--muon-lr", type=float, default=6e-4)
    p.add_argument("--muon-min-lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--know-micros", type=int, default=3)
    p.add_argument("--replay-micros", type=int, default=1)
    p.add_argument("--know-alpha-ce", type=float, default=0.35)
    p.add_argument("--know-alpha-kl", type=float, default=0.65)
    p.add_argument("--replay-alpha-ce", type=float, default=0.25)
    p.add_argument("--replay-alpha-kl", type=float, default=0.75)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--chunk-size", type=int, default=2048)
    p.add_argument("--aux-loop-scale", type=float, default=0.0)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-steps", type=int, default=20)
    p.add_argument("--ckpt-interval", type=int, default=250)
    p.add_argument("--keep-remote", type=int, default=2)
    p.add_argument("--local-jsonl", type=str, default="", help="offline test data path")
    p.add_argument("--hf-repo", type=str, default="")
    p.add_argument("--wandb-project", type=str, default="osrt")
    p.add_argument("--wandb-run-name", type=str, default="osrt-v7-kd-v1")
    p.add_argument("--wandb-run-id", type=str, default="")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--out-dir", type=str, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    grad_accum = args.know_micros + args.replay_micros
    if grad_accum <= 0:
        raise ValueError("know_micros + replay_micros must be > 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    t_dtype = torch.bfloat16 if use_amp else torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sync = None
    if args.hf_repo:
        from scripts import hf_ckpt_sync as sync

        sync.pull_latest(args.hf_repo, str(out_dir), "osrt_kd")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    init_sd = ckpt.get("model_state_dict", ckpt)
    saved_cfg = ckpt.get("config")
    if not isinstance(saved_cfg, dict) or not saved_cfg:
        raise RuntimeError(f"Checkpoint {args.ckpt} missing saved config dict")
    cfg = OSRTConfig.from_dict(saved_cfg)
    cfg.mtp_loss_weight = 0.0
    if args.aux_loop_scale <= 0.0:
        cfg.aux_loop_loss_weight = 0.0
        cfg.loop_improvement_loss_weight = 0.0
    else:
        cfg.per_loop_aux_weights = _exp_loop_weights(
            max(1, cfg.recursive_loops - 1), 3.0,
        )
    cfg.fused_cross_entropy_chunks = max(4, args.seq_len // args.chunk_size)
    last_shape = ckpt.get("model_shape")

    student = OSRTForCausalLM(copy.deepcopy(cfg))
    load_model_state_or_raise(
        student, init_sd, context="kd student", allow_rope_recompute=True,
    )
    student.to(device=device).train()
    student.model._osrt_grad_ckpt = use_amp
    student.set_moe_telemetry(False)
    set_router_gumbel_tau(student, 0.0)

    # Anchor teacher: frozen copy of init OSRT checkpoint (full 49,184 vocab)
    anchor: OSRTForCausalLM | None = None
    if args.replay_micros > 0 and not args.no_anchor:
        anchor = OSRTForCausalLM(copy.deepcopy(cfg))
        load_model_state_or_raise(
            anchor, init_sd, context="kd anchor", allow_rope_recompute=True,
        )
        anchor.to(device=device, dtype=t_dtype).eval()
        anchor.set_moe_telemetry(False)
        for param in anchor.parameters():
            param.requires_grad_(False)
    del ckpt, init_sd

    # Knowledge teacher: frozen SmolLM2-1.7B (or dummy self-teacher on CPU smoke)
    know_teacher = None
    know_teacher_backbone = None
    know_teacher_lm_w: Tensor | None = None
    know_base_vocab = SMOLLM2_BASE_VOCAB
    if args.know_micros > 0:
        if args.dummy_teacher:
            know_teacher = copy.deepcopy(student).to(device=device, dtype=t_dtype).eval()
            for param in know_teacher.parameters():
                param.requires_grad_(False)
            know_teacher_backbone = know_teacher.model
            know_teacher_lm_w = know_teacher.model.embedding.weight
            know_base_vocab = min(SMOLLM2_BASE_VOCAB, cfg.real_vocab_size)
        else:
            from transformers import AutoModelForCausalLM

            print(f"[kd] loading knowledge teacher {args.teacher_model}...", flush=True)
            know_teacher = AutoModelForCausalLM.from_pretrained(
                args.teacher_model,
                dtype=t_dtype,
                attn_implementation="sdpa" if use_amp else "eager",
            ).to(device=device).eval()
            for param in know_teacher.parameters():
                param.requires_grad_(False)
            know_teacher_backbone = know_teacher.model
            know_teacher_lm_w = know_teacher.lm_head.weight
            know_base_vocab = int(know_teacher.config.vocab_size)
            assert know_base_vocab <= cfg.real_vocab_size, (
                f"Teacher vocab {know_base_vocab} > student real_vocab {cfg.real_vocab_size}"
            )
            print(
                f"[kd] teacher ready: vocab={know_base_vocab}, "
                f"hidden={know_teacher.config.hidden_size}, "
                f"max_pos={know_teacher.config.max_position_embeddings}",
                flush=True,
            )

    if use_amp and not args.no_compile:
        import torch._dynamo as _dynamo

        _min_cache = max(64, cfg.recursive_loops * 12)
        if hasattr(_dynamo.config, "recompile_limit"):
            _dynamo.config.recompile_limit = max(_dynamo.config.recompile_limit, _min_cache)
        if hasattr(_dynamo.config, "cache_size_limit"):
            _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, _min_cache)
        if hasattr(_dynamo.config, "accumulated_recompile_limit"):
            _dynamo.config.accumulated_recompile_limit = max(
                _dynamo.config.accumulated_recompile_limit, _min_cache * 8,
            )
        if getattr(cfg, "moe_grouped_gemm", False):
            _dynamo.config.capture_scalar_outputs = True
            _dynamo.config.capture_dynamic_output_shape_ops = True
        student.model._compiled_blocks = [
            torch.compile(blk) for blk in student.model.blocks
        ]
        if anchor is not None:
            anchor.model._compiled_blocks = [
                torch.compile(blk) for blk in anchor.model.blocks
            ]
        if know_teacher_backbone is not None and not args.dummy_teacher:
            know_teacher_backbone = torch.compile(know_teacher_backbone)
        print("[kd] torch.compile enabled on student, anchor, and knowledge teacher", flush=True)

    # Hybrid Muon + AdamW optimiser matching OSRT midtrain/SFT
    muon_params, adamw_groups = build_param_groups(
        student.named_parameters(),
        weight_decay=args.weight_decay,
        per_head_attn=True,
        head_dim=cfg.head_dim,
    )
    muon = Muon(
        muon_params,
        lr=args.muon_lr,
        momentum=0.95,
        nesterov=True,
        ns_steps=8,
        ns_stable_steps=2,
        update_rms=0.18,
        weight_decay=args.weight_decay,
    )
    adamw = torch.optim.AdamW(
        adamw_groups, lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-8,
    )
    optimizer = HybridMuonAdamW(muon, adamw)

    start_step = 0
    know_resume_state = None
    replay_resume_state = None
    resume_path = _latest_kd_ckpt(out_dir, "osrt_kd")
    if resume_path is not None:
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        load_model_state_or_raise(
            student, rck["model_state_dict"],
            context=f"kd resume {resume_path.name}", allow_rope_recompute=True,
        )
        if "optimizer_state_dict" in rck:
            optimizer.load_state_dict(rck["optimizer_state_dict"])
        start_step = int(rck.get("step", 0))
        know_resume_state = rck.get("know_data_state")
        replay_resume_state = rck.get("replay_data_state")
        print(f"[kd] resumed from {resume_path.name} (step {start_step})", flush=True)
        del rck

    stop_step = args.stop_step if args.stop_step > 0 else args.steps
    stop_step = min(stop_step, args.steps)
    if start_step >= stop_step:
        print(f"[kd] already at step {start_step} >= stop_step {stop_step}", flush=True)
        return

    # Data loaders
    know_loader = None
    know_it = None
    if args.know_micros > 0:
        if args.local_jsonl:
            k_ds = [
                dict(
                    name="local-know",
                    hf_id="local",
                    local_jsonl=args.local_jsonl,
                    format="sft",
                    weight=1.0,
                    max_tokens=args.seq_len,
                )
            ]
            know_loader = make_sft_loader(
                k_ds, args.seq_len, args.tokenizer_path, args.batch_size,
                seed=42, resume_state=know_resume_state,
            )
        else:
            know_loader = make_loader(
                default_knowledge_datasets(),
                args.seq_len,
                args.tokenizer_path,
                args.batch_size,
                step_num=start_step,
                num_workers=0,
                resume_state=know_resume_state,
            )
        know_it = _AsyncPrefetch(know_loader) if not args.local_jsonl else iter(know_loader)

    replay_loader = None
    replay_it = None
    if args.replay_micros > 0:
        if args.local_jsonl:
            r_ds = [
                dict(
                    name="local-replay",
                    hf_id="local",
                    local_jsonl=args.local_jsonl,
                    format="sft",
                    weight=1.0,
                    max_tokens=args.seq_len,
                )
            ]
        else:
            r_ds = default_replay_datasets(args.seq_len)
        replay_loader = make_sft_loader(
            r_ds, args.seq_len, args.tokenizer_path, args.batch_size,
            seed=137, resume_state=replay_resume_state,
        )
        replay_it = _AsyncPrefetch(replay_loader) if not args.local_jsonl else iter(replay_loader)

    wb = None
    if not args.no_wandb and os.environ.get("WANDB_API_KEY"):
        import wandb

        id_file = out_dir / "wandb_run_id.txt"
        run_id = args.wandb_run_id or (
            id_file.read_text().strip() if id_file.is_file() else ""
        )
        wb = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            id=run_id or None,
            resume="allow",
            config=vars(args),
        )
        if wb is not None:
            id_file.write_text(wb.id)

    def _eval_fineweb(step_num: int) -> dict[str, float]:
        if args.local_jsonl or args.eval_steps <= 0:
            return {}
        student.eval()
        m = run_eval(
            student, args.tokenizer_path, 4096, 2, args.eval_steps, device,
        )
        student.train()
        print(
            f"[kd] eval step {step_num:4d} | fineweb {m['eval/loss']:.4f} "
            f"ppl {m['eval/perplexity']:.2f}",
            flush=True,
        )
        if wb is not None:
            wb.log(
                {
                    "eval/fineweb_loss": m["eval/loss"],
                    "eval/fineweb_ppl": m["eval/perplexity"],
                },
                step=step_num,
            )
        return m

    def _save_ckpt(path: Path, step_num: int, *, weights_only: bool = False) -> None:
        tmp = path.with_suffix(".pt.tmp")
        payload: dict = {
            "step": step_num,
            "config": cfg.to_dict(),
            "model_shape": last_shape,
            "training_stage": "kd_v1",
            "teacher_model": args.teacher_model,
            "model_state_dict": student.state_dict(),
        }
        if not weights_only:
            payload["optimizer_state_dict"] = optimizer.state_dict()
            if know_loader is not None and hasattr(know_loader.dataset, "state_dict"):
                payload["know_data_state"] = know_loader.dataset.state_dict()
            if replay_loader is not None and hasattr(replay_loader.dataset, "state_dict"):
                payload["replay_data_state"] = replay_loader.dataset.state_dict()
        torch.save(payload, tmp)
        os.replace(tmp, path)

    if start_step == 0:
        _eval_fineweb(0)

    tokens_per_step = args.batch_size * args.seq_len * grad_accum
    print(
        f"[kd] start={start_step} stop={stop_step}/{args.steps} | "
        f"tok/step={tokens_per_step:,} (know={args.know_micros} replay={args.replay_micros}) | "
        f"lr={args.peak_lr:.1e}/{args.muon_lr:.1e} ({args.lr_schedule})",
        flush=True,
    )

    t_start = time.time()
    min_ratio_adam = args.min_lr / max(args.peak_lr, 1e-12)
    min_ratio_muon = args.muon_min_lr / max(args.muon_lr, 1e-12)
    aux_w = float(getattr(cfg, "aux_loop_loss_weight", 0.0)) * args.aux_loop_scale
    per_loop_w = list(cfg.per_loop_aux_weights or [])

    for step in range(start_step, stop_step):
        t_step = time.time()
        f_adam = compute_kd_lr_factor(
            step,
            total_steps=args.steps,
            warmup_steps=args.warmup_steps,
            lr_schedule=args.lr_schedule,
            wsd_decay_frac=args.wsd_decay_frac,
            min_ratio=min_ratio_adam,
        )
        f_muon = compute_kd_lr_factor(
            step,
            total_steps=args.steps,
            warmup_steps=args.warmup_steps,
            lr_schedule=args.lr_schedule,
            wsd_decay_frac=args.wsd_decay_frac,
            min_ratio=min_ratio_muon,
        )
        cur_adam_lr = args.peak_lr * f_adam
        cur_muon_lr = args.muon_lr * f_muon
        for g in muon.param_groups:
            g["lr"] = cur_muon_lr
        for g in adamw.param_groups:
            g["lr"] = cur_adam_lr

        optimizer.zero_grad(set_to_none=True)
        k_ce_sum = k_kl_sum = r_ce_sum = r_kl_sum = aux_sum = total_sum = 0.0
        data_s = 0.0

        # Build interleaved schedule: knowledge microbatches + replay microbatches
        schedule = [("know", i) for i in range(args.know_micros)] + [
            ("replay", i) for i in range(args.replay_micros)
        ]

        for kind, _ in schedule:
            if kind == "know":
                assert know_it is not None and know_teacher_backbone is not None
                assert know_teacher_lm_w is not None
                td0 = time.time()
                input_ids, labels = next(know_it)
                data_s += time.time() - td0
                input_ids = input_ids.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                t_ids, shift_labels, kl_mask = prepare_smol_teacher_inputs(
                    input_ids, labels, base_vocab_size=know_base_vocab,
                )
                with torch.no_grad(), torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=use_amp,
                ):
                    if args.dummy_teacher:
                        t_hidden, *_ = know_teacher_backbone(input_ids)
                    else:
                        t_hidden = know_teacher_backbone(
                            input_ids=t_ids, use_cache=False,
                        ).last_hidden_state

                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=use_amp,
                ):
                    s_hidden, loop_rms, bal, z_l, seq_bal, _ = student.model(input_ids)
                    kd_loss, ce_v, kl_v = chunked_linear_ce_kl(
                        s_hidden[:, :-1, :],
                        student.model.embedding.weight,
                        t_hidden[:, :-1, :],
                        know_teacher_lm_w,
                        shift_labels,
                        kl_mask,
                        ce_vocab_size=cfg.real_vocab_size,
                        kl_vocab_size=know_base_vocab,
                        alpha_ce=args.know_alpha_ce,
                        alpha_kl=args.know_alpha_kl,
                        temperature=args.temperature,
                        chunk_size=args.chunk_size,
                    )
                    n_moe = cfg.num_blocks * max(1, len(loop_rms))
                    aux_loss = (
                        cfg.router_aux_loss_coeff * (bal / n_moe)
                        + cfg.router_z_loss_coeff * (z_l / n_moe)
                        + cfg.router_seq_balance_loss_coeff * (seq_bal / n_moe)
                    )
                    if aux_w > 0.0 and student.model.last_intermediate_hiddens:
                        loop_ce = s_hidden.new_zeros((), dtype=torch.float32)
                        for idx, h_l in enumerate(student.model.last_intermediate_hiddens):
                            h_n = student.model.norm_out(h_l)
                            w_i = per_loop_w[idx] if idx < len(per_loop_w) else 1.0
                            loop_ce = loop_ce + w_i * fused_linear_cross_entropy(
                                h_n[:, :-1, :].reshape(-1, h_n.shape[-1]),
                                student.model.embedding.weight,
                                shift_labels.reshape(-1),
                                real_vocab_size=cfg.real_vocab_size,
                                ignore_index=-100,
                                n_chunks=cfg.fused_cross_entropy_chunks,
                            )
                        aux_loss = aux_loss + aux_w * loop_ce
                    micro_loss = (kd_loss + aux_loss) / grad_accum
                micro_loss.backward()
                k_ce_sum += ce_v / max(args.know_micros, 1)
                k_kl_sum += kl_v / max(args.know_micros, 1)
                aux_sum += float(aux_loss.detach().item()) / grad_accum
                total_sum += float((kd_loss + aux_loss).detach().item()) / grad_accum
            else:
                assert replay_it is not None
                td0 = time.time()
                input_ids, labels = next(replay_it)
                data_s += time.time() - td0
                input_ids = input_ids.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                shift_labels = labels[:, 1:].contiguous()
                eos_boundary = input_ids[:, :-1] == cfg.eos_token_id
                shift_labels = shift_labels.masked_fill(eos_boundary, -100)
                kl_mask = shift_labels != -100

                a_hidden = None
                if anchor is not None:
                    with torch.no_grad(), torch.amp.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=use_amp,
                    ):
                        a_hidden, *_ = anchor.model(input_ids)

                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=use_amp,
                ):
                    s_hidden, loop_rms, bal, z_l, seq_bal, _ = student.model(input_ids)
                    if anchor is not None and a_hidden is not None:
                        kd_loss, ce_v, kl_v = chunked_linear_ce_kl(
                            s_hidden[:, :-1, :],
                            student.model.embedding.weight,
                            a_hidden[:, :-1, :],
                            anchor.model.embedding.weight,
                            shift_labels,
                            kl_mask,
                            ce_vocab_size=cfg.real_vocab_size,
                            kl_vocab_size=cfg.real_vocab_size,
                            alpha_ce=args.replay_alpha_ce,
                            alpha_kl=args.replay_alpha_kl,
                            temperature=args.temperature,
                            chunk_size=args.chunk_size,
                        )
                    else:
                        ce_t = fused_linear_cross_entropy(
                            s_hidden[:, :-1, :].reshape(-1, s_hidden.shape[-1]),
                            student.model.embedding.weight,
                            shift_labels.reshape(-1),
                            real_vocab_size=cfg.real_vocab_size,
                            ignore_index=-100,
                            n_chunks=cfg.fused_cross_entropy_chunks,
                        )
                        kd_loss = ce_t
                        ce_v, kl_v = float(ce_t.detach().item()), 0.0

                    n_moe = cfg.num_blocks * max(1, len(loop_rms))
                    aux_loss = (
                        cfg.router_aux_loss_coeff * (bal / n_moe)
                        + cfg.router_z_loss_coeff * (z_l / n_moe)
                        + cfg.router_seq_balance_loss_coeff * (seq_bal / n_moe)
                    )
                    micro_loss = (kd_loss + aux_loss) / grad_accum
                micro_loss.backward()
                r_ce_sum += ce_v / max(args.replay_micros, 1)
                r_kl_sum += kl_v / max(args.replay_micros, 1)
                aux_sum += float(aux_loss.detach().item()) / grad_accum
                total_sum += float((kd_loss + aux_loss).detach().item()) / grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(
            student.parameters(), args.grad_clip,
        )
        step_num = step + 1
        if torch.isfinite(grad_norm):
            optimizer.step()
            apply_router_balance_updates(student)
        else:
            optimizer.zero_grad(set_to_none=True)
            _reset_router_balance_accumulators(student)
            print(f"[kd] step {step_num}: non-finite grad_norm, skipped", flush=True)

        dt = max(time.time() - t_step, 1e-6)
        tok_s = tokens_per_step / dt

        if step_num % args.log_interval == 0 or step_num == start_step + 1 or step_num == stop_step:
            vram_gb = (
                torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0
            )
            print(
                f"[kd] step {step_num:4d}/{args.steps} | loss {total_sum:.4f} | "
                f"k_ce {k_ce_sum:.4f} k_kl {k_kl_sum:.4f} | "
                f"r_ce {r_ce_sum:.4f} r_kl {r_kl_sum:.4f} | aux {aux_sum:.4f} | "
                f"gn {float(grad_norm):.2f} | lr {cur_adam_lr:.2e}/{cur_muon_lr:.2e} | "
                f"{tok_s:,.0f} tok/s (data {data_s:.1f}s/{dt:.1f}s) | "
                f"vram {vram_gb:.1f}GB | {time.time() - t_start:.0f}s",
                flush=True,
            )
            if wb is not None:
                wb.log(
                    {
                        "kd/loss": total_sum,
                        "kd/know_ce": k_ce_sum,
                        "kd/know_kl": k_kl_sum,
                        "kd/replay_ce": r_ce_sum,
                        "kd/replay_kl": r_kl_sum,
                        "kd/aux_loss": aux_sum,
                        "kd/grad_norm": float(grad_norm),
                        "kd/lr_adam": cur_adam_lr,
                        "kd/lr_muon": cur_muon_lr,
                        "kd/tok_s": tok_s,
                    },
                    step=step_num,
                )

        if args.eval_interval > 0 and step_num % args.eval_interval == 0:
            _eval_fineweb(step_num)

        if step_num % args.ckpt_interval == 0 or step_num == stop_step:
            ck_path = out_dir / f"osrt_kd_step_{step_num}.pt"
            _save_ckpt(ck_path, step_num, weights_only=False)
            print(f"[kd] saved {ck_path.name}", flush=True)
            if sync is not None and args.hf_repo:
                ok = sync.flush(
                    args.hf_repo,
                    str(out_dir),
                    "osrt_kd",
                    keep_remote=args.keep_remote,
                )
                if not ok:
                    print(f"[kd] WARNING: HF flush returned False for {ck_path.name}", flush=True)

    if stop_step >= args.steps:
        final_path = out_dir / "osrt_kd_final.pt"
        _save_ckpt(final_path, stop_step, weights_only=True)
        print(f"[kd] saved weights-only {final_path.name}", flush=True)
        if args.hf_repo:
            from huggingface_hub import HfApi

            HfApi().upload_file(
                path_or_fileobj=str(final_path),
                path_in_repo="osrt_kd_final.pt",
                repo_id=args.hf_repo,
                commit_message=f"Add osrt_kd_final.pt (step {stop_step})",
            )
            print(f"[kd] pushed {args.hf_repo}/osrt_kd_final.pt", flush=True)

    if hasattr(know_it, "close"):
        know_it.close()
    if hasattr(replay_it, "close"):
        replay_it.close()
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
    os._exit(0)
