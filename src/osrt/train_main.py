"""Plain-Python entry point for pretraining outside Modal.

The Modal app (`app.py`) wraps `run_training` in `@app.function`
decorators bound to a Modal Volume for checkpoint persistence. Other
hosts (Lightning AI Studios, on-prem, EC2 spot, anything with a GPU
and persistent disk) don't need any of that — `run_training` is pure
PyTorch and only touches `vol.commit()` after each save, which becomes
a no-op when the underlying disk is already persistent.

Usage (Colab, Lightning Studio, EC2, or local with a CUDA GPU):

    # Required env: WANDB_API_KEY, HF_TOKEN
    python -m osrt.train_main \\
        --tokenizer-path ./tokenizer \\
        --ckpt-dir ./checkpoints/v7 \\
        --hf-repo user/osrt-v7-ckpt        # off-VM checkpoints (Colab)

Resumes automatically from the highest `osrt_step_N.pt` /
`osrt_rescue_step_N.pt` in `--ckpt-dir` (pulled from `--hf-repo` first
when set). To start fresh, point at an empty directory.

`--micro-batch-scale` defaults from the card's memory (1.0 on a 192 GB
B200, 0.5 on a 96 GB RTX PRO 6000, 0.25 on an 80 GB H100) — tokens per
step are unchanged, only micro-batch x accumulation moves. The W&B run
id is kept in `<ckpt-dir>/wandb_run_id.txt` (and mirrored through
`--hf-repo`), so re-runs continue ONE W&B run unless `--wandb-run-id`
says otherwise.

For a short smoke run pass `--total-steps N` with a separate `--ckpt-dir`
and `--no-wandb`; the launch gate of the real shape is
`modal run app.py --sanity` (see app.py).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import secrets
import sys

import torch

from osrt.config import OSRTConfig
from osrt.train import run_training
from osrt.train_config import (
    FullSFTConfig,
    FullSFTLongConfig,
    FullSFTV2Config,
    KnowledgeMidtrainConfig,
    LongContext32KConfig,
    LongContext128KConfig,
    LongContext256KConfig,
    LongRAGRefreshConfig,
    MidtrainConfig,
    MidtrainV5Config,
    PretrainConfig,
)

CONFIGS = {
    "pretrain": PretrainConfig,
    "midtrain": MidtrainConfig,
    "midtrain_v5": MidtrainV5Config,
    "knowledge_midtrain": KnowledgeMidtrainConfig,
    "long_ctx_32k": LongContext32KConfig,
    "long_ctx_128k": LongContext128KConfig,
    "long_ctx_256k": LongContext256KConfig,
    "full_sft": FullSFTConfig,
    "full_sft_v2": FullSFTV2Config,
    "full_sft_long": FullSFTLongConfig,
    "long_rag_refresh": LongRAGRefreshConfig,
}

V5_LINEAGE = frozenset({
    "midtrain_v5",
    "knowledge_midtrain",
    "long_ctx_32k",
    "long_ctx_128k",
    "long_ctx_256k",
    "full_sft_v2",
    "full_sft_long",
    "long_rag_refresh",
})

PRETRAIN_V5_FAMILY = frozenset({
    "midtrain_v5",
    "knowledge_midtrain",
    "long_ctx_32k",
    "long_ctx_128k",
    "long_ctx_256k",
})


def cooldown_schedule(resume_step: int, cooldown_steps: int) -> tuple[int, float]:
    """(total_steps, wsd_decay_frac) that hold the peak up to `resume_step` and
    decay linearly to min_lr over the next `cooldown_steps` (train.get_lr)."""
    if cooldown_steps < 1 or resume_step < 1:
        raise ValueError("cooldown needs a resumed step and >= 1 cooldown steps")
    total = resume_step + cooldown_steps
    return total, cooldown_steps / total


def latest_local_step(ckpt_dir: str) -> int | None:
    paths = glob.glob(os.path.join(ckpt_dir, "osrt_*step_*.pt"))
    steps = [int(m.group(1)) for p in paths if (m := re.search(r"step_(\d+)\.pt$", p))]
    return max(steps) if steps else None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

class _LocalVol:
    """Volume stub that satisfies `run_training`'s `vol.commit()` calls
    on hosts where the checkpoint directory is already on persistent
    storage (Lightning Studio's `/teamspace/...`, an EBS volume, a
    local SSD). Modal's `vol.commit()` flushes Modal Volume writes to
    the backing object store; on a host with persistent disk the writes
    are already durable, so `commit` is a no-op.
    """

    def commit(self) -> None:  # noqa: D401 — verbatim shim for Modal API
        return None


# Lives beside the checkpoints so it travels with them: scripts/hf_ckpt_sync.py
# lists the same name in SIDE_FILES (pulled before the run, pushed with it).
WANDB_RUN_ID_FILE = "wandb_run_id.txt"


def persisted_wandb_run_id(ckpt_dir: str, explicit: str | None = None) -> str:
    """One W&B run per checkpoint directory.

    Reads `<ckpt_dir>/wandb_run_id.txt`, or mints a random 8-char id and
    writes it, so every re-run against the same checkpoints — a Colab session
    that died, a Modal link re-spawned at the 23h boundary — continues the
    same dashboard run instead of opening a new one per session. An explicit
    id wins and is persisted in turn, so later re-runs follow it too.
    """
    path = os.path.join(ckpt_dir, WANDB_RUN_ID_FILE)
    current = ""
    try:
        with open(path, encoding="utf-8") as f:
            current = f.read().strip()
    except FileNotFoundError:
        pass
    run_id = explicit or current or secrets.token_hex(4)
    if run_id != current:
        os.makedirs(ckpt_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(run_id + "\n")
    return run_id


def _default_micro_batch_scale(total_memory_bytes: int) -> float:
    """The largest of the three measured shapes that fits the card:
    B200-class (>= 150 GiB) 1.0, RTX PRO 6000-class (>= 90 GiB) 0.5,
    everything smaller (80 GB H100/A100) 0.25."""
    gib = total_memory_bytes / 2**30
    if gib >= 150:
        return 1.0
    if gib >= 90:
        return 0.5
    return 0.25


def apply_micro_batch_size(train_cfg, micro_batch_size: int) -> None:
    if micro_batch_size < 1:
        raise ValueError(f"--micro-batch-size must be >= 1, got {micro_batch_size}")
    updated: dict[str, tuple[int, int]] = {}
    for name, ph in train_cfg.phases.items():
        orig_bs = ph.get("batch_size", train_cfg.batch_size)
        orig_ga = ph.get("grad_accum_steps", train_cfg.grad_accum_steps)
        seqs_per_step = orig_bs * orig_ga
        if seqs_per_step % micro_batch_size != 0:
            raise ValueError(
                f"phase {name!r}: orig_bs * orig_ga ({orig_bs} * {orig_ga} = "
                f"{seqs_per_step}) is not divisible by --micro-batch-size "
                f"{micro_batch_size}"
            )
        updated[name] = (micro_batch_size, seqs_per_step // micro_batch_size)
    for name, (new_bs, new_ga) in updated.items():
        train_cfg.phases[name]["batch_size"] = new_bs
        train_cfg.phases[name]["grad_accum_steps"] = new_ga
    eval_bs = getattr(train_cfg, "eval_batch_size", None)
    eval_steps = getattr(train_cfg, "eval_steps", None)
    eval_suite_steps = getattr(train_cfg, "eval_suite_steps", None)
    if eval_bs is not None and eval_steps is not None and eval_bs > micro_batch_size:
        total_eval_seqs = eval_bs * eval_steps
        new_eval_bs = next(
            d for d in range(micro_batch_size, 0, -1) if total_eval_seqs % d == 0
        )
        train_cfg.eval_batch_size = new_eval_bs
        train_cfg.eval_steps = total_eval_seqs // new_eval_bs
        if eval_suite_steps is not None and eval_suite_steps > 0:
            total_suite_seqs = eval_bs * eval_suite_steps
            if total_suite_seqs % new_eval_bs == 0:
                train_cfg.eval_suite_steps = total_suite_seqs // new_eval_bs
            else:
                train_cfg.eval_suite_steps = max(
                    1, round(total_suite_seqs / new_eval_bs)
                )


def _resolve_micro_batch_scale(
    scale: float | None,
    total_memory_bytes: int | None = None,
) -> float:
    if scale is not None:
        print(f"micro-batch scale {scale} (explicit)", flush=True)
        return scale
    mem = (
        torch.cuda.get_device_properties(0).total_memory
        if total_memory_bytes is None
        else total_memory_bytes
    )
    resolved = _default_micro_batch_scale(mem)
    print(
        f"micro-batch scale {resolved} (auto: {mem / 2**30:.0f} GiB card; "
        "--micro-batch-scale or --micro-batch-size overrides)",
        flush=True,
    )
    return resolved


def apply_runtime_overrides(
    train_cfg,
    args: argparse.Namespace,
    total_memory_bytes: int | None = None,
) -> None:
    if args.micro_batch_size is not None and args.micro_batch_scale is not None:
        raise ValueError("Pass only one of --micro-batch-size or --micro-batch-scale")
    if args.total_steps is not None:
        train_cfg.total_steps = args.total_steps
    if args.grad_ckpt:
        train_cfg.gradient_checkpointing = True
    if getattr(args, "eval_on_resume", False):
        train_cfg.eval_on_resume = True
    if args.micro_batch_size is not None:
        apply_micro_batch_size(train_cfg, args.micro_batch_size)
        suite_info = (
            f", eval_suite_steps={train_cfg.eval_suite_steps}"
            if getattr(train_cfg, "eval_suites", None)
            else ""
        )
        print(
            f"micro-batch size {args.micro_batch_size} (exact; "
            f"eval_batch_size={train_cfg.eval_batch_size}, "
            f"eval_steps={train_cfg.eval_steps}{suite_info})",
            flush=True,
        )
    else:
        scale = _resolve_micro_batch_scale(args.micro_batch_scale, total_memory_bytes)
        train_cfg.scale_micro_batches(scale)
    if args.wandb_run_name is not None:
        train_cfg.wandb_run_name = args.wandb_run_name
    if args.no_wandb:
        train_cfg.wandb_log = False


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pretrain OSRT v7 outside Modal (Colab, on-prem, etc.)",
    )
    p.add_argument(
        "--config",
        choices=sorted(CONFIGS),
        default="pretrain",
        help="Training recipe: 'pretrain' (the trunk), 'midtrain' "
             "(MidtrainConfig; resume from the midtrain HF mirror), or "
             "'full_sft' (FullSFTConfig; full-weight assistant-only SFT with "
             "Muon + AdamW from --init-weights or --init-hf-repo/--init-hf-file).",
    )
    p.add_argument(
        "--tokenizer-path",
        default=os.environ.get("OSRT_TOKENIZER_PATH", "./tokenizer"),
        help="Local path to the HF tokenizer directory (default: ./tokenizer "
             "or $OSRT_TOKENIZER_PATH).",
    )
    p.add_argument(
        "--ckpt-dir",
        default=os.environ.get("OSRT_CKPT_DIR", "./checkpoints/v7"),
        help="Directory for ckpts. Resumed from the highest step file here.",
    )
    p.add_argument(
        "--hf-repo",
        default=os.environ.get("OSRT_HF_CKPT_REPO", ""),
        help="Private HF repo id for cross-session checkpoint sync (e.g. "
             "'user/osrt-v7-ckpt'). Colab wipes local disk when the VM is "
             "released, so a multi-session run MUST persist off-VM. When set: "
             "pull the newest checkpoint before training, push each new one as "
             "it is written, and flush the tail before exit. Needs HF_TOKEN.",
    )
    p.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help=f"Override PretrainConfig.total_steps (default "
             f"{PretrainConfig().total_steps:,}). Useful for sanity / "
             f"partial-budget runs; never change it mid-run.",
    )
    p.add_argument(
        "--stop-step",
        type=int,
        default=None,
        help="Return once osrt_step_N.pt for this step is saved (schedule "
        "untouched, so the plateau can resume later).",
    )
    p.add_argument(
        "--cooldown-steps",
        type=int,
        default=None,
        help="Branch a WSD cooldown off the checkpoint in --ckpt-dir: the run "
             "ends `N` steps after the resumed step, decaying to min_lr over "
             "exactly those steps (optimizer state kept). Sets "
             "OSRT_ALLOW_RECIPE_DRIFT=1 for this process. Point --hf-repo at a "
             "SEPARATE mirror so the main run's 'latest' is untouched.",
    )
    p.add_argument(
        "--init-weights",
        default="",
        help="Local checkpoint path for weight-only initialisation at step 0 "
             "(fresh optimizer; ignored when --ckpt-dir already has a step "
             "checkpoint to resume from). Used by --config full_sft.",
    )
    p.add_argument(
        "--init-hf-repo",
        default="",
        help="HF repo id containing --init-hf-file for step-0 weight-only "
             "initialisation when starting fresh.",
    )
    p.add_argument(
        "--init-hf-file",
        default="",
        help="Filename inside --init-hf-repo to download as --init-weights.",
    )
    p.add_argument(
        "--wandb-run-name",
        default=None,
        help="Override the W&B run name. Defaults to the config's value.",
    )
    p.add_argument(
        "--wandb-run-id",
        default=None,
        help="W&B run id to log to. Default: the id in <ckpt-dir>/"
             f"{WANDB_RUN_ID_FILE}, minted on the first run, so re-runs "
             "continue one dashboard run. An explicit id replaces it.",
    )
    p.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B logging (still prints to stdout).",
    )
    mb_group = p.add_mutually_exclusive_group()
    mb_group.add_argument(
        "--micro-batch-scale",
        type=float,
        default=None,
        help=(
            "Scale every phase's micro-batch (accumulation adjusts to hold "
            "tokens/step). Default: chosen from the card's memory — 1.0 at "
            ">= 150 GiB (B200), 0.5 at >= 90 GiB (RTX PRO 6000), else 0.25 "
            "(80 GB H100). Mutually exclusive with --micro-batch-size."
        ),
    )
    mb_group.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help=(
            "Exact integer micro-batch size for every phase; sets "
            "grad_accum_steps = (orig_bs * orig_ga) // micro_batch_size and "
            "fails closed if not evenly divisible (zero float-rounding drift). "
            "Also caps eval_batch_size while preserving total eval tokens. "
            "Mutually exclusive with --micro-batch-scale."
        ),
    )
    p.add_argument(
        "--grad-ckpt",
        "--gradient-checkpointing",
        dest="grad_ckpt",
        action="store_true",
        default=False,
        help=(
            "Enable activation/gradient checkpointing on the recursive blocks "
            "(required on 24 GB GPUs such as RTX 3090)."
        ),
    )
    p.add_argument(
        "--eval-on-resume",
        action="store_true",
        default=False,
        help=(
            "Run held-out evaluation once immediately after resuming from a "
            "checkpoint (logged at start_step) before entering the loop."
        ),
    )
    p.add_argument(
        "--rope-theta",
        type=float,
        default=None,
        help="Override model RoPE base frequency (e.g. 500000.0 for 32K ABF).",
    )
    p.add_argument(
        "--max-pos",
        type=int,
        default=None,
        help="Override model max_position_embeddings.",
    )
    p.add_argument(
        "--rope-scaling-json",
        type=str,
        default=None,
        help=(
            "Override rope_scaling as JSON string "
            "(e.g. '{\"type\":\"yarn\",\"factor\":4.0}')."
        ),
    )
    p.add_argument(
        "--attn-mscale",
        type=float,
        default=None,
        help="Override explicit attention temperature mscale multiplier.",
    )
    p.add_argument(
        "--loop-sliding-window",
        type=int,
        default=None,
        help="Override middle-loop sliding window size (0 disables).",
    )
    p.add_argument(
        "--fused-ce-chunks",
        type=int,
        default=None,
        help="Override fused_cross_entropy_chunks (default from config or 8).",
    )
    return p.parse_args(argv)


def _exp_loop_weights(n_inter: int = 5, base: float = 3.0) -> list[float]:
    """Mean-1.0 exponential weights (sum == n_inter) preserving total aux scale."""
    raw = [base**i for i in range(n_inter)]
    s = sum(raw)
    return [n_inter * w / s for w in raw]


def _build_model_config(
    tokenizer_path: str,
    legacy_gates: bool = False,
    *,
    mtp_loss_weight: float | None = None,
    per_loop_aux_weights: list[float] | None = None,
    loop_improvement_loss_weight: float | None = None,
    max_position_embeddings: int | None = None,
    rope_theta: float | None = None,
    rope_scaling: dict | None = None,
    attn_mscale: float | None = None,
    loop_sliding_window: int | None = None,
    fused_cross_entropy_chunks: int = 8,
) -> OSRTConfig:
    """Load the tokenizer once to seed vocab/special-token IDs into the config.

    Two distinct vocab numbers, and conflating them is a real bug:

      * `real_vocab_size` — the tokenizer's true size. Logits are sliced to it,
        so it must match `len(tok)` exactly or the model can emit ids the
        tokenizer cannot decode.
      * `vocab_size` — the embedding/head row count, padded up to a multiple of
        128 for tensor cores. Padding rows are never valid targets.

    An earlier revision set BOTH to `len(tok)`, silently discarding the
    preset's padding.
    """
    from transformers import AutoTokenizer

    if not os.path.isdir(tokenizer_path):
        raise FileNotFoundError(
            f"Tokenizer directory not found at {tokenizer_path}. Build it with "
            f"`python scripts/build_tokenizer_v7.py --out {tokenizer_path}`.",
        )
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    # Fail closed on the tokenizer BEFORE building a model around it: pins
    # the real vocab size and every structural token id, so a swapped or
    # half-built tokenizer cannot start a run (a checkpoint trained at one
    # vocab cannot load at another).
    from osrt.tokenizer_contract import validate_tokenizer_contract
    validate_tokenizer_contract(tok)
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    print(f"Tokenizer loaded: real_vocab_size={real} -> vocab_size={padded}",
          flush=True)

    from osrt.presets import OSRT_V7, build_config
    if real != OSRT_V7["real_vocab_size"]:
        print(
            f"WARNING: tokenizer has {real} tokens but the OSRT_V7 preset "
            f"expects {OSRT_V7['real_vocab_size']}. The model will follow the "
            f"tokenizer. If this is not a deliberate tokenizer change, stop: "
            f"a checkpoint trained at one vocab cannot load at another.",
            flush=True,
        )
    extra: dict = {}
    if mtp_loss_weight is not None:
        extra["mtp_loss_weight"] = mtp_loss_weight
    if per_loop_aux_weights is not None:
        extra["per_loop_aux_weights"] = per_loop_aux_weights
    if loop_improvement_loss_weight is not None:
        extra["loop_improvement_loss_weight"] = loop_improvement_loss_weight
    if max_position_embeddings is not None:
        extra["max_position_embeddings"] = max_position_embeddings
    if rope_theta is not None:
        extra["rope_theta"] = rope_theta
    if rope_scaling is not None:
        extra["rope_scaling"] = rope_scaling
    if attn_mscale is not None:
        extra["attn_mscale"] = attn_mscale
    if loop_sliding_window is not None:
        extra["loop_sliding_window"] = loop_sliding_window
    return build_config(
        vocab_size=padded,
        real_vocab_size=real,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        fused_cross_entropy_chunks=fused_cross_entropy_chunks,
        router_bias_in_gates=legacy_gates,
        **extra,
    )


# What each `run_training` status means for the person at the keyboard.
_STATUS_HINTS = {
    "complete": "done; osrt_final.pt (+ its step alias) written",
    "stopped": "--stop-step reached; the plateau resumes from the mirror's latest",
    "already_complete": "nothing to do — a checkpoint at/after total_steps "
                        "already exists in --ckpt-dir",
    "early_stop": "health criteria failed; osrt_failed_step_N.pt holds the "
                  "state, and is NOT resumed",
    "rescued": "time boundary; rescue checkpoint written — re-run this "
               "command to continue",
    "data_dead": "every data source failed permanently; rescue checkpoint "
                 "written — fix the data, then re-run",
}


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    if not torch.cuda.is_available():
        print(
            "ERROR: pretraining requires a CUDA GPU. CPU runs are not "
            "supported (the kernels are torch.compile + bf16 autocast "
            "throughout). Spin up a CUDA-enabled host before retrying.",
            file=sys.stderr,
        )
        sys.exit(2)
    print(f"CUDA device: {torch.cuda.get_device_name(0)}", flush=True)

    # The midtrain, long-context, and full-SFT lineages keep the trunk's
    # routing function (router_bias_in_gates=True); the resume check refuses
    # anything else. Full-weight SFT and post-v5 continued pretrain zero MTP
    # loss to concentrate budget on main + loop-aux CE.
    train_cfg = CONFIGS[args.config]()
    v5_lineage = V5_LINEAGE
    legacy_lineage = {"midtrain", "full_sft", *v5_lineage}
    is_v5_lineage = args.config in v5_lineage
    is_pretrain_v5_family = args.config in PRETRAIN_V5_FAMILY

    rope_scaling = getattr(train_cfg, "rope_scaling", None)
    if args.rope_scaling_json is not None:
        import json
        rope_scaling = json.loads(args.rope_scaling_json)
    loop_sw = getattr(train_cfg, "loop_sliding_window", None)
    if args.loop_sliding_window is not None:
        loop_sw = None if args.loop_sliding_window <= 0 else args.loop_sliding_window
    fce_chunks = (
        args.fused_ce_chunks
        if args.fused_ce_chunks is not None
        else int(getattr(train_cfg, "fused_cross_entropy_chunks", 8))
    )

    model_config = _build_model_config(
        args.tokenizer_path,
        legacy_gates=args.config in legacy_lineage,
        mtp_loss_weight=(
            0.0
            if args.config in {"full_sft", *v5_lineage}
            else None
        ),
        per_loop_aux_weights=_exp_loop_weights(5, 3.0) if is_v5_lineage else None,
        loop_improvement_loss_weight=0.05 if is_pretrain_v5_family else None,
        max_position_embeddings=(
            args.max_pos
            if args.max_pos is not None
            else getattr(train_cfg, "max_position_embeddings", None)
        ),
        rope_theta=(
            args.rope_theta
            if args.rope_theta is not None
            else getattr(train_cfg, "rope_theta", None)
        ),
        rope_scaling=rope_scaling,
        attn_mscale=(
            args.attn_mscale
            if args.attn_mscale is not None
            else getattr(train_cfg, "attn_mscale", None)
        ),
        loop_sliding_window=loop_sw,
        fused_cross_entropy_chunks=fce_chunks,
    )
    apply_runtime_overrides(train_cfg, args)

    os.makedirs(args.ckpt_dir, exist_ok=True)

    # Cross-session chaining. run_training's resume-scan globs
    # {ckpt_dir}/osrt_step_*.pt, so pulling the newest file into that directory
    # before the scan is the whole mechanism — no trainer change needed.
    sync = None
    if args.hf_repo:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
        from scripts import hf_ckpt_sync as sync
        print(f"HF ckpt sync: {args.hf_repo} (prefix 'osrt')", flush=True)
        # Also pulls wandb_run_id.txt, so the id below is the previous
        # session's, not a fresh one on a wiped Colab disk.
        sync.pull_latest(args.hf_repo, args.ckpt_dir, "osrt")
    if latest_local_step(args.ckpt_dir) is None:
        init_weights = args.init_weights
        if not init_weights and args.init_hf_repo and args.init_hf_file:
            from huggingface_hub import hf_hub_download
            init_weights = hf_hub_download(
                args.init_hf_repo, args.init_hf_file,
                local_dir=os.path.join(args.ckpt_dir, "_init"),
            )
        if init_weights:
            train_cfg.init_weights_path = init_weights
            print(f"Init weights (step 0): {init_weights}", flush=True)
    if args.cooldown_steps is not None:
        resume_step = latest_local_step(args.ckpt_dir)
        if resume_step is None:
            sys.exit(f"--cooldown-steps: nothing to branch from in {args.ckpt_dir}")
        train_cfg.total_steps, train_cfg.wsd_decay_frac = cooldown_schedule(
            resume_step, args.cooldown_steps)
        os.environ["OSRT_ALLOW_RECIPE_DRIFT"] = "1"
        print(f"cooldown: step {resume_step} -> {train_cfg.total_steps}, "
              f"wsd_decay_frac {train_cfg.wsd_decay_frac:.4f}", flush=True)
    if train_cfg.wandb_log:
        train_cfg.wandb_run_id = persisted_wandb_run_id(
            args.ckpt_dir, args.wandb_run_id)
        print(f"W&B run id: {train_cfg.wandb_run_id}", flush=True)
    if sync is not None:
        # Raises here — before any GPU time — if the token cannot write.
        sync.start_push_daemon(args.hf_repo, args.ckpt_dir, "osrt")
    print(
        f"Pretrain (Muon hybrid + aux). Tokenizer={args.tokenizer_path}, "
        f"ckpt_dir={args.ckpt_dir}, total_steps={train_cfg.total_steps}",
        flush=True,
    )

    status = None
    try:
        status = run_training(
            model_config=model_config,
            train_cfg=train_cfg,
            vol=_LocalVol(),
            tokenizer_name=args.tokenizer_path,
            ckpt_dir=args.ckpt_dir,
            stop_step=args.stop_step,
        )
    finally:
        # The push daemon polls, and both the rescue path and the end-of-run
        # path exit within one interval of their final save — so the single
        # most important checkpoint is the one most likely to miss its upload
        # window. Flush synchronously, and do it in `finally` so a crash or a
        # Colab pre-emption still persists the tail. (ckpt-sync §2)
        if sync is not None:
            print("flushing checkpoints to HF...", flush=True)
            if not sync.flush(args.hf_repo, args.ckpt_dir, "osrt"):
                print("WARNING: flush incomplete — the newest checkpoint may "
                      "exist only on this disk", flush=True)
    hint = _STATUS_HINTS.get(status)
    print(f"run_training -> {status}" + (f": {hint}" if hint else ""),
          flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Non-daemon aiohttp/fsspec threads left behind by streaming HF datasets
    # can stall CPython interpreter teardown after flush + wandb.finish().
    os._exit(0)
