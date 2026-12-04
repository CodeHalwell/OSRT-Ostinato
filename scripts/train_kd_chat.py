"""Privileged-Context Chat-Format Exact-Vocab Knowledge Distillation for OSRT v7.

Fixes parametric knowledge gaps WITHOUT degrading chat, IFEval, HumanEval, or
long-context calibration by keeping 100% of updates in chat/Q&A distribution:

  1. Privileged-Context Knowledge microbatches (default 2/4 = 50%):
     Official train-split world/STEM/commonsense Q&A (`cais/mmlu` auxiliary_train,
     `allenai/sciq` train with reference `support` paragraphs, `allenai/ai2_arc`
     train, `allenai/openbookqa` train) rendered in BOTH OSRT chat format and
     standard MC/QA format.
     - Teacher (`HuggingFaceTB/SmolLM2-1.7B-Instruct`, Apache 2.0, 0 diffs across
       all 49,152 base tokens) sees the PRIVILEGED REFERENCE / HINT in its native
       `<|im_start|>system` prompt so its answer-token logits are open-book
       accurate and smoothly calibrated.
     - Student (`OSRT-Ostinato`) sees ONLY the bare question (NO hint).
     - Exact full-vocab 49,152-way forward KL + CE is aligned token-for-token on
       the identical answer span (plus CE on OSRT `<|end_turn|>` termination).

  2. Frozen-OSRT Self-Anchor Replay microbatches (default 2/4 = 50%):
     Curated 12-stream `FullSFTV2` replay (`dolci`, IF, code, math, tools,
     legal, finance, abstention, anti-sycophancy, longwriter) anchored with
     0.25 CE + 0.75 KL against a frozen copy of the starting OSRT checkpoint
     across all 49,184 OSRT tokens.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/train_kd_chat.py \
        --ckpt checkpoints/long_rag_refresh/osrt_final.pt \
        --steps 400 --out-dir checkpoints/kd_chat_v2
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osrt.chat_format import (  # noqa: E402
    ASSISTANT,
    END_TURN,
    USER,
    encode_with_markers,
)
from osrt.config import OSRTConfig  # noqa: E402
from osrt.model import OSRTForCausalLM  # noqa: E402
from osrt.muon import HybridMuonAdamW, Muon, build_param_groups  # noqa: E402
from osrt.sft_data import make_sft_loader  # noqa: E402
from osrt.train import (  # noqa: E402
    _reset_router_balance_accumulators,
    apply_router_balance_updates,
    load_model_state_or_raise,
    set_router_gumbel_tau,
)
from scripts.train_kd import (  # noqa: E402
    SMOLLM2_BASE_VOCAB,
    _AsyncPrefetch,
    chunked_linear_ce_kl,
    compute_kd_lr_factor,
    default_replay_datasets,
)

_LETTERS = ("A", "B", "C", "D", "E")


def load_privileged_qa_pool(
    *,
    max_mmlu_aux: int = 18_000,
    max_sciq: int = 11_679,
    seed: int = 42,
    offline: bool = False,
) -> list[dict[str, str]]:
    """Load strictly train-split knowledge Q&A items with privileged hints."""
    items: list[dict[str, str]] = []
    if offline:
        return [
            {
                "question": "What does a mutex ensure in concurrent programming?",
                "choices_str": "A. Parallel writes\nB. Mutual exclusion so only one thread accesses a shared resource at a time\nC. Garbage collection\nD. Faster disk I/O",
                "letter": "B",
                "answer_text": "Mutual exclusion so only one thread accesses a shared resource at a time",
                "hint": "A mutex (mutual exclusion lock) ensures only one thread enters a critical section at a time.",
                "source": "offline",
            }
        ] * 64

    from datasets import load_dataset

    rng = random.Random(seed)

    # 1. allenai/sciq (train — includes verified science `support` passages!)
    try:
        ds = load_dataset("allenai/sciq", split="train", streaming=True)
        for i, row in enumerate(ds):
            if i >= max_sciq:
                break
            q = str(row.get("question", "")).strip()
            ans = str(row.get("correct_answer", "")).strip()
            dists = [
                str(row.get(k, "")).strip()
                for k in ("distractor1", "distractor2", "distractor3")
                if str(row.get(k, "")).strip()
            ]
            support = str(row.get("support", "")).strip()
            if not q or not ans or len(dists) < 3:
                continue
            opts = [ans] + dists[:3]
            rng.shuffle(opts)
            idx = opts.index(ans)
            letter = _LETTERS[idx]
            choices_str = "\n".join(f"{_LETTERS[j]}. {opts[j]}" for j in range(4))
            hint = f"{support}\nCorrect answer: {letter}. {ans}" if support else f"Correct answer: {letter}. {ans}"
            items.append({
                "question": q,
                "choices_str": choices_str,
                "letter": letter,
                "answer_text": ans,
                "hint": hint[:1200],
                "source": "sciq_train",
            })
    except Exception as exc:  # noqa: BLE001
        print(f"[kd-chat] sciq skipped: {exc}", flush=True)

    # 2. cais/mmlu auxiliary_train (official non-test Hendrycks auxiliary training pool)
    try:
        ds = load_dataset("cais/mmlu", "auxiliary_train", split="train", streaming=True)
        added = 0
        for row in ds:
            if added >= max_mmlu_aux:
                break
            inner = row.get("train") if isinstance(row.get("train"), dict) else row
            q = str(inner.get("question", "")).strip()
            choices = list(inner.get("choices") or [])
            ans_idx = inner.get("answer")
            if not q or len(choices) < 2 or not isinstance(ans_idx, int) or not (0 <= ans_idx < len(choices)):
                continue
            if len(q) > 900:
                continue
            letter = _LETTERS[ans_idx]
            ans = str(choices[ans_idx]).strip()
            choices_str = "\n".join(f"{_LETTERS[j]}. {str(choices[j]).strip()}" for j in range(min(4, len(choices))))
            items.append({
                "question": q,
                "choices_str": choices_str,
                "letter": letter,
                "answer_text": ans,
                "hint": f"The verified correct option is {letter}. {ans}",
                "source": "mmlu_aux",
            })
            added += 1
    except Exception as exc:  # noqa: BLE001
        print(f"[kd-chat] mmlu_aux skipped: {exc}", flush=True)

    # 3. allenai/ai2_arc (ARC-Challenge + ARC-Easy train ONLY)
    for cfg_name in ("ARC-Challenge", "ARC-Easy"):
        try:
            ds = load_dataset("allenai/ai2_arc", cfg_name, split="train", streaming=True)
            for row in ds:
                q = str(row.get("question", "")).strip()
                ch = row.get("choices") or {}
                labels = list(ch.get("label") or [])
                texts = list(ch.get("text") or [])
                key = str(row.get("answerKey", "")).strip()
                if not q or key not in labels or len(labels) != len(texts):
                    continue
                idx = labels.index(key)
                if idx >= len(_LETTERS):
                    continue
                letter = _LETTERS[idx]
                ans = str(texts[idx]).strip()
                choices_str = "\n".join(
                    f"{_LETTERS[j]}. {str(texts[j]).strip()}"
                    for j in range(min(len(_LETTERS), len(texts)))
                )
                items.append({
                    "question": q,
                    "choices_str": choices_str,
                    "letter": letter,
                    "answer_text": ans,
                    "hint": f"The verified correct answer is {letter}. {ans}",
                    "source": f"arc_{cfg_name.lower()}_train",
                })
        except Exception as exc:  # noqa: BLE001
            print(f"[kd-chat] ai2_arc/{cfg_name} skipped: {exc}", flush=True)

    # 4. allenai/openbookqa (main train ONLY)
    try:
        ds = load_dataset("allenai/openbookqa", "main", split="train", streaming=True)
        for row in ds:
            q = str(row.get("question_stem", "")).strip()
            ch = row.get("choices") or {}
            labels = list(ch.get("label") or [])
            texts = list(ch.get("text") or [])
            key = str(row.get("answerKey", "")).strip()
            if not q or key not in labels or len(labels) != len(texts):
                continue
            idx = labels.index(key)
            if idx >= len(_LETTERS):
                continue
            letter = _LETTERS[idx]
            ans = str(texts[idx]).strip()
            choices_str = "\n".join(
                f"{_LETTERS[j]}. {str(texts[j]).strip()}"
                for j in range(min(len(_LETTERS), len(texts)))
            )
            items.append({
                "question": q,
                "choices_str": choices_str,
                "letter": letter,
                "answer_text": ans,
                "hint": f"The verified correct answer is {letter}. {ans}",
                "source": "openbookqa_train",
            })
    except Exception as exc:  # noqa: BLE001
        print(f"[kd-chat] openbookqa skipped: {exc}", flush=True)

    # 5. tau/commonsense_qa (train ONLY)
    try:
        ds = load_dataset("tau/commonsense_qa", split="train", streaming=True)
        for row in ds:
            q = str(row.get("question", "")).strip()
            ch = row.get("choices") or {}
            labels = list(ch.get("label") or [])
            texts = list(ch.get("text") or [])
            key = str(row.get("answerKey", "")).strip()
            if not q or key not in labels or len(labels) != len(texts):
                continue
            idx = labels.index(key)
            if idx >= len(_LETTERS):
                continue
            letter = _LETTERS[idx]
            ans = str(texts[idx]).strip()
            choices_str = "\n".join(
                f"{_LETTERS[j]}. {str(texts[j]).strip()}"
                for j in range(min(len(_LETTERS), len(texts)))
            )
            items.append({
                "question": q,
                "choices_str": choices_str,
                "letter": letter,
                "answer_text": ans,
                "hint": f"The verified commonsense answer is {letter}. {ans}",
                "source": "commonsense_qa_train",
            })
    except Exception as exc:  # noqa: BLE001
        print(f"[kd-chat] commonsense_qa skipped: {exc}", flush=True)

    # 6. Rowan/hellaswag (train ONLY — zero overlap with validation eval split)
    try:
        ds = load_dataset("Rowan/hellaswag", split="train", streaming=True)
        added = 0
        for row in ds:
            if added >= 12_000:
                break
            ctx = str(row.get("ctx", "")).strip()
            endings = [str(x).strip() for x in (row.get("endings") or [])]
            label_s = str(row.get("label", "")).strip()
            if not ctx or len(endings) != 4 or not label_s.isdigit():
                continue
            idx = int(label_s)
            if not (0 <= idx < 4):
                continue
            letter = _LETTERS[idx]
            ans = endings[idx]
            act = str(row.get("activity_label", "")).strip()
            choices_str = "\n".join(f"{_LETTERS[j]}. {endings[j]}" for j in range(4))
            hint = (
                f"Activity: {act}. Verified most plausible continuation: {letter}. {ans}"
                if act
                else f"Verified most plausible continuation: {letter}. {ans}"
            )
            items.append({
                "question": ctx,
                "choices_str": choices_str,
                "letter": letter,
                "answer_text": ans,
                "hint": hint[:1200],
                "source": "hellaswag_train",
            })
            added += 1
    except Exception as exc:  # noqa: BLE001
        print(f"[kd-chat] hellaswag skipped: {exc}", flush=True)

    rng.shuffle(items)
    print(f"[kd-chat] loaded {len(items):,} train-split privileged QA items", flush=True)
    return items


def build_privileged_qa_pair(
    item: dict[str, str],
    *,
    osrt_tok: Any,
    smol_tok: Any | None,
    mode: str,
    max_seq_len: int = 512,
    base_vocab_size: int = SMOLLM2_BASE_VOCAB,
) -> dict[str, Any]:
    """Build exact answer-span aligned `(student_ids, teacher_ids, ans_len, end_tok)` pair.

    Modes:
      - `'mc_eval'`: standard `lm-eval` MMLU/ARC prompt (`<q>\nA. ...\nAnswer:` -> ` <letter>`)
      - `'arc_cloze'`: `Question: <q>\nAnswer:` -> ` <answer_text>` (or HellaSwag `ctx` -> ` <ending>`)
      - `'chat_mc'`: OSRT `<|user|>...<|end_turn|><|assistant|>` -> `<letter>. <answer_text>`
      - `'chat_open'`: open-ended factual Q&A without choices -> `<answer_text>`
    """
    q = item["question"]
    choices_str = item["choices_str"]
    letter = item["letter"]
    ans_text = item["answer_text"]
    hint = item["hint"]
    is_hs = item.get("source") == "hellaswag_train"
    if mode == "chat_open" and is_hs:
        mode = "chat_mc"

    t_prefill = ""
    if mode == "mc_eval":
        s_prompt = f"{q}\n{choices_str}\nAnswer:"
        ans_str = f" {letter}"
        s_prompt_ids = osrt_tok.encode(s_prompt, add_special_tokens=False)
        end_tok = int(osrt_tok.eos_token_id)
        t_user = f"{q}\n{choices_str}\nReply with `Answer: <letter>`."
        t_prefill = "Answer:"
    elif mode == "arc_cloze":
        if is_hs:
            s_prompt = q
            t_user = f"Continue the following passage naturally:\n{q}"
            t_prefill = q
        else:
            s_prompt = f"Question: {q}\nAnswer:"
            t_user = f"Question: {q}\nReply with `Answer: <concise answer>`."
            t_prefill = "Answer:"
        ans_str = f" {ans_text}"
        s_prompt_ids = osrt_tok.encode(s_prompt, add_special_tokens=False)
        end_tok = int(osrt_tok.eos_token_id)
    elif mode == "chat_open":
        user_body = f"{q}\nAnswer concisely."
        s_prompt_ids = encode_with_markers(
            osrt_tok, f"{USER}{user_body}{END_TURN}{ASSISTANT}",
        )
        ans_str = ans_text
        end_tok = int(osrt_tok.convert_tokens_to_ids(END_TURN))
        t_user = f"{q}\nAnswer concisely with only the direct answer."
    else:
        user_body = f"{q}\n{choices_str}\nAnswer with the correct option letter and brief answer."
        s_prompt_ids = encode_with_markers(
            osrt_tok, f"{USER}{user_body}{END_TURN}{ASSISTANT}",
        )
        ans_str = f"{letter}. {ans_text}"
        end_tok = int(osrt_tok.convert_tokens_to_ids(END_TURN))
        t_user = f"{q}\n{choices_str}\nReply with `<letter>. <answer>`."

    # Answer tokens MUST lie strictly inside the shared 0..49151 base vocabulary
    ans_ids = [
        tid for tid in osrt_tok.encode(ans_str, add_special_tokens=False)
        if 0 <= tid < base_vocab_size
    ]
    if not ans_ids:
        ans_ids = osrt_tok.encode(f" {letter}" if t_prefill else letter, add_special_tokens=False)

    if smol_tok is not None and hasattr(smol_tok, "apply_chat_template") and smol_tok.chat_template:
        t_msgs = [
            {
                "role": "system",
                "content": (
                    "Use this verified reference to answer accurately and concisely.\n"
                    f"{hint}"
                ),
            },
            {"role": "user", "content": t_user},
        ]
        t_prompt = smol_tok.apply_chat_template(
            t_msgs, tokenize=False, add_generation_prompt=True,
        )
        if t_prefill:
            t_prompt = f"{t_prompt}{t_prefill}"
        t_prompt_ids = smol_tok.encode(t_prompt, add_special_tokens=False)
    else:
        t_prompt = f"Reference: {hint}\n\n{t_user}\n{t_prefill}"
        t_prompt_ids = [
            tid for tid in osrt_tok.encode(t_prompt, add_special_tokens=False)
            if 0 <= tid < base_vocab_size
        ]

    # Trim prefixes if needed so both sequences fit cleanly inside max_seq_len
    max_s_prompt = max(16, max_seq_len - len(ans_ids) - 1)
    max_t_prompt = max(16, max_seq_len - len(ans_ids))
    if len(s_prompt_ids) > max_s_prompt:
        s_prompt_ids = s_prompt_ids[-max_s_prompt:]
    if len(t_prompt_ids) > max_t_prompt:
        t_prompt_ids = t_prompt_ids[-max_t_prompt:]

    s_ids = s_prompt_ids + ans_ids + [end_tok]
    t_ids = t_prompt_ids + ans_ids
    return {
        "s_ids": s_ids,
        "t_ids": t_ids,
        "s_ans_start": len(s_prompt_ids),
        "t_ans_start": len(t_prompt_ids),
        "ans_len": len(ans_ids),
        "ans_ids": ans_ids,
        "end_tok": end_tok,
    }


def collate_privileged_qa_batch(
    pairs: list[dict[str, Any]],
    *,
    s_pad_id: int,
    t_pad_id: int,
    device: torch.device,
    fixed_seq_len: int | None = None,
) -> dict[str, Any]:
    """Right-pad student & teacher batches and precompute exact aligned gather indices."""
    bsz = len(pairs)
    s_max = max(len(p["s_ids"]) for p in pairs)
    t_max = max(len(p["t_ids"]) for p in pairs)
    if fixed_seq_len is not None:
        s_max = max(s_max, fixed_seq_len)
        t_max = max(t_max, fixed_seq_len)
    else:
        # Pad to multiple of 16 for clean tensor-core alignment
        s_max = ((s_max + 15) // 16) * 16
        t_max = ((t_max + 15) // 16) * 16

    s_ids = torch.full((bsz, s_max), s_pad_id, dtype=torch.long)
    t_ids = torch.full((bsz, t_max), t_pad_id, dtype=torch.long)
    t_attn = torch.zeros((bsz, t_max), dtype=torch.long)

    s_rows: list[int] = []
    s_cols: list[int] = []
    t_rows: list[int] = []
    t_cols: list[int] = []
    targets: list[int] = []
    kl_flags: list[bool] = []

    for b, p in enumerate(pairs):
        sl = len(p["s_ids"])
        tl = len(p["t_ids"])
        s_ids[b, :sl] = torch.tensor(p["s_ids"], dtype=torch.long)
        t_ids[b, :tl] = torch.tensor(p["t_ids"], dtype=torch.long)
        t_attn[b, :tl] = 1

        # Aligned answer tokens: pos (ans_start - 1 + j) predicts ans_ids[j]
        for j, tok_id in enumerate(p["ans_ids"]):
            s_rows.append(b)
            s_cols.append(p["s_ans_start"] - 1 + j)
            t_rows.append(b)
            t_cols.append(p["t_ans_start"] - 1 + j)
            targets.append(tok_id)
            kl_flags.append(True)

        # Final OSRT termination token (CE only, kl_mask=False)
        s_rows.append(b)
        s_cols.append(p["s_ans_start"] + p["ans_len"] - 1)
        t_rows.append(b)
        t_cols.append(p["t_ans_start"] + p["ans_len"] - 1)
        targets.append(p["end_tok"])
        kl_flags.append(False)

    return {
        "s_ids": s_ids.to(device, non_blocking=True),
        "t_ids": t_ids.to(device, non_blocking=True),
        "t_attn": t_attn.to(device, non_blocking=True),
        "s_rows": torch.tensor(s_rows, dtype=torch.long, device=device),
        "s_cols": torch.tensor(s_cols, dtype=torch.long, device=device),
        "t_rows": torch.tensor(t_rows, dtype=torch.long, device=device),
        "t_cols": torch.tensor(t_cols, dtype=torch.long, device=device),
        "targets": torch.tensor(targets, dtype=torch.long, device=device),
        "kl_mask": torch.tensor(kl_flags, dtype=torch.bool, device=device),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Privileged-Context Chat KD for OSRT v7.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--tokenizer-path", type=str, default=str(REPO_ROOT / "tokenizer"))
    p.add_argument("--teacher-model", type=str, default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    p.add_argument("--dummy-teacher", action="store_true")
    p.add_argument("--offline-qa", action="store_true")
    p.add_argument("--local-jsonl", type=str, default="")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--warmup-steps", type=int, default=30)
    p.add_argument("--peak-lr", type=float, default=1.2e-5)
    p.add_argument("--min-lr", type=float, default=1.2e-6)
    p.add_argument("--muon-lr", type=float, default=3.5e-4)
    p.add_argument("--muon-min-lr", type=float, default=3.5e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--qa-batch-size", type=int, default=16)
    p.add_argument("--qa-max-len", type=int, default=512)
    p.add_argument("--qa-micros", type=int, default=2)
    p.add_argument("--replay-seq-len", type=int, default=4096)
    p.add_argument("--replay-batch-size", type=int, default=4)
    p.add_argument("--replay-micros", type=int, default=2)
    p.add_argument("--qa-alpha-ce", type=float, default=0.35)
    p.add_argument("--qa-alpha-kl", type=float, default=0.65)
    p.add_argument("--replay-alpha-ce", type=float, default=0.25)
    p.add_argument("--replay-alpha-kl", type=float, default=0.75)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--ckpt-interval", type=int, default=300)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--hf-repo", type=str, default="")
    p.add_argument("--wandb-project", type=str, default="osrt")
    p.add_argument("--wandb-run-name", type=str, default="osrt-v7-kd-chat-v2")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--out-dir", type=str, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    grad_accum = args.qa_micros + args.replay_micros
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    t_dtype = torch.bfloat16 if use_amp else torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    osrt_tok = AutoTokenizer.from_pretrained(args.tokenizer_path)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    init_sd = ckpt.get("model_state_dict", ckpt)
    saved_cfg = ckpt.get("config")
    assert isinstance(saved_cfg, dict) and saved_cfg
    cfg = OSRTConfig.from_dict(saved_cfg)
    cfg.mtp_loss_weight = 0.0
    cfg.aux_loop_loss_weight = 0.0
    cfg.loop_improvement_loss_weight = 0.0
    last_shape = ckpt.get("model_shape")

    student = OSRTForCausalLM(copy.deepcopy(cfg))
    load_model_state_or_raise(
        student, init_sd, context="kd-chat student", allow_rope_recompute=True,
    )
    student.to(device=device).train()
    student.model._osrt_grad_ckpt = use_amp
    student.set_moe_telemetry(False)
    set_router_gumbel_tau(student, 0.0)

    anchor = OSRTForCausalLM(copy.deepcopy(cfg))
    load_model_state_or_raise(
        anchor, init_sd, context="kd-chat anchor", allow_rope_recompute=True,
    )
    anchor.to(device=device, dtype=t_dtype).eval()
    anchor.set_moe_telemetry(False)
    for p in anchor.parameters():
        p.requires_grad_(False)
    del ckpt, init_sd

    smol_tok = None
    if args.dummy_teacher:
        know_teacher = copy.deepcopy(student).to(device=device, dtype=t_dtype).eval()
        for p in know_teacher.parameters():
            p.requires_grad_(False)
        know_lm_w = know_teacher.model.embedding.weight
        know_vocab = min(SMOLLM2_BASE_VOCAB, cfg.real_vocab_size)
        t_pad_id = int(osrt_tok.pad_token_id)
    else:
        from transformers import AutoModelForCausalLM

        smol_tok = AutoTokenizer.from_pretrained(args.teacher_model)
        print(f"[kd-chat] loading teacher {args.teacher_model}...", flush=True)
        know_teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_model,
            dtype=t_dtype,
            attn_implementation="sdpa" if use_amp else "eager",
        ).to(device=device).eval()
        for p in know_teacher.parameters():
            p.requires_grad_(False)
        know_lm_w = know_teacher.lm_head.weight
        know_vocab = int(know_teacher.config.vocab_size)
        t_pad_id = int(smol_tok.pad_token_id if smol_tok.pad_token_id is not None else smol_tok.eos_token_id)

    know_teacher_backbone = know_teacher.model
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
        student.model._compiled_blocks = [torch.compile(blk) for blk in student.model.blocks]
        anchor.model._compiled_blocks = [torch.compile(blk) for blk in anchor.model.blocks]
        if not args.dummy_teacher:
            know_teacher_backbone = torch.compile(know_teacher_backbone)
        print("[kd-chat] torch.compile enabled on student, anchor, and teacher", flush=True)

    qa_pool = load_privileged_qa_pool(offline=args.offline_qa)
    rng = random.Random(42)

    replay_ds = (
        [dict(name="local", hf_id="local", local_jsonl=args.local_jsonl, format="sft", weight=1.0, max_tokens=args.replay_seq_len)]
        if args.local_jsonl
        else default_replay_datasets(args.replay_seq_len)
    )
    replay_loader = make_sft_loader(
        replay_ds, args.replay_seq_len, args.tokenizer_path, args.replay_batch_size, seed=137,
    )
    replay_it = _AsyncPrefetch(replay_loader) if not args.local_jsonl else iter(replay_loader)

    muon_params, adamw_groups = build_param_groups(
        student.named_parameters(),
        weight_decay=args.weight_decay,
        per_head_attn=True,
        head_dim=cfg.head_dim,
    )
    muon = Muon(
        muon_params, lr=args.muon_lr, momentum=0.95, nesterov=True,
        ns_steps=8, ns_stable_steps=2, update_rms=0.18, weight_decay=args.weight_decay,
    )
    adamw = torch.optim.AdamW(adamw_groups, lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-8)
    optimizer = HybridMuonAdamW(muon, adamw)

    wb = None
    if not args.no_wandb and os.environ.get("WANDB_API_KEY"):
        import wandb

        wb = wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))

    modes = ("mc_eval", "arc_cloze", "chat_mc", "chat_open")
    mode_probs = (0.30, 0.25, 0.30, 0.15)
    pool_idx = 0
    t0 = time.time()
    min_r_adam = args.min_lr / max(args.peak_lr, 1e-12)
    min_r_muon = args.muon_min_lr / max(args.muon_lr, 1e-12)

    def _save(path: Path, step_num: int, *, weights_only: bool = True) -> None:
        tmp = path.with_suffix(".pt.tmp")
        payload = {
            "step": step_num,
            "config": cfg.to_dict(),
            "model_shape": last_shape,
            "training_stage": "kd_chat_v2",
            "teacher_model": args.teacher_model,
            "model_state_dict": student.state_dict(),
        }
        if not weights_only:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        torch.save(payload, tmp)
        os.replace(tmp, path)

    for step in range(args.steps):
        ts = time.time()
        f_a = compute_kd_lr_factor(
            step, total_steps=args.steps, warmup_steps=args.warmup_steps,
            lr_schedule="cosine", min_ratio=min_r_adam,
        )
        f_m = compute_kd_lr_factor(
            step, total_steps=args.steps, warmup_steps=args.warmup_steps,
            lr_schedule="cosine", min_ratio=min_r_muon,
        )
        for g in adamw.param_groups:
            g["lr"] = args.peak_lr * f_a
        for g in muon.param_groups:
            g["lr"] = args.muon_lr * f_m

        optimizer.zero_grad(set_to_none=True)
        q_ce = q_kl = r_ce = r_kl = tot_l = 0.0

        for _ in range(args.qa_micros):
            pairs = []
            for _ in range(args.qa_batch_size):
                item = qa_pool[pool_idx % len(qa_pool)]
                pool_idx += 1
                if pool_idx % len(qa_pool) == 0:
                    rng.shuffle(qa_pool)
                mode = rng.choices(modes, weights=mode_probs, k=1)[0]
                pairs.append(
                    build_privileged_qa_pair(
                        item,
                        osrt_tok=osrt_tok,
                        smol_tok=smol_tok,
                        mode=mode,
                        max_seq_len=args.qa_max_len,
                        base_vocab_size=know_vocab,
                    )
                )
            batch = collate_privileged_qa_batch(
                pairs,
                s_pad_id=int(osrt_tok.pad_token_id),
                t_pad_id=t_pad_id,
                device=device,
                fixed_seq_len=args.qa_max_len if (use_amp and not args.no_compile) else None,
            )
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if args.dummy_teacher:
                    t_h_full, *_ = know_teacher_backbone(batch["t_ids"])
                else:
                    t_h_full = know_teacher_backbone(
                        input_ids=batch["t_ids"],
                        attention_mask=batch["t_attn"],
                        use_cache=False,
                    ).last_hidden_state
                t_ans_h = t_h_full[batch["t_rows"], batch["t_cols"]]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                s_h_full, loop_rms, bal, z_l, seq_bal, _ = student.model(batch["s_ids"])
                s_ans_h = s_h_full[batch["s_rows"], batch["s_cols"]]
                kd_l, ce_v, kl_v = chunked_linear_ce_kl(
                    s_ans_h,
                    student.model.embedding.weight,
                    t_ans_h,
                    know_lm_w,
                    batch["targets"],
                    batch["kl_mask"],
                    ce_vocab_size=cfg.real_vocab_size,
                    kl_vocab_size=know_vocab,
                    alpha_ce=args.qa_alpha_ce,
                    alpha_kl=args.qa_alpha_kl,
                    temperature=args.temperature,
                    chunk_size=args.chunk_size,
                )
                n_moe = cfg.num_blocks * max(1, len(loop_rms))
                aux = (
                    cfg.router_aux_loss_coeff * (bal / n_moe)
                    + cfg.router_z_loss_coeff * (z_l / n_moe)
                    + cfg.router_seq_balance_loss_coeff * (seq_bal / n_moe)
                )
                ((kd_l + aux) / grad_accum).backward()
            q_ce += ce_v / max(args.qa_micros, 1)
            q_kl += kl_v / max(args.qa_micros, 1)
            tot_l += float((kd_l + aux).detach().item()) / grad_accum

        for _ in range(args.replay_micros):
            input_ids, labels = next(replay_it)
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            shift_labels = labels[:, 1:].contiguous()
            eos_boundary = input_ids[:, :-1] == cfg.eos_token_id
            shift_labels = shift_labels.masked_fill(eos_boundary, -100)
            kl_mask = shift_labels != -100

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                a_h, *_ = anchor.model(input_ids)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                s_h, loop_rms, bal, z_l, seq_bal, _ = student.model(input_ids)
                kd_l, ce_v, kl_v = chunked_linear_ce_kl(
                    s_h[:, :-1, :],
                    student.model.embedding.weight,
                    a_h[:, :-1, :],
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
                n_moe = cfg.num_blocks * max(1, len(loop_rms))
                aux = (
                    cfg.router_aux_loss_coeff * (bal / n_moe)
                    + cfg.router_z_loss_coeff * (z_l / n_moe)
                    + cfg.router_seq_balance_loss_coeff * (seq_bal / n_moe)
                )
                ((kd_l + aux) / grad_accum).backward()
            r_ce += ce_v / max(args.replay_micros, 1)
            r_kl += kl_v / max(args.replay_micros, 1)
            tot_l += float((kd_l + aux).detach().item()) / grad_accum

        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
        step_num = step + 1
        if torch.isfinite(gn):
            optimizer.step()
            apply_router_balance_updates(student)
        else:
            optimizer.zero_grad(set_to_none=True)
            _reset_router_balance_accumulators(student)

        if step_num % args.log_interval == 0 or step_num == 1 or step_num == args.steps:
            vram = torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0
            print(
                f"[kd-chat] step {step_num:4d}/{args.steps} | loss {tot_l:.4f} | "
                f"qa_ce {q_ce:.4f} qa_kl {q_kl:.4f} | r_ce {r_ce:.4f} r_kl {r_kl:.4f} | "
                f"gn {float(gn):.2f} | {time.time() - ts:.1f}s/step | vram {vram:.1f}GB | "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
            if wb is not None:
                wb.log(
                    {
                        "kd_chat/loss": tot_l,
                        "kd_chat/qa_ce": q_ce,
                        "kd_chat/qa_kl": q_kl,
                        "kd_chat/r_ce": r_ce,
                        "kd_chat/r_kl": r_kl,
                        "kd_chat/grad_norm": float(gn),
                    },
                    step=step_num,
                )

        if step_num % args.ckpt_interval == 0 and step_num < args.steps:
            ck_p = out_dir / f"osrt_kd_chat_step_{step_num}.pt"
            _save(ck_p, step_num, weights_only=True)
            if args.hf_repo:
                from huggingface_hub import HfApi

                HfApi().upload_file(
                    path_or_fileobj=str(ck_p),
                    path_in_repo=ck_p.name,
                    repo_id=args.hf_repo,
                    commit_message=f"Add {ck_p.name}",
                )

    final_p = out_dir / "osrt_kd_chat_final.pt"
    _save(final_p, args.steps, weights_only=True)
    print(f"[kd-chat] saved {final_p}", flush=True)
    if args.hf_repo:
        from huggingface_hub import HfApi

        HfApi().upload_file(
            path_or_fileobj=str(final_p),
            path_in_repo="osrt_kd_chat_final.pt",
            repo_id=args.hf_repo,
            commit_message=f"Add osrt_kd_chat_final.pt (step {args.steps})",
        )
        print(f"[kd-chat] pushed {args.hf_repo}/osrt_kd_chat_final.pt", flush=True)

    if hasattr(replay_it, "close"):
        replay_it.close()
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
    os._exit(0)
