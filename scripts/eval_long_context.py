"""Long-context evaluation suite for OSRT-Ostinato v7 (Track LC).

Implements deterministic synthetic RULER benchmarks and LongWriter output-length
/ anti-collapse probes across arbitrary context lengths (4K -> 256K):
  1. Single-Needle NIAH (passkey retrieval across depth positions 10%-90%)
  2. Multi-Needle NIAH (3 distinct key-value facts retrieved together)
  3. Variable Tracking (multi-hop assignment chain buried in distractor prose)
  4. Common Words Extraction (top-K frequent marker words in long stream)
  5. LongWriter Output Coherence (distinct n-gram ratio & stall detection)

Usage:
    PYTHONPATH=src .venv/bin/python scripts/eval_long_context.py \\
        --ckpt checkpoints/long_ctx_32k/osrt_final.pt \\
        --lengths 4096,16384,32768 \\
        --rope-theta 500000 --max-pos 32768
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osrt.eval_provenance import collect_eval_provenance  # noqa: E402
from osrt.model import OSRTForCausalLM  # noqa: E402
from osrt.train import load_model_state_or_raise  # noqa: E402
from osrt.train_main import _build_model_config, _exp_loop_weights  # noqa: E402

EVAL_VERSION = "2.0"

_FILLER_SENTENCES = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
    "Archive note: routine telemetry remained within nominal operating limits throughout the quarter.",
    "Field engineers inspected the northern relay station and recorded steady barometric readings.",
    "Historical ledgers document grain shipments arriving by canal barge during late autumn.",
    "Standard operating procedures specify periodic calibration of every pressure transducer.",
)

_WORD_POOL = (
    "albatross", "basalt", "cinnabar", "dahlia", "equinox", "fjord",
    "galena", "halcyon", "indigo", "jasper", "kestrel", "labyrinth",
    "monolith", "nebula", "obsidian", "paradox", "quartz", "solstice",
    "topaz", "umbra", "velvet", "wisteria", "xenon", "zephyr",
)


@dataclass(frozen=True)
class RulerSample:
    task: str
    target_tokens: int
    depth: float
    prompt: str
    expected: tuple[str, ...]


def _build_filler_chunks(
    tok, target_tokens: int, rng: random.Random,
) -> list[str]:
    """Generate filler sentences totalling roughly `target_tokens` tokens."""
    est_tokens_per_sent = 18
    n_sent = max(4, target_tokens // est_tokens_per_sent)
    chunks = [rng.choice(_FILLER_SENTENCES) for _ in range(n_sent)]
    # Refine once with actual token count so lengths stay close to target.
    sample_tok = len(tok.encode(" ".join(chunks[: min(32, len(chunks))])))
    if sample_tok > 0:
        tok_per_sent = sample_tok / min(32, len(chunks))
        exact_n = max(4, int(target_tokens / max(tok_per_sent, 1.0)))
        if exact_n > len(chunks):
            chunks.extend(rng.choice(_FILLER_SENTENCES) for _ in range(exact_n - len(chunks)))
        else:
            chunks = chunks[:exact_n]
    return chunks


def make_single_niah(
    tok, target_tokens: int, depth: float, seed: int,
) -> RulerSample:
    rng = random.Random(seed)
    passkey = str(rng.randint(100_000, 999_999))
    needle = f"The special magic passkey for the vault is: {passkey}."
    chunks = _build_filler_chunks(tok, max(64, target_tokens - 96), rng)
    insert_idx = min(len(chunks), max(0, int(len(chunks) * depth)))
    chunks.insert(insert_idx, needle)
    body = " ".join(chunks)
    prompt = (
        f"Read the following document carefully and recall the exact passkey.\n\n"
        f"{body}\n\n"
        f"Question: What is the special magic passkey for the vault?\n"
        f"Answer: The special magic passkey for the vault is:"
    )
    return RulerSample("single_niah", target_tokens, depth, prompt, (passkey,))


def make_multi_niah(
    tok, target_tokens: int, seed: int, n_needles: int = 3,
) -> RulerSample:
    rng = random.Random(seed)
    cities = rng.sample(
        ["Bristol", "Cardiff", "Edinburgh", "York", "Norwich", "Exeter", "Durham"],
        k=n_needles,
    )
    codes = [str(rng.randint(10_000, 99_999)) for _ in range(n_needles)]
    chunks = _build_filler_chunks(tok, max(128, target_tokens - 160), rng)
    depths = [(i + 1) / (n_needles + 1) for i in range(n_needles)]
    for offset, (city, code, d) in enumerate(zip(cities, codes, depths, strict=True)):
        pos = min(len(chunks), int(len(chunks) * d) + offset)
        chunks.insert(pos, f"The access code for station {city} is {code}.")
    body = " ".join(chunks)
    city_list = ", ".join(cities)
    prompt = (
        f"Read the archive below and list every station access code requested.\n\n"
        f"{body}\n\n"
        f"Question: List the exact access codes for stations {city_list}.\n"
        f"Answer:"
    )
    return RulerSample("multi_niah", target_tokens, 0.5, prompt, tuple(codes))


def make_variable_tracking(
    tok, target_tokens: int, seed: int, hops: int = 4,
) -> RulerSample:
    rng = random.Random(seed)
    value = str(rng.randint(10_000, 99_999))
    vars_ = [f"VAR_{chr(65 + i)}{rng.randint(1, 9)}" for i in range(hops)]
    stmts = [f"ASSIGN {vars_[0]} = {value}."]
    for i in range(1, hops):
        stmts.append(f"ASSIGN {vars_[i]} = {vars_[i - 1]}.")
    chunks = _build_filler_chunks(tok, max(128, target_tokens - 160), rng)
    step = max(1, len(chunks) // (hops + 1))
    for i, st in enumerate(stmts):
        pos = min(len(chunks), (i + 1) * step + i)
        chunks.insert(pos, st)
    body = " ".join(chunks)
    prompt = (
        f"Track the variable assignments through the log below.\n\n"
        f"{body}\n\n"
        f"Question: What numeric value does {vars_[-1]} hold?\n"
        f"Answer: {vars_[-1]} ="
    )
    return RulerSample("variable_tracking", target_tokens, 0.5, prompt, (value,))


def make_common_words(
    tok, target_tokens: int, seed: int, top_k: int = 3,
) -> RulerSample:
    rng = random.Random(seed)
    targets = rng.sample(_WORD_POOL, k=top_k)
    decoys = [w for w in _WORD_POOL if w not in targets]
    n_slots = max(60, target_tokens // 6)
    tokens_words: list[str] = []
    for _ in range(n_slots):
        tokens_words.append(rng.choice(decoys))
    # Inject each target word clearly above background frequency.
    freq_target = max(18, n_slots // 8)
    for w in targets:
        for _ in range(freq_target):
            idx = rng.randint(0, len(tokens_words))
            tokens_words.insert(idx, w)
    # Trim approximate length while keeping exact ground truth from sliced list.
    stream_words = tokens_words[: max(80, target_tokens // 3)]
    counts = Counter(stream_words)
    true_top = tuple(w for w, _ in counts.most_common(top_k))
    body = " ".join(stream_words)
    prompt = (
        f"Find the {top_k} most frequent words in the list below.\n\n"
        f"{body}\n\n"
        f"Question: What are the {top_k} most frequent words?\n"
        f"Answer:"
    )
    return RulerSample("common_words", target_tokens, 0.5, prompt, true_top)


def score_ruler_response(response: str, expected: tuple[str, ...]) -> float:
    """Fraction of expected targets appearing verbatim (case-insensitive)."""
    if not expected:
        return 1.0
    low = response.lower()
    hits = sum(1 for item in expected if item.lower() in low)
    return hits / len(expected)


def ngram_repetition_metrics(text: str, n: int = 5) -> dict[str, float]:
    """Measure output length and degenerate n-gram repetition (LongWriter gate)."""
    words = re.findall(r"\S+", text.lower())
    n_words = len(words)
    if n_words < n:
        return {
            "word_count": float(n_words),
            "distinct_ngram_ratio": 1.0,
            "max_ngram_repeat": 1.0 if n_words else 0.0,
        }
    ngrams = [tuple(words[i : i + n]) for i in range(n_words - n + 1)]
    counts = Counter(ngrams)
    return {
        "word_count": float(n_words),
        "distinct_ngram_ratio": len(counts) / len(ngrams),
        "max_ngram_repeat": float(counts.most_common(1)[0][1]),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RULER + LongWriter eval for OSRT v7.")
    p.add_argument("--ckpt", type=str, required=True, help="Checkpoint .pt path")
    p.add_argument(
        "--tokenizer-path",
        type=str,
        default=str(REPO_ROOT / "tokenizer"),
    )
    p.add_argument("--lengths", type=str, default="4096,16384,32768")
    p.add_argument("--depths", type=str, default="0.1,0.5,0.9")
    p.add_argument(
        "--n-per-task", type=int, default=1,
        help="Trials per task per length (e.g. 25 -> 100 samples/length).",
    )
    p.add_argument(
        "--chat-format", action="store_true", default=False,
        help="Wrap RULER prompts in OSRT chat markers and enforce turn stops.",
    )
    p.add_argument("--max-pos", type=int, default=32_768)
    p.add_argument("--rope-theta", type=float, default=500_000.0)
    p.add_argument("--rope-scaling-json", type=str, default=None)
    p.add_argument("--attn-mscale", type=float, default=1.0)
    p.add_argument("--loop-sliding-window", type=int, default=None)
    p.add_argument("--legacy-gates", action="store_true", default=True)
    p.add_argument("--kv-quant", type=str, default=None, choices=[None, "int8", "fp8"])
    p.add_argument("--last-loop-kv", action="store_true", default=False)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--longwriter-tokens", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default=None)
    return p.parse_args()


def _serving_stop_ids(tok) -> list[int]:
    from osrt.chat_format import END_TURN, SYSTEM, TOOL_RESULT, USER

    ids: set[int] = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    for marker in (END_TURN, USER, SYSTEM, TOOL_RESULT):
        tid = tok.convert_tokens_to_ids(marker)
        if tid is not None and tid != tok.unk_token_id:
            ids.add(int(tid))
    return sorted(ids)


@torch.no_grad()
def main() -> None:
    from osrt.chat_format import encode_chat_messages
    from osrt.config import OSRTConfig

    args = _parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    saved_cfg = ckpt.get("config")
    if isinstance(saved_cfg, dict) and saved_cfg and args.rope_scaling_json is None:
        cfg = OSRTConfig.from_dict(saved_cfg)
    else:
        rope_scaling = (
            json.loads(args.rope_scaling_json) if args.rope_scaling_json else None
        )
        cfg = _build_model_config(
            args.tokenizer_path,
            legacy_gates=args.legacy_gates,
            mtp_loss_weight=0.0,
            per_loop_aux_weights=_exp_loop_weights(5, 3.0),
            max_position_embeddings=args.max_pos,
            rope_theta=args.rope_theta,
            rope_scaling=rope_scaling,
            attn_mscale=args.attn_mscale,
            loop_sliding_window=args.loop_sliding_window,
        )
    model = OSRTForCausalLM(cfg)
    sd = ckpt.get("model_state_dict", ckpt)
    load_model_state_or_raise(
        model, sd, context=f"eval_long_context {args.ckpt}",
        allow_rope_recompute=True,
    )
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    model.to(device=device, dtype=dtype).eval()
    model.set_moe_telemetry(False)

    tok = AutoTokenizer.from_pretrained(args.tokenizer_path)
    stop_ids = _serving_stop_ids(tok)
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    depths = [float(x.strip()) for x in args.depths.split(",") if x.strip()]
    n_per = max(1, int(args.n_per_task))

    summary: dict[str, Any] = {
        "ckpt": args.ckpt,
        "n_per_task": n_per,
        "provenance": collect_eval_provenance(
            args.ckpt,
            "eval_long_context",
            EVAL_VERSION,
            settings={
                "tokenizer_path": args.tokenizer_path,
                "lengths": lengths,
                "depths": depths,
                "n_per_task": n_per,
                "chat_format": bool(args.chat_format),
                "max_pos": int(cfg.max_position_embeddings),
                "rope_theta": float(cfg.rope_theta),
                "rope_scaling": cfg.rope_scaling,
                "loop_sliding_window": cfg.loop_sliding_window,
                "kv_quant": args.kv_quant,
                "last_loop_kv": bool(args.last_loop_kv),
                "max_new_tokens": int(args.max_new_tokens),
                "longwriter_tokens": int(args.longwriter_tokens),
                "seed": int(args.seed),
            },
        ),
        "lengths": {},
    }
    for length in lengths:
        samples: list[RulerSample] = []
        if n_per == 1:
            s_depths = depths
        else:
            s_depths = [
                0.05 + 0.90 * (i / max(n_per - 1, 1)) for i in range(n_per)
            ]
        for di, d in enumerate(s_depths):
            samples.append(make_single_niah(tok, length, d, args.seed + length + di))
        for ti in range(n_per):
            samples.append(
                make_multi_niah(tok, length, args.seed + length + 1000 + ti)
            )
            samples.append(
                make_variable_tracking(tok, length, args.seed + length + 2000 + ti)
            )
            samples.append(
                make_common_words(tok, length, args.seed + length + 3000 + ti)
            )

        by_task: dict[str, list[float]] = {}
        t0 = time.time()
        for s in samples:
            if args.chat_format:
                ids = encode_chat_messages(
                    tok, [{"role": "user", "content": s.prompt}],
                    add_generation_prompt=True,
                )
            else:
                ids = tok.encode(s.prompt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = model.generate(
                inp,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                stop_token_ids=stop_ids if args.chat_format else None,
                cache_impl="static_latent",
                kv_quant=args.kv_quant,
                last_loop_kv=args.last_loop_kv,
            )
            gen_text = tok.decode(out[0, inp.shape[1]:], skip_special_tokens=True)
            sc = score_ruler_response(gen_text, s.expected)
            by_task.setdefault(s.task, []).append(sc)
        task_means = {k: round(sum(v) / len(v), 4) for k, v in by_task.items()}
        overall = round(sum(task_means.values()) / max(len(task_means), 1), 4)
        dt = round(time.time() - t0, 1)
        summary["lengths"][str(length)] = {
            "overall": overall,
            "n_samples": len(samples),
            "tasks": task_means,
            "sec": dt,
        }
        print(
            f"RULER@{length:<6d} (n={len(samples)}) overall={overall:.3f} ({dt}s) | "
            + " ".join(f"{k}={v:.3f}" for k, v in task_means.items()),
            flush=True,
        )

    if args.longwriter_tokens > 0:
        prompt = (
            "Write a comprehensive, detailed technical specification for a "
            "distributed event-sourced storage engine covering architecture, "
            "storage layout, replication, failure recovery, and operational "
            "runbooks without placeholders or omissions."
        )
        ids = encode_chat_messages(
            tok, [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
        )
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        t0 = time.time()
        out = model.generate(
            inp,
            max_new_tokens=args.longwriter_tokens,
            temperature=0.3,
            top_p=0.95,
            stop_token_ids=stop_ids,
            cache_impl="static_latent",
            kv_quant=args.kv_quant,
            last_loop_kv=args.last_loop_kv,
        )
        gen_ids = out[0, inp.shape[1]:]
        stopped_cleanly = bool(
            gen_ids.numel() > 0 and int(gen_ids[-1].item()) in stop_ids
        )
        # Strip trailing stop token before grading the first assistant turn
        if stopped_cleanly:
            gen_ids = gen_ids[:-1]
        gen_text = tok.decode(gen_ids, skip_special_tokens=True)
        lw = ngram_repetition_metrics(gen_text, n=5)
        required_sections = (
            "architecture", "storage", "replication", "recovery", "runbook",
        )
        low_text = gen_text.lower()
        lw["section_coverage"] = sum(
            1 for sec in required_sections if sec in low_text
        ) / len(required_sections)
        lw["stopped_cleanly"] = 1.0 if stopped_cleanly else 0.0
        lw["generated_tokens"] = float(gen_ids.numel())
        lw["sec"] = round(time.time() - t0, 1)
        summary["longwriter"] = lw
        print(
            f"LONGWRITER tokens={int(lw['generated_tokens'])} "
            f"words={int(lw['word_count'])} "
            f"sections={lw['section_coverage']:.2f} "
            f"stopped={stopped_cleanly} "
            f"distinct_5gram={lw['distinct_ngram_ratio']:.3f} "
            f"max_repeat={int(lw['max_ngram_repeat'])} ({lw['sec']}s)",
            flush=True,
        )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
        print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
