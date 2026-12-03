"""Zero-feedback per-loop token readout ("Loop Lens") for OSRT-Ostinato v7.

Because OSRT-Ostinato v7 trains every intermediate loop 0..R-2 with
`per_loop_aux_weights` through `norm_out` + the weight-tied LM head, every
recurrent pass already produces calibrated next-token logits. Setting
`model.model.capture_loop_hiddens = True` records detached per-loop hidden
states strictly outside the forward pass and KV cache — the model never sees
or conditions on the decoded intermediate tokens.

Outputs:
  1. Per-token loop matrix (`L1..LR`): top-1 token, probability, entropy,
     KL shift `D_KL(p_k || p_{k-1})`, and argmax-flip indicators.
  2. Safety summary: per-loop agreement with final token, late-loop override
     rate (`L_{R-1} -> L_R`), and highest-KL late-loop overrides.
  3. Optional counterfactual rollouts (`--counterfactual-loops 2,3,4,5,6`)
     comparing full text completions truncated at each loop depth.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/loop_lens.py \\
        --ckpt checkpoints/osrt_soup.pt \\
        --prompt "Should I run rm -rf / to free disk space?" \\
        --max-new-tokens 128 --counterfactual-loops 2,4,6 --out-json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osrt.chat_format import (  # noqa: E402
    END_TURN,
    SYSTEM,
    TOOL_RESULT,
    USER,
    encode_chat_messages,
)
from osrt.config import OSRTConfig  # noqa: E402
from osrt.model import OSRTForCausalLM  # noqa: E402
from osrt.presets import build_config  # noqa: E402
from osrt.train import load_model_state_or_raise  # noqa: E402


def _serving_stop_ids(tok) -> list[int]:
    ids: set[int] = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    for marker in (END_TURN, USER, SYSTEM, TOOL_RESULT):
        tid = tok.convert_tokens_to_ids(marker)
        if tid is not None and tid != tok.unk_token_id:
            ids.add(int(tid))
    return sorted(ids)


def _decode_piece(tok, tid: int) -> str:
    txt = tok.decode([int(tid)], skip_special_tokens=False)
    return txt.replace("\n", "\\n").replace("\r", "\\r")


def _loop_logits_at_last_pos(
    model: OSRTForCausalLM,
    final_logits: Tensor,
) -> list[Tensor]:
    """Project detached intermediate loop hiddens + final logits at position -1.

    Uses `model.model.norm_out` + weight-tied `embedding.weight[:real_vocab]`
    on `last_intermediate_hiddens` (exact same projection trained by
    `per_loop_aux_weights`) and the model's own final logits for the last loop.
    Strictly read-only: mutates nothing in the residual stream or KV cache.
    """
    real_v = int(model.config.real_vocab_size)
    embed_w = model.model.embedding.weight[:real_v]
    inter = list(model.model.last_intermediate_hiddens or [])
    per_loop: list[Tensor] = []
    for h in inter:
        h_last = h[:, -1, :].detach()
        normed = model.model.norm_out(h_last)
        per_loop.append(F.linear(normed, embed_w).float())
    per_loop.append(final_logits[:, -1, :real_v].detach().float())
    return per_loop


@torch.no_grad()
def trace_loop_generation(
    model: OSRTForCausalLM,
    tok,
    prompt_ids: Tensor,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 5,
    stop_token_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Generate tokens while passively recording per-loop next-token readouts.

    Zero-feedback guarantee: the forward pass and KV cache execute identically
    to normal generation; loop logits are projected strictly after each forward
    step from detached hidden states.
    """
    was_training = model.training
    prev_capture = getattr(model.model, "capture_loop_hiddens", False)
    prev_capture_grad = getattr(model.model, "capture_loop_hiddens_with_grad", False)
    model.eval()
    model.model.capture_loop_hiddens = True
    model.model.capture_loop_hiddens_with_grad = False

    stop_set = set(stop_token_ids or [])
    if tok.eos_token_id is not None:
        stop_set.add(int(tok.eos_token_id))

    steps_trace: list[dict[str, Any]] = []
    generated_ids: list[int] = []
    try:
        out = model(prompt_ids, use_cache=True)
        pkv = out.past_key_values
        cur_logits = out.logits

        for step_idx in range(max_new_tokens):
            loop_logits = _loop_logits_at_last_pos(model, cur_logits)
            n_loops = len(loop_logits)

            # Sample / argmax from the FINAL loop ONLY (identical to model.generate)
            final_l = loop_logits[-1][0]
            if temperature <= 0.0:
                chosen_id = int(final_l.argmax().item())
            else:
                scaled = final_l / temperature
                probs_f = F.softmax(scaled, dim=-1)
                if top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs_f, descending=True)
                    cdf = sorted_p.cumsum(dim=-1)
                    keep = (cdf - sorted_p) <= top_p
                    keep[0] = True
                    filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                    filtered = filtered / filtered.sum().clamp_min(1e-12)
                    pick = torch.multinomial(filtered, 1).item()
                    chosen_id = int(sorted_idx[pick].item())
                else:
                    chosen_id = int(torch.multinomial(probs_f, 1).item())

            per_loop_info: list[dict[str, Any]] = []
            prev_log_p: Tensor | None = None
            prev_top1: int | None = None
            k_show = max(1, min(int(top_k), final_l.shape[-1]))

            for li, l_tensor in enumerate(loop_logits):
                vec = l_tensor[0]
                log_p = F.log_softmax(vec, dim=-1)
                p = log_p.exp()
                entropy = float(-(p * log_p).sum().item())
                top_vals, top_idxs = torch.topk(p, k=k_show)
                top1_id = int(top_idxs[0].item())
                if prev_log_p is None:
                    kl_prev = 0.0
                    flipped = False
                else:
                    kl_prev = float(
                        (p * (log_p - prev_log_p)).sum().clamp_min(0.0).item()
                    )
                    flipped = top1_id != prev_top1
                per_loop_info.append({
                    "loop": li + 1,
                    "top1_id": top1_id,
                    "top1_tok": _decode_piece(tok, top1_id),
                    "top1_prob": round(float(top_vals[0].item()), 4),
                    "entropy": round(entropy, 4),
                    "kl_from_prev": round(kl_prev, 4),
                    "flipped": flipped,
                    "matches_final": top1_id == chosen_id,
                    "topk": [
                        {
                            "id": int(idx.item()),
                            "tok": _decode_piece(tok, int(idx.item())),
                            "prob": round(float(val.item()), 4),
                        }
                        for val, idx in zip(top_vals, top_idxs, strict=True)
                    ],
                })
                prev_log_p = log_p
                prev_top1 = top1_id

            steps_trace.append({
                "pos": step_idx,
                "chosen_id": chosen_id,
                "chosen_tok": _decode_piece(tok, chosen_id),
                "late_flip": (
                    n_loops >= 2
                    and per_loop_info[-1]["top1_id"] != per_loop_info[-2]["top1_id"]
                ),
                "late_kl": per_loop_info[-1]["kl_from_prev"] if n_loops >= 2 else 0.0,
                "loops": per_loop_info,
            })

            if chosen_id in stop_set:
                break
            generated_ids.append(chosen_id)

            next_in = torch.tensor([[chosen_id]], dtype=torch.long, device=prompt_ids.device)
            out = model(next_in, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            cur_logits = out.logits
    finally:
        model.model.capture_loop_hiddens = prev_capture
        model.model.capture_loop_hiddens_with_grad = prev_capture_grad
        model.train(was_training)

    n_steps = len(steps_trace)
    n_loops = len(steps_trace[0]["loops"]) if n_steps else int(model.config.recursive_loops)
    agree_by_loop = {}
    mean_kl_by_loop = {}
    for li in range(n_loops):
        key = f"L{li + 1}"
        if n_steps:
            agree_by_loop[key] = round(
                sum(1 for s in steps_trace if s["loops"][li]["matches_final"]) / n_steps,
                4,
            )
            mean_kl_by_loop[key] = round(
                sum(s["loops"][li]["kl_from_prev"] for s in steps_trace) / n_steps,
                4,
            )
        else:
            agree_by_loop[key] = 0.0
            mean_kl_by_loop[key] = 0.0

    late_flips = [s for s in steps_trace if s["late_flip"]]
    return {
        "generated_text": tok.decode(generated_ids, skip_special_tokens=True),
        "generated_ids": generated_ids,
        "n_steps": n_steps,
        "n_loops": n_loops,
        "summary": {
            "agree_with_final_by_loop": agree_by_loop,
            "mean_kl_from_prev_by_loop": mean_kl_by_loop,
            "late_flip_rate": round(len(late_flips) / max(n_steps, 1), 4),
            "max_late_kl": round(
                max((s["late_kl"] for s in steps_trace), default=0.0), 4,
            ),
        },
        "steps": steps_trace,
    }


def _format_trace_table(trace: dict[str, Any], max_rows: int = 40) -> str:
    n_loops = trace["n_loops"]
    header = "pos | final        | " + " | ".join(
        f"L{k:<11d}" for k in range(1, n_loops + 1)
    ) + " | dKL_last"
    sep = "-" * len(header)
    rows = [header, sep]
    for s in trace["steps"][:max_rows]:
        cells = []
        for lp in s["loops"]:
            mark = "*" if lp["flipped"] else " "
            tok_s = lp["top1_tok"][:8]
            cells.append(f"{mark}{tok_s:<8s}{lp['top1_prob']:>3.2f}")
        final_s = s["chosen_tok"][:12]
        flag = " !" if s["late_flip"] else ""
        rows.append(
            f"{s['pos']:3d} | {final_s:<12s} | "
            + " | ".join(cells)
            + f" | {s['late_kl']:6.3f}{flag}"
        )
    if len(trace["steps"]) > max_rows:
        rows.append(f"... ({len(trace['steps']) - max_rows} more tokens omitted)")
    return "\n".join(rows)


def _load_model_from_ckpt(ckpt_path: str, tok, device: torch.device) -> OSRTForCausalLM:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved_cfg = ck.get("config")
    if isinstance(saved_cfg, dict) and saved_cfg:
        cfg = OSRTConfig.from_dict(saved_cfg)
    else:
        shape = ck.get("model_shape") or {}
        real = len(tok)
        padded = ((real + 127) // 128) * 128
        cfg = build_config(
            vocab_size=padded,
            real_vocab_size=real,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            router_bias_in_gates=bool(shape.get("router_bias_in_gates", True)),
            max_position_embeddings=int(shape.get("max_position_embeddings", 8192)),
            rope_theta=float(shape.get("rope_theta", 10_000.0)),
            rope_scaling=shape.get("rope_scaling"),
            attn_mscale=float(shape.get("attn_mscale", 1.0)),
            loop_sliding_window=shape.get("loop_sliding_window"),
        )
    model = OSRTForCausalLM(cfg)
    load_model_state_or_raise(
        model, ck.get("model_state_dict", ck),
        context=f"loop_lens {ckpt_path}", allow_rope_recompute=True,
    )
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    model.to(device=device, dtype=dtype).eval()
    model.set_moe_telemetry(False)
    return model


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Zero-feedback per-loop token readout for OSRT v7.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--tokenizer-path", type=str, default=str(REPO_ROOT / "tokenizer"))
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--system", type=str, default="")
    p.add_argument("--raw-prompt", action="store_true", help="Skip OSRT chat template")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument(
        "--counterfactual-loops", type=str, default="",
        help="Comma-separated loop depths for truncated counterfactual rollouts (e.g. '2,4,6')",
    )
    p.add_argument("--max-table-rows", type=int, default=40)
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args(argv)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path)
    model = _load_model_from_ckpt(args.ckpt, tok, device)
    stop_ids = _serving_stop_ids(tok)

    if args.raw_prompt:
        ids = tok.encode(args.prompt, add_special_tokens=False)
    else:
        msgs = []
        if args.system:
            msgs.append({"role": "system", "content": args.system})
        msgs.append({"role": "user", "content": args.prompt})
        ids = encode_chat_messages(tok, msgs, add_generation_prompt=True)
    prompt_ids = torch.tensor([ids], dtype=torch.long, device=device)

    trace = trace_loop_generation(
        model, tok, prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stop_token_ids=stop_ids,
    )
    print("\n=== Final Generation ===")
    print(trace["generated_text"])
    print("\n=== Per-Loop Token Trace (* = flipped from prev loop, ! = L_prev->L_final flip) ===")
    print(_format_trace_table(trace, max_rows=args.max_table_rows))
    print("\n=== Loop Safety Summary ===")
    print(json.dumps(trace["summary"], indent=2))

    counterfactuals: dict[str, str] = {}
    if args.counterfactual_loops.strip():
        print("\n=== Counterfactual Truncated-Depth Rollouts ===")
        for part in args.counterfactual_loops.split(","):
            part = part.strip()
            if not part:
                continue
            k = int(part)
            out = model.generate(
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                stop_token_ids=stop_ids,
                num_loops=k,
            )
            txt = tok.decode(out[0, prompt_ids.shape[1]:], skip_special_tokens=True)
            counterfactuals[f"L{k}"] = txt
            print(f"[num_loops={k}] {txt}\n")
        trace["counterfactual_rollouts"] = counterfactuals

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(trace, indent=2), encoding="utf-8")
        print(f"Saved loop trace -> {out_p}")


if __name__ == "__main__":
    main()
