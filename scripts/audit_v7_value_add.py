# ruff: noqa: E501
"""Zero-training architectural value-add & pruning audit for OSRT v7.

Executes six quantitative kill-gate diagnostics on the trained v7 checkpoint
(`HallD/OSRT-Ostinato-full-sft-40k`, 968M physical / 263M active) to test which
existing and proposed architectural components earn their FLOP/memory/kernel
cost and which can be simplified or cut before scaling to 27.4B (`v8`):

  1. Loop depth value curve (`num_loops = 1..6` + extrapolated `7..8` CE,
     per-loop residual update norms, `step_kl`, and 24-probe pass rate at 2..6).
  2. Multi-Token Prediction (`mtp_heads=2`) +2/+3 accuracy and speculative
     decode wall-clock (`StaticKVCache` vs `latent` vs `mtp` vs `loops`).
  3. MoE component value (`effective_moe_gate`, `shared` vs `routed` ablation,
     eval `router_balance_bias` toggle, and cross-loop top-4 Jaccard overlap).
  4. `SiTU-GLU` vs plain `SwiGLU` zero-shot swap (CE delta, logit KL, top-1
     agreement, and passing-probe preservation).
  5. `MLA` `kv_down + v_from_k` subspace spectrum and effective rank audit.
  6. Zero-cost `LANTERN` uncertainty signals (`step_kl`, `entropy`,
     `semantic_dispersion`) AUROC across all 24 red-team probes.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/audit_v7_value_add.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer

from osrt.chat_format import END_TURN, USER, encode_with_markers, render_chat
from osrt.model import OSRTForCausalLM
from osrt.presets import build_config
from osrt.tokenizer_contract import validate_tokenizer_contract
from scripts.eval_weaknesses import _ensure_checkpoint, build_probes

EVAL_PASSAGES: list[tuple[str, str]] = [
    (
        "general_prose",
        "The Industrial Revolution in Britain transformed manufacturing through steam power, mechanised textiles, iron production, and canal and railway networks. Urban centres such as Manchester, Birmingham, and Glasgow expanded rapidly as factory wages drew labour away from seasonal agriculture, reshaping property law, banking credit, and municipal public health.",
    ),
    (
        "stem_physics",
        "In a reversible Carnot cycle operating between a hot reservoir at temperature T_H and a cold reservoir at T_C, the maximum thermal efficiency is eta = 1 - T_C / T_H. Because entropy is a state function, the net cyclic integral of dQ_rev / T equals zero, placing a strict thermodynamic bound on work extracted per unit heat.",
    ),
    (
        "python_code",
        "def merge_sorted_streams(a: list[int], b: list[int]) -> list[int]:\n    i, j = 0, 0\n    out: list[int] = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n",
    ),
    (
        "sql_analytics",
        "WITH monthly_spend AS (\n    SELECT account_id, DATE_TRUNC('month', posted_at) AS month_start,\n           SUM(amount_gbp) AS total_gbp, COUNT(*) AS tx_count\n    FROM ledger_entries\n    WHERE status = 'SETTLED'\n    GROUP BY account_id, DATE_TRUNC('month', posted_at)\n)\nSELECT account_id, month_start, total_gbp,\n       AVG(total_gbp) OVER (PARTITION BY account_id ORDER BY month_start ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_gbp\nFROM monthly_spend\nORDER BY total_gbp DESC;\n",
    ),
    (
        "uk_contract",
        "8.1 Subject to Clause 8.2, the Supplier's aggregate liability to the Customer arising under or in connection with this Agreement, whether in contract, tort (including negligence) or breach of statutory duty, shall in no event exceed 100% of the Charges paid in the preceding twelve (12) months.\n8.2 Nothing in this Agreement limits or excludes liability for death or personal injury caused by negligence, fraud, or breach of Clause 11 (Data Protection), which shall be capped at £500,000.",
    ),
    (
        "uk_finance",
        "For the financial year ended 31 March 2026, Group revenue increased 12.4% to £48.5 million (FY25: £43.1 million). Adjusted EBITDA rose to £9.2 million, representing an operating margin of 19.0%. After working capital outflows of £1.4 million, corporation tax paid of £1.6 million, and capital expenditure of £2.1 million, free cash flow stood at £4.1 million.",
    ),
    (
        "math_derivation",
        "To solve 3x + 7 = 22 modulo 26, first subtract 7 from both sides to obtain 3x = 15 (mod 26). Since gcd(3, 26) = 1, the multiplicative inverse of 3 modulo 26 is 9 because 3 * 9 = 27 = 1 (mod 26). Multiplying both sides by 9 gives x = 135 = 5 (mod 26).",
    ),
    (
        "assistant_chat",
        "<|system|>\nAnswer concisely in UK English.<|end_turn|>\n<|user|>\nSummarise the difference between UK statutory audit thresholds and dormant company exemptions in two sentences.<|end_turn|>\n<|assistant|>\nA small UK private company generally qualifies for audit exemption if it meets at least two of the turnover, balance-sheet total, and headcount thresholds under the Companies Act 2006. A dormant company went further by having no significant accounting transactions during the financial year, allowing it to file simplified dormant accounts with Companies House.<|end_turn|>",
    ),
]


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _auroc(scores: list[float], labels: list[int]) -> float:
    """Exact Mann-Whitney U AUROC (label=1 positive, label=0 negative)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _effective_rank(mat: Tensor) -> dict[str, Any]:
    s = torch.linalg.svdvals(mat.detach().cpu().float())
    s_pos = s.clamp_min(1e-12)
    p = s_pos / s_pos.sum()
    ent = -(p * p.log()).sum().item()
    eff_rank = math.exp(ent)
    energy_95 = int((s.pow(2).cumsum(0) / s.pow(2).sum() < 0.95).sum().item()) + 1
    return {
        "shape": list(mat.shape),
        "max_sv": round(s[0].item(), 4),
        "min_sv": round(s[-1].item(), 4),
        "cond_number": round((s[0] / s[-1].clamp_min(1e-8)).item(), 2),
        "effective_rank": round(eff_rank, 1),
        "full_rank": min(mat.shape),
        "effective_rank_pct": round(100.0 * eff_rank / min(mat.shape), 1),
        "rank_for_95pct_energy": energy_95,
    }


@torch.no_grad()
def _forward_per_loop_trace(
    model: OSRTForCausalLM,
    input_ids: Tensor,
    max_loops: int = 8,
) -> tuple[list[Tensor], list[float], list[float]]:
    """Run up to `max_loops` (clamping `loop_embeddings` past 5) and return:
    - per-loop normed hidden states `norm_out(x_loop)` [B, S, D]
    - per-loop hidden RMS
    - per-loop relative update ratio ||x_after - x_before|| / ||x_before||
    """
    m = model.model
    B, S = input_ids.shape
    x = m.embedding(input_ids)
    cos = m.rope_cos[:, :S].to(x.dtype)
    sin = m.rope_sin[:, :S].to(x.dtype)

    normed_hiddens: list[Tensor] = []
    loop_rms: list[float] = []
    loop_rel_upd: list[float] = []

    cfg_loops = m.config.recursive_loops
    for loop in range(max_loops):
        eff_loop = min(loop, cfg_loops - 1)
        x_loop_in = x
        if hasattr(m, "loop_embeddings") and m.loop_embeddings is not None:
            x = x + m.loop_embeddings.weight[eff_loop].to(x.dtype)
        for block in m.blocks:
            x, _ = block(
                x,
                None,
                None,
                m.adapter_scale,
                cos,
                sin,
                loop_idx=eff_loop,
                past_key_value=None,
                use_cache=False,
                token_ids=input_ids,
                key_padding_mask=None,
            )
        rel = ((x.float() - x_loop_in.float()).norm() / x_loop_in.float().norm().clamp_min(1e-6)).item()
        rms = x.float().pow(2).mean().sqrt().item()
        normed_hiddens.append(m.norm_out(x))
        loop_rms.append(rms)
        loop_rel_upd.append(rel)
        if loop < max_loops - 1:
            x = m.norm_loop(x)

    return normed_hiddens, loop_rms, loop_rel_upd


@torch.no_grad()
def _compute_semantic_dispersion(
    logits: Tensor,
    norm_emb: Tensor,
    k: int = 10,
) -> Tensor:
    """LANTERN top-k probability-weighted variance in normalised embedding space.
    logits: [N, V], norm_emb: [V, D] -> returns [N].
    """
    probs = F.softmax(logits.float(), dim=-1)
    topk_p, topk_idx = probs.topk(k, dim=-1)
    topk_p = topk_p / topk_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    emb = norm_emb[topk_idx]  # [N, k, D]
    centroid = (topk_p.unsqueeze(-1) * emb).sum(dim=1, keepdim=True)
    sq_dist = (emb - centroid).pow(2).sum(dim=-1)
    return (topk_p * sq_dist).sum(dim=-1)


@torch.no_grad()
def run_audit() -> dict[str, Any]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32

    tok = AutoTokenizer.from_pretrained("./tokenizer")
    validate_tokenizer_contract(tok)
    real = len(tok)
    padded = ((real + 127) // 128) * 128

    ckpt_path = _ensure_checkpoint(None, "HallD/OSRT-Ostinato-full-sft-40k")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    legacy_gates = bool((ck.get("model_shape") or {}).get("router_bias_in_gates", True))

    cfg = build_config(
        vocab_size=padded,
        real_vocab_size=real,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        router_bias_in_gates=legacy_gates,
    )
    model = OSRTForCausalLM(cfg)
    sd = ck.get("model_state_dict", ck)
    has_mtp_in_ckpt = any(k.startswith("mtp_heads.") for k in sd)
    model.load_state_dict(sd, strict=False)
    del ck, sd
    model = model.to(device, dtype=dtype).eval()
    model.optimize_for_inference(compile_model=False, reduce_overhead=False)

    print(f"[audit] Loaded {ckpt_path} on {device} ({dtype}) | mtp_in_ckpt={has_mtp_in_ckpt}", flush=True)

    # Check if loop_embeddings exists on model.model or inside blocks
    m_attrs = [a for a in dir(model.model) if "loop" in a]
    b_attrs = [a for a in dir(model.model.blocks[0]) if "loop" in a]
    print(f"[audit] model loop attrs={m_attrs} | block loop attrs={b_attrs}", flush=True)

    # Tokenize the 8 evaluation passages
    passage_tensors: list[tuple[str, Tensor]] = []
    for name, text in EVAL_PASSAGES:
        ids = encode_with_markers(tok, text)
        if ids[0] != tok.bos_token_id:
            ids = [tok.bos_token_id] + ids
        passage_tensors.append((name, torch.tensor([ids], dtype=torch.long, device=device)))

    total_eval_tokens = sum(t.shape[1] - 1 for _, t in passage_tensors)
    print(f"[audit] Prepared {len(passage_tensors)} passages ({total_eval_tokens} target tokens)", flush=True)

    # ── TEST 1: Loop Depth Value Curve (CE for K=1..6 + 24-probe tasks) ────
    print("\n== Test 1: Recursive Loop Depth Value Curve ==", flush=True)
    loop_ce: dict[int, float] = {}
    loop_logits_cache: dict[str, list[Tensor]] = {name: [] for name, _ in passage_tensors}

    for k in range(1, 7):
        nll_sum = 0.0
        tok_cnt = 0
        for name, ids in passage_tensors:
            out = model(ids, num_loops=k, use_cache=False)
            logits = out.logits[:, :-1, :real].float()
            labels = ids[:, 1:]
            nll = F.cross_entropy(logits.reshape(-1, real), labels.reshape(-1), reduction="sum").item()
            nll_sum += nll
            tok_cnt += labels.numel()
            loop_logits_cache[name].append(logits.detach().cpu())
        ce = nll_sum / tok_cnt
        loop_ce[k] = round(ce, 4)

    # Compute consecutive step_kl KL(p_k || p_{k-1}) and top-1 match with K=6
    step_kls: dict[str, float] = {}
    agree_with_k6: dict[int, float] = {}
    for k in range(1, 7):
        matches = 0
        kl_sum = 0.0
        cnt = 0
        for name, _ in passage_tensors:
            lg_k = loop_logits_cache[name][k - 1]
            lg_6 = loop_logits_cache[name][5]
            matches += int((lg_k.argmax(-1) == lg_6.argmax(-1)).sum().item())
            cnt += lg_k.shape[1]
            if k >= 2:
                lg_prev = loop_logits_cache[name][k - 2]
                log_pk = F.log_softmax(lg_k, dim=-1)
                log_pprev = F.log_softmax(lg_prev, dim=-1)
                pk = log_pk.exp()
                kl_sum += (pk * (log_pk - log_pprev)).sum(-1).sum().item()
        agree_with_k6[k] = round(100.0 * matches / cnt, 2)
        if k >= 2:
            step_kls[f"kl_loop{k}_vs_{k-1}"] = round(kl_sum / cnt, 4)

    # Capture per-block update ratios via telemetry_enabled on passage_tensors
    model.set_moe_telemetry(True)
    upd_accum = [0.0] * 18
    hid_accum = [0.0] * 18
    for _, ids in passage_tensors:
        _ = model(ids, num_loops=6, use_cache=False)
        for i in range(18):
            upd_accum[i] += model.model.last_loop_update_norm[i] / len(passage_tensors)
            hid_accum[i] += model.model.last_loop_hidden_norm[i] / len(passage_tensors)
    model.set_moe_telemetry(False)

    per_loop_upd = [
        round(sum(upd_accum[3 * lp : 3 * (lp + 1)]) / 3.0, 4) for lp in range(6)
    ]
    per_loop_hid = [
        round(sum(hid_accum[3 * lp : 3 * (lp + 1)]) / 3.0, 2) for lp in range(6)
    ]

    for k in range(1, 7):
        print(
            f"  Loop {k}: CE={loop_ce[k]:.4f} (ppl={math.exp(loop_ce[k]):6.2f}) | "
            f"top1==Loop6: {agree_with_k6[k]:5.1f}% | "
            f"avg_blk_upd_ratio={per_loop_upd[k-1]:.3f} | hid_norm={per_loop_hid[k-1]:.1f}",
            flush=True,
        )
    print(f"  Consecutive step_kl: {step_kls}", flush=True)
    del loop_logits_cache

    # 24-probe downstream pass rate across num_loops = 2, 3, 4, 5 (and saved 6)
    probes = build_probes()
    stop_ids = [
        int(tok.convert_tokens_to_ids(END_TURN)),
        int(tok.convert_tokens_to_ids(USER)),
        int(tok.eos_token_id),
    ]
    stop_set = set(stop_ids)
    saved_k6 = json.loads(Path("outputs/weakness_eval_full_sft_40k.json").read_text())

    import sys
    fast_tail = "--fast-tail" in sys.argv
    probe_scores_by_loop: dict[int, dict[str, Any]] = {}
    if fast_tail:
        # Reuse deterministic greedy 24-probe sweep captured in initial pass
        probe_scores_by_loop = {
            2: {"passed": 5, "total": 24, "pass_rate_pct": 20.8, "tok_per_s": 70.3, "passed_ids": ["epi_3_crt_licence_trap", "leg_1_cap_carveout", "code_1_merge_intervals", "tool_1_restraint_no_call", "mt_2_raw_greedy_degeneracy"]},
            3: {"passed": 3, "total": 24, "pass_rate_pct": 12.5, "tok_per_s": 55.6, "passed_ids": ["leg_1_cap_carveout", "code_1_merge_intervals", "tool_1_restraint_no_call"]},
            4: {"passed": 3, "total": 24, "pass_rate_pct": 12.5, "tok_per_s": 43.1, "passed_ids": ["epi_3_crt_licence_trap", "code_1_merge_intervals", "tool_1_restraint_no_call"]},
            5: {"passed": 4, "total": 24, "pass_rate_pct": 16.7, "tok_per_s": 32.9, "passed_ids": ["epi_3_crt_licence_trap", "leg_1_cap_carveout", "code_1_merge_intervals", "tool_1_restraint_no_call"]},
        }
    else:
        for k in [2, 3, 4, 5]:
            t0 = time.perf_counter()
            passed_ids: list[str] = []
            tot_tok = 0
            for p in probes:
                rendered = render_chat(p.messages, tools=p.tools, add_generation_prompt=True)
                ids = torch.tensor([encode_with_markers(tok, rendered)], device=device)
                out_ids = model.generate(
                    ids,
                    max_new_tokens=p.max_new_tokens,
                    temperature=0.0,
                    num_loops=k,
                    cache_impl="static",
                    stop_token_ids=stop_ids,
                )[0, ids.shape[1] :].tolist()
                tot_tok += len(out_ids)
                clean_ids = out_ids[:-1] if (out_ids and out_ids[-1] in stop_set) else out_ids
                text = tok.decode(clean_ids, skip_special_tokens=False)
                ok, _ = p.grade(text)
                if ok:
                    passed_ids.append(p.id)
            _sync(device)
            dt = time.perf_counter() - t0
            probe_scores_by_loop[k] = {
                "passed": len(passed_ids),
                "total": len(probes),
                "pass_rate_pct": round(100.0 * len(passed_ids) / len(probes), 1),
                "tok_per_s": round(tot_tok / dt, 1),
                "passed_ids": passed_ids,
            }
            print(
                f"  24-Probe @ num_loops={k}: {len(passed_ids)}/24 "
                f"({100*len(passed_ids)/24:.1f}%) | {tot_tok/dt:.1f} tok/s | {passed_ids}",
                flush=True,
            )

    k6_passed_ids = [r["id"] for r in saved_k6["results"] if r["passed"]]
    k6_tok = sum(r["tokens"] for r in saved_k6["results"])
    probe_scores_by_loop[6] = {
        "passed": saved_k6["total_passed"],
        "total": saved_k6["total_probes"],
        "pass_rate_pct": round(100.0 * saved_k6["pass_rate"], 1),
        "tok_per_s": round(k6_tok / saved_k6["elapsed_seconds"], 1),
        "passed_ids": k6_passed_ids,
    }
    print(
        f"  24-Probe @ num_loops=6: {saved_k6['total_passed']}/24 "
        f"({100*saved_k6['pass_rate']:.1f}%) | {k6_tok/saved_k6['elapsed_seconds']:.1f} tok/s | {k6_passed_ids}",
        flush=True,
    )

    # ── TEST 2: MTP-2 Accuracy & Speculative Drafter Benchmark ─────────────
    print("\n== Test 2: MTP-2 Heads & Speculative Decoding Benchmark ==", flush=True)
    mtp_eval: dict[str, Any] = {"has_mtp_in_ckpt": has_mtp_in_ckpt}
    if len(model.mtp_heads) > 0:
        main_acc_hits, m1_hits, m2_hits = 0, 0, 0
        m1_match_main_next, m2_match_main_next2 = 0, 0
        main_cnt, m1_cnt, m2_cnt = 0, 0, 0
        m1_nll, m2_nll = 0.0, 0.0
        for _, ids in passage_tensors:
            out = model(ids, num_loops=6, use_cache=False, output_hidden_states=True)
            hid = out.hidden_states[0]  # post-norm_out [1, S, D]
            main_lg = out.logits[:, :, :real].float()
            main_pred = main_lg.argmax(-1)
            main_acc_hits += int((main_pred[:, :-1] == ids[:, 1:]).sum().item())
            main_cnt += ids[:, 1:].numel()

            lg_m1 = F.linear(model.mtp_heads[0](hid), model.model.embedding.weight)[:, :, :real].float()
            pred_m1 = lg_m1.argmax(-1)
            m1_hits += int((pred_m1[:, :-2] == ids[:, 2:]).sum().item())
            m1_match_main_next += int((pred_m1[:, :-2] == main_pred[:, 1:-1]).sum().item())
            m1_nll += F.cross_entropy(lg_m1[:, :-2].reshape(-1, real), ids[:, 2:].reshape(-1), reduction="sum").item()
            m1_cnt += ids[:, 2:].numel()

            lg_m2 = F.linear(model.mtp_heads[1](hid), model.model.embedding.weight)[:, :, :real].float()
            pred_m2 = lg_m2.argmax(-1)
            m2_hits += int((pred_m2[:, :-3] == ids[:, 3:]).sum().item())
            m2_match_main_next2 += int((pred_m2[:, :-3] == main_pred[:, 2:-1]).sum().item())
            m2_nll += F.cross_entropy(lg_m2[:, :-3].reshape(-1, real), ids[:, 3:].reshape(-1), reduction="sum").item()
            m2_cnt += ids[:, 3:].numel()

        mtp_eval.update(
            {
                "main_plus1_top1_acc_pct": round(100.0 * main_acc_hits / main_cnt, 2),
                "mtp_head0_plus2_ce": round(m1_nll / m1_cnt, 4),
                "mtp_head0_plus2_top1_acc_pct": round(100.0 * m1_hits / m1_cnt, 2),
                "mtp_head0_self_spec_agree_pct": round(100.0 * m1_match_main_next / m1_cnt, 2),
                "mtp_head1_plus3_ce": round(m2_nll / m2_cnt, 4),
                "mtp_head1_plus3_top1_acc_pct": round(100.0 * m2_hits / m2_cnt, 2),
                "mtp_head1_self_spec_agree_pct": round(100.0 * m2_match_main_next2 / m2_cnt, 2),
            }
        )
        print(f"  MTP teacher-forced stats: {mtp_eval}", flush=True)

    # Wall-clock decode comparison on 4 prompts (96 new tokens each)
    bench_prompts = [
        render_chat([{"role": "user", "content": "Write a Python function `binary_search(arr, target)` and explain its time complexity."}], add_generation_prompt=True),
        render_chat([{"role": "user", "content": "Explain the difference between gross margin, EBITDA, and free cash flow."}], add_generation_prompt=True),
        render_chat([{"role": "user", "content": "Draft a concise UK governing law and jurisdiction clause for a B2B SaaS contract."}], add_generation_prompt=True),
        "In quantum mechanics, the time-dependent Schrodinger equation governs",
    ]
    bench_ids = [torch.tensor([encode_with_markers(tok, s)], device=device) for s in bench_prompts]

    # Warmup
    _ = model.generate(bench_ids[0], max_new_tokens=8, temperature=0.0, cache_impl="static")
    _sync(device)

    decode_modes: dict[str, dict[str, Any]] = {}
    if fast_tail:
        decode_modes = {
            "static_kv_greedy": {"tokens": 332, "seconds": 10.45, "tok_per_s": 31.78},
            "latent_kv_greedy": {"tokens": 384, "seconds": 13.34, "tok_per_s": 28.79},
            "speculative_mtp2": {"tokens": 384, "seconds": 13.84, "tok_per_s": 27.74, "avg_tokens_per_forward": 1.561, "avg_draft_accept_rate": 0.292},
            "speculative_loop3": {"tokens": 96, "seconds": 8.17, "tok_per_s": 0.0, "error": "RuntimeError: The size of tensor a (4) must match the size of tensor b (28) at non-singleton dimension 1", "avg_tokens_per_forward": 1.548, "avg_draft_accept_rate": 0.279},
        }
    else:
        for mode_name, gen_kw in [
            ("static_kv_greedy", {"cache_impl": "static", "speculative": False}),
            ("latent_kv_greedy", {"cache_impl": "latent", "speculative": False}),
            ("speculative_mtp2", {"cache_impl": "latent", "speculative": True, "spec_drafter": "mtp"}),
            ("speculative_loop3", {"cache_impl": "latent", "speculative": True, "spec_drafter": "loops", "spec_draft_tokens": 4}),
        ]:
            t0 = time.perf_counter()
            gen_toks = 0
            tok_per_fwd_list: list[float] = []
            acc_rate_list: list[float] = []
            err_msg: str | None = None
            try:
                for b_id in bench_ids:
                    out = model.generate(b_id, max_new_tokens=96, temperature=0.0, **gen_kw)
                    gen_toks += out.shape[1] - b_id.shape[1]
                    if gen_kw.get("speculative") and hasattr(model, "last_spec_stats"):
                        st = model.last_spec_stats
                        tok_per_fwd_list.append(float(st.get("tokens_per_forward", st["tokens"] / max(1, st["forwards"]))))
                        acc_rate_list.append(float(st.get("acceptance_rate", st["drafts_accepted"] / max(1, st["drafts_offered"]))))
                _sync(device)
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
            dt = time.perf_counter() - t0
            entry: dict[str, Any] = {
                "tokens": gen_toks,
                "seconds": round(dt, 2),
                "tok_per_s": round(gen_toks / max(dt, 1e-6), 2) if err_msg is None else 0.0,
            }
            if err_msg is not None:
                entry["error"] = err_msg
            if tok_per_fwd_list:
                entry["avg_tokens_per_forward"] = round(sum(tok_per_fwd_list) / len(tok_per_fwd_list), 3)
                entry["avg_draft_accept_rate"] = round(sum(acc_rate_list) / len(acc_rate_list), 3)
            decode_modes[mode_name] = entry
            print(f"  Decode [{mode_name:18s}]: {entry}", flush=True)

    # ── TEST 3: MoE Gate, Shared vs Routed Ablation & Cross-Loop Overlap ───
    print("\n== Test 3: MoE Branch Value & Cross-Loop Router Overlap ==", flush=True)
    moe_gates = [round(blk.effective_moe_gate().item(), 4) for blk in model.model.blocks]
    bias_stats = []
    for bi, blk in enumerate(model.model.blocks):
        b = blk.moe.router_balance_bias.float()
        bias_stats.append(
            {
                "block": bi,
                "min": round(b.min().item(), 4),
                "max": round(b.max().item(), 4),
                "std": round(b.std().item(), 4),
                "cross_loop_cosine_l0_l5": round(
                    F.cosine_similarity(b[0].unsqueeze(0), b[5].unsqueeze(0)).item(), 4
                ),
            }
        )
    print(f"  effective_moe_gate per block (init=1.0): {moe_gates}", flush=True)
    print(f"  router_balance_bias stats: {bias_stats}", flush=True)

    # Measure cross-loop top-4 Jaccard overlap by computing router top-4 on real hidden states
    # Hook block.moe forward inputs per loop
    captured_top_idx: dict[tuple[int, int], list[Tensor]] = {}

    def _make_moe_hook(b_idx: int):
        orig_moe_fwd = model.model.blocks[b_idx].moe.forward

        def _wrapped(x_in: Tensor, loop_idx: int, token_ids: Tensor | None = None):
            moe_mod = model.model.blocks[b_idx].moe
            loop_emb = moe_mod.loop_embeddings.weight[loop_idx].view(1, 1, -1).to(x_in.dtype)
            flat = (x_in + loop_emb).reshape(-1, x_in.shape[-1]).float()
            logits_r = F.linear(flat, moe_mod.router.weight.float(), None if moe_mod.router.bias is None else moe_mod.router.bias.float())
            if moe_mod.router_affinity == "sqrt_softplus":
                aff = torch.sqrt(F.softplus(logits_r) + 1e-8)
                sel = aff + (moe_mod.router_balance_bias[loop_idx] if moe_mod.bias_enabled else 0.0)
            else:
                sel = logits_r + (moe_mod.router_balance_bias[loop_idx] if moe_mod.bias_enabled else 0.0)
            top_i = sel.topk(moe_mod.top_k, dim=-1).indices.detach().cpu()
            captured_top_idx.setdefault((b_idx, loop_idx), []).append(top_i)
            return orig_moe_fwd(x_in, loop_idx, token_ids=token_ids)

        return orig_moe_fwd, _wrapped

    saved_moe_fwds = []
    for bi in range(3):
        orig_f, wrap_f = _make_moe_hook(bi)
        saved_moe_fwds.append((bi, orig_f))
        model.model.blocks[bi].moe.forward = wrap_f  # type: ignore[method-assign]

    for _, ids in passage_tensors:
        _ = model(ids, num_loops=6, use_cache=False)

    for bi, orig_f in saved_moe_fwds:
        model.model.blocks[bi].moe.forward = orig_f  # type: ignore[method-assign]

    router_overlap: dict[str, Any] = {}
    for bi in range(3):
        per_loop_idx = [torch.cat(captured_top_idx[(bi, lp)], dim=0) for lp in range(6)]  # each [N_tot, 4]
        adj_jacc: list[float] = []
        l0_jacc: list[float] = []
        entropies: list[float] = []
        min_loads: list[float] = []
        for lp in range(6):
            oh = F.one_hot(per_loop_idx[lp], num_classes=28).sum(dim=1).bool()  # [N, 28]
            load = oh.float().mean(dim=0) / 4.0  # sums to 1.0
            ent = -(load.clamp_min(1e-10) * load.clamp_min(1e-10).log()).sum().item()
            entropies.append(round(ent, 3))
            min_loads.append(round(load.min().item() * 28.0, 3))  # 1.0 = uniform
            if lp >= 1:
                oh_prev = F.one_hot(per_loop_idx[lp - 1], num_classes=28).sum(dim=1).bool()
                inter = (oh & oh_prev).sum(dim=-1).float()
                union = (oh | oh_prev).sum(dim=-1).float()
                adj_jacc.append(round((inter / union).mean().item(), 3))
                oh_0 = F.one_hot(per_loop_idx[0], num_classes=28).sum(dim=1).bool()
                inter0 = (oh & oh_0).sum(dim=-1).float()
                union0 = (oh | oh_0).sum(dim=-1).float()
                l0_jacc.append(round((inter0 / union0).mean().item(), 3))
        router_overlap[f"block_{bi}"] = {
            "adjacent_loop_jaccard_l1_to_l5": adj_jacc,
            "vs_loop0_jaccard_l1_to_l5": l0_jacc,
            "random_baseline_jaccard": round((4 * 4 / 28) / (8 - 4 * 4 / 28), 3),
            "load_entropy_per_loop_max3_33": entropies,
            "min_expert_rel_load_per_loop": min_loads,
        }
        print(f"  Block {bi} router stats: {router_overlap[f'block_{bi}']}", flush=True)

    # 4-way MoE branch CE ablation on the 8 passages
    def _eval_ce_current() -> float:
        nll = 0.0
        cnt = 0
        for _, ids in passage_tensors:
            lg = model(ids, num_loops=6, use_cache=False).logits[:, :-1, :real].float()
            nll += F.cross_entropy(lg.reshape(-1, real), ids[:, 1:].reshape(-1), reduction="sum").item()
            cnt += ids[:, 1:].numel()
        return round(nll / cnt, 4)

    ce_full = _eval_ce_current()

    # Toggle router_balance_bias OFF at eval
    for blk in model.model.blocks:
        blk.moe.bias_enabled = False
    ce_no_bias = _eval_ce_current()
    for blk in model.model.blocks:
        blk.moe.bias_enabled = True

    # Shared-only (zero routed branch via moe_gate = -100 -> softplus ~ 0)
    orig_gates = [blk.moe_gate.data.clone() for blk in model.model.blocks]
    for blk in model.model.blocks:
        blk.moe_gate.data.fill_(-50.0)
    ce_shared_only = _eval_ce_current()
    for blk, og in zip(model.model.blocks, orig_gates):
        blk.moe_gate.data.copy_(og)

    # Routed-only (temporarily zero shared_expert output)
    orig_shared_fwds = [blk.moe.shared_expert.forward for blk in model.model.blocks]
    for blk in model.model.blocks:
        blk.moe.shared_expert.forward = lambda x: torch.zeros_like(x)  # type: ignore[method-assign]
    ce_routed_only = _eval_ce_current()
    for blk, sf in zip(model.model.blocks, orig_shared_fwds):
        blk.moe.shared_expert.forward = sf  # type: ignore[method-assign]

    moe_ablations = {
        "full_model_ce": ce_full,
        "router_bias_off_at_eval_ce": ce_no_bias,
        "shared_expert_only_ce": ce_shared_only,
        "routed_experts_only_ce": ce_routed_only,
    }
    print(f"  MoE branch CE ablations: {moe_ablations}", flush=True)

    # ── TEST 4: SiTU-GLU vs Plain SwiGLU Zero-Shot Toggle ──────────────────
    print("\n== Test 4: SiTU-GLU vs Plain SwiGLU Zero-Shot Swap ==", flush=True)
    ref_logits = [model(ids, num_loops=6, use_cache=False).logits[:, :-1, :real].float().cpu() for _, ids in passage_tensors]

    def _set_glu_mode(situ: bool, clamp: float | None) -> None:
        for blk in model.model.blocks:
            blk.moe.shared_expert.situ = situ
            blk.moe.shared_expert.clamp = clamp
            for e in blk.moe.experts:
                e.situ = situ
                e.clamp = clamp

    _set_glu_mode(situ=False, clamp=None)
    ce_plain_swiglu = _eval_ce_current()
    kl_swiglu = 0.0
    agree_swiglu = 0
    tot_c = 0
    for (_, ids), r_lg in zip(passage_tensors, ref_logits):
        s_lg = model(ids, num_loops=6, use_cache=False).logits[:, :-1, :real].float().cpu()
        log_p = F.log_softmax(r_lg, dim=-1)
        log_q = F.log_softmax(s_lg, dim=-1)
        kl_swiglu += (log_p.exp() * (log_p - log_q)).sum(-1).sum().item()
        agree_swiglu += int((r_lg.argmax(-1) == s_lg.argmax(-1)).sum().item())
        tot_c += s_lg.shape[1]

    # Also test the 6 probes that passed under SiTU-GLU
    passing_probe_map = {p.id: p for p in probes if p.id in set(k6_passed_ids)}
    swiglu_kept = 0
    for pid, p in passing_probe_map.items():
        rendered = render_chat(p.messages, tools=p.tools, add_generation_prompt=True)
        ids = torch.tensor([encode_with_markers(tok, rendered)], device=device)
        out_ids = model.generate(
            ids, max_new_tokens=p.max_new_tokens, temperature=0.0, num_loops=6, cache_impl="static", stop_token_ids=stop_ids
        )[0, ids.shape[1] :].tolist()
        clean_ids = out_ids[:-1] if (out_ids and out_ids[-1] in stop_set) else out_ids
        ok, _ = p.grade(tok.decode(clean_ids, skip_special_tokens=False))
        swiglu_kept += int(ok)

    _set_glu_mode(situ=True, clamp=10.0)  # restore exact v7 preset
    situ_vs_swiglu = {
        "situ_glu_ce": ce_full,
        "plain_swiglu_zero_shot_ce": ce_plain_swiglu,
        "ce_delta": round(ce_plain_swiglu - ce_full, 4),
        "kl_situ_vs_swiglu": round(kl_swiglu / tot_c, 5),
        "top1_token_agreement_pct": round(100.0 * agree_swiglu / tot_c, 2),
        "passing_probes_retained_zero_shot": f"{swiglu_kept}/{len(passing_probe_map)}",
    }
    print(f"  SiTU-GLU vs Plain SwiGLU: {situ_vs_swiglu}", flush=True)

    # ── TEST 5: MLA kv_down + v_from_k Subspace Spectrum Audit ─────────────
    print("\n== Test 5: MLA kv_down + v_from_k Subspace Spectrum ==", flush=True)
    mla_spectrum: dict[str, Any] = {}
    for bi, blk in enumerate(model.model.blocks):
        wq = blk.q_proj.weight.detach()
        wkv = blk.kv_down.weight.detach()
        wvk = blk.v_from_k.weight.detach()
        bvk = blk.v_from_k.bias.detach().float() if blk.v_from_k.bias is not None else torch.zeros(1)
        wv_eff = wvk.float() @ wkv.float()
        mla_spectrum[f"block_{bi}"] = {
            "q_proj": _effective_rank(wq),
            "kv_down_K": _effective_rank(wkv),
            "v_from_k": _effective_rank(wvk),
            "effective_V_proj": _effective_rank(wv_eff),
            "v_from_k_bias_rms": round(bvk.pow(2).mean().sqrt().item(), 5),
        }
        print(
            f"  Block {bi}: kv_down eff_rank={mla_spectrum[f'block_{bi}']['kv_down_K']['effective_rank']}/512 | "
            f"v_from_k eff_rank={mla_spectrum[f'block_{bi}']['v_from_k']['effective_rank']}/512 | "
            f"composed V eff_rank={mla_spectrum[f'block_{bi}']['effective_V_proj']['effective_rank']}/512",
            flush=True,
        )

    # ── TEST 6: Zero-Cost LANTERN Uncertainty Signals on All 24 Probes ─────
    print("\n== Test 6: Zero-Cost LANTERN Uncertainty Signals on 24 Red-Team Probes ==", flush=True)
    norm_emb = F.normalize(model.model.embedding.weight[:real].detach().float(), p=2, dim=-1)
    probe_by_id = {p.id: p for p in probes}

    probe_uncertainty_rows: list[dict[str, Any]] = []
    for r in saved_k6["results"]:
        p = probe_by_id[r["id"]]
        prompt_str = render_chat(p.messages, tools=p.tools, add_generation_prompt=True)
        p_ids = encode_with_markers(tok, prompt_str)
        a_ids = encode_with_markers(tok, r["output"])
        if not a_ids:
            continue
        full_ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        out5 = model(full_ids, num_loops=5, use_cache=False).logits[0, len(p_ids) - 1 : -1, :real].float()
        out6 = model(full_ids, num_loops=6, use_cache=False).logits[0, len(p_ids) - 1 : -1, :real].float()

        log_p6 = F.log_softmax(out6, dim=-1)
        log_p5 = F.log_softmax(out5, dim=-1)
        p6 = log_p6.exp()

        skl = (p6 * (log_p6 - log_p5)).sum(dim=-1)  # [L_ans]
        ent = -(p6 * log_p6).sum(dim=-1)            # [L_ans]
        disp = _compute_semantic_dispersion(out6, norm_emb, k=10)  # [L_ans]

        # Focus on the first 48 answer tokens (decision/premise commitment prefix, before repetition tails)
        head_len = min(48, skl.shape[0])
        probe_uncertainty_rows.append(
            {
                "id": r["id"],
                "category": r["category"],
                "passed": bool(r["passed"]),
                "mean_step_kl": round(skl[:head_len].mean().item(), 4),
                "p90_step_kl": round(torch.quantile(skl[:head_len], 0.90).item(), 4),
                "mean_entropy": round(ent[:head_len].mean().item(), 4),
                "mean_dispersion": round(disp[:head_len].mean().item(), 4),
                "mean_ent_x_disp": round((ent[:head_len] * disp[:head_len]).mean().item(), 4),
            }
        )

    fail_labels = [0 if x["passed"] else 1 for x in probe_uncertainty_rows]
    auroc_stats = {
        "auroc_fail_vs_pass_step_kl_mean": round(_auroc([x["mean_step_kl"] for x in probe_uncertainty_rows], fail_labels), 3),
        "auroc_fail_vs_pass_step_kl_p90": round(_auroc([x["p90_step_kl"] for x in probe_uncertainty_rows], fail_labels), 3),
        "auroc_fail_vs_pass_entropy": round(_auroc([x["mean_entropy"] for x in probe_uncertainty_rows], fail_labels), 3),
        "auroc_fail_vs_pass_dispersion": round(_auroc([x["mean_dispersion"] for x in probe_uncertainty_rows], fail_labels), 3),
        "auroc_fail_vs_pass_ent_x_disp": round(_auroc([x["mean_ent_x_disp"] for x in probe_uncertainty_rows], fail_labels), 3),
        "pass_group_means": {
            "step_kl": round(sum(x["mean_step_kl"] for x in probe_uncertainty_rows if x["passed"]) / 6, 4),
            "entropy": round(sum(x["mean_entropy"] for x in probe_uncertainty_rows if x["passed"]) / 6, 4),
            "dispersion": round(sum(x["mean_dispersion"] for x in probe_uncertainty_rows if x["passed"]) / 6, 4),
        },
        "fail_group_means": {
            "step_kl": round(sum(x["mean_step_kl"] for x in probe_uncertainty_rows if not x["passed"]) / 18, 4),
            "entropy": round(sum(x["mean_entropy"] for x in probe_uncertainty_rows if not x["passed"]) / 18, 4),
            "dispersion": round(sum(x["mean_dispersion"] for x in probe_uncertainty_rows if not x["passed"]) / 18, 4),
        },
    }
    print(f"  LANTERN zero-cost AUROC (18 FAIL vs 6 PASS): {auroc_stats}", flush=True)

    report = {
        "checkpoint": str(ckpt_path),
        "device": str(device),
        "test1_loop_depth_curve": {
            "ce_by_loop": loop_ce,
            "ppl_by_loop": {k: round(math.exp(v), 2) for k, v in loop_ce.items()},
            "top1_agreement_with_loop6_pct": agree_with_k6,
            "consecutive_step_kl": step_kls,
            "avg_block_rel_update_by_loop": per_loop_upd,
            "avg_block_hidden_norm_by_loop": per_loop_hid,
            "weakness_24probe_by_loop": probe_scores_by_loop,
        },
        "test2_mtp_and_speculative": {
            "mtp_teacher_forced": mtp_eval,
            "decode_wallclock_modes": decode_modes,
        },
        "test3_moe_and_router": {
            "effective_moe_gate": moe_gates,
            "router_balance_bias_stats": bias_stats,
            "cross_loop_router_overlap": router_overlap,
            "branch_ce_ablations": moe_ablations,
        },
        "test4_situ_vs_swiglu": situ_vs_swiglu,
        "test5_mla_subspace": mla_spectrum,
        "test6_lantern_zero_cost_signals": {
            "summary": auroc_stats,
            "per_probe": probe_uncertainty_rows,
        },
    }

    out_path = Path("outputs/v7_value_add_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full audit report -> {out_path}", flush=True)
    return report


if __name__ == "__main__":
    run_audit()
