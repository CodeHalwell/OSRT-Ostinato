"""Decode-speed ladder for a v7 checkpoint on one H100 (Modal).

Measures greedy generation, batch 1 unless stated, over the same prompts in
four modes, each warmed up first, and reports tok/s plus agreement with the
eager run (continuations compared up to and including the first stop):

  eager      plain Python decode loop, latent KV cache (what lm-eval used)
  compiled   optimize_for_inference(): telemetry off, prepacked experts,
             torch.compile(fullgraph, dynamic) of forward; latent cache
  graphs     + reduce_overhead=True and generate(cache_impl="static"):
             static KV cache, CUDA-graph decode step
  mtp-spec   compiled latent + speculative decoding from the two MTP heads
  eager-b8   eager, the prompt repeated 8x (throughput, not latency)

The inductor cache persists on the volume, so a second run skips the cold
compile. Pulls the checkpoint from the private HF mirror when it is not on
the volume (same rules as scripts/lm_eval_trunk.py).

    MODAL_PROFILE=inference-syn uv run modal run --detach scripts/bench_decode.py \\
        --ckpt osrt-v7-sft-probe_merged_step_1000.pt --hf-subdir sft --chat
"""
from __future__ import annotations

import sys
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "TORCHINDUCTOR_CACHE_DIR": "/vol/inductor_cache"})
    .pip_install(
        "torch==2.15.0",  # PyPI wheel, CUDA 13.2 (PROGRESS §9f)
    )
    .pip_install(
        "transformers==5.3.0", "triton~=3.9.0", "tokenizers==0.22.2",
        "safetensors==0.7.0", "huggingface_hub>=0.35", "numpy",
    )
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), "/root/src")
    .add_local_dir(
        str(Path(__file__).resolve().parent.parent / "tokenizer"), "/root/tokenizer")
)
vol = modal.Volume.from_name("osrt-v7-ladder-ckpt", create_if_missing=True)
app = modal.App("osrt-bench-decode", image=image)

PLAIN_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Question: A bakery sells 12 muffins per tray and bakes 7 trays. "
    "How many muffins is that?\nAnswer:",
    "In 1905, Albert Einstein published",
]
CHAT_PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "A bakery sells 12 muffins per tray and bakes 7 trays. How many muffins "
    "is that? Think step by step and give the final number.",
    "Explain in three sentences what Albert Einstein published in 1905.",
]


@app.function(gpu="H100", timeout=3600, volumes={"/vol": vol},
              secrets=[modal.Secret.from_name("hf-secret")])
def bench(ckpt: str, hf_subdir: str, hf_repo: str, chat: bool,
          max_new_tokens: int, legacy_gates: bool, skip_graphs: bool,
          fast_latent_only: bool = False) -> str:
    import os
    import time

    import torch

    sys.path.insert(0, "/root/src")
    from transformers import AutoTokenizer

    from osrt.chat_format import END_TURN, render_chat
    from osrt.config import OSRTConfig
    from osrt.model import OSRTForCausalLM
    from osrt.presets import OSRT_V7, build_config
    from osrt.train import load_model_state_or_raise

    vol.reload()
    sub = hf_subdir.strip("/")
    rel = f"{sub}/{ckpt}" if sub else ckpt
    path = f"/vol/{rel}"
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        print(f"[bench] pulling {rel} from {hf_repo}", flush=True)
        path = hf_hub_download(hf_repo, rel, local_dir="/root/ckpt")

    tok = AutoTokenizer.from_pretrained("/root/tokenizer")
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    assert real == OSRT_V7["real_vocab_size"], real
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck)
    saved_cfg = ck.get("config")
    if isinstance(saved_cfg, dict) and saved_cfg:
        cfg = OSRTConfig.from_dict(saved_cfg)
    else:
        cfg = build_config(
            vocab_size=padded, real_vocab_size=real,
            bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id, router_bias_in_gates=legacy_gates,
        )
    model = OSRTForCausalLM(cfg)
    load_model_state_or_raise(
        model, sd, context=f"bench {ckpt}", allow_rope_recompute=True,
    )
    missing, unexpected = [], []
    del ck, sd
    model = model.to("cuda", dtype=torch.bfloat16).eval()
    n_params = sum(p.numel() for p in model.parameters())
    lines = [f"[bench] {ckpt} | params {n_params:,} | missing={len(missing)} "
             f"unexpected={len(unexpected)} | H100 bf16 | max_new={max_new_tokens} "
             f"| torch {torch.__version__}"]
    print(lines[-1], flush=True)

    eos = tok.eos_token_id
    end_turn = tok.convert_tokens_to_ids(END_TURN)
    stop_ids = [end_turn] if chat else None
    prompts = CHAT_PROMPTS if chat else PLAIN_PROMPTS
    texts = [render_chat([{"role": "user", "content": p}], add_generation_prompt=True)
             if chat else p for p in prompts]
    from osrt.chat_format import encode_with_markers
    prompt_ids = [torch.tensor([encode_with_markers(tok, t)], device="cuda")
                  for t in texts]

    def to_stop(seq: list[int]) -> list[int]:
        stops = {eos} | set(stop_ids or [])
        for i, t in enumerate(seq):
            if t in stops:
                return seq[: i + 1]
        return seq

    def run_mode(name: str, **kw) -> dict:
        """Warm up on every prompt (compile / graph capture), then time."""
        t_warm = time.perf_counter()
        for ids in prompt_ids:
            model.generate(ids, max_new_tokens=8, temperature=0.0,
                           stop_token_ids=stop_ids, **kw)
        for ids in prompt_ids:
            model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.0,
                           stop_token_ids=stop_ids, **kw)
        torch.cuda.synchronize()
        warm_s = time.perf_counter() - t_warm
        outs, tot_tok, tot_s = [], 0, 0.0
        for ids in prompt_ids:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.0,
                                 stop_token_ids=stop_ids, **kw)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            new = out[0, ids.shape[1]:].tolist()
            outs.append(to_stop(new))
            tot_tok += len(new)
            tot_s += dt
        stats = getattr(model, "last_spec_stats", None) if "speculative" in kw else None
        r = {"name": name, "tps": tot_tok / tot_s, "tokens": tot_tok, "s": tot_s,
             "warm_s": warm_s, "outs": outs, "spec": stats}
        extra = (f" | accept {stats['acceptance_rate']:.2f} tok/fwd "
                 f"{stats['tokens_per_forward']:.2f}") if stats else ""
        line = (f"  {name:10} {r['tps']:7.1f} tok/s  ({tot_tok} tok in {tot_s:.1f}s; "
                f"warmup {warm_s:.0f}s){extra}")
        lines.append(line)
        print(line, flush=True)
        return r

    results = {}
    base_outs = None
    if not fast_latent_only:
        results["eager"] = run_mode("eager")
        base_outs = results["eager"]["outs"]
        for name, o in zip(prompts, base_outs):
            s = f"    eager> {name[:40]!r}: {tok.decode(o)[:120]!r}"
            lines.append(s)
            print(s, flush=True)

        # batch-8 throughput, eager (identical rows -> no padding needed)
        ids8 = prompt_ids[1].repeat(8, 1)
        model.generate(ids8, max_new_tokens=8, temperature=0.0, stop_token_ids=stop_ids)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out8 = model.generate(ids8, max_new_tokens=max_new_tokens, temperature=0.0,
                              stop_token_ids=stop_ids)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n8 = (out8.shape[1] - ids8.shape[1]) * 8
        line = f"  {'eager-b8':10} {n8 / dt:7.1f} tok/s  ({n8} tok in {dt:.1f}s; 8 rows)"
        lines.append(line)
        print(line, flush=True)

    import torch._dynamo as _dynamo
    _dynamo.config.cache_size_limit = max(
        int(getattr(_dynamo.config, "cache_size_limit", 8)), 32,
    )

    # Exact Triton vs PyTorch single-latent parity check before compiling
    from osrt.triton_latent_attn import TRITON_AVAILABLE, fused_static_latent_decode
    if TRITON_AVAILABLE:
        blk0 = model.model.blocks[0]
        B_t, L_t, H_kv, G_t, D_h = 4, 256, cfg.num_kv_heads, cfg.heads // cfg.num_kv_heads, cfg.head_dim
        kv_d = H_kv * D_h
        q_t = torch.randn(B_t, H_kv, G_t, D_h, device="cuda", dtype=torch.bfloat16)
        c_t = torch.randn(B_t, L_t, kv_d, device="cuda", dtype=torch.bfloat16)
        cos_t, sin_t = model.model._get_rope(L_t, torch.device("cuda"))
        cos_2d = cos_t[0, :L_t, 0, :].contiguous()
        sin_2d = sin_t[0, :L_t, 0, :].contiguous()
        cur_t = torch.tensor([140], dtype=torch.long, device="cuda")
        kval_t = torch.ones(B_t, L_t, dtype=torch.bool, device="cuda")
        kval_t[0, :70] = False  # exercises all-masked tile guard + left-padding!
        kval_t[2, :15] = False
        rms_eps = float(blk0.norm_k.eps) if blk0.norm_k.eps is not None else float(torch.finfo(torch.bfloat16).eps)
        sc_attn = 1.0 / (D_h ** 0.5)
        for win in (None, 64):
            tri_out = fused_static_latent_decode(
                q_t, c_t, None, blk0.norm_k.weight, cos_2d, sin_2d, cur_t, kval_t,
                scale=sc_attn, rms_eps=rms_eps, window=win,
            )
            # Reference PyTorch math
            k_ref = blk0.norm_k(c_t.view(B_t, L_t, H_kv, D_h)).to(torch.bfloat16)
            from osrt.model import apply_rope as _apply_rope
            k_ref = _apply_rope(k_ref, cos_t[:, :L_t].to(torch.bfloat16), sin_t[:, :L_t].to(torch.bfloat16)).transpose(1, 2)
            scores = torch.matmul(q_t, k_ref.transpose(-1, -2)) * sc_attn
            kpos = torch.arange(L_t, device="cuda")
            valid = (kpos <= cur_t) & (kpos > (cur_t - win) if win is not None else True)
            valid = valid.view(1, 1, 1, L_t) & kval_t.view(B_t, 1, 1, L_t)
            probs = torch.softmax(scores.float().masked_fill(~valid, float("-inf")), dim=-1).to(torch.bfloat16)
            ref_out = torch.bmm(probs.view(B_t, H_kv * G_t, L_t), c_t).view(B_t, H_kv, G_t, kv_d)
            max_err = float((tri_out.float() - ref_out.float()).abs().max().item())
            p_line = f"  triton-lat-parity (win={win}): max|Δ|={max_err:.5f}"
            lines.append(p_line)
            print(p_line, flush=True)
            assert max_err < 5e-2, f"Triton single-latent parity failed: {max_err}"

        # Also verify FP8 fused dequant path
        from osrt.model import _dequantize_latent, _quantize_latent
        c_fp8, s_fp8 = _quantize_latent(c_t, "fp8")
        tri_fp8 = fused_static_latent_decode(
            q_t, c_fp8, s_fp8, blk0.norm_k.weight, cos_2d, sin_2d, cur_t, kval_t,
            scale=sc_attn, rms_eps=rms_eps, window=64,
        )
        c_deq = _dequantize_latent(c_fp8, s_fp8, torch.bfloat16)
        k_fp8 = _apply_rope(blk0.norm_k(c_deq.view(B_t, L_t, H_kv, D_h)).to(torch.bfloat16), cos_t[:, :L_t].to(torch.bfloat16), sin_t[:, :L_t].to(torch.bfloat16)).transpose(1, 2)
        sc_fp8 = torch.matmul(q_t, k_fp8.transpose(-1, -2)) * sc_attn
        valid64 = ((kpos <= cur_t) & (kpos > (cur_t - 64))).view(1, 1, 1, L_t) & kval_t.view(B_t, 1, 1, L_t)
        pr_fp8 = torch.softmax(sc_fp8.float().masked_fill(~valid64, float("-inf")), dim=-1).to(torch.bfloat16)
        ref_fp8 = torch.bmm(pr_fp8.view(B_t, H_kv * G_t, L_t), c_deq).view(B_t, H_kv, G_t, kv_d)
        fp8_err = float((tri_fp8.float() - ref_fp8.float()).abs().max().item())
        p_line = f"  triton-fp8-parity (win=64):   max|Δ|={fp8_err:.5f}"
        lines.append(p_line)
        print(p_line, flush=True)
        assert fp8_err < 5e-2, f"Triton FP8 parity failed: {fp8_err}"

    model.optimize_for_inference(compile_model=True, reduce_overhead=not skip_graphs)
    from osrt.model import StaticKVCache, StaticLatentCache
    n_layers = cfg.num_blocks * cfg.recursive_loops
    if not fast_latent_only:
        results["compiled"] = run_mode("compiled")
    if not skip_graphs:
        b1_cap = 2048
        for gname, gkw in (
            ("graphs", {
                "cache_impl": "static",
                "static_cache": StaticKVCache(n_layers, 1, cfg.num_kv_heads, cfg.head_dim, b1_cap, torch.device("cuda"), torch.bfloat16),
            }),
            ("lat-b1", {
                "cache_impl": "static_latent",
                "static_cache": StaticLatentCache(n_layers, 1, cfg.num_kv_heads, cfg.head_dim, b1_cap, torch.device("cuda"), torch.bfloat16),
            }),
            ("lat-fp8-b1", {
                "cache_impl": "static_latent",
                "kv_quant": "fp8",
                "static_cache": StaticLatentCache(n_layers, 1, cfg.num_kv_heads, cfg.head_dim, b1_cap, torch.device("cuda"), torch.bfloat16, kv_quant="fp8"),
            }),
        ):
            try:
                results[gname] = run_mode(gname, **gkw)
            except Exception as exc:  # noqa: BLE001
                line = f"  {gname:10} FAILED: {type(exc).__name__}: {str(exc)[:300]}"
                lines.append(line)
                print(line, flush=True)
        if base_outs is None and "graphs" in results:
            base_outs = results["graphs"]["outs"]

    # RLVR rollout throughput: batch=32 (4 prompts x 8 group) on fixed max_len=2048 cache
    ids32 = prompt_ids[1].repeat(32, 1)
    rlvr_cap = max(2048, ids32.shape[1] + max_new_tokens + 16)
    b32_modes = (
        ("graph-b32", {
            "cache_impl": "static",
            "static_cache": StaticKVCache(n_layers, 32, cfg.num_kv_heads, cfg.head_dim, rlvr_cap, torch.device("cuda"), torch.bfloat16),
        }),
        ("lat-b32", {
            "cache_impl": "static_latent",
            "static_cache": StaticLatentCache(n_layers, 32, cfg.num_kv_heads, cfg.head_dim, rlvr_cap, torch.device("cuda"), torch.bfloat16),
        }),
        ("lat-fp8-32", {
            "cache_impl": "static_latent",
            "kv_quant": "fp8",
            "static_cache": StaticLatentCache(n_layers, 32, cfg.num_kv_heads, cfg.head_dim, rlvr_cap, torch.device("cuda"), torch.bfloat16, kv_quant="fp8"),
        }),
    )
    if not fast_latent_only:
        b32_modes = (("comp-b32", {}),) + b32_modes
    b32_outs = {}
    for bname, bkw in b32_modes:
        if bname != "comp-b32" and skip_graphs:
            continue
        try:
            t_w = time.perf_counter()
            model.generate(ids32, max_new_tokens=16, temperature=0.0,
                           stop_token_ids=stop_ids, **bkw)
            torch.cuda.synchronize()
            warm_s = time.perf_counter() - t_w
            t0 = time.perf_counter()
            out32 = model.generate(ids32, max_new_tokens=max_new_tokens, temperature=0.0,
                                   stop_token_ids=stop_ids, **bkw)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            n32 = (out32.shape[1] - ids32.shape[1]) * 32
            b32_outs[bname] = to_stop(out32[0, ids32.shape[1]:].tolist())
            sc_obj = bkw.get("static_cache")
            if isinstance(sc_obj, StaticLatentCache):
                c_mb = sum(t.numel() * t.element_size() for t in sc_obj.c) / 1e6
            elif isinstance(sc_obj, StaticKVCache):
                c_mb = sum(t.numel() * t.element_size() for t in (*sc_obj.k, *sc_obj.v)) / 1e6
            else:
                c_mb = 0.0
            line = (
                f"  {bname:10} {n32 / dt:7.1f} tok/s  ({n32} tok in {dt:.2f}s; "
                f"32 rows; warm {warm_s:.0f}s; cache {c_mb:.0f}MB)"
            )
            lines.append(line)
            print(line, flush=True)
        except Exception as exc:  # noqa: BLE001
            line = f"  {bname:10} FAILED: {type(exc).__name__}: {str(exc)[:240]}"
            lines.append(line)
            print(line, flush=True)

    if "graph-b32" in b32_outs:
        ref32 = b32_outs["graph-b32"]
        for k, v in b32_outs.items():
            if k == "graph-b32":
                continue
            d = next((i for i in range(min(len(v), len(ref32))) if v[i] != ref32[i]), -1)
            line = f"  {k:10} vs graph-b32 exact={v == ref32} | first_div={d} (len {len(v)} vs {len(ref32)})"
            lines.append(line)
            print(line, flush=True)

    if not fast_latent_only:
        try:
            results["mtp-spec"] = run_mode("mtp-spec", speculative=True,
                                           spec_drafter="mtp")
        except Exception as exc:  # noqa: BLE001
            line = f"  mtp-spec   FAILED: {type(exc).__name__}: {str(exc)[:300]}"
            lines.append(line)
            print(line, flush=True)

    ref_label = "eager" if not fast_latent_only else "graphs"
    if base_outs is not None:
        for name, r in results.items():
            if name == ref_label:
                continue
            same = sum(int(a == b) for a, b in zip(r["outs"], base_outs))
            first_div = []
            for a, b in zip(r["outs"], base_outs):
                d = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), -1)
                first_div.append(d)
            line = (f"  {name:10} identical_to_stop vs {ref_label} {same}/{len(base_outs)} "
                    f"| first divergence {first_div}")
            lines.append(line)
            print(line, flush=True)
    summary = " | ".join(f"{k} {v['tps']:.1f}" for k, v in results.items())
    lines.append(f"TOTAL tok/s: {summary}")
    print(lines[-1], flush=True)
    out_dir = "/vol/bench"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/{Path(ckpt).stem}_decode.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    vol.commit()
    return "\n".join(lines)


@app.local_entrypoint()
def main(ckpt: str = "osrt_soup_17000_17500_18000.pt", hf_subdir: str = "trunk",
         hf_repo: str = "HallD/OSRT-Ostinato-trunk", chat: bool = False,
         max_new_tokens: int = 128, legacy_gates: bool = True,
         skip_graphs: bool = False, fast_latent_only: bool = False):
    print(bench.remote(ckpt, hf_subdir, hf_repo, chat, max_new_tokens,
                       legacy_gates, skip_graphs, fast_latent_only))
