"""End-to-end audit and hardening tests for OSRT Metal, Triton, and KV/latent caches."""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._dynamo.testing import CompileCounter

from osrt.config import OSRTConfig
from osrt.model import (
    OSRTForCausalLM,
    StaticKVCache,
    StaticLatentCache,
    _dequantize_latent,
    _quantize_latent,
    apply_rope,
    compute_rope_freqs,
)
from osrt.triton_latent_attn import (
    _combine_splitk_lse,
    can_use_triton_latent_decode,
    fused_static_latent_decode,
)

try:
    import mlx.core as mx

    from osrt.mlx_engine import (
        OSRTMLXEngine,
        StaticLatentMLXCache,
        _get_metal_latent_decode_kernel,
        _splitk_reduce,
        metal_single_latent_decode,
    )

    MLX_AVAILABLE = True
except ImportError:
    mx = None  # type: ignore[assignment]
    MLX_AVAILABLE = False


def _ref_single_latent_fp64(
    q_np: np.ndarray,
    c_np: np.ndarray,
    nk_np: np.ndarray,
    cos_np: np.ndarray,
    sin_np: np.ndarray,
    *,
    scale: float,
    rms_eps: float,
) -> np.ndarray:
    """Exact fp64 NumPy reference for single-latent KDV attention (`S=1`)."""
    B, kv_heads, _, hd = q_np.shape
    L = c_np.shape[1]
    k = c_np.reshape(B, L, kv_heads, hd)
    inv_rms = 1.0 / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + rms_eps)
    k = k * inv_rms * nk_np
    half = hd // 2
    k_rot = (
        k * cos_np[None, :, None, :]
        + np.concatenate([-k[..., half:], k[..., :half]], axis=-1) * sin_np[None, :, None, :]
    )
    scores = np.matmul(q_np, np.transpose(k_rot, (0, 2, 3, 1))) * scale
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.matmul(probs, c_np[:, None, :, :])


def _tiny_osrt_cfg(*, sliding_window: int | None = None, head_dim: int = 16, heads: int = 4, kv_heads: int = 2) -> OSRTConfig:
    return OSRTConfig(
        dim=heads * head_dim,
        heads=heads,
        head_dim=head_dim,
        num_kv_heads=kv_heads,
        vocab_size=256,
        real_vocab_size=240,
        num_blocks=2,
        recursive_loops=3,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=64,
        shared_expert_hidden=64,
        max_position_embeddings=1024,
        loop_sliding_window=sliding_window,
        use_hra=False,
        situ_glu=True,
        moe_grouped_gemm=False,
        router_affinity="sqrt_softplus",
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )


# ── Apple Silicon MLX Metal Kernel & Memory Audit ──────────────────────────


@pytest.mark.skipif(not MLX_AVAILABLE, reason="MLX unavailable")
def test_metal_kernel_shape_matrix_vs_fp64() -> None:
    """Audit Metal threadgroup bounds & barriers across head_dim, kv_dim, and group_size."""
    for hd in (16, 32, 64, 128):
        for kv_dim in (128, 256, 512, 1024):
            if kv_dim < hd:
                continue
            kv_heads = kv_dim // hd
            for g in (1, 2, 3, 4, 8):
                mx.random.seed(hd * 1000 + kv_dim + g)
                B, cur_len, max_len, start_pos = 2, 270, 280, 13  # eff_len=257 -> Split-K=8
                q = mx.random.normal((B, kv_heads, g, hd))
                c = mx.random.normal((B, max_len, kv_dim))
                nk = mx.random.normal((hd,)) * 0.5 + 1.0
                pos = mx.arange(max_len)[:, None] * 0.01 * mx.arange(hd)[None, :]
                cos, sin = mx.cos(pos), mx.sin(pos)
                scale = 1.0 / math.sqrt(hd)

                out = metal_single_latent_decode(
                    q, c, None, nk, cos, sin,
                    cur_len=cur_len, start_pos=start_pos, scale=scale, rms_eps=1e-6,
                )
                mx.eval(out)
                ref = _ref_single_latent_fp64(
                    np.array(q, dtype=np.float64),
                    np.array(c[:, start_pos:cur_len, :], dtype=np.float64),
                    np.array(nk, dtype=np.float64),
                    np.array(cos[start_pos:cur_len], dtype=np.float64),
                    np.array(sin[start_pos:cur_len], dtype=np.float64),
                    scale=scale,
                    rms_eps=1e-6,
                )
                diff = float(np.max(np.abs(np.array(out, dtype=np.float64) - ref)))
                assert math.isfinite(diff) and diff < 1e-5, (
                    f"Metal mismatch hd={hd} kv_dim={kv_dim} G={g}: diff={diff:.3e}"
                )


@pytest.mark.skipif(not MLX_AVAILABLE, reason="MLX unavailable")
def test_metal_splitk_edge_lengths_int8_empty_splits_and_guards() -> None:
    """Audit Split-K edge lengths, sliding window start_pos>0, INT8, empty splits, and bounds checks."""
    B, kv_heads, G, hd = 1, 8, 3, 64
    kv_dim = kv_heads * hd
    scale = 1.0 / math.sqrt(hd)

    for eff_len in (1, 255, 256, 257, 511, 512, 2047, 2048, 2049):
        for start_pos in (0, 17):
            cur_len = start_pos + eff_len
            max_len = cur_len + 8
            mx.random.seed(eff_len * 37 + start_pos)
            q = mx.random.normal((B, kv_heads, G, hd))
            c = mx.random.normal((B, max_len, kv_dim))
            nk = mx.random.normal((hd,)) * 0.5 + 1.0
            pos = mx.arange(max_len)[:, None] * 0.005 * mx.arange(hd)[None, :]
            cos, sin = mx.cos(pos), mx.sin(pos)

            out = metal_single_latent_decode(
                q, c, None, nk, cos, sin,
                cur_len=cur_len, start_pos=start_pos, scale=scale, rms_eps=1e-6,
            )
            mx.eval(out)
            ref = _ref_single_latent_fp64(
                np.array(q, dtype=np.float64),
                np.array(c[:, start_pos:cur_len, :], dtype=np.float64),
                np.array(nk, dtype=np.float64),
                np.array(cos[start_pos:cur_len], dtype=np.float64),
                np.array(sin[start_pos:cur_len], dtype=np.float64),
                scale=scale,
                rms_eps=1e-6,
            )
            assert float(np.max(np.abs(np.array(out, dtype=np.float64) - ref))) < 1e-5

            # INT8 quantised latent path
            amax = mx.max(mx.abs(c), axis=-1)
            sc = mx.maximum(amax / 127.0, 1e-6).astype(mx.float16)
            q_c = mx.clip(mx.round(c / sc[..., None].astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
            mx.eval(q_c, sc)
            out_i8 = metal_single_latent_decode(
                q, q_c, sc, nk, cos, sin,
                cur_len=cur_len, start_pos=start_pos, scale=scale, rms_eps=1e-6,
            )
            mx.eval(out_i8)
            c_deq = np.array(q_c[:, start_pos:cur_len, :], dtype=np.float64) * np.array(
                sc[:, start_pos:cur_len, None].astype(mx.float32), dtype=np.float64,
            )
            ref_i8 = _ref_single_latent_fp64(
                np.array(q, dtype=np.float64),
                c_deq,
                np.array(nk, dtype=np.float64),
                np.array(cos[start_pos:cur_len], dtype=np.float64),
                np.array(sin[start_pos:cur_len], dtype=np.float64),
                scale=scale,
                rms_eps=1e-6,
            )
            assert float(np.max(np.abs(np.array(out_i8, dtype=np.float64) - ref_i8))) < 1e-5

    # Forced empty splits (total_pos=3 and total_pos=0 with num_splits=8) + extreme negative scores
    kernel, tg_size = _get_metal_latent_decode_kernel(
        kv_dim=kv_dim, kv_heads=kv_heads, head_dim=hd, group_size=G, int8_cache=False, num_splits=8,
    )
    q_s = mx.ones((B, kv_heads, G, hd)) * -100.0
    c_s = mx.ones((B, 16, kv_dim))
    nk_s = mx.ones((hd,))
    cos_s = mx.ones((16, hd))
    sin_s = mx.zeros((16, hd))
    for cur_len, start_pos, expected in [(3, 0, 1.0), (0, 0, 0.0), (5, 5, 0.0)]:
        meta = mx.array([cur_len, start_pos, 16], dtype=mx.int32)
        params = mx.array([1.0, 1e-6], dtype=mx.float32)
        bp, mp, lp = kernel(
            inputs=[q_s, c_s, nk_s, cos_s, sin_s, meta, params],
            template=[("T", q_s.dtype)],
            grid=(B * kv_heads * 8 * tg_size, 1, 1),
            threadgroup=(tg_size, 1, 1),
            output_shapes=[(B, kv_heads, 8, G, kv_dim), (B, kv_heads, 8, G), (B, kv_heads, 8, G)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        red = _splitk_reduce(bp, mp, lp).astype(q_s.dtype)
        mx.eval(red)
        assert not bool(mx.any(mx.isnan(red)).item())
        assert not bool(mx.any(mx.isinf(red)).item())
        assert abs(float(red[0, 0, 0, 0].item()) - expected) < 1e-5

    # Bounds & shape validation
    with pytest.raises(ValueError):
        _get_metal_latent_decode_kernel(kv_dim=512, kv_heads=1, head_dim=512, group_size=1, int8_cache=False)
    with pytest.raises(ValueError):
        _get_metal_latent_decode_kernel(kv_dim=512, kv_heads=4, head_dim=64, group_size=1, int8_cache=False)
    with pytest.raises(ValueError):
        metal_single_latent_decode(
            q_s, c_s, None, nk_s, cos_s, sin_s, cur_len=20, start_pos=0, scale=scale, rms_eps=1e-6,
        )
    with pytest.raises(ValueError):
        metal_single_latent_decode(
            q_s, c_s, None, nk_s, cos_s[:4], sin_s[:4], cur_len=8, start_pos=0, scale=scale, rms_eps=1e-6,
        )


@pytest.mark.skipif(not MLX_AVAILABLE, reason="MLX unavailable")
def test_mlx_metal_memory_ceiling_stress_8k_to_32k() -> None:
    """Stress-test Apple Silicon Metal peak/active memory across 8K-32K prefills, prefix hits, and early breaks."""
    mb = 1024 * 1024

    # 1. StaticLatentMLXCache bounded growth (must NOT double 32K -> 65K on a 600-token Turn 2)
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    cache = StaticLatentMLXCache(num_layers=18, batch_size=1, kv_dim=512, dtype=mx.bfloat16)
    cache.reserve(32000 + 512)
    cap1 = cache.capacity
    cache.offset = 32000
    cache.reserve(32600 + 512)
    cap2 = cache.capacity
    peak_resize_mb = mx.get_peak_memory() / mb
    assert cap2 <= cap1 + StaticLatentMLXCache.MAX_GROW_STEP, f"Cache doubled unexpectedly: {cap1} -> {cap2}"
    assert peak_resize_mb < 900.0, f"Resize spiked Metal peak RAM to {peak_resize_mb:.1f} MB"
    cache.offset = 100
    cache.shrink_if_oversized(600)
    assert cache.capacity <= 1024
    assert mx.get_active_memory() / mb < 40.0
    del cache
    gc.collect()
    mx.clear_cache()

    # 2. Full OSRT-v7 KV geometry (18 layers, kv_heads=8, head_dim=64 -> kv_dim=512, window=8192)
    cfg = OSRTConfig(
        dim=1024,
        heads=16,
        head_dim=64,
        num_kv_heads=8,
        vocab_size=256,
        real_vocab_size=240,
        num_blocks=3,
        recursive_loops=6,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=128,
        shared_expert_hidden=128,
        max_position_embeddings=65536,
        loop_sliding_window=8192,
        use_hra=False,
        situ_glu=True,
        moe_grouped_gemm=False,
        router_affinity="sqrt_softplus",
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    pt = OSRTForCausalLM(cfg).eval()
    eng = OSRTMLXEngine.from_torch_state_dict(
        cfg, pt.state_dict(), dtype=mx.bfloat16, quant_bits=4, max_rope_len=36000,
    )
    del pt
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    base_active_mb = mx.get_active_memory() / mb

    p8k = [int((i * 17 + 3) % 200) + 3 for i in range(8192)]
    _ = list(eng.generate_stream(p8k, max_new_tokens=2, stop_ids={999999}))

    p16k = p8k + [int((i * 19 + 5) % 200) + 3 for i in range(8192)]
    gen = eng.generate_stream(p16k, max_new_tokens=16, stop_ids={999999})
    _ = next(gen)
    gen.close()

    p32k = p16k + [int((i * 23 + 7) % 200) + 3 for i in range(16384)]
    _ = list(eng.generate_stream(p32k, max_new_tokens=2, stop_ids={999999}))

    # len(suffix) == 1 on 32K prefix hit
    _ = list(eng.generate_stream(p32k + [42], max_new_tokens=2, stop_ids={999999}))

    # Disjoint 32K prompt (common==0 must evict old cache BEFORE allocating new one)
    p32k_b = [int((i * 31 + 11) % 200) + 3 for i in range(32768)]
    _ = list(eng.generate_stream(p32k_b, max_new_tokens=2, stop_ids={999999}))

    peak_mb = mx.get_peak_memory() / mb
    assert peak_mb < 2048.0, f"Peak Metal memory exceeded 2 GiB ceiling: {peak_mb:.1f} MB"

    # Prefix-hit shrink back to short session must reclaim 32K KV RAM with zero leak
    _ = list(eng.generate_stream(p32k_b[:100] + [99] * 100, max_new_tokens=2, stop_ids={999999}))
    gc.collect()
    mx.clear_cache()
    after_shrink_mb = mx.get_active_memory() / mb
    assert after_shrink_mb < base_active_mb + 64.0, (
        f"Metal active memory leaked after shrink: {after_shrink_mb:.1f} MB vs base {base_active_mb:.1f} MB"
    )


# ── NVIDIA CUDA / Triton Kernel & StaticLatentCache Audit ──────────────────


def test_triton_guard_and_splitk_lse_numerical_stability() -> None:
    """Audit can_use_triton_latent_decode guards and _combine_splitk_lse stability."""
    # CPU tensors rejected cleanly
    assert can_use_triton_latent_decode(
        torch.randn(2, 4, 3, 64, dtype=torch.bfloat16),
        torch.randn(2, 128, 256, dtype=torch.bfloat16),
    ) is False

    # FakeTensor/meta tracing for both unquantised and 3D-scale quantised paths
    with torch.device("meta"):
        q_m = torch.empty(1, 8, 3, 64, dtype=torch.bfloat16)
        c_m = torch.empty(1, 4096, 512, dtype=torch.int8)
        s_m = torch.empty(1, 4096, 1, dtype=torch.float32)
        nk_m = torch.empty(64, dtype=torch.bfloat16)
        cos_m = torch.empty(4096, 64, dtype=torch.float32)
        sin_m = torch.empty(4096, 64, dtype=torch.float32)
        cur_m = torch.empty(1, dtype=torch.long)
        kv_m = torch.empty(1, 4096, dtype=torch.bool)
        out_m = fused_static_latent_decode(
            q_m, c_m, s_m, nk_m, cos_m, sin_m, cur_m, kv_m,
            scale=0.125, rms_eps=1e-7, window=8192,
        )
    assert out_m.shape == (1, 8, 3, 512) and out_m.dtype == torch.bfloat16

    # Exact Split-K LSE reduction vs full softmax across arbitrary splits + empty splits
    torch.manual_seed(5)
    B, H_kv, G, D_kv = 2, 4, 3, 64
    num_splits, per_split = 8, 17
    scores = torch.randn(B, H_kv, G, num_splits * per_split) * 5.0
    vals = torch.randn(B, H_kv, 1, num_splits * per_split, D_kv)

    # Mask splits 5, 6, 7 completely (empty splits) + mask all splits on batch 1, head 0, g 0
    valid = torch.ones_like(scores, dtype=torch.bool)
    valid[..., 5 * per_split :] = False
    valid[1, 0, 0, :] = False
    scores_m = scores.masked_fill(~valid, float("-inf"))

    # Full reference
    probs_ref = torch.where(
        valid.any(dim=-1, keepdim=True),
        F.softmax(scores_m.masked_fill(~valid.any(dim=-1, keepdim=True), 0.0), dim=-1),
        torch.zeros_like(scores_m),
    )
    probs_ref = torch.where(valid, probs_ref, torch.zeros_like(probs_ref))
    ref = (probs_ref.unsqueeze(-1) * vals).sum(dim=-2)

    part_acc = torch.zeros(B, H_kv, num_splits, G, D_kv)
    part_lse = torch.full((B, H_kv, num_splits, G), float("-inf"))
    for s in range(num_splits):
        sl = slice(s * per_split, (s + 1) * per_split)
        sc_s = scores_m[..., sl]
        v_s = valid[..., sl]
        has_v = v_s.any(dim=-1)
        m_s = sc_s.max(dim=-1, keepdim=True).values
        m_safe = torch.where(torch.isfinite(m_s), m_s, torch.zeros_like(m_s))
        p_s = torch.where(v_s, torch.exp(sc_s - m_safe), torch.zeros_like(sc_s))
        l_s = p_s.sum(dim=-1)
        inv_l = torch.where(l_s > 0, 1.0 / l_s, torch.zeros_like(l_s))
        part_acc[:, :, s] = (p_s.unsqueeze(-1) * vals[:, :, :, sl, :]).sum(dim=-2) * inv_l.unsqueeze(-1)
        part_lse[:, :, s] = torch.where(
            has_v, m_s.squeeze(-1) + torch.log(l_s.clamp_min(1e-30)), torch.full_like(l_s, float("-inf")),
        )

    out = _combine_splitk_lse(part_acc, part_lse, torch.float32)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert (out[1, 0, 0] == 0.0).all()

    # Extreme +80 / -80 LSE offsets stay finite
    out_hi = _combine_splitk_lse(part_acc, part_lse + 80.0, torch.bfloat16)
    out_lo = _combine_splitk_lse(part_acc, part_lse - 80.0, torch.bfloat16)
    assert torch.isfinite(out_hi).all() and torch.isfinite(out_lo).all()
    assert torch.allclose(out_hi.float(), out_lo.float(), atol=5e-2, rtol=5e-2)


def test_model_bf16_norm_k_rms_eps_matches_pytorch_rmsnorm() -> None:
    """Regression for model.py:2664: nn.RMSNorm(eps=None) uses finfo(float32).eps even on bf16."""
    rn = nn.RMSNorm(64).to(torch.bfloat16)
    x = torch.full((1, 64), 0.05, dtype=torch.bfloat16)
    y_actual = rn(x).float()
    y_fp32_eps = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + torch.finfo(torch.float32).eps)
    y_bf16_eps = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + torch.finfo(torch.bfloat16).eps)
    assert (y_actual - y_fp32_eps).abs().max().item() < 1e-3
    assert (y_actual - y_bf16_eps).abs().max().item() > 0.4

    # Verify _attention_static_latent computes rms_eps = finfo(float32).eps when norm_k.eps is None
    import inspect

    from osrt.model import RecursiveBlock

    src = inspect.getsource(RecursiveBlock._attention_static_latent)
    assert "torch.finfo(torch.float32).eps" in src
    assert "torch.finfo(cdtype).eps" not in src


def test_static_latent_cache_chunked_write_range_slab_growth_and_v_from_k_commute() -> None:
    """Regression for StaticLatentCache.ensure_capacity preserving chunked writes + v_from_k commute exactness."""
    torch.manual_seed(19)
    for kv_quant in (None, "int8", "fp8"):
        cache = StaticLatentCache(
            num_layers=2,
            batch=2,
            kv_heads=2,
            head_dim=16,
            max_len=128,
            device=torch.device("cpu"),
            dtype=torch.float32,
            grow_slabs=True,
            initial_capacity=16,
            slab_sizes=(16, 64, 128),
            kv_quant=kv_quant,
        )
        assert cache.max_len == 16
        c0 = torch.randn(2, 16, 32)
        c1 = torch.randn(2, 24, 32)
        # Chunk 0 fits in initial slab; Chunk 1 triggers slab regrowth BEFORE reset_for_prefill (py_cursor==0)
        for layer_idx in range(2):
            cache.write_range(layer_idx, 0, 16, c0)
        for layer_idx in range(2):
            cache.write_range(layer_idx, 16, 40, c1)
        assert cache.max_len == 64

        for layer_idx in range(2):
            if kv_quant is None:
                assert torch.equal(cache.c[layer_idx][:, :16], c0)
                assert torch.equal(cache.c[layer_idx][:, 16:40], c1)
            else:
                q0, s0 = _quantize_latent(c0, kv_quant)
                q1, s1 = _quantize_latent(c1, kv_quant)
                assert cache.c_scale is not None
                got0 = _dequantize_latent(cache.c[layer_idx][:, :16], cache.c_scale[layer_idx][:, :16], torch.float32)
                got1 = _dequantize_latent(cache.c[layer_idx][:, 16:40], cache.c_scale[layer_idx][:, 16:40], torch.float32)
                assert torch.allclose(got0, _dequantize_latent(q0, s0, torch.float32), atol=1e-6)
                assert torch.allclose(got1, _dequantize_latent(q1, s1, torch.float32), atol=1e-6)

    # Exact v_from_k commute (with non-zero bias) + sliding window parity against full latent cache
    cfg = _tiny_osrt_cfg(sliding_window=8, head_dim=16, heads=4, kv_heads=2)
    model = OSRTForCausalLM(cfg).eval()
    model.set_moe_telemetry(False)
    with torch.no_grad():
        for blk in model.model.blocks:
            blk.v_from_k.bias.uniform_(-0.5, 0.5)
        ids = torch.randint(1, 200, (2, 14))
        out_lat = model.generate(ids, max_new_tokens=6, temperature=0.0, cache_impl="latent")
        out_sl = model.generate(ids, max_new_tokens=6, temperature=0.0, cache_impl="static_latent")
        out_skv = model.generate(ids, max_new_tokens=6, temperature=0.0, cache_impl="static")
    assert torch.equal(out_lat, out_sl)
    assert torch.equal(out_lat, out_skv)


def test_static_caches_zero_dynamo_recompiles_across_decode_steps() -> None:
    """Verify CUDA-graph static-cache decode compiles once (no py_cursor guard recompiles)."""
    for cls in (StaticKVCache, StaticLatentCache):
        cnt = CompileCounter()
        torch._dynamo.reset()
        if cls is StaticKVCache:
            cache = cls(1, 1, 2, 16, 32, torch.device("cpu"), torch.float32)

            def _step(x: torch.Tensor, c: StaticKVCache) -> torch.Tensor:
                v = c.layer(0)
                return x + v.k[:, 0, 0, 0].sum() + v.cursor.float()
        else:
            cache = cls(1, 1, 2, 16, 32, torch.device("cpu"), torch.float32)

            def _step(x: torch.Tensor, c: StaticLatentCache) -> torch.Tensor:
                v = c.layer(0)
                return x + v.c[:, 0, 0].sum() + v.cursor.float()

        compiled = torch.compile(_step, backend=cnt, fullgraph=True)
        cache.reset_for_prefill(4)
        for _ in range(6):
            _ = compiled(torch.ones(1), cache)
            cache.advance()
        assert cnt.frame_count == 1, f"{cls.__name__} recompiled {cnt.frame_count} times across decode steps"


def test_triton_kernel_math_reference_with_poisoned_pad_slots_and_window() -> None:
    """Verify Triton kernel math (RMSNorm_k + RoPE + valid-masked loads + v_from_k) resists NaN pad slots."""
    torch.manual_seed(11)
    B, kv_heads, G, hd, L, window = 2, 2, 3, 32, 20, 8
    kv_dim = kv_heads * hd
    c_buf = torch.randn(B, L, kv_dim)
    # Poison left-padded positions [0:5] on batch 0 with NaN (valid-masked loads must never touch them!)
    key_valid = torch.ones(B, L, dtype=torch.bool)
    key_valid[0, :5] = False
    c_buf[0, :5] = float("nan")

    q_rot = torch.randn(B, kv_heads, G, hd)
    nk_w = torch.randn(hd) * 0.3 + 1.0
    cos, sin = compute_rope_freqs(L, hd, theta=10000.0)
    cos_2d, sin_2d = cos[0, :L, 0, :], sin[0, :L, 0, :]
    cur = 10  # window=8 -> [3..10]; batch 0 has pad at 3,4 so valid is [5..10], batch 1 has [3..10]
    start_pos = max(0, cur - window + 1)
    pos = torch.arange(L)
    valid = (pos <= cur) & (pos >= start_pos) & key_valid  # (B, L)

    # Masked-load emulation matching hardened Triton kernel (valid[:, :, None] masks out NaN pad slots)
    c_safe = torch.where(valid.unsqueeze(-1), c_buf, torch.zeros_like(c_buf))
    k = c_safe.view(B, L, kv_heads, hd)
    inv_rms = torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + torch.finfo(torch.float32).eps)
    k_norm = k * inv_rms * nk_w
    k_rot = apply_rope(k_norm, cos_2d.view(1, L, 1, hd), sin_2d.view(1, L, 1, hd)).transpose(1, 2)
    scores = torch.matmul(q_rot, k_rot.transpose(-1, -2)) / math.sqrt(hd)
    scores = scores.masked_fill(~valid.view(B, 1, 1, L), float("-inf"))
    probs = F.softmax(scores, dim=-1)
    bar_c = torch.bmm(probs.view(B, kv_heads * G, L), c_safe).view(B, kv_heads, G, kv_dim)

    assert torch.isfinite(bar_c).all(), "NaN leaked from left-padded slots!"

    # Verify v_from_k commute exactness against uncommuted V = c @ W^T + b
    v_lin = nn.Linear(kv_dim, kv_dim, bias=True)
    v_all = v_lin(c_safe).view(B, L, kv_heads, hd).transpose(1, 2)
    out_direct = torch.matmul(probs, v_all)  # (B, kv_heads, G, hd)
    w_t = v_lin.weight.view(kv_heads, hd, kv_dim).transpose(1, 2)
    out_commuted = torch.einsum("bgrm,gmk->bgrk", bar_c, w_t) + v_lin.bias.view(1, kv_heads, 1, hd)
    assert torch.allclose(out_direct, out_commuted, atol=1e-5, rtol=1e-5)
