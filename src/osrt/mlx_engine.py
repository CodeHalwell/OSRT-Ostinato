"""Native Apple Silicon (MLX) Single-Latent KDV Inference Engine for OSRT v7.

Implements exact OSRT-Ostinato v7 architecture on Apple Silicon GPUs with:
  1. Single-Latent KDV Cache (`StaticLatentMLXCache`): stores ONLY un-rotated
     `c_kv` (`kv_dim = 512`) per effective layer (50% KV memory vs standard KV),
     with optional per-token INT8 latent quantisation (`kv_quant="int8"`, 75%
     memory savings) and native ring-bounded `loop_sliding_window` (`8192`) on
     middle loops `1..recursive_loops-2` so 256K context runs easily in RAM.
  2. Custom Fused Metal Single-Latent Flash-Decoding Kernel (`mx.fast.metal_kernel`):
     reads each cached `c_kv` vector ONCE in coalesced Metal threadgroup memory,
     performs inline `RMSNorm_k` + half-split YaRN `RoPE` + `Q @ K^T` + online
     fp32 Flash softmax + `bar_c = sum_j P_j * c_j` in registers/SRAM (zero HBM
     materialisation of `K`, `V`, `scores`, or `probs`), then commutes `v_from_k`
     once on `bar_c` (`O(1)` vs `O(L)`). Supports Split-K parallelism for long
     contexts (`L > 256`).
  3. Fused MoE Dispatch via `mx.gather_mm` (bf16/fp16) and `mx.gather_qmm`
     (4-bit / 8-bit affine quantised weights, ~530 MB total at Q4), plus
     `mx.compile` over the full decode step.

Usage:
    from osrt.mlx_engine import OSRTMLXEngine
    engine = OSRTMLXEngine.from_torch_checkpoint("osrt_final.pt", quant_bits=4)
    for tok_id in engine.generate_stream(prompt_ids, max_new_tokens=256):
        ...
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn

from osrt.config import OSRTConfig

# ── Custom Metal Single-Latent Flash-Decoding Kernel ───────────────────────

_METAL_LATENT_DECODE_CACHE: dict[tuple[int, int, int, int, bool, int], Any] = {}


def _get_metal_latent_decode_kernel(
    *,
    kv_dim: int,
    kv_heads: int,
    head_dim: int,
    group_size: int,
    int8_cache: bool,
    num_splits: int = 1,
):
    """Build & cache a fused Metal kernel for single-latent KDV decode (S=1).

    For each `(b, h_kv, split_id)`:
      - `TG_SIZE` threads collaboratively process positions `[p_start, p_end)`.
      - Every thread owns `ELEMS_PER_THREAD = ceil(kv_dim / TG_SIZE)` latent
        coordinates across all `group_size` query heads in registers.
      - Coalesced loads fetch `c_kv[pos]` ONCE (with optional INT8 dequant),
        compute per-head `RMSNorm_k + half-split RoPE` in threadgroup memory,
        dot against `q_rot[b, h_kv, g]`, update online fp32 Flash softmax
        `(m[g], l[g])`, and accumulate `acc[g, d]`.
      - When `num_splits == 1`, outputs normalised `bar_c` `[B, H_kv, G, kv_dim]`.
      - When `num_splits > 1`, outputs partial `(bar_c_part, m_part, l_part)` for
        an exact log-sum-exp Split-K reduction across splits.
    """
    if head_dim <= 0 or head_dim > 256 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even and in [2, 256], got {head_dim}")
    if kv_heads <= 0 or kv_dim != kv_heads * head_dim:
        raise ValueError(f"kv_dim={kv_dim} must equal kv_heads*head_dim ({kv_heads}*{head_dim})")
    if group_size <= 0 or num_splits <= 0:
        raise ValueError(f"group_size and num_splits must be >= 1, got {group_size}, {num_splits}")

    key = (kv_dim, kv_heads, head_dim, group_size, int8_cache, num_splits)
    if key in _METAL_LATENT_DECODE_CACHE:
        return _METAL_LATENT_DECODE_CACHE[key]

    half_d = head_dim // 2
    tg_size = 256 if kv_dim >= 256 else max(64, 1 << (kv_dim - 1).bit_length())
    elems = (kv_dim + tg_size - 1) // tg_size
    c_load_expr = (
        "(float(c_buf[c_base + long(d)]) * c_sc)" if int8_cache else "float(c_buf[c_base + long(d)])"
    )
    scale_read = "float c_sc = float(c_scale[long(b) * long(max_len) + long(pos)]);" if int8_cache else ""

    header = f"""
    constant constexpr int KV_DIM = {kv_dim};
    constant constexpr int KV_HEADS = {kv_heads};
    constant constexpr int HEAD_DIM = {head_dim};
    constant constexpr int HALF_D = {half_d};
    constant constexpr int GROUP_SIZE = {group_size};
    constant constexpr int TG_SIZE = {tg_size};
    constant constexpr int ELEMS = {elems};
    constant constexpr int NUM_SPLITS = {num_splits};
    """

    write_out = (
        """
    for (int g = 0; g < GROUP_SIZE; ++g) {
        float inv_l = (l_val[g] > 0.0f) ? (1.0f / l_val[g]) : 0.0f;
        long out_base = (long(b * KV_HEADS + h_kv) * long(GROUP_SIZE) + long(g)) * long(KV_DIM);
        for (int e = 0; e < ELEMS; ++e) {
            int d = int(tid) + e * TG_SIZE;
            if (d < KV_DIM) {
                bar_c[out_base + long(d)] = T(acc[g][e] * inv_l);
            }
        }
    }
        """
        if num_splits == 1
        else """
    for (int g = 0; g < GROUP_SIZE; ++g) {
        float inv_l = (l_val[g] > 0.0f) ? (1.0f / l_val[g]) : 0.0f;
        long slot = ((long(b * KV_HEADS + h_kv) * long(NUM_SPLITS) + long(split_id)) * long(GROUP_SIZE) + long(g));
        long out_base = slot * long(KV_DIM);
        for (int e = 0; e < ELEMS; ++e) {
            int d = int(tid) + e * TG_SIZE;
            if (d < KV_DIM) {
                bar_c[out_base + long(d)] = acc[g][e] * inv_l;
            }
        }
        if (tid == 0) {
            m_out[slot] = m_val[g];
            l_out[slot] = l_val[g];
        }
    }
        """
    )

    source = f"""
    uint tid = thread_position_in_threadgroup.x;
    uint bh_s = threadgroup_position_in_grid.x;
    int split_id = int(bh_s % uint(NUM_SPLITS));
    uint bh = bh_s / uint(NUM_SPLITS);
    int b = int(bh / uint(KV_HEADS));
    int h_kv = int(bh % uint(KV_HEADS));

    int max_len = max(0, meta[2]);
    int cur_len = min(meta[0], max_len);
    int start_pos = max(0, min(meta[1], cur_len));
    float attn_scale = params[0];
    float rms_eps = params[1];

    int total_pos = max(0, cur_len - start_pos);
    int chunk = (total_pos + NUM_SPLITS - 1) / NUM_SPLITS;
    int p_start = start_pos + split_id * chunk;
    int p_end = min(cur_len, p_start + chunk);

    threadgroup float tg_q[GROUP_SIZE * HEAD_DIM];
    threadgroup float tg_nk[HEAD_DIM];
    threadgroup float tg_k[HEAD_DIM];
    threadgroup float tg_sq[8];
    threadgroup float tg_red[GROUP_SIZE * 8];

    // Load Q for this (b, h_kv) and norm_k weight once into threadgroup SRAM
    long q_base = long(b * KV_HEADS + h_kv) * long(GROUP_SIZE * HEAD_DIM);
    for (int i = int(tid); i < GROUP_SIZE * HEAD_DIM; i += TG_SIZE) {{
        tg_q[i] = float(q_rot[q_base + long(i)]);
    }}
    if (int(tid) < HEAD_DIM) {{
        tg_nk[tid] = float(nk_w[tid]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_val[GROUP_SIZE];
    float l_val[GROUP_SIZE];
    float acc[GROUP_SIZE][ELEMS];
    for (int g = 0; g < GROUP_SIZE; ++g) {{
        m_val[g] = -INFINITY;
        l_val[g] = 0.0f;
        for (int e = 0; e < ELEMS; ++e) {{
            acc[g][e] = 0.0f;
        }}
    }}

    int k_offset = h_kv * HEAD_DIM;
    for (int pos = p_start; pos < p_end; ++pos) {{
        long c_base = (long(b) * long(max_len) + long(pos)) * long(KV_DIM);
        {scale_read}
        float c_reg[ELEMS];
        for (int e = 0; e < ELEMS; ++e) {{
            int d = int(tid) + e * TG_SIZE;
            if (d < KV_DIM) {{
                float v = {c_load_expr};
                c_reg[e] = v;
                int kd = d - k_offset;
                if (kd >= 0 && kd < HEAD_DIM) {{
                    tg_k[kd] = v;
                }}
            }} else {{
                c_reg[e] = 0.0f;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute RMSNorm_k over HEAD_DIM using hardware simd_sum into dedicated tg_sq
        float sq = (int(tid) < HEAD_DIM) ? (tg_k[tid] * tg_k[tid]) : 0.0f;
        float sq_sg = metal::simd_sum(sq);
        if ((tid & 31u) == 0u && int(tid) < HEAD_DIM) {{
            tg_sq[tid >> 5] = sq_sg;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Apply norm_k + half-split RoPE and compute all G dot products (SIMD-uniform)
        if (int(tid) < ((HEAD_DIM + 31) & ~31)) {{
            float sq_tot = tg_sq[0];
            for (int sg = 1; sg < ((HEAD_DIM + 31) >> 5); ++sg) {{
                sq_tot += tg_sq[sg];
            }}
            float inv_rms = metal::rsqrt(sq_tot / float(HEAD_DIM) + rms_eps);
            float k_rot = 0.0f;
            if (int(tid) < HEAD_DIM) {{
                long rope_base = long(pos) * long(HEAD_DIM);
                float kn = tg_k[tid] * inv_rms * tg_nk[tid];
                int mate = (int(tid) < HALF_D) ? (int(tid) + HALF_D) : (int(tid) - HALF_D);
                float kn_mate = tg_k[mate] * inv_rms * tg_nk[mate];
                float c_r = float(rope_cos[rope_base + long(tid)]);
                float s_r = float(rope_sin[rope_base + long(tid)]);
                k_rot = (int(tid) < HALF_D)
                    ? (kn * c_r - kn_mate * s_r)
                    : (kn * c_r + kn_mate * s_r);
            }}
            for (int g = 0; g < GROUP_SIZE; ++g) {{
                float p = (int(tid) < HEAD_DIM) ? (tg_q[g * HEAD_DIM + tid] * k_rot) : 0.0f;
                float dot_sg = metal::simd_sum(p);
                if ((tid & 31u) == 0u) {{
                    tg_red[g * 8 + (tid >> 5)] = dot_sg;
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online Flash softmax update across all latent dims in registers
        for (int g = 0; g < GROUP_SIZE; ++g) {{
            float dot_tot = tg_red[g * 8];
            for (int sg = 1; sg < ((HEAD_DIM + 31) >> 5); ++sg) {{
                dot_tot += tg_red[g * 8 + sg];
            }}
            float sc = dot_tot * attn_scale;
            float m_new = metal::max(m_val[g], sc);
            float alpha = (l_val[g] > 0.0f) ? metal::exp(m_val[g] - m_new) : 0.0f;
            float w = metal::exp(sc - m_new);
            l_val[g] = l_val[g] * alpha + w;
            m_val[g] = m_new;
            for (int e = 0; e < ELEMS; ++e) {{
                acc[g][e] = acc[g][e] * alpha + w * c_reg[e];
            }}
        }}
    }}
    {write_out}
    """

    in_names = (
        ["q_rot", "c_buf", "c_scale", "nk_w", "rope_cos", "rope_sin", "meta", "params"]
        if int8_cache
        else ["q_rot", "c_buf", "nk_w", "rope_cos", "rope_sin", "meta", "params"]
    )
    out_names = ["bar_c"] if num_splits == 1 else ["bar_c", "m_out", "l_out"]
    kernel = mx.fast.metal_kernel(
        name=f"osrt_latent_dec_{kv_dim}_{head_dim}_{group_size}_{int(int8_cache)}_{num_splits}",
        input_names=in_names,
        output_names=out_names,
        header=header,
        source=source,
    )
    _METAL_LATENT_DECODE_CACHE[key] = (kernel, tg_size)
    return kernel, tg_size


def metal_single_latent_decode(
    q_rot: mx.array,
    c_buf: mx.array,
    c_scale: mx.array | None,
    nk_w: mx.array,
    rope_cos: mx.array,
    rope_sin: mx.array,
    *,
    cur_len: int,
    start_pos: int,
    scale: float,
    rms_eps: float,
) -> mx.array:
    """Invoke fused Metal single-latent KDV Flash-Decoding for `S=1`."""
    B, kv_heads, group_size, head_dim = q_rot.shape
    max_len, kv_dim = c_buf.shape[1], c_buf.shape[2]
    if c_buf.shape[0] != B:
        raise ValueError(f"Batch mismatch: q_rot B={B} vs c_buf B={c_buf.shape[0]}")
    if not (0 <= start_pos <= cur_len <= max_len):
        raise ValueError(f"Invalid bounds: start_pos={start_pos}, cur_len={cur_len}, max_len={max_len}")
    if cur_len > rope_cos.shape[0] or cur_len > rope_sin.shape[0]:
        raise ValueError(f"RoPE table too short ({rope_cos.shape[0]}) for cur_len={cur_len}")
    if c_scale is not None and (c_scale.shape[0] != B or c_scale.shape[1] != max_len):
        raise ValueError(f"c_scale shape {tuple(c_scale.shape)} mismatches (B={B}, max_len={max_len})")
    int8_cache = c_scale is not None
    eff_len = max(1, cur_len - start_pos)
    if eff_len >= 2048:
        num_splits = 32
    elif eff_len >= 512:
        num_splits = 16
    elif eff_len >= 256:
        num_splits = 8
    else:
        num_splits = 1

    kernel, tg_size = _get_metal_latent_decode_kernel(
        kv_dim=kv_dim,
        kv_heads=kv_heads,
        head_dim=head_dim,
        group_size=group_size,
        int8_cache=int8_cache,
        num_splits=num_splits,
    )
    meta = mx.array([cur_len, start_pos, max_len], dtype=mx.int32)
    params = mx.array([scale, rms_eps], dtype=mx.float32)
    inputs = (
        [q_rot, c_buf, c_scale, nk_w, rope_cos, rope_sin, meta, params]
        if int8_cache
        else [q_rot, c_buf, nk_w, rope_cos, rope_sin, meta, params]
    )
    grid = (B * kv_heads * num_splits * tg_size, 1, 1)
    threadgroup = (tg_size, 1, 1)

    if num_splits == 1:
        (bar_c,) = kernel(
            inputs=inputs,
            template=[("T", q_rot.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(B, kv_heads, group_size, kv_dim)],
            output_dtypes=[q_rot.dtype],
        )
        return bar_c

    bar_part, m_part, l_part = kernel(
        inputs=inputs,
        template=[("T", q_rot.dtype)],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[
            (B, kv_heads, num_splits, group_size, kv_dim),
            (B, kv_heads, num_splits, group_size),
            (B, kv_heads, num_splits, group_size),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    bar_c = _splitk_reduce(bar_part, m_part, l_part).astype(q_rot.dtype)
    return bar_c


# ── Single-Latent KDV Cache on Apple Silicon ───────────────────────────────

class StaticLatentMLXCache:
    """Single-latent KDV cache (`c_kv` only, 50% RAM; optional INT8 = 75% savings).

    Pre-allocates dynamically grown chunks (`step_alloc=256`, capped growth
    step `max_grow_step=4096`) so short prompts stay tiny while long prompts
    up to 256K never double 32K->64K or copy O(L^2).
    """

    MAX_GROW_STEP = 4096

    def __init__(
        self,
        *,
        num_layers: int,
        batch_size: int,
        kv_dim: int,
        dtype: mx.Dtype = mx.bfloat16,
        kv_quant: str | None = None,
        step_alloc: int = 256,
        max_grow_step: int = MAX_GROW_STEP,
    ) -> None:
        if kv_quant not in (None, "int8"):
            raise ValueError(f"Unsupported MLX kv_quant={kv_quant!r}; use None or 'int8'")
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.kv_dim = kv_dim
        self.dtype = dtype
        self.kv_quant = kv_quant
        self.step_alloc = step_alloc
        self.max_grow_step = max(step_alloc, int(max_grow_step))
        self.offset = 0
        self.capacity = 0
        self.c: list[mx.array | None] = [None] * num_layers
        self.c_scale: list[mx.array | None] = [None] * num_layers

    def _round_cap(self, target: int) -> int:
        return ((max(1, target) + self.step_alloc - 1) // self.step_alloc) * self.step_alloc

    def _reallocate_layer(self, layer_idx: int, new_cap: int, *, eval_now: bool) -> None:
        buf = self.c[layer_idx]
        copy_len = min(buf.shape[1], self.offset, new_cap) if buf is not None else 0
        if self.kv_quant == "int8":
            new_c = mx.zeros((self.batch_size, new_cap, self.kv_dim), dtype=mx.int8)
            new_s = mx.ones((self.batch_size, new_cap), dtype=mx.float16)
            if buf is not None and copy_len > 0:
                new_c[:, :copy_len, :] = buf[:, :copy_len, :]
                s_old = self.c_scale[layer_idx]
                assert s_old is not None
                new_s[:, :copy_len] = s_old[:, :copy_len]
            self.c[layer_idx] = new_c
            self.c_scale[layer_idx] = new_s
            del buf
            if eval_now:
                mx.eval(new_c, new_s)
        else:
            new_c = mx.zeros((self.batch_size, new_cap, self.kv_dim), dtype=self.dtype)
            if buf is not None and copy_len > 0:
                new_c[:, :copy_len, :] = buf[:, :copy_len, :]
            self.c[layer_idx] = new_c
            del buf
            if eval_now:
                mx.eval(new_c)

    def _ensure_capacity(
        self,
        layer_idx: int,
        needed: int,
        *,
        exact: bool = False,
        eval_now: bool = False,
    ) -> None:
        buf = self.c[layer_idx]
        if buf is not None and buf.shape[1] >= needed:
            return
        cur_cap = buf.shape[1] if buf is not None else 0
        if cur_cap == 0:
            target = needed
        elif exact:
            # Small bounded cushion on multi-turn growth avoids per-turn realloc without doubling 32K->64K
            target = max(needed, cur_cap + min(cur_cap, self.max_grow_step // 2))
        else:
            target = max(needed, cur_cap + min(cur_cap, self.max_grow_step))
        new_cap = self._round_cap(target)
        self._reallocate_layer(layer_idx, new_cap, eval_now=eval_now)
        self.capacity = max(self.capacity, new_cap)

    def reserve(self, needed: int) -> None:
        """Pre-allocate latent cache capacity layer-by-layer so old Metal buffers free immediately."""
        had_existing = self.capacity > 0
        prev_cap = self.capacity
        for layer_idx in range(self.num_layers):
            self._ensure_capacity(layer_idx, needed, exact=True, eval_now=True)
        if had_existing and self.capacity > prev_cap and self.capacity >= 2048:
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()

    def shrink_if_oversized(self, needed: int, *, min_cap: int = 4096) -> None:
        """Release excess Metal RAM when a short request reuses a huge prefix cache."""
        target = self._round_cap(max(needed, self.offset))
        if self.capacity <= max(min_cap, target * 2):
            return
        for layer_idx in range(self.num_layers):
            if self.c[layer_idx] is not None and self.c[layer_idx].shape[1] > target:
                self._reallocate_layer(layer_idx, target, eval_now=True)
        self.capacity = target
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def update(self, layer_idx: int, c_new: mx.array) -> tuple[mx.array, mx.array | None, int]:
        """Append `c_new` `(B, S, kv_dim)` at `self.offset` and return full storage buffer."""
        S = c_new.shape[1]
        end = self.offset + S
        self._ensure_capacity(layer_idx, end)
        buf = self.c[layer_idx]
        assert buf is not None
        if self.kv_quant == "int8":
            amax = mx.max(mx.abs(c_new.astype(mx.float32)), axis=-1)
            sc = mx.maximum(amax / 127.0, 1e-6).astype(mx.float16)
            q_c = mx.clip(mx.round(c_new.astype(mx.float32) / sc[..., None].astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
            buf[:, self.offset : end, :] = q_c
            s_buf = self.c_scale[layer_idx]
            assert s_buf is not None
            s_buf[:, self.offset : end] = sc
            self.c[layer_idx] = buf
            self.c_scale[layer_idx] = s_buf
            return buf, s_buf, end
        buf[:, self.offset : end, :] = c_new.astype(self.dtype)
        self.c[layer_idx] = buf
        return buf, None, end

    def advance(self, n_tokens: int) -> None:
        self.offset += n_tokens


# ── Linear / Quantised Linear Helpers ──────────────────────────────────────

class _MLXLinear(nn.Module):
    """Unified full-precision or affine-quantised linear projection."""

    def __init__(self, weight: mx.array, bias: mx.array | None = None, *, bits: int = 0, group_size: int = 64) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.bias = bias
        if bits in (4, 8) and weight.shape[-1] % group_size == 0:
            qw, sc, bi = mx.quantize(weight, group_size=group_size, bits=bits)
            self.weight = qw
            self.scales = sc
            self.qbiases = bi
        else:
            self.bits = 0
            self.weight = weight
            self.scales = None
            self.qbiases = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.bits:
            y = mx.quantized_matmul(
                x, self.weight, scales=self.scales, biases=self.qbiases,
                transpose=True, group_size=self.group_size, bits=self.bits,
            )
        else:
            y = x @ self.weight.T
        if self.bias is not None:
            y = y + self.bias
        return y


def _rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


@mx.compile
def _splitk_reduce(bar_part: mx.array, m_part: mx.array, l_part: mx.array) -> mx.array:
    valid = l_part > 0.0
    m_masked = mx.where(valid, m_part, -mx.inf)
    m_max = mx.max(m_masked, axis=2, keepdims=True)
    m_safe = mx.where(mx.isfinite(m_max), m_max, 0.0)
    w = mx.where(valid, l_part * mx.exp(m_masked - m_safe), 0.0)
    w_sum = mx.maximum(mx.sum(w, axis=2, keepdims=True), 1e-30)
    weights = (w / w_sum)[..., None]
    return mx.sum(bar_part.astype(mx.float32) * weights, axis=2)


@mx.compile
def _norm_q_rope_decode(
    q: mx.array, norm_q_w: mx.array, cos_q: mx.array, sin_q: mx.array, eps: float,
    kv_heads: int, group_size: int, head_dim: int,
) -> mx.array:
    q_n = mx.fast.rms_norm(q, norm_q_w, eps)
    d = head_dim // 2
    q_rot = q_n * cos_q.astype(q_n.dtype) + mx.concatenate([-q_n[..., d:], q_n[..., :d]], axis=-1) * sin_q.astype(q_n.dtype)
    return q_rot[:, 0, :, :].reshape(q.shape[0], kv_heads, group_size, head_dim)


def _apply_rope_mlx(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    d = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    x_rot = mx.concatenate([-x2, x1], axis=-1)
    c = cos.astype(x.dtype)
    s = sin.astype(x.dtype)
    return x * c + x_rot * s


@mx.compile
def _situ_glu_fused(gate_up: mx.array, b_gate: float, b_up: float) -> mx.array:
    """Single compiled Metal kernel for fused gate_up split + SiTU-GLU."""
    half = gate_up.shape[-1] // 2
    gate = gate_up[..., :half]
    up = gate_up[..., half:]
    return (b_gate * mx.tanh(gate / b_gate) * mx.sigmoid(gate)) * (b_up * mx.tanh(up / b_up))


@mx.compile
def _swiglu_fused(gate_up: mx.array) -> mx.array:
    half = gate_up.shape[-1] // 2
    return nn.silu(gate_up[..., :half]) * gate_up[..., half:]


def _glu_combine_fused(
    gate_up: mx.array,
    *,
    situ: bool,
    b_gate: float,
    b_up: float,
    clamp: float | None,
) -> mx.array:
    if situ:
        return _situ_glu_fused(gate_up, b_gate, b_up)
    if clamp is not None:
        half = gate_up.shape[-1] // 2
        gate = mx.minimum(gate_up[..., :half], clamp)
        up = mx.clip(gate_up[..., half:], -clamp, clamp)
        return nn.silu(gate) * up
    return _swiglu_fused(gate_up)


@mx.compile
def _route_sqrt_softplus_bias(
    x: mx.array,
    loop_emb_l: mx.array,
    router_w: mx.array,
    loop_bias_l: mx.array,
    top_k: int,
    bias_in_gates: bool,
) -> tuple[mx.array, mx.array]:
    """Compiled fp32 router: loop_emb + matmul + sqrt(softplus) + top-k + renorm."""
    D = x.shape[-1]
    r_in = (x + loop_emb_l.reshape(1, 1, D)).reshape(-1, D).astype(mx.float32)
    r_logits = r_in @ router_w.T
    affinity = mx.sqrt(nn.softplus(r_logits))
    clean = mx.maximum(affinity + loop_bias_l, 0.0)
    probs = clean / mx.maximum(mx.sum(clean, axis=-1, keepdims=True), 1e-9)
    top_idx = mx.argpartition(-probs, kth=top_k - 1, axis=-1)[:, :top_k]
    if bias_in_gates:
        gate_vals = mx.take_along_axis(probs, top_idx, axis=-1)
    else:
        prebias = affinity / mx.maximum(mx.sum(affinity, axis=-1, keepdims=True), 1e-9)
        gate_vals = mx.take_along_axis(prebias, top_idx, axis=-1)
    top_probs = gate_vals / mx.maximum(mx.sum(gate_vals, axis=-1, keepdims=True), 1e-9)
    return top_idx, top_probs.astype(x.dtype)


def _compute_rope_tables_mlx(cfg: OSRTConfig, max_pos: int) -> tuple[mx.array, mx.array]:
    """Exact YaRN / standard RoPE cos & sin matching `osrt.model.compute_rope_freqs`."""
    from osrt.model import compute_rope_freqs

    cos_t, sin_t = compute_rope_freqs(
        max_pos,
        cfg.head_dim,
        cfg.rope_theta,
        scaling=cfg.rope_scaling,
        attn_mscale=getattr(cfg, "attn_mscale", 1.0),
    )
    # Shape: (max_pos, head_dim) in float32 for exact Metal & prefill indexing
    cos_np = cos_t[0, :, 0, :].float().cpu().numpy()
    sin_np = sin_t[0, :, 0, :].float().cpu().numpy()
    return mx.array(cos_np, dtype=mx.float32), mx.array(sin_np, dtype=mx.float32)


# ── OSRT v7 MLX Block & Model ──────────────────────────────────────────────

class _MLXMoELayer(nn.Module):
    def __init__(
        self,
        *,
        cfg: OSRTConfig,
        shared_gate: mx.array,
        shared_up: mx.array,
        shared_down: mx.array,
        router_w: mx.array,
        router_b: mx.array | None,
        loop_emb: mx.array,
        router_balance_bias: mx.array,
        e_gate: mx.array,   # (E, H, D)
        e_up: mx.array,     # (E, H, D)
        e_down: mx.array,   # (E, D, H)
        bits: int = 0,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.top_k = cfg.top_k_experts
        self.num_experts = cfg.num_routed_experts
        self.router_affinity = getattr(cfg, "router_affinity", "sqrt_softplus")
        self.bias_enabled = bool(getattr(cfg, "router_balance_bias_enabled", True))
        self.bias_in_gates = bool(getattr(cfg, "router_bias_in_gates", True))
        self.situ = bool(getattr(cfg, "situ_glu", True))
        self.b_gate = float(getattr(cfg, "situ_beta_gate", 4.0))
        self.b_up = float(getattr(cfg, "situ_beta_up", 25.0))
        self.clamp = getattr(cfg, "swiglu_clamp", None)
        self.bits = bits if (bits in (4, 8) and e_gate.shape[-1] % group_size == 0 and e_down.shape[-1] % group_size == 0) else 0
        self.group_size = group_size

        # Fuse shared gate + up into ONE projection (halves launch + x read)
        self.shared_gate_up = _MLXLinear(
            mx.concatenate([shared_gate, shared_up], axis=0), bits=self.bits, group_size=group_size,
        )
        self.shared_down = _MLXLinear(shared_down, bits=self.bits, group_size=group_size)

        self.router_w = router_w.astype(mx.float32)
        self.router_b = router_b.astype(mx.float32) if router_b is not None else None
        self.loop_emb = loop_emb
        self.router_balance_bias = router_balance_bias.astype(mx.float32)

        # Fuse routed experts gate + up into ONE gather_mm / gather_qmm call!
        e_gate_up = mx.concatenate([e_gate, e_up], axis=1)  # (E, 2*H, D)
        if self.bits:
            self.e_gu_w, self.e_gu_s, self.e_gu_b = mx.quantize(e_gate_up, group_size=group_size, bits=self.bits)
            self.e_down_w, self.e_down_s, self.e_down_b = mx.quantize(e_down, group_size=group_size, bits=self.bits)
        else:
            self.e_gu_t = mx.swapaxes(e_gate_up, -1, -2)
            self.e_down_t = mx.swapaxes(e_down, -1, -2)

    def __call__(self, x: mx.array, loop_idx: int) -> tuple[mx.array, mx.array]:
        B, S, D = x.shape
        N = B * S
        x_flat = x.reshape(N, D)

        # Shared expert (1 fused gate_up matmul + 1 compiled SiTU-GLU + 1 down matmul)
        sh_act = _glu_combine_fused(
            self.shared_gate_up(x),
            situ=self.situ, b_gate=self.b_gate, b_up=self.b_up, clamp=self.clamp,
        )
        shared_out = self.shared_down(sh_act)

        # Router in fp32 (compiled fast path for v7 sqrt_softplus + bias + no router_b)
        if self.router_affinity == "sqrt_softplus" and self.bias_enabled and self.router_b is None:
            top_idx, top_probs = _route_sqrt_softplus_bias(
                x, self.loop_emb[loop_idx], self.router_w, self.router_balance_bias[loop_idx],
                self.top_k, self.bias_in_gates,
            )
        else:
            r_in = (x + self.loop_emb[loop_idx].reshape(1, 1, D)).reshape(N, D).astype(mx.float32)
            r_logits = r_in @ self.router_w.T
            if self.router_b is not None:
                r_logits = r_logits + self.router_b
            if self.router_affinity == "sqrt_softplus":
                affinity = mx.sqrt(nn.softplus(r_logits))
                clean = mx.maximum(affinity + self.router_balance_bias[loop_idx], 0.0) if self.bias_enabled else affinity
                probs = clean / mx.maximum(mx.sum(clean, axis=-1, keepdims=True), 1e-9)
                prebias_probs = affinity / mx.maximum(mx.sum(affinity, axis=-1, keepdims=True), 1e-9)
            else:
                clean_logits = r_logits + self.router_balance_bias[loop_idx] if self.bias_enabled else r_logits
                probs = mx.softmax(clean_logits, axis=-1)
                prebias_probs = mx.softmax(r_logits, axis=-1)
            top_idx = mx.argpartition(-probs, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
            gate_src = probs if self.bias_in_gates else prebias_probs
            gate_vals = mx.take_along_axis(gate_src, top_idx, axis=-1)
            top_probs = (gate_vals / mx.maximum(mx.sum(gate_vals, axis=-1, keepdims=True), 1e-9)).astype(x.dtype)

        # Fused MoE dispatch: 1 gather_qmm/gather_mm for gate+up + 1 compiled GLU + 1 down!
        x_exp = x_flat[:, None, None, :]
        if self.bits:
            gu_out = mx.gather_qmm(
                x_exp, self.e_gu_w, scales=self.e_gu_s, biases=self.e_gu_b,
                rhs_indices=top_idx, transpose=True, group_size=self.group_size, bits=self.bits,
            )
            act = _glu_combine_fused(
                gu_out, situ=self.situ, b_gate=self.b_gate, b_up=self.b_up, clamp=self.clamp,
            )
            d_out = mx.gather_qmm(
                act, self.e_down_w, scales=self.e_down_s, biases=self.e_down_b,
                rhs_indices=top_idx, transpose=True, group_size=self.group_size, bits=self.bits,
            )
        else:
            gu_out = mx.gather_mm(x_exp, self.e_gu_t, rhs_indices=top_idx)
            act = _glu_combine_fused(
                gu_out, situ=self.situ, b_gate=self.b_gate, b_up=self.b_up, clamp=self.clamp,
            )
            d_out = mx.gather_mm(act, self.e_down_t, rhs_indices=top_idx)

        routed_flat = mx.sum(d_out[:, :, 0, :] * top_probs[..., None], axis=1)
        return shared_out, routed_flat.reshape(B, S, D)


class _MLXRecursiveBlock(nn.Module):
    def __init__(
        self,
        *,
        cfg: OSRTConfig,
        norm_attn_w: mx.array,
        q_w: mx.array,
        kv_down_w: mx.array,
        v_from_k_w: mx.array,
        v_from_k_b: mx.array | None,
        norm_q_w: mx.array,
        norm_k_w: mx.array,
        out_w: mx.array,
        norm_moe_w: mx.array,
        moe_gate: mx.array,
        moe: _MLXMoELayer,
        bits: int = 0,
        group_size: int = 64,
        rms_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.head_dim
        self.kv_heads = cfg.num_kv_heads
        self.kv_dim = self.kv_heads * self.head_dim
        self.group_size = self.heads // self.kv_heads
        self.recursive_loops = cfg.recursive_loops
        self.loop_sliding_window = getattr(cfg, "loop_sliding_window", None)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rms_eps = rms_eps

        self.norm_attn_w = norm_attn_w
        self.q_dim = self.heads * self.head_dim
        # Fuse q_proj + kv_down into ONE linear projection (saves 18 matmul launches/tok!)
        self.qkv_proj = _MLXLinear(
            mx.concatenate([q_w, kv_down_w], axis=0), bits=bits, group_size=group_size,
        )
        # Keep v_from_k in full compute dtype (only 512x512 = 0.5 MB) for exact O(1) commute
        self.v_from_k_w = v_from_k_w
        self.v_from_k_w_t = mx.swapaxes(
            v_from_k_w.reshape(self.kv_heads, self.head_dim, self.kv_dim), 1, 2
        )
        self.v_from_k_b = v_from_k_b
        self.norm_q_w = norm_q_w
        self.norm_k_w = norm_k_w
        self.out_proj = _MLXLinear(out_w, bits=bits, group_size=group_size)

        self.norm_moe_w = norm_moe_w
        self.eff_moe_gate = nn.softplus(moe_gate.astype(mx.float32))
        self.moe = moe

    def _effective_window(self, loop_idx: int) -> int | None:
        if self.loop_sliding_window is not None and 0 < loop_idx < self.recursive_loops - 1:
            return int(self.loop_sliding_window)
        return None

    def __call__(
        self,
        x: mx.array,
        *,
        loop_idx: int,
        layer_idx: int,
        cache: StaticLatentMLXCache,
        rope_cos: mx.array,
        rope_sin: mx.array,
    ) -> mx.array:
        B, S, D = x.shape
        h = _rms_norm(x, self.norm_attn_w, self.rms_eps)
        qkv = self.qkv_proj(h)
        q = qkv[..., : self.q_dim].reshape(B, S, self.heads, self.head_dim)
        c_new = qkv[..., self.q_dim :]

        past_len = cache.offset
        c_buf, c_scale, total_len = cache.update(layer_idx, c_new)
        window = self._effective_window(loop_idx)
        start_pos = max(0, total_len - window) if (window is not None and total_len > window) else 0

        cos_q = rope_cos[past_len:total_len][None, :, None, :]
        sin_q = rope_sin[past_len:total_len][None, :, None, :]

        if S == 1:
            # Fused compiled Q-norm + RoPE + custom Metal Single-Latent Flash-Decoding
            q_g = _norm_q_rope_decode(
                q, self.norm_q_w, cos_q, sin_q, self.rms_eps,
                self.kv_heads, self.group_size, self.head_dim,
            )
            bar_c = metal_single_latent_decode(
                q_g,
                c_buf,
                c_scale,
                self.norm_k_w,
                rope_cos,
                rope_sin,
                cur_len=total_len,
                start_pos=start_pos,
                scale=self.scale,
                rms_eps=self.rms_eps,
            )
            # Commute v_from_k ONCE on reduced bar_c: (B, H_kv, G, kv_dim) @ (H_kv, kv_dim, hd)
            attn_v = mx.matmul(bar_c, self.v_from_k_w_t[None, ...].astype(bar_c.dtype))
            if self.v_from_k_b is not None:
                attn_v = attn_v + self.v_from_k_b.astype(bar_c.dtype).reshape(1, self.kv_heads, 1, self.head_dim)
            attn_out = attn_v.reshape(B, 1, D).astype(x.dtype)
        else:
            q_norm = _rms_norm(q, self.norm_q_w, self.rms_eps)
            q_rot = _apply_rope_mlx(q_norm, cos_q, sin_q)
            # Prefill path: slice K/V to the active sliding window when windowed
            # so chunked prefill stays O(L * window) up to 256K context.
            k_start = (
                max(0, past_len - (window - 1))
                if (window is not None and total_len > window)
                else 0
            )
            c_slice = c_buf[:, k_start:total_len, :]
            if c_scale is not None:
                c_slice = (
                    c_slice.astype(mx.float32)
                    * c_scale[:, k_start:total_len, None].astype(mx.float32)
                ).astype(x.dtype)
            k_len = total_len - k_start
            k = _rms_norm(
                c_slice.reshape(B, k_len, self.kv_heads, self.head_dim),
                self.norm_k_w,
                self.rms_eps,
            )
            k = _apply_rope_mlx(
                k,
                rope_cos[k_start:total_len][None, :, None, :],
                rope_sin[k_start:total_len][None, :, None, :],
            )
            v = c_slice @ self.v_from_k_w.T.astype(c_slice.dtype)
            if self.v_from_k_b is not None:
                v = v + self.v_from_k_b.astype(c_slice.dtype)
            v = v.reshape(B, k_len, self.kv_heads, self.head_dim)

            # Transpose to (B, H, L, hd) for mx.fast.scaled_dot_product_attention
            q_sdpa = mx.transpose(q_rot, (0, 2, 1, 3))
            k_sdpa = mx.transpose(k, (0, 2, 1, 3))
            v_sdpa = mx.transpose(v, (0, 2, 1, 3))

            if window is not None and k_len > window:
                attn_h = mx.fast.scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa, scale=self.scale, mask="causal", window_size=window,
                )
            else:
                attn_h = mx.fast.scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa, scale=self.scale, mask="causal",
                )
            attn_out = mx.transpose(attn_h, (0, 2, 1, 3)).reshape(B, S, D).astype(x.dtype)

        x = x + self.out_proj(attn_out)
        sh_out, rt_out = self.moe(_rms_norm(x, self.norm_moe_w, self.rms_eps), loop_idx)
        x = x + sh_out + self.eff_moe_gate.astype(x.dtype) * rt_out
        return x


@dataclass
class MLXGenerationStats:
    prompt_tokens: int
    generated_tokens: int
    prefill_s: float
    decode_s: float

    @property
    def prefill_tok_s(self) -> float:
        return self.prompt_tokens / max(self.prefill_s, 1e-6)

    @property
    def decode_tok_s(self) -> float:
        return self.generated_tokens / max(self.decode_s, 1e-6)


class OSRTMLXEngine:
    """Native Apple Silicon MLX inference engine for OSRT-Ostinato v7."""

    def __init__(
        self,
        *,
        cfg: OSRTConfig,
        embedding_w: mx.array,
        blocks: list[_MLXRecursiveBlock],
        norm_loop_w: mx.array,
        norm_out_w: mx.array,
        rope_cos: mx.array,
        rope_sin: mx.array,
        dtype: mx.Dtype = mx.bfloat16,
        quant_bits: int = 0,
        group_size: int = 64,
        rms_eps: float = 1e-6,
    ) -> None:
        self.cfg = cfg
        self.dtype = dtype
        self.quant_bits = quant_bits
        self.group_size = group_size
        self.rms_eps = rms_eps
        self.real_vocab = int(cfg.real_vocab_size)
        self.embedding_w = embedding_w
        # Weight-tied LM head over real_vocab_size tokens
        lm_w = embedding_w[: self.real_vocab]
        self.lm_head = _MLXLinear(lm_w, bits=quant_bits, group_size=group_size)
        self.blocks = blocks
        self.norm_loop_w = norm_loop_w
        self.norm_out_w = norm_out_w
        self.rope_cos = rope_cos
        self.rope_sin = rope_sin
        self._prefix_tokens: list[int] = []
        self._prefix_cache: StaticLatentMLXCache | None = None
        self._prefix_key: tuple[int, str | None] | None = None
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(2 * 1024 * 1024 * 1024)

    @classmethod
    def from_torch_state_dict(
        cls,
        cfg: OSRTConfig,
        state_dict: dict[str, Any],
        *,
        dtype: mx.Dtype = mx.bfloat16,
        quant_bits: int = 0,
        group_size: int = 64,
        max_rope_len: int | None = None,
    ) -> OSRTMLXEngine:
        """Convert an in-memory PyTorch OSRT state_dict directly to MLX arrays."""
        import torch

        if getattr(cfg, "use_hra", False):
            raise ValueError("OSRTMLXEngine does not yet support use_hra=True; merge HRA adapters first.")
        if getattr(cfg, "attention_sink", False):
            raise ValueError("OSRTMLXEngine does not yet support attention_sink=True.")

        clean_sd = {
            (k[10:] if k.startswith("_orig_mod.") else k): v
            for k, v in state_dict.items()
        }

        # PyTorch nn.RMSNorm(eps=None) under amp autocast runs in fp32 (eps ~ 1e-7..1e-6);
        # using finfo(bfloat16).eps (= 0.0078) severely distorts 18 recursive norms!
        rms_eps = 1e-6

        def _t(key: str, target_dtype: mx.Dtype = dtype) -> mx.array:
            ten = clean_sd[key].detach().cpu()
            if ten.dtype == torch.bfloat16:
                arr = mx.array(ten.float().numpy()).astype(target_dtype)
            else:
                arr = mx.array(ten.numpy()).astype(target_dtype)
            return arr

        def _t_opt(key: str, target_dtype: mx.Dtype = dtype) -> mx.array | None:
            return _t(key, target_dtype) if key in clean_sd and clean_sd[key] is not None else None

        prefix = "model." if "model.embedding.weight" in clean_sd else ""
        emb_w = _t(f"{prefix}embedding.weight")
        norm_loop_w = _t(f"{prefix}norm_loop.weight")
        norm_out_w = _t(f"{prefix}norm_out.weight")

        max_pos = int(max_rope_len or min(cfg.max_position_embeddings, 65_536))
        if f"{prefix}rope_cos" in clean_sd and clean_sd[f"{prefix}rope_cos"].shape[1] >= max_pos:
            rc = clean_sd[f"{prefix}rope_cos"][0, :max_pos, 0, :].float().cpu().numpy()
            rs = clean_sd[f"{prefix}rope_sin"][0, :max_pos, 0, :].float().cpu().numpy()
            rope_cos = mx.array(rc, dtype=mx.float32)
            rope_sin = mx.array(rs, dtype=mx.float32)
        else:
            rope_cos, rope_sin = _compute_rope_tables_mlx(cfg, max_pos)

        blocks: list[_MLXRecursiveBlock] = []
        for bi in range(cfg.num_blocks):
            bp = f"{prefix}blocks.{bi}."
            mp = f"{bp}moe."
            e_gate = mx.stack([_t(f"{mp}experts.{e}.w_gate.weight") for e in range(cfg.num_routed_experts)], axis=0)
            e_up = mx.stack([_t(f"{mp}experts.{e}.w_up.weight") for e in range(cfg.num_routed_experts)], axis=0)
            e_down = mx.stack([_t(f"{mp}experts.{e}.w_down.weight") for e in range(cfg.num_routed_experts)], axis=0)
            moe = _MLXMoELayer(
                cfg=cfg,
                shared_gate=_t(f"{mp}shared_expert.w_gate.weight"),
                shared_up=_t(f"{mp}shared_expert.w_up.weight"),
                shared_down=_t(f"{mp}shared_expert.w_down.weight"),
                router_w=_t(f"{mp}router.weight", mx.float32),
                router_b=_t_opt(f"{mp}router.bias", mx.float32),
                loop_emb=_t(f"{mp}loop_embeddings.weight"),
                router_balance_bias=_t(f"{mp}router_balance_bias", mx.float32),
                e_gate=e_gate,
                e_up=e_up,
                e_down=e_down,
                bits=quant_bits,
                group_size=group_size,
            )
            blocks.append(
                _MLXRecursiveBlock(
                    cfg=cfg,
                    norm_attn_w=_t(f"{bp}norm_attn.weight"),
                    q_w=_t(f"{bp}q_proj.weight"),
                    kv_down_w=_t(f"{bp}kv_down.weight"),
                    v_from_k_w=_t(f"{bp}v_from_k.weight"),
                    v_from_k_b=_t_opt(f"{bp}v_from_k.bias"),
                    norm_q_w=_t(f"{bp}norm_q.weight"),
                    norm_k_w=_t(f"{bp}norm_k.weight"),
                    out_w=_t(f"{bp}out_proj.weight"),
                    norm_moe_w=_t(f"{bp}norm_moe.weight"),
                    moe_gate=_t(f"{bp}moe_gate", mx.float32),
                    moe=moe,
                    bits=quant_bits,
                    group_size=group_size,
                    rms_eps=rms_eps,
                )
            )
        engine = cls(
            cfg=cfg,
            embedding_w=emb_w,
            blocks=blocks,
            norm_loop_w=norm_loop_w,
            norm_out_w=norm_out_w,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            dtype=dtype,
            quant_bits=quant_bits,
            group_size=group_size,
            rms_eps=rms_eps,
        )
        mx.eval(engine.embedding_w, engine.norm_loop_w, engine.norm_out_w, engine.rope_cos, engine.rope_sin)
        # Cap MLX Metal buffer pool so long prefills (32K-256K) never starve macOS WindowServer
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(2 * 1024 * 1024 * 1024)
        return engine

    @classmethod
    def from_torch_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        dtype: mx.Dtype = mx.bfloat16,
        quant_bits: int = 0,
        group_size: int = 64,
        max_rope_len: int | None = None,
    ) -> OSRTMLXEngine:
        import torch

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", ck)
        saved_cfg = ck.get("config")
        if isinstance(saved_cfg, dict) and saved_cfg:
            cfg = OSRTConfig.from_dict(saved_cfg)
        else:
            from osrt.presets import build_v7_config

            cfg = build_v7_config(router_bias_in_gates=True)
        return cls.from_torch_state_dict(
            cfg, sd, dtype=dtype, quant_bits=quant_bits, group_size=group_size, max_rope_len=max_rope_len,
        )

    def make_cache(
        self,
        *,
        batch_size: int = 1,
        num_loops: int | None = None,
        kv_quant: str | None = None,
        step_alloc: int = 256,
    ) -> StaticLatentMLXCache:
        n_loops = int(num_loops or self.cfg.recursive_loops)
        return StaticLatentMLXCache(
            num_layers=self.cfg.num_blocks * n_loops,
            batch_size=batch_size,
            kv_dim=self.cfg.num_kv_heads * self.cfg.head_dim,
            dtype=self.dtype,
            kv_quant=kv_quant,
            step_alloc=step_alloc,
        )

    def _ensure_rope(self, needed_len: int) -> None:
        if needed_len <= self.rope_cos.shape[0]:
            return
        new_len = max(needed_len, min(self.cfg.max_position_embeddings, self.rope_cos.shape[0] * 2))
        self.rope_cos, self.rope_sin = _compute_rope_tables_mlx(self.cfg, new_len)
        mx.eval(self.rope_cos, self.rope_sin)

    def step(
        self,
        input_ids: mx.array,
        cache: StaticLatentMLXCache,
        *,
        num_loops: int | None = None,
    ) -> mx.array:
        """Run prefill (`S > 1`) or single-latent decode (`S == 1`) and return last-token logits."""
        n_loops = int(num_loops or self.cfg.recursive_loops)
        S = input_ids.shape[1]
        self._ensure_rope(cache.offset + S)

        x = self.embedding_w[input_ids]
        for loop in range(n_loops):
            for bi, blk in enumerate(self.blocks):
                x = blk(
                    x,
                    loop_idx=loop,
                    layer_idx=loop * self.cfg.num_blocks + bi,
                    cache=cache,
                    rope_cos=self.rope_cos,
                    rope_sin=self.rope_sin,
                )
            if loop < n_loops - 1:
                x = _rms_norm(x, self.norm_loop_w, self.rms_eps)

        cache.advance(S)
        x_last = _rms_norm(x[:, -1:, :], self.norm_out_w, self.rms_eps)
        return self.lm_head(x_last)[:, 0, :]

    def _sample(self, logits: mx.array, *, temperature: float = 0.0, top_p: float = 0.95) -> mx.array:
        if temperature <= 0.0:
            return mx.argmax(logits, axis=-1)
        scaled = logits.astype(mx.float32) / float(temperature)
        if 0.0 < top_p < 1.0:
            probs = mx.softmax(scaled, axis=-1)
            order = mx.argsort(-probs, axis=-1)
            sorted_p = mx.take_along_axis(probs, order, axis=-1)
            cum_p = mx.cumsum(sorted_p, axis=-1)
            keep = (cum_p - sorted_p) <= top_p
            filtered = mx.where(keep, sorted_p, 0.0)
            filtered = filtered / mx.maximum(mx.sum(filtered, axis=-1, keepdims=True), 1e-12)
            idx = mx.random.categorical(mx.log(mx.maximum(filtered, 1e-12)))
            return mx.take_along_axis(order, idx[:, None], axis=-1)[:, 0]
        return mx.random.categorical(scaled)

    def _claim_prefix_cache(
        self,
        prompt_ids: list[int],
        *,
        eff_loops: int,
        kv_quant: str | None,
        target_cap: int,
    ) -> tuple[StaticLatentMLXCache, list[int], int]:
        """Claim matching prefix cache (detaching immediately) or free old cache before allocating."""
        cache_key = (eff_loops, kv_quant)
        prev_cache = self._prefix_cache
        prev_tokens = self._prefix_tokens
        prev_key = self._prefix_key
        # Detach immediately so an interrupted prefill or concurrent stream never sees mutated state
        self._prefix_cache = None
        self._prefix_tokens = []
        self._prefix_key = None

        common = 0
        if (
            prev_cache is not None
            and prev_key == cache_key
            and prev_cache.offset == len(prev_tokens)
            and len(prompt_ids) > 1
        ):
            lim = min(len(prev_tokens), len(prompt_ids) - 1)
            while common < lim and prev_tokens[common] == prompt_ids[common]:
                common += 1

        if common > 0 and prev_cache is not None:
            prev_cache.offset = common
            prev_cache.shrink_if_oversized(target_cap)
            return prev_cache, prev_tokens[:common], common

        was_large = prev_cache is not None and prev_cache.capacity >= 2048
        del prev_cache
        if was_large:
            if hasattr(mx, "synchronize"):
                mx.synchronize()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        return self.make_cache(batch_size=1, num_loops=eff_loops, kv_quant=kv_quant), [], 0

    @staticmethod
    def _eval_cache(cache: StaticLatentMLXCache, *extra: mx.array) -> None:
        arrays: list[mx.array] = list(extra)
        arrays.extend(c for c in cache.c if c is not None)
        arrays.extend(s for s in cache.c_scale if s is not None)
        if arrays:
            mx.eval(*arrays)

    def generate_stream(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop_ids: set[int] | None = None,
        num_loops: int | None = None,
        kv_quant: str | None = None,
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[int]:
        """Stream generated token IDs asynchronously using Apple Silicon single-latent KDV."""
        import time

        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")

        stops = stop_ids if stop_ids is not None else {int(self.cfg.eos_token_id)}
        eff_loops = int(num_loops or self.cfg.recursive_loops)
        cache_key = (eff_loops, kv_quant)
        target_cap = len(prompt_ids) + min(max(max_new_tokens, 0), 512)
        cache, cached_tokens, common = self._claim_prefix_cache(
            prompt_ids, eff_loops=eff_loops, kv_quant=kv_quant, target_cap=target_cap,
        )

        t0 = time.perf_counter()
        t_prefill = 0.0
        t_dec0: float | None = None
        gen_count = 0
        pending_async = False
        prefill_ok = False
        next_tok: mx.array | None = None
        try:
            # Reserve full prompt + decode headroom once and chunk at 512 tokens to bound peak RAM.
            cache.reserve(target_cap)
            chunk_sz = 512
            logits = None
            suffix = prompt_ids[common:]
            clear_each_chunk = len(prompt_ids) >= 2048 and hasattr(mx, "clear_cache")
            for start in range(0, len(suffix), chunk_sz):
                sub = suffix[start : start + chunk_sz]
                p_arr = mx.array([sub], dtype=mx.int32)
                logits = self.step(p_arr, cache, num_loops=eff_loops)
                cached_tokens.extend(sub)
                self._eval_cache(cache, logits)
                if clear_each_chunk:
                    mx.clear_cache()
            assert logits is not None
            next_tok = self._sample(logits, temperature=temperature, top_p=top_p)
            mx.eval(next_tok)
            prefill_ok = True
            t_prefill = time.perf_counter() - t0

            t_dec0 = time.perf_counter()
            for step_i in range(max_new_tokens):
                tok_val = int(next_tok[0].item())
                pending_async = False
                if tok_val in stops:
                    break
                gen_count += 1
                # Async double-buffering: enqueue next GPU step BEFORE yielding current token
                if step_i + 1 < max_new_tokens:
                    cur_in = next_tok[:, None]
                    next_logits = self.step(cur_in, cache, num_loops=eff_loops)
                    cached_tokens.append(tok_val)
                    next_tok = self._sample(next_logits, temperature=temperature, top_p=top_p)
                    mx.async_eval(next_tok)
                    pending_async = True
                yield tok_val
        finally:
            if pending_async and next_tok is not None:
                self._eval_cache(cache, next_tok)
            if prefill_ok and cache.offset == len(cached_tokens):
                self._prefix_cache = cache
                self._prefix_tokens = cached_tokens
                self._prefix_key = cache_key
            if stats_out is not None and t_dec0 is not None:
                stats_out["stats"] = MLXGenerationStats(
                    prompt_tokens=len(prompt_ids),
                    generated_tokens=gen_count,
                    prefill_s=t_prefill,
                    decode_s=time.perf_counter() - t_dec0,
                )
