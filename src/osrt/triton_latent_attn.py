"""Fused Triton Single-Latent Flash-Decoding kernel for OSRT `StaticLatentCache`.

Replaces the 4-round-trip PyTorch decode path (`c_all -> k_all -> scores -> probs -> bar_c`,
~140 MB/layer HBM traffic at B=32, L=2048) with ONE fused CUDA-graph-capturable
Triton kernel that:
  1. Reads each `c_kv` tile ONCE from HBM (with optional fused FP8/INT8 dequant).
  2. Early-exits on GPU past `cursor` (`start_n > cur`) AND starts at the
     sliding-window boundary (`max(0, cur - window + 1)`) — legal inside CUDA
     graphs because grid launch dimensions stay static.
  3. Computes `RMSNorm_k` + half-split `apply_rope` + `Q @ K^T` + `key_valid`
     left-padding mask + online fp32 Flash softmax + `bar_c += P @ c_tile`
     entirely in SRAM/registers (zero HBM writes of `k_all`, `scores`, `probs`).
  4. Uses single-pass `(B, kv_heads)` grid for batched RLVR (`B*kv_heads >= 32`)
     and Split-K Flash-Decoding `(B, kv_heads, num_splits)` for small-batch
     long-context serving (`B=1..4`).

Registered via `torch.library.custom_op("osrt::static_latent_decode")` with
`register_fake` so `torch.compile(fullgraph=True, mode="reduce-overhead")`
captures it into CUDA graphs with zero graph breaks.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def can_use_triton_latent_decode(q_rot: Tensor, c_buf: Tensor) -> bool:
    """Return True when the fused Triton single-latent kernel supports this shape."""
    if not TRITON_AVAILABLE or not q_rot.is_cuda or not c_buf.is_cuda:
        return False
    if q_rot.ndim != 4 or c_buf.ndim != 3:
        return False
    if q_rot.shape[0] != c_buf.shape[0]:
        return False
    if q_rot.dtype not in (torch.bfloat16, torch.float16):
        return False
    kv_heads = int(q_rot.shape[1])
    head_dim = int(q_rot.shape[-1])
    kv_dim = int(c_buf.shape[-1])
    # HALF_D = head_dim // 2 must be >= 16 for native TensorCore tl.dot, and
    # kv_heads * head_dim must match kv_dim so head_col + offs_half stays in bounds.
    return (
        kv_heads >= 1
        and head_dim >= 32
        and kv_dim >= 16
        and kv_heads * head_dim == kv_dim
        and _is_power_of_two(head_dim)
        and _is_power_of_two(kv_dim)
        and kv_dim <= 512
    )


def _combine_splitk_lse(
    part_acc: Tensor,
    part_lse: Tensor,
    out_dtype: torch.dtype,
) -> Tensor:
    """Numerically stable log-sum-exp combine across Split-K partial outputs.

    Handles empty or all-masked splits (`-inf` LSE) without generating `NaN`.
    """
    finite = torch.isfinite(part_lse)
    lse_clean = torch.where(finite, part_lse, torch.full_like(part_lse, float("-inf")))
    max_lse = lse_clean.max(dim=2, keepdim=True).values
    max_safe = torch.where(torch.isfinite(max_lse), max_lse, torch.zeros_like(max_lse))
    w = torch.where(
        finite,
        torch.exp(lse_clean - max_safe),
        torch.zeros_like(lse_clean),
    )
    denom = w.sum(dim=2, keepdim=True).clamp_min(1e-30)
    probs_s = (w / denom).unsqueeze(-1)
    return (part_acc * probs_s).sum(dim=2).to(out_dtype)


if TRITON_AVAILABLE:

    @triton.jit
    def _static_latent_decode_single_kernel(
        q_ptr,
        c_ptr,
        scale_ptr,
        nk_ptr,
        cos_ptr,
        sin_ptr,
        cursor_ptr,
        kv_valid_ptr,
        out_ptr,
        stride_qb, stride_qh, stride_qg, stride_qd,
        stride_cb, stride_cn, stride_cd,
        stride_sb, stride_sn,
        stride_cos_n, stride_cos_d,
        stride_kvb, stride_kvn,
        stride_ob, stride_oh, stride_og, stride_od,
        attn_scale,
        rms_eps,
        MAX_LEN: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        KV_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        WINDOW: tl.constexpr,
        HAS_SCALE: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)

        cur = tl.load(cursor_ptr).to(tl.int32)
        cur = tl.minimum(cur, MAX_LEN - 1)
        start_pos = 0
        if WINDOW > 0:
            start_pos = tl.maximum(0, cur - WINDOW + 1)
        tile_start = (start_pos // BLOCK_N) * BLOCK_N
        end_pos = cur + 1

        offs_g = tl.arange(0, BLOCK_G)
        offs_half = tl.arange(0, HALF_D)
        offs_d = tl.arange(0, KV_DIM)
        g_mask = offs_g < GROUP_SIZE

        # Load Q split into two halves (BLOCK_G, HALF_D) once into registers
        q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
        q1 = tl.load(
            q_base + offs_g[:, None] * stride_qg + offs_half[None, :] * stride_qd,
            mask=g_mask[:, None],
            other=0.0,
        )
        q2 = tl.load(
            q_base
            + offs_g[:, None] * stride_qg
            + (HALF_D + offs_half[None, :]) * stride_qd,
            mask=g_mask[:, None],
            other=0.0,
        )

        # Load RMSNorm_k weights once into fp32 registers
        w1 = tl.load(nk_ptr + offs_half).to(tl.float32)
        w2 = tl.load(nk_ptr + HALF_D + offs_half).to(tl.float32)

        head_col = pid_h * HEAD_DIM
        c_b_ptr = c_ptr + pid_b * stride_cb
        kv_b_ptr = kv_valid_ptr + pid_b * stride_kvb
        s_b_ptr = scale_ptr + pid_b * stride_sb

        m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc = tl.zeros([BLOCK_G, KV_DIM], dtype=tl.float32)

        inv_hd = 1.0 / HEAD_DIM
        start_n = tile_start
        while start_n < end_pos:
            offs_n = start_n + tl.arange(0, BLOCK_N)
            offs_n64 = offs_n.to(tl.int64)
            in_bounds = (offs_n <= cur) & (offs_n < MAX_LEN)
            if WINDOW > 0:
                in_bounds = in_bounds & (offs_n >= start_pos)
            kv_ok = tl.load(
                kv_b_ptr + offs_n64 * stride_kvn, mask=in_bounds, other=0,
            ).to(tl.int1)
            valid = in_bounds & kv_ok

            # Load this KV head's 2 halves from c_buf (masked by valid so left-pad slots
            # never leak stale NaN/Inf into RMSNorm_k or tl.dot)
            c1_raw = tl.load(
                c_b_ptr + offs_n64[:, None] * stride_cn + (head_col + offs_half[None, :]) * stride_cd,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            c2_raw = tl.load(
                c_b_ptr
                + offs_n64[:, None] * stride_cn
                + (head_col + HALF_D + offs_half[None, :]) * stride_cd,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)

            if HAS_SCALE:
                tok_scale = tl.load(
                    s_b_ptr + offs_n64 * stride_sn,
                    mask=valid,
                    other=1.0,
                ).to(tl.float32)
                c1_f = c1_raw * tok_scale[:, None]
                c2_f = c2_raw * tok_scale[:, None]
            else:
                tok_scale = tl.zeros([BLOCK_N], dtype=tl.float32)
                c1_f = c1_raw
                c2_f = c2_raw

            # Exact RMSNorm_k in fp32
            mean_sq = (tl.sum(c1_f * c1_f, axis=1) + tl.sum(c2_f * c2_f, axis=1)) * inv_hd
            inv_rms = tl.rsqrt(mean_sq + rms_eps)
            n1 = c1_f * inv_rms[:, None] * w1[None, :]
            n2 = c2_f * inv_rms[:, None] * w2[None, :]

            # Half-split RoPE in registers (exact match to apply_rope)
            cos1 = tl.load(
                cos_ptr + offs_n64[:, None] * stride_cos_n + offs_half[None, :] * stride_cos_d,
                mask=valid[:, None],
                other=1.0,
            ).to(tl.float32)
            cos2 = tl.load(
                cos_ptr
                + offs_n64[:, None] * stride_cos_n
                + (HALF_D + offs_half[None, :]) * stride_cos_d,
                mask=valid[:, None],
                other=1.0,
            ).to(tl.float32)
            sin1 = tl.load(
                sin_ptr + offs_n64[:, None] * stride_cos_n + offs_half[None, :] * stride_cos_d,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            sin2 = tl.load(
                sin_ptr
                + offs_n64[:, None] * stride_cos_n
                + (HALF_D + offs_half[None, :]) * stride_cos_d,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)

            k1 = (n1 * cos1 - n2 * sin1).to(q1.dtype)
            k2 = (n2 * cos2 + n1 * sin2).to(q2.dtype)

            # Native TensorCore Q @ K^T (accumulated in fp32)
            qk = (tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))) * attn_scale
            qk = tl.where(valid[None, :], qk, float("-inf"))

            # Numerically stable online Flash softmax (handles all-masked pad tiles)
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_safe))
            p = tl.where(valid[None, :], tl.exp(qk - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            # Load full KV_DIM latent tile (hot in L1) and accumulate bar_c
            c_full = tl.load(
                c_b_ptr + offs_n64[:, None] * stride_cn + offs_d[None, :] * stride_cd,
                mask=valid[:, None],
                other=0.0,
            )
            if HAS_SCALE:
                c_full = (c_full.to(tl.float32) * tok_scale[:, None]).to(q1.dtype)
            else:
                c_full = c_full.to(q1.dtype)

            acc = acc * alpha[:, None] + tl.dot(p.to(q1.dtype), c_full)
            start_n += BLOCK_N

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = (acc * inv_l[:, None]).to(q1.dtype)
        o_base = out_ptr + pid_b * stride_ob + pid_h * stride_oh
        tl.store(
            o_base + offs_g[:, None] * stride_og + offs_d[None, :] * stride_od,
            out,
            mask=g_mask[:, None],
        )

    @triton.jit
    def _static_latent_decode_splitk_kernel(
        q_ptr,
        c_ptr,
        scale_ptr,
        nk_ptr,
        cos_ptr,
        sin_ptr,
        cursor_ptr,
        kv_valid_ptr,
        part_acc_ptr,
        part_lse_ptr,
        stride_qb, stride_qh, stride_qg, stride_qd,
        stride_cb, stride_cn, stride_cd,
        stride_sb, stride_sn,
        stride_cos_n, stride_cos_d,
        stride_kvb, stride_kvn,
        stride_pab, stride_pah, stride_pas, stride_pag, stride_pad,
        stride_plb, stride_plh, stride_pls, stride_plg,
        attn_scale,
        rms_eps,
        MAX_LEN: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        KV_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        WINDOW: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)
        pid_s_i32 = tl.program_id(2)

        cur = tl.load(cursor_ptr).to(tl.int32)
        cur = tl.minimum(cur, MAX_LEN - 1)
        start_pos = 0
        if WINDOW > 0:
            start_pos = tl.maximum(0, cur - WINDOW + 1)
        tile_start_all = (start_pos // BLOCK_N) * BLOCK_N
        end_pos = cur + 1

        total_tiles = (end_pos - tile_start_all + BLOCK_N - 1) // BLOCK_N
        tiles_per_split = (total_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        my_first_tile = pid_s_i32 * tiles_per_split
        my_last_tile = tl.minimum(total_tiles, my_first_tile + tiles_per_split)

        offs_g = tl.arange(0, BLOCK_G)
        offs_half = tl.arange(0, HALF_D)
        offs_d = tl.arange(0, KV_DIM)
        g_mask = offs_g < GROUP_SIZE

        pa_base = (
            part_acc_ptr
            + pid_b * stride_pab
            + pid_h * stride_pah
            + pid_s * stride_pas
        )
        pl_base = (
            part_lse_ptr
            + pid_b * stride_plb
            + pid_h * stride_plh
            + pid_s * stride_pls
        )

        if my_first_tile >= my_last_tile:
            tl.store(
                pa_base + offs_g[:, None] * stride_pag + offs_d[None, :] * stride_pad,
                tl.zeros([BLOCK_G, KV_DIM], dtype=tl.float32),
                mask=g_mask[:, None],
            )
            tl.store(
                pl_base + offs_g * stride_plg,
                tl.full([BLOCK_G], float("-inf"), dtype=tl.float32),
                mask=g_mask,
            )
            return

        q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
        q1 = tl.load(
            q_base + offs_g[:, None] * stride_qg + offs_half[None, :] * stride_qd,
            mask=g_mask[:, None],
            other=0.0,
        )
        q2 = tl.load(
            q_base
            + offs_g[:, None] * stride_qg
            + (HALF_D + offs_half[None, :]) * stride_qd,
            mask=g_mask[:, None],
            other=0.0,
        )
        w1 = tl.load(nk_ptr + offs_half).to(tl.float32)
        w2 = tl.load(nk_ptr + HALF_D + offs_half).to(tl.float32)

        head_col = pid_h * HEAD_DIM
        c_b_ptr = c_ptr + pid_b * stride_cb
        kv_b_ptr = kv_valid_ptr + pid_b * stride_kvb
        s_b_ptr = scale_ptr + pid_b * stride_sb

        m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc = tl.zeros([BLOCK_G, KV_DIM], dtype=tl.float32)

        inv_hd = 1.0 / HEAD_DIM
        t_idx = my_first_tile
        while t_idx < my_last_tile:
            start_n = tile_start_all + t_idx * BLOCK_N
            offs_n = start_n + tl.arange(0, BLOCK_N)
            offs_n64 = offs_n.to(tl.int64)
            in_bounds = (offs_n <= cur) & (offs_n < MAX_LEN)
            if WINDOW > 0:
                in_bounds = in_bounds & (offs_n >= start_pos)
            kv_ok = tl.load(
                kv_b_ptr + offs_n64 * stride_kvn, mask=in_bounds, other=0,
            ).to(tl.int1)
            valid = in_bounds & kv_ok

            c1_raw = tl.load(
                c_b_ptr + offs_n64[:, None] * stride_cn + (head_col + offs_half[None, :]) * stride_cd,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            c2_raw = tl.load(
                c_b_ptr
                + offs_n64[:, None] * stride_cn
                + (head_col + HALF_D + offs_half[None, :]) * stride_cd,
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            if HAS_SCALE:
                tok_scale = tl.load(
                    s_b_ptr + offs_n64 * stride_sn, mask=valid, other=1.0,
                ).to(tl.float32)
                c1_f = c1_raw * tok_scale[:, None]
                c2_f = c2_raw * tok_scale[:, None]
            else:
                tok_scale = tl.zeros([BLOCK_N], dtype=tl.float32)
                c1_f = c1_raw
                c2_f = c2_raw

            mean_sq = (tl.sum(c1_f * c1_f, axis=1) + tl.sum(c2_f * c2_f, axis=1)) * inv_hd
            inv_rms = tl.rsqrt(mean_sq + rms_eps)
            n1 = c1_f * inv_rms[:, None] * w1[None, :]
            n2 = c2_f * inv_rms[:, None] * w2[None, :]

            cos1 = tl.load(
                cos_ptr + offs_n64[:, None] * stride_cos_n + offs_half[None, :] * stride_cos_d,
                mask=valid[:, None], other=1.0,
            ).to(tl.float32)
            cos2 = tl.load(
                cos_ptr + offs_n64[:, None] * stride_cos_n + (HALF_D + offs_half[None, :]) * stride_cos_d,
                mask=valid[:, None], other=1.0,
            ).to(tl.float32)
            sin1 = tl.load(
                sin_ptr + offs_n64[:, None] * stride_cos_n + offs_half[None, :] * stride_cos_d,
                mask=valid[:, None], other=0.0,
            ).to(tl.float32)
            sin2 = tl.load(
                sin_ptr + offs_n64[:, None] * stride_cos_n + (HALF_D + offs_half[None, :]) * stride_cos_d,
                mask=valid[:, None], other=0.0,
            ).to(tl.float32)

            k1 = (n1 * cos1 - n2 * sin1).to(q1.dtype)
            k2 = (n2 * cos2 + n1 * sin2).to(q2.dtype)
            qk = (tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))) * attn_scale
            qk = tl.where(valid[None, :], qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_safe))
            p = tl.where(valid[None, :], tl.exp(qk - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            c_full = tl.load(
                c_b_ptr + offs_n64[:, None] * stride_cn + offs_d[None, :] * stride_cd,
                mask=valid[:, None], other=0.0,
            )
            if HAS_SCALE:
                c_full = (c_full.to(tl.float32) * tok_scale[:, None]).to(q1.dtype)
            else:
                c_full = c_full.to(q1.dtype)

            acc = acc * alpha[:, None] + tl.dot(p.to(q1.dtype), c_full)
            t_idx += 1

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse = tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), float("-inf"))
        tl.store(
            pa_base + offs_g[:, None] * stride_pag + offs_d[None, :] * stride_pad,
            acc * inv_l[:, None],
            mask=g_mask[:, None],
        )
        tl.store(
            pl_base + offs_g * stride_plg,
            lse,
            mask=g_mask,
        )


@torch.library.custom_op("osrt::static_latent_decode", mutates_args=())
def _static_latent_decode_op(
    q_rot: Tensor,
    c_buf: Tensor,
    c_scale: Tensor,
    norm_k_weight: Tensor,
    rope_cos: Tensor,
    rope_sin: Tensor,
    cursor: Tensor,
    key_valid: Tensor,
    scale: float,
    rms_eps: float,
    window: int,
    has_scale: bool,
) -> Tensor:
    B, kv_heads, group_size, head_dim = q_rot.shape
    max_len = c_buf.shape[1]
    kv_dim = c_buf.shape[2]
    if kv_heads * head_dim != kv_dim:
        raise ValueError(f"kv_heads*head_dim ({kv_heads}*{head_dim}) != kv_dim ({kv_dim})")
    if norm_k_weight.shape != (head_dim,):
        raise ValueError(f"norm_k_weight shape {tuple(norm_k_weight.shape)} != ({head_dim},)")
    if rope_cos.shape[0] < max_len or rope_sin.shape[0] < max_len:
        raise ValueError(f"RoPE tables shorter than max_len={max_len}")
    if rope_cos.shape[1] != head_dim or rope_sin.shape[1] != head_dim:
        raise ValueError(f"RoPE head_dim mismatch: expected {head_dim}")
    if key_valid.shape != (B, max_len):
        raise ValueError(f"key_valid shape {tuple(key_valid.shape)} != ({B}, {max_len})")
    if cursor.numel() != 1:
        raise ValueError(f"cursor must be a 1-element tensor, got shape {tuple(cursor.shape)}")
    out = q_rot.new_empty((B, kv_heads, group_size, kv_dim))

    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed; cannot launch osrt::static_latent_decode")

    block_g = triton.next_power_of_2(max(group_size, 16))
    half_d = head_dim // 2
    block_n = 64

    q_c = q_rot.contiguous()
    nk_c = norm_k_weight.contiguous()
    cos_c = rope_cos.contiguous()
    sin_c = rope_sin.contiguous()
    kv_c = key_valid.contiguous()
    s_c = c_scale.contiguous()
    if has_scale:
        if s_c.ndim not in (2, 3) or s_c.shape[0] != B or s_c.shape[1] < max_len or (s_c.ndim == 3 and s_c.shape[2] != 1):
            raise ValueError(f"c_scale shape {tuple(s_c.shape)} incompatible with (B={B}, max_len={max_len})")
    stride_sb = s_c.stride(0) if has_scale else 0
    stride_sn = s_c.stride(1) if has_scale else 0

    # Split-K Flash-Decoding for small-batch long-context serving (B*kv_heads < 32);
    # single-pass zero-overhead grid for batched decode (e.g. RLVR B=32 -> 128 CTAs).
    eff_span = min(max_len, int(window)) if window > 0 else max_len
    use_splitk = (B * kv_heads < 32) and (eff_span >= 1024)
    if not use_splitk:
        grid = (B, kv_heads)
        _static_latent_decode_single_kernel[grid](
            q_c, c_buf, s_c, nk_c, cos_c, sin_c, cursor, kv_c, out,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            c_buf.stride(0), c_buf.stride(1), c_buf.stride(2),
            stride_sb, stride_sn,
            cos_c.stride(0), cos_c.stride(1),
            kv_c.stride(0), kv_c.stride(1),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            float(scale),
            float(rms_eps),
            MAX_LEN=max_len,
            GROUP_SIZE=group_size,
            BLOCK_G=block_g,
            HEAD_DIM=head_dim,
            HALF_D=half_d,
            KV_DIM=kv_dim,
            BLOCK_N=block_n,
            WINDOW=int(window),
            HAS_SCALE=bool(has_scale),
            num_warps=4,
            num_stages=2,
        )
        return out

    num_splits = 16 if eff_span >= 4096 else 8
    part_acc = torch.empty(
        (B, kv_heads, num_splits, group_size, kv_dim),
        device=q_c.device, dtype=torch.float32,
    )
    part_lse = torch.empty(
        (B, kv_heads, num_splits, group_size),
        device=q_c.device, dtype=torch.float32,
    )
    grid = (B, kv_heads, num_splits)
    _static_latent_decode_splitk_kernel[grid](
        q_c, c_buf, s_c, nk_c, cos_c, sin_c, cursor, kv_c, part_acc, part_lse,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        c_buf.stride(0), c_buf.stride(1), c_buf.stride(2),
        stride_sb, stride_sn,
        cos_c.stride(0), cos_c.stride(1),
        kv_c.stride(0), kv_c.stride(1),
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
        part_acc.stride(3), part_acc.stride(4),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), part_lse.stride(3),
        float(scale),
        float(rms_eps),
        MAX_LEN=max_len,
        GROUP_SIZE=group_size,
        BLOCK_G=block_g,
        HEAD_DIM=head_dim,
        HALF_D=half_d,
        KV_DIM=kv_dim,
        BLOCK_N=block_n,
        WINDOW=int(window),
        HAS_SCALE=bool(has_scale),
        NUM_SPLITS=num_splits,
        num_warps=4,
        num_stages=2,
    )
    return _combine_splitk_lse(part_acc, part_lse, q_c.dtype)


@_static_latent_decode_op.register_fake
def _static_latent_decode_fake(
    q_rot: Tensor,
    c_buf: Tensor,
    c_scale: Tensor,
    norm_k_weight: Tensor,
    rope_cos: Tensor,
    rope_sin: Tensor,
    cursor: Tensor,
    key_valid: Tensor,
    scale: float,
    rms_eps: float,
    window: int,
    has_scale: bool,
) -> Tensor:
    B, kv_heads, group_size, _ = q_rot.shape
    kv_dim = c_buf.shape[-1]
    return q_rot.new_empty((B, kv_heads, group_size, kv_dim))


def fused_static_latent_decode(
    q_rot: Tensor,
    c_buf: Tensor,
    c_scale: Tensor | None,
    norm_k_weight: Tensor,
    rope_cos: Tensor,
    rope_sin: Tensor,
    cursor: Tensor,
    key_valid: Tensor,
    *,
    scale: float,
    rms_eps: float,
    window: int | None = None,
) -> Tensor:
    """Compute attention-weighted latent sum `bar_c (B, kv_heads, group_size, kv_dim)`.

    Calls the `osrt::static_latent_decode` custom op so `torch.compile` and
    CUDA-graph capture see a single fused op with zero graph breaks.
    """
    has_scale = c_scale is not None
    scale_t = c_scale if c_scale is not None else q_rot.new_ones((1,), dtype=torch.float32)
    return _static_latent_decode_op(
        q_rot,
        c_buf,
        scale_t,
        norm_k_weight,
        rope_cos,
        rope_sin,
        cursor,
        key_valid,
        float(scale),
        float(rms_eps),
        int(window) if window is not None else 0,
        bool(has_scale),
    )
