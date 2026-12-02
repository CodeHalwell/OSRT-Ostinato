"""TurboQuant-style int4 quantization for the MLA KV-cache latent.

docs/ARCHITECTURE.md §13.3 / §14.1: at deployment the per-effective-layer K_DOWN
latent (the ONLY thing cached — V is recomputed from it) is compressed from
bf16 to int4 with a TurboQuant random-rotation + symmetric int4 quantizer. This
pairs with the MLA latent cache to hit the §13.3 deployment KV-cache size
targets (~9-18 MB at 4K context for the K-only baseline, ~2-5 MB with a
sliding window on top).

This is a STANDALONE deployment / RL-rollout utility. It is NOT wired into the
training forward (training keeps the full-precision latent) and is not enabled
in generate() by default — the model code is unchanged. A caller that wants a
quantized rollout cache quantizes each layer's latent with quantize_kv_latent()
and dequantizes it back with dequantize_kv_latent() before feeding it to the
attention math, e.g. in an offline rollout collector.

Why a random rotation (the "Turbo" in TurboQuant)
-------------------------------------------------
Symmetric int4 has only 15 usable levels; a single large-magnitude channel in a
block forces a big quantization step and wastes precision on the many small
channels (the classic outlier problem in low-bit KV quantization). A fixed
random ORTHOGONAL rotation applied before quantization mixes every channel into
every other, so a lone outlier is spread across the block and the per-block max
(which sets the step) drops toward the RMS rather than the peak. Because the
rotation is orthogonal it is exactly invertible: dequantize rotates back with
the transpose. We use a normalized Hadamard rotation when the block size is a
power of two and fall back to a seeded random orthogonal matrix (QR of a
Gaussian) otherwise. Both are currently materialized as a dense n×n block matrix
and applied by matmul (O(n²) per block — fine at the small block sizes used
here; a fast Walsh–Hadamard transform would make the power-of-two path
O(n log n) if larger blocks are ever needed). The matrix is rebuilt on demand
from a fixed seed rather than persisted, so encode and decode agree with no side
channel and nothing matrix-sized is stored.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# int4 symmetric range. We use the symmetric 15-level grid [-7, 7] (dropping
# the asymmetric -8 level) so that quantize(-x) == -quantize(x) exactly — the
# rotation produces zero-mean, near-symmetric blocks, and a symmetric grid
# avoids a half-step DC bias. Codes are stored in an int8 tensor (one int4
# value per byte); see pack_int4 / unpack_int4 for the optional 2-per-byte
# packing used when on-disk size actually matters.
INT4_QMAX = 7
NVFP4_MAX = 6.0
NVFP4_E4M3_MAX = 448.0
# IEEE / NVIDIA Blackwell FP4 E2M1 non-negative magnitude codebook (indices 0..7).
_NVFP4_MAG_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Exact round-to-nearest-even midpoint boundaries between consecutive E2M1 levels.
_NVFP4_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


# ── Random rotation (Hadamard-style, seeded & invertible) ───────────────────


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _hadamard_matrix(n: int, device, dtype) -> Tensor:
    """Dense normalized Sylvester-Hadamard matrix H_n (n a power of two).

    H is symmetric and orthogonal: H @ H.T == I. Normalizing by 1/sqrt(n)
    makes the transform norm-preserving. Built once per (n, device, dtype);
    n is the block size (<= a few hundred) so the n×n matrix is tiny.
    """
    assert _is_pow2(n), "Hadamard size must be a power of two"
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0,
        )
    return h / math.sqrt(n)


@functools.lru_cache(maxsize=32)
def _cached_rotation_cpu(dim: int, seed: int) -> Tensor:
    """CPU-side fixed orthogonal rotation matrix build."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if _is_pow2(dim):
        h = _hadamard_matrix(dim, device="cpu", dtype=torch.float32)
        signs = torch.randint(
            0, 2, (dim,), generator=gen, dtype=torch.float32,
        ) * 2.0 - 1.0  # ±1
        r = h * signs.view(1, -1)
    else:
        a = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
        q, _ = torch.linalg.qr(a)
        r = q
    return r


def make_rotation(dim: int, seed: int, device=None, dtype=torch.float32) -> Tensor:
    """Build a fixed, seeded orthogonal rotation matrix of shape (dim, dim).

    Power-of-two dim: a randomized Hadamard rotation — a normalized Sylvester
    Hadamard matrix with a random ±1 diagonal sign flip (the standard cheap
    random rotation; the signs are what randomize it so a fixed Hadamard
    doesn't align with the data axes). Otherwise: the Q factor of a QR
    decomposition of a seeded Gaussian, a general random orthogonal matrix.
    Either way the result R satisfies R @ R.T == I, so the inverse rotation is
    just R.T — dequantization needs no separately stored inverse.
    """
    r = _cached_rotation_cpu(dim, seed)
    return r.to(device=device, dtype=dtype)


# ── int4 pack / unpack (optional 2-values-per-byte storage) ─────────────────


def pack_int4(codes: Tensor) -> Tensor:
    """Pack an int8 tensor of int4 values (last dim even) into uint8, two
    nibbles per byte. Halves the on-disk/in-RAM footprint vs one-per-byte.
    Values are stored two's-complement in [-7, 7] mapped to nibbles [0, 15].
    """
    if codes.shape[-1] % 2 != 0:
        raise ValueError(
            f"pack_int4 needs an even last dim, got {codes.shape[-1]}"
        )
    nib = (codes.to(torch.int16) & 0x0F).to(torch.uint8)  # 4-bit two's complement
    low = nib[..., 0::2]
    high = nib[..., 1::2]
    return (low | (high << 4)).to(torch.uint8)


def unpack_int4(packed: Tensor, last_dim: int) -> Tensor:
    """Inverse of pack_int4. Returns an int8 tensor with signed values in
    [-7, 7] and last dim == last_dim."""
    low = (packed & 0x0F).to(torch.int8)
    high = ((packed >> 4) & 0x0F).to(torch.int8)
    # Sign-extend the 4-bit two's-complement nibble back to int8.
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    out = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], -1)
    return out[..., :last_dim]


# ── Quantized-latent container ──────────────────────────────────────────────


@dataclass
class QuantizedKV:
    """Round-trippable int4 representation of one cached latent tensor.

    codes  : int8, the int4 quantization codes in [-7, 7], same shape as the
             rotated input (one value per element; pack with pack_int4 for the
             2-per-byte on-disk form).
    scale  : float32 per-block step size, shape (..., n_blocks, 1).
    seed   : the rotation seed (so dequantize rebuilds the exact rotation).
    block_size : last-dim block length the per-block scale was computed over.
    orig_dim   : original last-dim size before any block padding.
    rotated    : whether a random rotation was applied (False = plain int4).
    """

    codes: Tensor
    scale: Tensor
    seed: int
    block_size: int
    orig_dim: int
    rotated: bool


# ── Public API ──────────────────────────────────────────────────────────────


def quantize_kv_latent(
    x: Tensor,
    block_size: int | None = None,
    seed: int = 0,
    rotate: bool = True,
) -> QuantizedKV:
    """Quantize a KV latent (..., kv_dim) to symmetric int4 with a TurboQuant
    random rotation.

    Steps:
      1. (optional) rotate the LAST dim by a fixed seeded orthogonal matrix,
         spreading outliers so the per-block max — and hence the int4 step —
         shrinks toward the block RMS.
      2. split the last dim into blocks of `block_size` (default: the whole
         last dim, i.e. per-tensor-row / per-token-per-layer), compute a
         symmetric per-block scale = max|.| / 7, and round to the int4 grid.

    Returns a QuantizedKV; pair with dequantize_kv_latent() to reconstruct.
    The rotation is applied per block (block_size must then match the rotation
    dim), so for a whole-row rotation leave block_size=None.
    """
    if x.dim() < 1:
        raise ValueError("quantize_kv_latent expects a tensor with a last dim")
    orig_dim = x.shape[-1]
    bs = orig_dim if block_size is None else block_size
    if orig_dim % bs != 0:
        raise ValueError(
            f"last dim {orig_dim} must be divisible by block_size {bs}"
        )

    work = x.float()
    if rotate:
        # Rotate each block by the same seeded R (block_size × block_size).
        r = make_rotation(bs, seed=seed, device=work.device, dtype=torch.float32)
        lead = work.shape[:-1]
        blocked = work.reshape(*lead, orig_dim // bs, bs)
        blocked = blocked @ r  # (..., n_blocks, bs) rotated along the last dim
        work = blocked
    else:
        work = work.reshape(*work.shape[:-1], orig_dim // bs, bs)

    # Symmetric per-block scale. clamp_min avoids a zero step for an all-zero
    # block (which would divide by zero); such a block quantizes to all zeros.
    amax = work.abs().amax(dim=-1, keepdim=True)
    scale = (amax / INT4_QMAX).clamp_min(1e-12)
    codes = torch.round(work / scale).clamp_(-INT4_QMAX, INT4_QMAX).to(torch.int8)

    return QuantizedKV(
        codes=codes,
        scale=scale,
        seed=seed,
        block_size=bs,
        orig_dim=orig_dim,
        rotated=rotate,
    )


def dequantize_kv_latent(q: QuantizedKV) -> Tensor:
    """Reconstruct the (..., kv_dim) latent from a QuantizedKV.

    Inverse of quantize_kv_latent: scale the int4 codes back up, then (if the
    encoder rotated) un-rotate with R.T — R is orthogonal so its transpose is
    its inverse and is rebuilt from the stored seed. Returns a float32 tensor
    of the original shape.
    """
    work = q.codes.float() * q.scale  # (..., n_blocks, block_size)
    if q.rotated:
        r = make_rotation(
            q.block_size, seed=q.seed, device=work.device, dtype=torch.float32,
        )
        work = work @ r.T  # un-rotate (R orthogonal ⇒ R^{-1} == R^T)
    lead = work.shape[:-2]
    x_hat = work.reshape(*lead, q.orig_dim)
    return x_hat


def kv_quant_rel_error(x: Tensor, q: QuantizedKV) -> float:
    """Mean relative reconstruction error ‖x - x_hat‖ / ‖x‖ (Frobenius), a
    convenience for tests / deployment calibration."""
    x_hat = dequantize_kv_latent(q)
    num = (x.float() - x_hat).norm().item()
    den = x.float().norm().clamp_min(1e-12).item()
    return num / den


# ── Track Q: Fake-Quant STE Weight QAT & Ternary/Int4 Packing ───────────────


def _group_pad(w: Tensor, group_size: int) -> tuple[Tensor, int]:
    """Reshape 2D weight `(out, in)` into `(out, n_groups, group_size)` with tail pad."""
    out_f, in_f = w.shape
    rem = in_f % group_size
    if rem != 0:
        pad = group_size - rem
        w = F.pad(w, (0, pad))
    return w.view(out_f, -1, group_size), in_f


def fake_quant_group_sym(
    w: Tensor,
    bits: int = 4,
    group_size: int = 64,
) -> Tensor:
    """Group-wise symmetric fake quantisation with Straight-Through Estimator."""
    if bits not in (4, 8):
        raise ValueError(f"fake_quant_group_sym supports bits=4 or 8, got {bits}")
    qmax = 7 if bits == 4 else 127
    wf = w.float()
    if bits == 8 and group_size <= 0:
        # Per-output-channel symmetric int8
        scale = (wf.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
        wq = (torch.round(wf / scale).clamp(-qmax, qmax) * scale).to(w.dtype)
        return w + (wq - w).detach()
    g, orig_in = _group_pad(wf, group_size)
    scale = (g.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
    gq = torch.round(g / scale).clamp(-qmax, qmax) * scale
    wq = gq.reshape(w.shape[0], -1)[:, :orig_in].to(w.dtype)
    return w + (wq - w).detach()


def fake_quant_ternary(w: Tensor, group_size: int = 64) -> Tensor:
    """BitNet b1.58 / Tequila per-group ternary `{-1, 0, +1}` fake quant (STE)."""
    wf = w.float()
    g, orig_in = _group_pad(wf, group_size)
    gamma = g.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    gq = torch.round(g / gamma).clamp(-1.0, 1.0) * gamma
    wq = gq.reshape(w.shape[0], -1)[:, :orig_in].to(w.dtype)
    return w + (wq - w).detach()


def _e2m1_encode_nibbles(x: Tensor) -> Tensor:
    """Quantise float32 tensor in `[-6, 6]` to 4-bit FP4 E2M1 nibbles (`0..15`).

    Bit 3 is sign (`1` for negative); bits 0..2 index `_NVFP4_MAG_VALUES`
    with round-to-nearest-even at midpoints (`0.25->0`, `0.75->1`, `1.25->1`,
    `1.75->2`, `2.5->2`, `3.5->4`, `5.0->4`).
    """
    neg = x < 0
    ax = x.abs().clamp_max(NVFP4_MAX)
    # Round-to-nearest-even: odd-index levels (0.5, 1.5, 3.0) take strict `>`
    # on their lower tie and `>=` on their upper tie so exact ties round to even.
    idx = torch.zeros_like(ax, dtype=torch.uint8)
    idx = idx + (ax > 0.25).to(torch.uint8)    # 0.0 <-> 0.5 (tie -> 0.0, idx 0 even)
    idx = idx + (ax >= 0.75).to(torch.uint8)   # 0.5 <-> 1.0 (tie -> 1.0, idx 2 even)
    idx = idx + (ax > 1.25).to(torch.uint8)    # 1.0 <-> 1.5 (tie -> 1.0, idx 2 even)
    idx = idx + (ax >= 1.75).to(torch.uint8)   # 1.5 <-> 2.0 (tie -> 2.0, idx 4 even)
    idx = idx + (ax > 2.5).to(torch.uint8)     # 2.0 <-> 3.0 (tie -> 2.0, idx 4 even)
    idx = idx + (ax >= 3.5).to(torch.uint8)    # 3.0 <-> 4.0 (tie -> 4.0, idx 6 even)
    idx = idx + (ax > 5.0).to(torch.uint8)     # 4.0 <-> 6.0 (tie -> 4.0, idx 6 even)
    return idx | (neg.to(torch.uint8) << 3)


def _e2m1_decode_nibbles(nibbles: Tensor) -> Tensor:
    """Decode `uint8` E2M1 nibbles (`0..15`) to float32 values in `[-6, 6]`."""
    lut = torch.tensor(
        _NVFP4_MAG_VALUES, device=nibbles.device, dtype=torch.float32,
    )
    mag = lut[(nibbles & 0x07).long()]
    sign = torch.where((nibbles & 0x08) != 0, -1.0, 1.0)
    return mag * sign


def pack_u4_nibbles(nibbles: Tensor) -> Tensor:
    """Pack unsigned 4-bit nibbles (`0..15`, even last dim) into `uint8`."""
    if nibbles.shape[-1] % 2 != 0:
        raise ValueError(
            f"pack_u4_nibbles needs an even last dim, got {nibbles.shape[-1]}"
        )
    n = nibbles.to(torch.uint8) & 0x0F
    return (n[..., 0::2] | (n[..., 1::2] << 4)).to(torch.uint8)


def unpack_u4_nibbles(packed: Tensor, last_dim: int) -> Tensor:
    """Inverse of `pack_u4_nibbles`. Returns `uint8` nibbles in `0..15`."""
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    out = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], -1)
    return out[..., :last_dim]


def fake_quant_nvfp4(w: Tensor, group_size: int = 16) -> Tensor:
    """Blackwell NVFP4 fake quantisation (`E2M1` + 16-elem `E4M3` micro-block
    scales + fp32 tensor scale) with Straight-Through Estimator."""
    wf = w.float()
    g, orig_in = _group_pad(wf, group_size)
    global_amax = wf.abs().amax().clamp_min(1e-12)
    s_global = global_amax / (NVFP4_MAX * NVFP4_E4M3_MAX)
    block_amax = g.abs().amax(dim=-1, keepdim=True)
    s_block_raw = (block_amax / NVFP4_MAX) / s_global
    s_block_fp8 = s_block_raw.clamp(0.0, NVFP4_E4M3_MAX).to(torch.float8_e4m3fn)
    eff_scale = (s_block_fp8.float() * s_global).clamp_min(1e-12)
    nibbles = _e2m1_encode_nibbles(g / eff_scale)
    gq = _e2m1_decode_nibbles(nibbles) * eff_scale
    wq = gq.reshape(w.shape[0], -1)[:, :orig_in].to(w.dtype)
    return w + (wq - w).detach()


def pack_ternary_2bit(codes: Tensor) -> Tensor:
    """Pack ternary `int8` codes in `{-1, 0, +1}` into `uint8` (4 values/byte)."""
    last = codes.shape[-1]
    rem = last % 4
    if rem != 0:
        codes = F.pad(codes, (0, 4 - rem), value=0)
    mapped = (codes.to(torch.int16) + 1).clamp(0, 2).to(torch.uint8)
    b0 = mapped[..., 0::4]
    b1 = mapped[..., 1::4]
    b2 = mapped[..., 2::4]
    b3 = mapped[..., 3::4]
    return (b0 | (b1 << 2) | (b2 << 4) | (b3 << 6)).to(torch.uint8)


def unpack_ternary_2bit(packed: Tensor, last_dim: int) -> Tensor:
    """Inverse of `pack_ternary_2bit`. Returns `int8` values in `{-1, 0, +1}`."""
    b0 = (packed & 0x03).to(torch.int8) - 1
    b1 = ((packed >> 2) & 0x03).to(torch.int8) - 1
    b2 = ((packed >> 4) & 0x03).to(torch.int8) - 1
    b3 = ((packed >> 6) & 0x03).to(torch.int8) - 1
    out = torch.stack([b0, b1, b2, b3], dim=-1).reshape(*packed.shape[:-1], -1)
    return out[..., :last_dim]


def quantize_weight_tensor(
    w: Tensor,
    scheme: str,
    group_size: int = 64,
) -> dict[str, Tensor | int | str]:
    """Quantise and pack a 2D weight tensor for deployment export."""
    wf = w.detach().float().cpu()
    out_f, in_f = wf.shape
    if scheme == "int8_ch":
        scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        codes = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
        return {
            "scheme": scheme,
            "data": codes,
            "scale": scale.squeeze(-1).to(torch.float16),
            "shape": (out_f, in_f),
            "group_size": 0,
        }
    if scheme == "int4_g64":
        g, _ = _group_pad(wf, group_size)
        scale = (g.abs().amax(dim=-1, keepdim=True) / INT4_QMAX).clamp_min(1e-8)
        codes = torch.round(g / scale).clamp(-INT4_QMAX, INT4_QMAX).to(torch.int8)
        packed = pack_int4(codes.reshape(out_f, -1))
        return {
            "scheme": scheme,
            "data": packed,
            "scale": scale.squeeze(-1).to(torch.float16),
            "shape": (out_f, in_f),
            "group_size": group_size,
        }
    if scheme == "ternary_g64":
        g, _ = _group_pad(wf, group_size)
        gamma = g.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        codes = torch.round(g / gamma).clamp(-1, 1).to(torch.int8)
        packed = pack_ternary_2bit(codes.reshape(out_f, -1))
        return {
            "scheme": scheme,
            "data": packed,
            "scale": gamma.squeeze(-1).to(torch.float16),
            "shape": (out_f, in_f),
            "group_size": group_size,
        }
    if scheme == "nvfp4_g16":
        gs = 16
        g, _ = _group_pad(wf, gs)
        global_amax = wf.abs().amax().clamp_min(1e-12)
        s_global = global_amax / (NVFP4_MAX * NVFP4_E4M3_MAX)
        block_amax = g.abs().amax(dim=-1, keepdim=True)
        s_block_fp8 = (
            ((block_amax / NVFP4_MAX) / s_global)
            .clamp(0.0, NVFP4_E4M3_MAX)
            .to(torch.float8_e4m3fn)
        )
        eff_scale = (s_block_fp8.float() * s_global).clamp_min(1e-12)
        nibbles = _e2m1_encode_nibbles(g / eff_scale)
        packed = pack_u4_nibbles(nibbles.reshape(out_f, -1))
        return {
            "scheme": scheme,
            "data": packed,
            "scale": s_block_fp8.squeeze(-1),
            "tensor_scale": s_global.reshape(1).to(torch.float32),
            "shape": (out_f, in_f),
            "group_size": gs,
        }
    raise ValueError(f"Unknown quantisation scheme: {scheme!r}")


def dequantize_weight_tensor(entry: dict[str, Any]) -> Tensor:
    """Reconstruct float32 2D weight from `quantize_weight_tensor` output."""
    scheme = str(entry["scheme"])
    out_f, in_f = entry["shape"]
    scale = entry["scale"].float()
    if scheme == "int8_ch":
        return entry["data"].float() * scale.unsqueeze(-1)
    gs = int(entry["group_size"])
    padded_in = ((in_f + gs - 1) // gs) * gs
    if scheme == "nvfp4_g16":
        nibbles = unpack_u4_nibbles(entry["data"], padded_in)
        vals = _e2m1_decode_nibbles(nibbles)
        t_scale = entry["tensor_scale"].float().reshape(1, 1, 1)
        g = vals.view(out_f, -1, gs) * (scale.unsqueeze(-1) * t_scale)
        return g.reshape(out_f, padded_in)[:, :in_f]
    if scheme == "int4_g64":
        codes = unpack_int4(entry["data"], padded_in).float()
    elif scheme == "ternary_g64":
        codes = unpack_ternary_2bit(entry["data"], padded_in).float()
    else:
        raise ValueError(f"Unknown quantisation scheme: {scheme!r}")
    g = codes.view(out_f, -1, gs) * scale.unsqueeze(-1)
    return g.reshape(out_f, padded_in)[:, :in_f]


class QATLinear(nn.Module):
    """Drop-in STE fake-quantisation wrapper around `nn.Linear`.

    Exposes `.weight`, `.bias`, and `.effective_weight()` so BOTH eager
    `nn.Linear` calls AND OSRT's grouped-GEMM `_effective_weight` dispatch
    consume the exact STE-quantised weight matrix during QAT-KD training.
    """

    def __init__(
        self,
        linear: nn.Linear,
        scheme: str,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.scheme = scheme
        self.group_size = group_size

    def effective_weight(self) -> Tensor:
        if self.scheme == "int8_ch":
            return fake_quant_group_sym(self.weight, bits=8, group_size=0)
        if self.scheme == "int4_g64":
            return fake_quant_group_sym(self.weight, bits=4, group_size=self.group_size)
        if self.scheme == "ternary_g64":
            return fake_quant_ternary(self.weight, group_size=self.group_size)
        if self.scheme == "nvfp4_g16":
            return fake_quant_nvfp4(self.weight, group_size=16)
        return self.weight

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.effective_weight(), self.bias)


def qat_scheme_for_module(name: str, mode: str) -> str | None:
    """Mixed-precision Track Q policy for OSRT-Ostinato v7.

    Routers (`*.moe.router`) and norms ALWAYS stay unquantised (`None`).
      - `mode="q4"`: routed experts -> `int4_g64`; attention + shared expert -> `int8_ch`.
      - `mode="q2"`: routed experts -> `ternary_g64`; attention + shared expert -> `int4_g64`.
      - `mode="nvfp4"`: routed experts + attention + shared expert -> `nvfp4_g16`
        (Blackwell E2M1 + 16-elem E4M3 micro-block scales + fp32 tensor scale).
    """
    if mode not in ("q4", "q2", "nvfp4"):
        raise ValueError(f"mode must be 'q4', 'q2', or 'nvfp4', got {mode!r}")
    if name.endswith(".router") or "mtp_heads" in name:
        return None
    is_routed_expert = ".moe.experts." in name
    is_sensitive = any(
        k in name
        for k in (".q_proj", ".kv_down", ".v_from_k", ".out_proj", ".shared_expert.")
    )
    if mode == "nvfp4":
        if is_routed_expert or is_sensitive:
            return "nvfp4_g16"
        return None
    if mode == "q4":
        if is_routed_expert:
            return "int4_g64"
        if is_sensitive:
            return "int8_ch"
        return None
    if is_routed_expert:
        return "ternary_g64"
    if is_sensitive:
        return "int4_g64"
    return None


def attach_qat_wrappers(
    model: nn.Module,
    mode: str = "q4",
    group_size: int = 64,
) -> dict[str, int]:
    """Replace eligible `nn.Linear` layers in-place with `QATLinear` wrappers."""
    counts: dict[str, int] = {}
    targets: list[tuple[nn.Module, str, nn.Linear, str]] = []
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        scheme = qat_scheme_for_module(full_name, mode)
        if scheme is None:
            continue
        parts = full_name.rsplit(".", 1)
        parent = model.get_submodule(parts[0]) if len(parts) == 2 else model
        attr = parts[-1]
        targets.append((parent, attr, mod, scheme))

    for parent, attr, lin, scheme in targets:
        setattr(parent, attr, QATLinear(lin, scheme=scheme, group_size=group_size))
        counts[scheme] = counts.get(scheme, 0) + 1
    return counts
