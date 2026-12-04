"""OSRT — Mixtral-style MoE without dense FFN.

Architecture changes from v4:
  - Dense FFN removed. Shared expert (hidden=4096) replaces it.
  - 8 routed experts × hidden=2048 (was 11 × 1024).
  - Top-2 softmax routing (Mixtral-style), renormalised gates.
  - Switch balance loss: num_experts * sum(f_i * p_i).
    NO importance loss (it enforced uniformity and killed v4's router).
    Uses a DeepSeek-style balance-bias controller plus annealed Gumbel top-k
    noise to keep experts alive while the router learns token preferences.
  - Capacity factor 2.0, tokens exceeding capacity skip that expert's branch.
  - Orthogonal per-expert initialisation breaks symmetry at step 0.

Kept from v4:
  - Recursive weight sharing (3 physical blocks × 6 loops).
  - Per-pass low-rank adapters (residual, not LoRA).
  - Causal attention with RoPE.
  - KV cache.
  - Loop embeddings for per-loop routing preferences.
  - HuggingFace PreTrainedModel compatibility.

Parameter counts are deliberately not stated here: `scripts/compute_budget.py`
instantiates the real model on a meta device and is the only trusted source
(CLAUDE.md). The committed v7 shape is `osrt.presets.OSRT_V7`.
"""

import math
import random
from contextlib import contextmanager
from typing import NamedTuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as gradient_checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from osrt.config import OSRTConfig
from osrt.fused_ce import fused_linear_cross_entropy
from osrt.triton_latent_attn import (
    can_use_triton_latent_decode,
    fused_static_latent_decode,
)

# ── RoPE ────────────────────────────────────────────────────────────────


def yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    """YaRN attention logit temperature factor (Peng et al., 2023 §3.2)."""
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_find_correction_dim(
    num_rotations: float, dim: int, base: float, max_pos: int,
) -> float:
    return (
        dim * math.log(max_pos / (num_rotations * 2.0 * math.pi))
    ) / (2.0 * math.log(base))


def _yarn_find_correction_range(
    low_rot: float, high_rot: float, dim: int, base: float, max_pos: int,
) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_pos))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_pos))
    return max(low, 0), min(high, dim // 2 - 1)


def compute_rope_freqs(
    seq_len: int,
    dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
    scaling: dict | None = None,
    attn_mscale: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Pre-compute RoPE cos/sin tensors. Shape: (1, seq_len, 1, dim).

    Supports:
      - `scaling=None`: standard RoPE / ABF with base `theta`.
      - `scaling={"type": "ntk", "factor": s}`: NTK-aware base scaling.
      - `scaling={"type": "linear", "factor": s}`: linear position interpolation.
      - `scaling={"type": "yarn", "factor": s, ...}`: YaRN NTK-by-parts frequency
        ramp + automatic `mscale` attention temperature scaling.
    """
    if dim % 2 != 0:
        raise ValueError(f"RoPE requires even dimension, got dim={dim}")

    pair_idx = torch.arange(0, dim // 2, dtype=torch.float32, device=device)
    effective_theta = float(theta)
    inv_freq: Tensor | None = None
    scale_mscale = 1.0

    if scaling is not None:
        stype = str(
            scaling.get("type") or scaling.get("rope_type") or ""
        ).lower()
        factor = float(scaling.get("factor", 1.0))
        if stype == "ntk" and factor > 1.0:
            effective_theta = effective_theta * (factor ** (dim / (dim - 2)))
        elif stype == "linear" and factor > 1.0:
            inv_freq = (
                1.0 / (effective_theta ** (2.0 * pair_idx / dim))
            ) / factor
        elif stype == "yarn" and factor > 1.0:
            orig_ctx = int(scaling.get("original_max_position_embeddings", 8192))
            beta_fast = float(scaling.get("beta_fast", 32.0))
            beta_slow = float(scaling.get("beta_slow", 1.0))
            inv_freq_extrap = 1.0 / (effective_theta ** (2.0 * pair_idx / dim))
            inv_freq_interp = inv_freq_extrap / factor
            low, high = _yarn_find_correction_range(
                beta_fast, beta_slow, dim, effective_theta, orig_ctx,
            )
            span = max(float(high - low), 1e-3)
            ramp = ((pair_idx - float(low)) / span).clamp(0.0, 1.0)
            inv_freq = inv_freq_interp * ramp + inv_freq_extrap * (1.0 - ramp)
            if "attention_factor" in scaling and scaling["attention_factor"] is not None:
                scale_mscale = float(scaling["attention_factor"])
            else:
                scale_mscale = yarn_get_mscale(
                    factor, float(scaling.get("mscale", 1.0)),
                )

    if inv_freq is None:
        inv_freq = 1.0 / (effective_theta ** (2.0 * pair_idx / dim))

    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    total_mscale = scale_mscale * float(attn_mscale)
    if total_mscale != 1.0:
        cos = cos * total_mscale
        sin = sin * total_mscale
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)
    return cos, sin


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # RoPE buffers are stored in fp32 for stable precompute, but attention runs
    # under bf16 autocast. Cast here so q/k do not get promoted back to fp32.
    if cos.dtype != x.dtype or cos.device != x.device:
        cos = cos.to(device=x.device, dtype=x.dtype)
    if sin.dtype != x.dtype or sin.device != x.device:
        sin = sin.to(device=x.device, dtype=x.dtype)
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    x_rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + x_rot * sin


# ── Expert FFN ──────────────────────────────────────────────────────────


def _glu_combine(
    gate: Tensor,
    up: Tensor,
    *,
    clamp: float | None,
    situ: bool,
    b_gate: float,
    b_up: float,
) -> Tensor:
    """Combine the gate and up branches of a (Swi)GLU expert.

    Shared by the eager `ExpertFFN.forward` and the grouped-GEMM path so the
    two stay bit-identical.

    Default (`situ=False`): SwiGLU — `F.silu(gate) * up` — with the optional
    hard `clamp` on the pre-activations. Unchanged from the original path.

    `situ=True`: SiTU-GLU (Kimi K3 §2.3.2). Smoothly caps the linear factor of
    the Swish gate and the up branch:

        gate' = b_gate * tanh(gate / b_gate) * sigmoid(gate)   # capped Swish
        up'   = b_up   * tanh(up   / b_up)
        out   = gate' * up'                                    # |out| <= b_gate*b_up

    It matches SwiGLU to first order near the origin, bounds large activations,
    and — unlike the hard clamp — keeps nonzero gradients past the cap. Adds no
    parameters, so it REPLACES the hard clamp rather than stacking with it.
    """
    if situ:
        gate = b_gate * torch.tanh(gate / b_gate) * torch.sigmoid(gate)
        up = b_up * torch.tanh(up / b_up)
        return gate * up
    if clamp is not None:
        gate = gate.clamp(max=clamp)
        up = up.clamp(min=-clamp, max=clamp)
    return F.silu(gate) * up


def _effective_weight(lin: nn.Module) -> Tensor:
    """The (out, in) weight a linear layer applies, adapters included.

    The grouped-GEMM and bmm dispatch paths stack the routed experts' weight
    TENSORS instead of calling the modules, so anything a wrapper adds in its
    forward is bypassed. `osrt.hra.HRALinear` (the post-training adapter)
    exposes `.weight` as the frozen base weight plus `adapter_a @ adapter_b`
    in its forward — under the grouped path its adapters were silently dead
    (no gradient, no effect on the output; verified 2026-09-29). Fold the
    adapter into the stacked weight instead: W + scale * (A @ B)^T, which is
    differentiable in A and B, so injected experts train under every path.
    """
    eff_fn = getattr(lin, "effective_weight", None)
    if callable(eff_fn):
        return eff_fn()
    w = lin.weight
    a = getattr(lin, "adapter_a", None)
    if a is not None:
        w = w + lin.scale * (a @ lin.adapter_b).t()
    return w


# Quantile-Balancing score range. Brackets both router-score conventions
# (sqrt(softplus) affinity >= 0, and raw logits). Bin COUNT is configurable
# via config.router_qb_histogram_bins.
QB_LO = -8.0
QB_HI = 8.0


class ExpertFFN(nn.Module):
    """SwiGLU / SiTU-GLU feed-forward. Used for both shared and routed experts."""

    def __init__(
        self,
        dim: int,
        hidden: int,
        clamp: float | None = None,
        *,
        situ: bool = False,
        situ_beta_gate: float = 4.0,
        situ_beta_up: float = 25.0,
    ) -> None:
        super().__init__()
        hidden = 64 * ((hidden + 63) // 64)  # TC-align
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)
        # Optional SwiGLU stability clamp (docs/ARCHITECTURE.md §7.8): bound the
        # gate (max) and up (both sides) pre-activations so a single extreme
        # activation can't blow up the product. None → no clamp (no-op for a
        # healthy model; the bound just caps tails).
        self.clamp = clamp
        # SiTU-GLU (Kimi K3 §2.3.2): param-free smooth cap; when on it replaces
        # SwiGLU + the hard clamp. See `_glu_combine`.
        self.situ = situ
        self.situ_beta_gate = situ_beta_gate
        self.situ_beta_up = situ_beta_up

    def forward(self, x: Tensor) -> Tensor:
        gate = self.w_gate(x)
        up = self.w_up(x)
        return self.w_down(_glu_combine(
            gate, up, clamp=self.clamp, situ=self.situ,
            b_gate=self.situ_beta_gate, b_up=self.situ_beta_up,
        ))


def orthogonal_expert_init(expert: ExpertFFN, seed: int, gain: float = 1.0) -> None:
    """Initialise an expert's projections with orthogonal columns.

    Ensures experts start in different feature subspaces so gradients
    push them in distinct directions. Uses QR decomposition of a random
    matrix (deterministic given seed).

    w_gate, w_up: (hidden, dim) — columns span a subspace of R^hidden
    w_down: (dim, hidden) — rows span a subspace of R^dim

    `gain` scales the resulting matrix to match standard init variance
    (roughly 1/sqrt(fan_in) for nn.Linear).
    """
    gen = torch.Generator(device=expert.w_gate.weight.device)
    gen.manual_seed(seed)
    with torch.no_grad():
        for lin in (expert.w_gate, expert.w_up, expert.w_down):
            w = lin.weight  # (out, in)
            rows, cols = w.shape
            # Generate random matrix with same dtype/device
            rand = torch.randn(
                max(rows, cols), min(rows, cols),
                generator=gen, device=w.device, dtype=w.dtype,
            )
            q, _ = torch.linalg.qr(rand)
            # q is orthonormal along its shorter axis. After slicing:
            #   rows >= cols (fat): q has orthonormal columns; element
            #     std = 1/sqrt(rows), NOT 1/sqrt(cols). This was the
            #     previous bug — for w_gate/w_up (hidden > dim) the
            #     weights came out ~13% under the claimed fan_in std.
            #   rows <  cols (tall, w_down): q has orthonormal rows
            #     after transpose; element std = 1/sqrt(cols) already.
            q = q[:rows, :cols] if rows >= cols else q[:cols, :rows].T
            # Target: std = gain / sqrt(fan_in) where fan_in = cols.
            # q's native element std is 1/sqrt(max(rows, cols)), so
            # rescale by sqrt(max(rows, cols) / cols) * gain.
            scale = gain * math.sqrt(max(rows, cols) / cols)
            w.copy_(q * scale)


# ── MoE Layer (Switch-style) ────────────────────────────────────────────


def _ref_grouped_mm(a: Tensor, b: Tensor, offs: Tensor) -> Tensor:
    """Reference (CPU-safe) grouped matmul matching torch._grouped_mm.

    a:    (M, K) tokens already sorted into contiguous per-expert spans.
    b:    (G, K, N) per-expert weight matrices.
    offs: (G,) int cumulative END offsets into M (offs[-1] == M); expert g is
          rows [prev:offs[g]] @ b[g].
    Returns (M, N).

    torch._grouped_mm's CUDA kernel is the production path (fused, no graph
    break). Its CPU *backward* is broken in torch 2.10, so this loop-of-matmuls
    is used on CPU (forward+backward both correct) and as the parity oracle for
    the kernel. The Python loop over G groups graph-breaks under compile — fine,
    it only ever runs on CPU/tests; CUDA uses the fused kernel.
    """
    outs = []
    lo = 0
    offs_list = offs.tolist()
    for g, hi in enumerate(offs_list):
        if hi > lo:
            outs.append(a[lo:hi] @ b[g])
            lo = hi
    if not outs:
        return a.new_empty((0, b.shape[2]))
    return torch.cat(outs, dim=0)


class MoELayer(nn.Module):
    """Mixtral-style MoE: top-k (default 2) softmax routing, capacity-limited.

    Key differences from v4's MoELayer:
      - Switch balance loss: N * sum(f_i * p_i) — minimises at uniform without
        enforcing it on router probs.
      - No importance/z loss and no soft warmup/blend — sparse routing from
        step 0.
      - Optional persistent balance bias directly controls expert load.
      - Optional training-only Gumbel top-k noise, annealed by the trainer.
      - Dropped tokens (exceeded per-expert capacity) skip that expert's branch
        for this batch.
      - Orthogonal expert init (per-expert QR decomposition).
      - Top-k gates are renormalised so they sum to 1 — router decisions
        don't down-weight the MoE output just because k > 1.
    """

    def __init__(
        self, config: OSRTConfig, moe_seed: int = 0, block_idx: int = 0,
    ) -> None:
        super().__init__()
        self.dim = config.dim
        self.num_routed = config.num_routed_experts
        self.top_k = config.top_k_experts
        # B4: grouped-GEMM dispatch (vs the per-expert .nonzero() loop).
        self.grouped_gemm = getattr(config, "moe_grouped_gemm", False)
        self.expert_hidden = config.expert_hidden
        # Per-expert capacity cap. Only the per-expert .nonzero() loop applies
        # it; the grouped-GEMM path (the v7 preset) is dropless by construction
        # and ignores it, so `drop_rate` telemetry is identically 0 there.
        self.capacity_factor = config.router_capacity_factor
        self.num_loops = config.recursive_loops
        # DeepSeek-V3 semantics by default: the balance bias (and Gumbel noise)
        # steer top-k SELECTION; gating weights come from the pre-bias affinity.
        self.bias_in_gates = getattr(config, "router_bias_in_gates", False)
        # Save seed for deferred orthogonal init (applied after post_init).
        self._moe_seed = moe_seed
        self._orthogonal_init_requested = config.expert_orthogonal_init
        # Hash routing (docs/ARCHITECTURE.md §7.5): this physical block uses
        # deterministic top-1 hash routing instead of the learned router iff
        # block_idx < hash_routing_blocks. Hard switch, decided at construction.
        self.block_idx = block_idx
        self.use_hash_routing = block_idx < config.hash_routing_blocks

        # Shared expert: always active, larger hidden than routed experts.
        # Replaces v4's parallel dense FFN.
        clamp = getattr(config, "swiglu_clamp", None)
        situ_kw = {
            "situ": getattr(config, "situ_glu", False),
            "situ_beta_gate": getattr(config, "situ_beta_gate", 4.0),
            "situ_beta_up": getattr(config, "situ_beta_up", 25.0),
        }
        self.shared_expert = ExpertFFN(
            config.dim, config.shared_expert_hidden, clamp=clamp, **situ_kw,
        )

        # Routed experts
        self.experts = nn.ModuleList([
            ExpertFFN(config.dim, config.expert_hidden, clamp=clamp, **situ_kw)
            for _ in range(self.num_routed)
        ])

        # Router: projects (hidden + loop_emb) → num_routed logits
        self.loop_embeddings = nn.Embedding(config.recursive_loops, config.dim)
        self.loop_embeddings._osrt_init_std = config.loop_embedding_init_std
        self.router = nn.Linear(config.dim, self.num_routed, bias=False)
        # Affinity transform: "softmax" (historical) or "sqrt_softplus"
        # (DeepSeek-V4). See forward() for how each maps logits -> routing.
        self.router_affinity = config.router_affinity
        self.register_buffer(
            "gumbel_tau",
            torch.tensor(config.router_gumbel_tau_init, dtype=torch.float32),
        )

        # Per-loop, per-expert additive load-balancing bias. This is part of
        # the routing mechanism, not an optimizer parameter: it is applied in
        # train/eval selection and saved in checkpoints, then updated once per
        # optimizer step by the training loop via apply_balance_update().
        #
        # Capacity is enforced per MoE call, so loop-specific load imbalance
        # must be corrected per loop. A single block-level bias can look
        # balanced in aggregate while individual loop calls overflow.
        self.balance_mode = config.router_balance_mode
        self.bias_enabled = config.router_balance_bias_enabled
        self.bias_update_rate = config.router_balance_bias_update_rate
        self.bias_ema_rate = config.router_balance_bias_ema_rate
        self.bias_max = config.router_balance_bias_max
        self.register_buffer(
            "router_balance_bias",
            torch.zeros(self.num_loops, self.num_routed, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "balance_count_accum",
            torch.zeros(self.num_loops, self.num_routed, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "balance_total_accum",
            torch.zeros(self.num_loops, dtype=torch.float32),
            persistent=False,
        )
        # ── Quantile Balancing (Kimi K3) ────────────────────────────────
        # Histogram of the PRE-BIAS router score per (loop, expert). The
        # update sets each expert's bias from the score quantile matching its
        # target load, so every expert ends up with the same share of its own
        # distribution above the selection threshold. Deterministic: no update
        # rate, no EMA, no clamp target to tune. QB_LO/HI bracket both score
        # conventions (sqrt(softplus) affinity >= 0, and raw logits).
        self.qb_bins = config.router_qb_histogram_bins
        self.qb_lo, self.qb_hi = QB_LO, QB_HI
        self.register_buffer(
            "qb_hist",
            torch.zeros(self.num_loops, self.num_routed, self.qb_bins,
                        dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "qb_token_count",
            torch.zeros(self.num_loops, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "expert_ema_fraction",
            torch.full(
                (self.num_loops, self.num_routed),
                1.0 / self.num_routed,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_balance_accum_scale",
            torch.ones((), dtype=torch.float32),
            persistent=False,
        )
        self._balance_accum_enabled: bool = True

        # When False, MoELayer.forward skips the ~21 .item()/.tolist()
        # calls in the telemetry block (one per stat × multiple stats).
        # On CUDA each .item() forces synchronisation; with 18 effective
        # MoE applications per forward this adds up. The training loop
        # flips this off on non-logging steps via
        # OSRTForCausalLM.set_moe_telemetry(False). Default True so
        # downstream consumers (monitoring, test_monitoring)
        # keep working without explicit opt-in.
        self.telemetry_enabled: bool = True

        # NOTE: orthogonal expert init is NOT applied here because HF's
        # post_init() walks the module tree and calls _init_weights on every
        # nn.Linear, which would stomp the orthogonal weights. Apply via
        # apply_orthogonal_init() after post_init() has finished.

        # Per-layer losses (set during forward, read by wrapper).
        # balance_loss   — Switch global imbalance, scaled by aux coeff.
        # z_loss         — (logsumexp router_logits)^2; bounds magnitude.
        # seq_balance_loss — Per-sequence Switch; opt-in long-context safety.
        self.balance_loss: Tensor | None = None
        self.z_loss: Tensor | None = None
        self.seq_balance_loss: Tensor | None = None

        # Telemetry — plain Python lists, zero cost.
        # per_token_entropy: mean_token entropy of softmax (real sharpness signal).
        # marginal_entropy: entropy of batch-mean p vector (balance proxy).
        # assignment_entropy: entropy of hard-assignment fractions f.
        # raw_max_prob: mean top-1 softmax prob BEFORE renormalisation (router
        #   confidence — uniform 1/E means no opinion, >1/E means preferences).
        # top_margin: mean (p_rank0 - p_rank1) (confidence gap).
        # drop_rate: fraction of (token, rank) pairs dropped by capacity cap.
        self.last_per_token_entropy: list[float] = [0.0] * config.recursive_loops
        self.last_marginal_entropy: list[float] = [0.0] * config.recursive_loops
        self.last_assignment_entropy: list[float] = [0.0] * config.recursive_loops
        self.last_clean_per_token_entropy: list[float] = [
            0.0
        ] * config.recursive_loops
        self.last_clean_marginal_entropy: list[float] = [
            0.0
        ] * config.recursive_loops
        self.last_clean_assignment_entropy: list[float] = [
            0.0
        ] * config.recursive_loops
        self.last_expert_fraction: list[list[float]] = [
            [0.0] * self.num_routed for _ in range(config.recursive_loops)
        ]
        self.last_clean_expert_fraction: list[list[float]] = [
            [0.0] * self.num_routed for _ in range(config.recursive_loops)
        ]
        self.last_drop_rate: list[float] = [0.0] * config.recursive_loops
        self.last_raw_max_prob: list[float] = [0.0] * config.recursive_loops
        self.last_top_margin: list[float] = [0.0] * config.recursive_loops
        self.last_prebias_per_token_entropy: list[float] = [
            0.0
        ] * config.recursive_loops
        self.last_prebias_marginal_entropy: list[float] = [
            0.0
        ] * config.recursive_loops
        self.last_prebias_assignment_entropy: list[float] = [
            0.0
        ] * config.recursive_loops
        self.last_prebias_expert_fraction: list[list[float]] = [
            [0.0] * self.num_routed for _ in range(config.recursive_loops)
        ]
        self.last_prebias_raw_max_prob: list[float] = [
            0.0
        ] * config.recursive_loops
        self.last_prebias_top_margin: list[float] = [
            0.0
        ] * config.recursive_loops
        self.last_clean_raw_max_prob: list[float] = [0.0] * config.recursive_loops
        self.last_clean_top_margin: list[float] = [0.0] * config.recursive_loops

    def apply_orthogonal_init(self) -> None:
        """Apply orthogonal per-expert init. MUST be called after HF post_init()."""
        if not self._orthogonal_init_requested:
            return
        # Skip on the meta device: HF from_pretrained builds the skeleton on
        # meta (torch.Generator(device=meta) would raise), then loads the real
        # weights — which overwrite this init anyway. Only fresh construction on
        # a real device needs the orthogonal init.
        if self.experts[0].w_gate.weight.is_meta:
            return
        # nn.ModuleList iterates as Module (generic); we know ours contains
        # ExpertFFN instances because we just constructed them.
        for ei, expert in enumerate(self.experts):
            assert isinstance(expert, ExpertFFN)
            orthogonal_expert_init(
                expert, seed=self._moe_seed * 1000 + ei, gain=1.0,
            )

    @property
    def balance_accum_enabled(self) -> bool:
        return self._balance_accum_enabled

    @balance_accum_enabled.setter
    def balance_accum_enabled(self, value: bool) -> None:
        self._balance_accum_enabled = bool(value)
        if not self._balance_accum_scale.is_meta:
            self._balance_accum_scale.fill_(1.0 if value else 0.0)

    @torch.no_grad()
    def _accumulate_balance_counts(
        self, top_idx: Tensor, loop_idx: int, score: Tensor | None = None,
    ) -> None:
        """Accumulate load statistics for the bias controller.

        `score` is the PRE-BIAS per-expert router score (N, E) and is required
        only by Quantile Balancing, which needs the distribution rather than
        just the realised counts.

        Scaled by the 0-D `_balance_accum_scale` buffer (1.0 in forward, 0.0
        during gradient-checkpoint recomputation or when disabled) instead of a
        Python `if self.balance_accum_enabled:` guard so Dynamo compiles ONE
        shared graph for both forward and checkpoint recompute (zero backward
        recompilations and zero CheckpointError risk under `recompile_limit`).
        """
        if not self.bias_enabled:
            return
        scale = self._balance_accum_scale
        flat = top_idx.reshape(-1)
        # scatter_add, not bincount: bincount's data-dependent output shape
        # was why this method sat behind torch._dynamo.disable, which broke
        # the compiled graph at every MoE layer (18x per micro-batch; profiled
        # 2026-11-02 at half the step's GPU time in eager glue).
        acc_dtype = self.balance_count_accum.dtype
        counts = torch.zeros(
            self.num_routed, dtype=acc_dtype, device=flat.device,
        ).scatter_add_(0, flat, torch.ones_like(flat, dtype=acc_dtype))
        s_acc = scale.to(dtype=acc_dtype)
        self.balance_count_accum[loop_idx].add_(counts * s_acc)
        self.balance_total_accum[loop_idx].add_(counts.sum() * s_acc)

        if self.balance_mode == "quantile" and score is not None:
            width = (self.qb_hi - self.qb_lo) / self.qb_bins
            idx = ((score.detach().float() - self.qb_lo) / width).long()
            idx = idx.clamp_(0, self.qb_bins - 1).t()          # (E, N)
            qb_dtype = self.qb_hist.dtype
            self.qb_hist[loop_idx].scatter_add_(
                1, idx, torch.ones_like(idx, dtype=qb_dtype) * scale.to(dtype=qb_dtype),
            )
            self.qb_token_count[loop_idx].add_(
                scale.to(dtype=self.qb_token_count.dtype) * float(score.shape[0]),
            )

    @torch.no_grad()
    def _apply_quantile_balance(self) -> None:
        """Quantile Balancing (Kimi K3): set each expert's bias from the
        router-score quantile that matches its target load.

        For a target selection fraction p = top_k / num_routed, find for every
        expert the score threshold t_e with exactly p of ITS OWN score mass
        above it, then set bias_e = mean(t) - t_e. Every expert then presents
        the same fraction of its distribution above the common selection
        threshold, so load equalises in one shot rather than by nudging.

        Deterministic and hyperparameter-free: no update rate, no EMA, no
        clamp target. Contrast the heuristic controller, whose +/-gamma step
        was tuned at E=8 and which at E=28 must move 3.5x as many biases with
        3.5x less load signal per expert.
        """
        active = self.qb_token_count > 0
        if not active.any():
            return
        p = self.top_k / self.num_routed
        width = (self.qb_hi - self.qb_lo) / self.qb_bins

        hist = self.qb_hist[active]                       # (A, E, B)
        target = p * self.qb_token_count[active].view(-1, 1)   # (A, 1)
        # Mass at or above each bin. Non-increasing in bin index, so the count
        # of bins meeting the target is exactly the highest qualifying index+1.
        cum_above = hist.flip(-1).cumsum(-1).flip(-1)      # (A, E, B)
        idx = (cum_above >= target.unsqueeze(-1)).sum(-1) - 1   # (A, E)
        idx = idx.clamp_(0, self.qb_bins - 1)
        thresh = self.qb_lo + (idx.float() + 0.5) * width  # (A, E)

        # Centre so the biases sum to zero: only differences steer top-k, and
        # an uncentred set would drift without bound across updates.
        bias = thresh.mean(dim=-1, keepdim=True) - thresh
        self.router_balance_bias[active] = bias.clamp(
            -self.bias_max, self.bias_max,
        )
        self.qb_hist.zero_()
        self.qb_token_count.zero_()

    @torch.no_grad()
    def apply_balance_update(self) -> None:
        """Update per-expert routing bias once from accumulated clean load."""
        if not self.bias_enabled:
            return
        if self.balance_mode == "quantile":
            self._apply_quantile_balance()
            self.balance_count_accum.zero_()
            self.balance_total_accum.zero_()
            return
        active = self.balance_total_accum > 0
        if not active.any():
            return

        current_frac = self.expert_ema_fraction.clone()
        current_frac[active] = (
            self.balance_count_accum[active]
            / self.balance_total_accum[active].unsqueeze(-1)
        )
        self.expert_ema_fraction[active] = torch.lerp(
            self.expert_ema_fraction[active],
            current_frac[active],
            self.bias_ema_rate,
        )

        target = 1.0 / self.num_routed
        delta = torch.zeros_like(self.router_balance_bias)
        delta[active] = current_frac[active] - target
        self.router_balance_bias.add_(delta, alpha=-self.bias_update_rate)
        self.router_balance_bias.clamp_(-self.bias_max, self.bias_max)

        self.balance_count_accum.zero_()
        self.balance_total_accum.zero_()

    def _hash_route(
        self,
        x: Tensor,
        x_flat: Tensor,
        shared_out: Tensor,
        token_ids: Tensor,
        loop_idx: int,
    ) -> tuple[Tensor, Tensor]:
        """Deterministic top-1 hash routing (docs/ARCHITECTURE.md §7.5).

        Each token is sent to exactly one expert,
            expert_id = (token_id + loop_idx) % num_routed_experts
        with gating weight 1.0. The shared expert is unaffected; we return the
        same (shared_out, routed_out) contract as the learned path so the Block
        is oblivious to the routing mode. Routing is deterministic, so there is
        no balance/z/seq aux loss to learn — those are set to zero tensors (kept
        non-None so the model's accumulation stays well-defined), and the
        telemetry attributes are populated from the hard hash histogram (never
        left stale from a previous forward, so the collapse monitor stays sane).
        """
        B, S, D = x.shape
        N = B * S
        E = self.num_routed
        device = x.device

        # Loop-indexed hash assignment, one expert per token.
        assign = (token_ids.reshape(N) + loop_idx) % E  # (N,), long

        # Dispatch: gather every token routed to each expert, run it, scatter
        # back at gate weight 1.0. No capacity cap — top-1 hashing is balanced
        # in expectation and dropping tokens here would only add noise.
        moe_out = torch.zeros_like(x_flat)
        for ei, expert in enumerate(self.experts):
            token_indices = (assign == ei).nonzero(as_tuple=True)[0]
            if token_indices.numel() == 0:
                continue
            # Cast to moe_out.dtype: under bf16 autocast the expert may
            # emit a dtype that index_add_ rejects against the bf16 buffer.
            moe_out.index_add_(
                0, token_indices,
                expert(x_flat[token_indices]).to(moe_out.dtype),
            )
        moe_out = moe_out.view(B, S, D)

        # Aux losses: deterministic routing has nothing to balance. Keep them as
        # zero tensors (not None) so OSRTModel.forward's `is not None` checks and
        # the wrapper's normalisation see a valid contribution.
        zero = torch.zeros((), device=device)
        self.balance_loss = zero
        self.z_loss = zero
        self.seq_balance_loss = zero

        # Telemetry from the hard hash assignment. f_i = fraction of tokens on
        # expert i (top-1, so it sums to 1). Entropy of f is the only meaningful
        # signal here; per-token entropy is 0 (a one-hot assignment) and the
        # "router confidence" metrics are 1.0 by construction.
        with torch.no_grad():
            counts = torch.bincount(assign, minlength=E).float()
            f = counts / counts.sum().clamp_min(1.0)
            f_list = f.tolist()
            f_log = torch.log(f.clamp_min(1e-10))
            assign_ent = -(f * f_log).sum().item()

            self.last_per_token_entropy[loop_idx] = 0.0
            self.last_marginal_entropy[loop_idx] = assign_ent
            self.last_assignment_entropy[loop_idx] = assign_ent
            self.last_expert_fraction[loop_idx] = f_list
            self.last_drop_rate[loop_idx] = 0.0
            self.last_raw_max_prob[loop_idx] = 1.0
            self.last_top_margin[loop_idx] = 1.0
            # Mirror onto the prebias and clean diagnostic families so the
            # collapse monitor (which reads last_clean_*) sees the deterministic
            # assignment rather than stale learned-router values.
            self.last_prebias_per_token_entropy[loop_idx] = 0.0
            self.last_prebias_marginal_entropy[loop_idx] = assign_ent
            self.last_prebias_assignment_entropy[loop_idx] = assign_ent
            self.last_prebias_expert_fraction[loop_idx] = f_list
            self.last_prebias_raw_max_prob[loop_idx] = 1.0
            self.last_prebias_top_margin[loop_idx] = 1.0
            self.last_clean_per_token_entropy[loop_idx] = 0.0
            self.last_clean_marginal_entropy[loop_idx] = assign_ent
            self.last_clean_assignment_entropy[loop_idx] = assign_ent
            self.last_clean_expert_fraction[loop_idx] = f_list
            self.last_clean_raw_max_prob[loop_idx] = 1.0
            self.last_clean_top_margin[loop_idx] = 1.0

        return shared_out, moe_out

    def _dispatch_loop(
        self, x_flat: Tensor, top_idx: Tensor, top_probs: Tensor, capacity: int,
    ) -> tuple[Tensor, int]:
        """Per-expert .nonzero() gather + index_add dispatch (the default).

        For each expert, gather every token that picked it at ANY top-k rank,
        apply the per-expert capacity cap (dropping a shuffled subset on
        overflow), run the expert, and scatter-add the gated output. Returns
        (moe_out_flat (N, D), total_dropped). The data-dependent .nonzero()
        graph-breaks torch.compile — see _dispatch_grouped for the fused path.
        """
        moe_out = torch.zeros_like(x_flat)
        total_dropped = 0
        for ei, expert in enumerate(self.experts):
            is_chosen = (top_idx == ei)  # (N, K), bool
            token_indices, rank_indices = is_chosen.nonzero(as_tuple=True)
            if token_indices.numel() == 0:
                continue
            # Capacity cap. nonzero() returns token-major order, so a naive
            # [:capacity] always drops late positions — shuffle first so every
            # position has equal survival probability. In eval capacity == N*K
            # so this never triggers.
            if token_indices.numel() > capacity:
                total_dropped += (token_indices.numel() - capacity)
                perm = torch.randperm(
                    token_indices.numel(), device=token_indices.device,
                )
                keep = perm[:capacity]
                token_indices = token_indices[keep]
                rank_indices = rank_indices[keep]
            expert_input = x_flat[token_indices]  # (T, D)
            expert_output = expert(expert_input)   # (T, D)
            # Gate = renormalised softmax prob for this (token, rank) pair;
            # applied in fp32 then cast (index_add_ rejects an fp32 source
            # against a bf16 buffer under autocast).
            gates = top_probs[token_indices, rank_indices].unsqueeze(-1)
            moe_out.index_add_(
                0, token_indices,
                (expert_output * gates).to(moe_out.dtype),
            )
        return moe_out, total_dropped

    def prepack_expert_weights(self, keep_static: bool = False) -> None:
        """Pre-stack + pre-cast the routed experts' SwiGLU weights for decode.

        When called again on a module whose packed buffers already exist with
        matching shape/dtype/device, copies IN-PLACE so captured CUDA graphs
        keep valid static pointers across RLVR optimizer steps. Pass
        ``keep_static=True`` so ``.train(True)`` retains the allocated buffers
        (while training forwards bypass them via ``not self.training``).
        """
        cdt = torch.bfloat16
        if keep_static:
            self._keep_static_packed = True
        with torch.no_grad():
            wg = torch.stack([_effective_weight(e.w_gate).t()
                              for e in self.experts]).to(cdt).contiguous()
            wu = torch.stack([_effective_weight(e.w_up).t()
                              for e in self.experts]).to(cdt).contiguous()
            wd = torch.stack([_effective_weight(e.w_down).t()
                              for e in self.experts]).to(cdt).contiguous()
            wgu = torch.cat([wg, wu], dim=-1).contiguous()

            cur_wg = getattr(self, "_packed_w_gate", None)
            cur_wu = getattr(self, "_packed_w_up", None)
            cur_wd = getattr(self, "_packed_w_down", None)
            cur_wgu = getattr(self, "_packed_w_gate_up", None)
            if (
                cur_wg is not None
                and cur_wu is not None
                and cur_wd is not None
                and cur_wgu is not None
                and cur_wg.shape == wg.shape
                and cur_wg.dtype == wg.dtype
                and cur_wg.device == wg.device
            ):
                cur_wg.copy_(wg)
                cur_wu.copy_(wu)
                cur_wd.copy_(wd)
                cur_wgu.copy_(wgu)
            else:
                self.register_buffer("_packed_w_gate", wg, persistent=False)
                self.register_buffer("_packed_w_up", wu, persistent=False)
                self.register_buffer("_packed_w_down", wd, persistent=False)
                self.register_buffer("_packed_w_gate_up", wgu, persistent=False)
                if wg.is_cuda:
                    try:
                        from torch._dynamo import mark_static_address

                        for buf in (
                            self._packed_w_gate,
                            self._packed_w_up,
                            self._packed_w_down,
                            self._packed_w_gate_up,
                        ):
                            mark_static_address(buf)
                    except ImportError:
                        pass

    def _invalidate_packed_weights(self) -> None:
        """Drop the prepacked buffers (fast path falls back to per-call
        stacking). Registered-buffer assignment to None keeps the names valid
        for getattr while freeing the memory."""
        if getattr(self, "_packed_w_gate", None) is not None:
            self._packed_w_gate = None
            self._packed_w_up = None
            self._packed_w_down = None
            self._packed_w_gate_up = None

    def train(self, mode: bool = True) -> "MoELayer":
        # Entering training invalidates the packs unless keep_static was opted
        # in (RLVR CUDA-graph reuse: training forwards bypass packed buffers
        # via `not self.training`, and eval refreshes them in-place).
        if mode and not getattr(self, "_keep_static_packed", False):
            self._invalidate_packed_weights()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        # New weights (checkpoint swap into a live model) invalidate any packs
        # built from the old ones. Re-run prepack_expert_weights() (or
        # optimize_for_inference()) after loading to re-enable the fast path.
        self._invalidate_packed_weights()
        super()._load_from_state_dict(*args, **kwargs)

    def _grouped_ffn(
        self, x_sorted: Tensor, offs: Tensor, use_kernel: bool | None = None,
    ) -> Tensor:
        """SwiGLU across all experts via grouped GEMM.

        x_sorted: (T, D) tokens sorted into contiguous per-expert spans.
        offs:     (E,) int32 cumulative END offsets (one per routed expert).
        Stacks the per-expert SwiGLU weights into (E, D, H)/(E, H, D) and runs
        three grouped matmuls. use_kernel=None auto-selects torch._grouped_mm on
        CUDA (fused, compile-friendly) and the CPU-safe reference otherwise
        (the kernel's CPU backward is broken). Weights are cast to the token
        dtype so the matmul precision matches the loop path's autocast.

        When prepack_expert_weights() has run (inference), the pre-stacked bf16
        buffers are used instead — same values, zero per-call stack/cast cost.
        """
        if use_kernel is None:
            use_kernel = x_sorted.is_cuda
        packed = None if self.training else getattr(self, "_packed_w_gate", None)
        if packed is not None and use_kernel:
            # Inference fast path: identical (E, in, out) bf16 tensors, built
            # once. bf16(w) commutes with stack/t(), so values match the
            # per-call path bit-for-bit.
            w_gate_b, w_up_b, w_down_b = (
                self._packed_w_gate, self._packed_w_up, self._packed_w_down,
            )
            cdt = torch.bfloat16
            xs = x_sorted.to(cdt)
            gate = torch._grouped_mm(xs, w_gate_b, offs=offs)
            up = torch._grouped_mm(xs, w_up_b, offs=offs)
            e0 = self.experts[0]
            h = _glu_combine(
                gate, up, clamp=e0.clamp, situ=e0.situ,
                b_gate=e0.situ_beta_gate, b_up=e0.situ_beta_up,
            )
            return torch._grouped_mm(h.to(cdt), w_down_b, offs=offs)
        if packed is not None and (not use_kernel) and x_sorted.dtype == packed.dtype:
            w_gate, w_up, w_down = (
                self._packed_w_gate, self._packed_w_up, self._packed_w_down,
            )
        else:
            # nn.Linear weight is (out, in); grouped_mm wants b = (E, in, out).
            # _effective_weight folds any injected HRA adapter into the stack.
            w_gate = torch.stack(
                [_effective_weight(e.w_gate).t() for e in self.experts]
            )
            w_up = torch.stack(
                [_effective_weight(e.w_up).t() for e in self.experts]
            )
            w_down = torch.stack(
                [_effective_weight(e.w_down).t() for e in self.experts]
            )
        if use_kernel:
            # torch._grouped_mm (compiled) supports only bf16/fp16. The model
            # trains under bf16 autocast, so casting tokens + weights to bf16
            # also matches the loop path's matmul precision (autocast casts
            # nn.Linear inputs to bf16). The fp32 residual stream is cast here
            # exactly as autocast would for the loop's nn.Linear calls.
            cdt = torch.bfloat16
            xs = x_sorted.to(cdt)
            gate = torch._grouped_mm(xs, w_gate.to(cdt), offs=offs)
            up = torch._grouped_mm(xs, w_up.to(cdt), offs=offs)
        else:
            dt = x_sorted.dtype
            gate = _ref_grouped_mm(x_sorted, w_gate.to(dt), offs)
            up = _ref_grouped_mm(x_sorted, w_up.to(dt), offs)
        e0 = self.experts[0]
        h = _glu_combine(
            gate, up, clamp=e0.clamp, situ=e0.situ,
            b_gate=e0.situ_beta_gate, b_up=e0.situ_beta_up,
        )
        if use_kernel:
            out = torch._grouped_mm(h.to(cdt), w_down.to(cdt), offs=offs)
        else:
            out = _ref_grouped_mm(h, w_down.to(x_sorted.dtype), offs)
        return out

    def _dispatch_grouped(
        self, x_flat: Tensor, top_idx: Tensor, top_probs: Tensor,
    ) -> tuple[Tensor, int]:
        """Grouped-GEMM dispatch (B4). Dropless by construction.

        Flatten the (token, rank) pairs, sort by chosen expert, run one grouped
        SwiGLU over the sorted tokens, gate, then scatter-add back per token.
        Equivalent to _dispatch_loop in the no-drop regime; in training it keeps
        every token (no capacity cap). Fixed-shape ops only (argsort,
        scatter_add, cumsum, index_add) so the path is torch.compile-clean AND
        CUDA-graph capturable. Returns (moe_out_flat (N, D), 0).
        """
        N, D = x_flat.shape
        K = self.top_k
        E = self.num_routed
        pair_expert = top_idx.reshape(-1)                  # (N*K,)
        pair_gate = top_probs.reshape(-1)                  # (N*K,)
        pair_token = torch.arange(
            N, device=x_flat.device,
        ).repeat_interleave(K)                             # (N*K,)
        # Sort pairs by expert (stable → deterministic) so each expert's tokens
        # form one contiguous span for the grouped GEMM.
        order = torch.argsort(pair_expert, stable=True)
        sorted_token = pair_token[order]
        sorted_gate = pair_gate[order]
        # Per-expert counts via scatter_add, NOT torch.bincount: CUDA bincount
        # synchronizes internally (device->host max-value inspection), which
        # invalidates CUDA-graph stream capture (cudaErrorStreamCaptureInvalidated
        # — located via the generated inductor partition code). scatter_add of
        # ones is pure device work with identical integer results.
        counts = torch.zeros(
            E, dtype=torch.long, device=x_flat.device,
        ).scatter_add_(0, pair_expert, torch.ones_like(pair_expert))
        offs = counts.cumsum(0).to(torch.int32)            # (E,) cumulative ends
        x_sorted = x_flat[sorted_token]                    # (N*K, D)
        out = self._grouped_ffn(x_sorted, offs)            # (N*K, D)
        # Gate in fp32 (like the loop), then scatter-add back per token.
        out = out * sorted_gate.unsqueeze(-1)
        moe_out = torch.zeros_like(x_flat)
        moe_out.index_add_(0, sorted_token, out.to(moe_out.dtype))
        return moe_out, 0

    def _dispatch_bmm(
        self, x_flat: Tensor, top_idx: Tensor, top_probs: Tensor,
    ) -> tuple[Tensor, int]:
        """Small-N decode dispatch via gather + bmm. CUDA-graph capture-safe.

        torch._grouped_mm performs CUDA operations that are not permitted
        during stream capture (cudaErrorStreamCaptureUnsupported — located via
        the inductor partition traceback), so the decode step cannot use
        _dispatch_grouped under CUDA graphs. At decode N (=B) is tiny, so
        instead: index_select each (token, rank) pair's expert weights from
        the prepacked (E, in, out) stacks and run three bmms. No sort, no
        counts, no offsets — every op is capture-safe, and for N*K this small
        it also skips _dispatch_grouped's argsort/scatter entirely.

        Same experts, same weights; bmm-vs-grouped bf16 accumulation order may
        differ (gate with logits/ppl like every other inference change).
        Requires prepack_expert_weights() (falls back to stacking on the fly
        if the packs are absent — correct, just slower).
        """
        N, D = x_flat.shape
        K = self.top_k
        pair_expert = top_idx.reshape(-1)                    # (N*K,)
        # The bf16 prepacked stacks are used on CUDA, or on MPS/accelerator runs
        # already in bf16; on CPU fp32 tests/reference runs they stay unused so
        # decode is not cast to bf16 while prefill stayed fp32.
        packed_gu = None if self.training else getattr(self, "_packed_w_gate_up", None)
        use_packed = packed_gu is not None and (
            x_flat.is_cuda or x_flat.dtype == packed_gu.dtype
        )
        e0 = self.experts[0]
        if use_packed:
            cdt = packed_gu.dtype
            x_pairs = (
                x_flat.to(cdt).unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
            )
            gu = torch.bmm(x_pairs, packed_gu.index_select(0, pair_expert))
            gate, up = gu.chunk(2, dim=-1)
            h = _glu_combine(
                gate, up, clamp=e0.clamp, situ=e0.situ,
                b_gate=e0.situ_beta_gate, b_up=e0.situ_beta_up,
            )
            out = torch.bmm(
                h.to(cdt), self._packed_w_down.index_select(0, pair_expert),
            )
        else:
            cdt = x_flat.dtype
            w_gate = torch.stack(
                [_effective_weight(e.w_gate).t() for e in self.experts]).to(cdt)
            w_up = torch.stack(
                [_effective_weight(e.w_up).t() for e in self.experts]).to(cdt)
            w_down = torch.stack(
                [_effective_weight(e.w_down).t() for e in self.experts]).to(cdt)
            x_pairs = (
                x_flat.to(cdt).unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
            )
            gate = torch.bmm(x_pairs, w_gate.index_select(0, pair_expert))
            up = torch.bmm(x_pairs, w_up.index_select(0, pair_expert))
            h = _glu_combine(
                gate, up, clamp=e0.clamp, situ=e0.situ,
                b_gate=e0.situ_beta_gate, b_up=e0.situ_beta_up,
            )
            out = torch.bmm(h.to(cdt), w_down.index_select(0, pair_expert))
        # Gate and combine the K experts per token.
        out = out.view(N, K, D) * top_probs.unsqueeze(-1).to(out.dtype)
        return out.sum(dim=1).to(x_flat.dtype), 0

    def forward(
        self,
        x: Tensor,
        loop_idx: int,
        token_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass through MoE.

        Args:
            x: Hidden states (B, S, dim).
            loop_idx: Current recursive loop index.
            token_ids: Optional (B, S) input token ids. Only consumed when this
                block hash-routes (block_idx < hash_routing_blocks); the learned
                router never looks at them. Defaults to None so the standard
                path and signature stay backward-compatible.

        Returns:
            (shared_out, routed_out): both (B, S, dim). Caller applies
            moe_gate to routed_out only; shared_out is always full weight.
        """
        B, S, D = x.shape
        N = B * S
        x_flat = x.reshape(N, D)

        # Reset losses (prevents stale values in eval)
        self.balance_loss = None
        self.z_loss = None
        self.seq_balance_loss = None

        # Shared expert (always active, not gated by caller's moe_gate)
        shared_out = self.shared_expert(x)

        # ── Hash routing (docs/ARCHITECTURE.md §7.5) ──
        # Deterministic top-1 dispatch: expert_id = (token_id + loop_idx) % E,
        # a loop-indexed hash. No learned router, no balance loss/z-loss/Gumbel.
        # Used to stabilise early blocks before the learned router warms up.
        if self.use_hash_routing:
            if token_ids is None:
                raise ValueError(
                    "hash routing requires token_ids at the MoE layer; "
                    "OSRTModel.forward must thread input_ids through the block."
                )
            return self._hash_route(x, x_flat, shared_out, token_ids, loop_idx)

        # Router: add loop embedding, project to expert scores. The router runs
        # in fp32 regardless of autocast (Switch Transformer §2.4 "selective
        # precision", DeepSeek-V3): under bf16 a top-k tie inside one ulp
        # (2^-8 relative) is decided by rounding, and the Quantile-Balancing
        # histogram's 0.0078-wide bins are narrower than bf16's spacing at
        # |score| >= 2. It is an (N, D) x (D, E) matmul — negligible.
        loop_emb = self.loop_embeddings.weight[loop_idx].view(1, 1, D)
        router_input = (x + loop_emb).reshape(N, D)
        with torch.autocast(device_type=x.device.type, enabled=False):
            if isinstance(self.router, nn.Linear):
                bias = self.router.bias
                router_logits = F.linear(
                    router_input.float(), self.router.weight.float(),
                    None if bias is None else bias.float(),
                )  # (N, E) fp32
            else:
                # A swapped-in router module (tests, research probes): run it
                # outside autocast and upcast whatever it returns.
                router_logits = self.router(router_input).float()

        # The routing math below operates on a per-expert "probability-like"
        # view of three router states — raw (pre-bias, no Gumbel), clean (bias,
        # no Gumbel) and the noisy selection path (bias + Gumbel). Two affinity
        # transforms are supported and produce these three views differently:
        #
        #   "softmax"       — historical Mixtral/v5 path. The balance bias is
        #                     added to the LOGITS pre-softmax; each view is a
        #                     softmax over its logits.
        #   "sqrt_softplus" — DeepSeek-V4. affinity = sqrt(softplus(logits)) is
        #                     always non-negative; the balance bias is added to
        #                     the AFFINITY (not the logits); top-k selection
        #                     operates on that balanced affinity. Telemetry and
        #                     the Switch balance loss consume an
        #                     affinity-normalised probability view
        #                     (affinity / affinity.sum) so every downstream
        #                     entropy/fraction/z-loss stays well-defined.
        # Gating weights (what multiplies each chosen expert's output) come
        # from the PRE-BIAS view by default (`router_bias_in_gates=False`,
        # DeepSeek-V3 §2.1.2): the controller steers WHICH experts, the
        # learned router alone says HOW MUCH. See the top_probs block below.
        # Inference fast path (eval + telemetry off): only the deployed
        # routing decision is needed — balanced affinity -> ONE top-k ->
        # renormalised gates -> dispatch. The clean/prebias top-k views and
        # the balance/Z/seq losses exist for training gradient + telemetry;
        # at eval probs == clean_probs exactly (Gumbel is training-only), so
        # they are duplicates. Skipping them removes 2 top-ks + 3 fp32
        # reductions per MoE call (x18/token at decode) and shrinks the
        # CUDA-graph capture surface.
        compute_aux = self.training or self.telemetry_enabled
        affinity_mode = self.router_affinity
        if affinity_mode == "sqrt_softplus":
            # Non-negative per-expert affinity. softplus keeps it smooth and
            # strictly positive; sqrt compresses the tail (DeepSeek-V4).
            affinity = torch.sqrt(F.softplus(router_logits))  # (N, E)
            if self.bias_enabled:
                loop_bias = self.router_balance_bias[loop_idx].view(1, -1)
                clean_affinity = affinity + loop_bias
            else:
                clean_affinity = affinity
            # The aux-loss-free balance bias can push an affinity negative;
            # clamp at 0 so the normalised view and the gating weights stay
            # non-negative (the bias still steers top-k selection via ordering).
            clean_affinity = clean_affinity.clamp_min(0.0)

            # Training-time noisy exploration: Gumbel is added to the balanced
            # AFFINITY (not logits) so cold experts still get explored under the
            # affinity transform. Annealed to 0 by the trainer before eval.
            selection_affinity = clean_affinity
            if self.training:
                u = torch.rand_like(clean_affinity).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                tau = cast(Tensor, self.gumbel_tau).to(
                    dtype=clean_affinity.dtype,
                )
                selection_affinity = (clean_affinity + tau * gumbel).clamp_min(
                    0.0,
                )
            probs = selection_affinity / selection_affinity.sum(
                dim=-1, keepdim=True,
            ).clamp_min(1e-9)
            if compute_aux:
                raw_router_probs = affinity / affinity.sum(
                    dim=-1, keepdim=True,
                ).clamp_min(1e-9)
                clean_probs = clean_affinity / clean_affinity.sum(
                    dim=-1, keepdim=True,
                ).clamp_min(1e-9)
        else:
            if self.bias_enabled:
                loop_bias = self.router_balance_bias[loop_idx].view(1, -1)
                clean_logits = router_logits + loop_bias
            else:
                clean_logits = router_logits

            # Training-time noisy top-k exploration. This prevents experts that
            # lose the first few router updates from going permanently cold. The
            # trainer anneals gumbel_tau to zero before the 5k health gate, so
            # the final pass is evaluated on the clean router.
            selection_logits = clean_logits
            if self.training:
                u = torch.rand_like(clean_logits).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                tau = cast(Tensor, self.gumbel_tau).to(dtype=clean_logits.dtype)
                selection_logits = clean_logits + tau * gumbel

            # Softmax probabilities
            probs = F.softmax(selection_logits, dim=-1)  # (N, E)
            if compute_aux:
                raw_router_probs = F.softmax(router_logits, dim=-1)
                # "Clean" means deterministic deployed routing: bias applied,
                # no Gumbel. Raw un-biased logits are diagnostic only once the
                # controller is enabled.
                clean_probs = F.softmax(clean_logits, dim=-1)  # (N, E)

        # Top-k selection (raw probs, before renormalisation)
        raw_top_probs, top_idx = probs.topk(self.top_k, dim=-1)  # (N, K)
        if compute_aux:
            clean_raw_top_probs, clean_top_idx = clean_probs.topk(
                self.top_k, dim=-1,
            )
            prebias_raw_top_probs, raw_balance_top_idx = raw_router_probs.topk(
                self.top_k, dim=-1,
            )
        if self.training:
            prebias_score = (
                affinity if affinity_mode == "sqrt_softplus" else router_logits
            )
            self._accumulate_balance_counts(
                clean_top_idx, loop_idx, score=prebias_score,
            )

        # Gating weights for the K chosen experts, renormalised to sum to 1.
        # Without renormalisation the MoE output would be down-weighted when
        # K > 1 just because the distribution is spread across E > K experts.
        if self.bias_in_gates:
            # v6 behaviour: gates from the bias-adjusted, Gumbel-noised
            # selection distribution.
            gate_vals = raw_top_probs
        else:
            # DeepSeek-V3: gates from the ORIGINAL affinity at the selected
            # indices. The bias re-solved by Quantile Balancing every step
            # then changes which experts fire, never by how much.
            if affinity_mode == "sqrt_softplus":
                gate_source = affinity
            else:
                gate_source = (
                    raw_router_probs if compute_aux
                    else F.softmax(router_logits, dim=-1)
                )
            gate_vals = gate_source.gather(-1, top_idx)
        top_probs = gate_vals / gate_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        # Per-expert capacity (loop dispatch only; the grouped path is
        # dropless and never reads it). In training, enforce the cap to force
        # balancing pressure. In eval/inference, disable drops entirely so
        # generation is chunk-stable (prefill-then-decode must match a full
        # forward). Inference non-determinism across chunks was a documented
        # v4 failure mode — v5 makes eval drop-free by construction.
        if self.training and not self.grouped_gemm:
            capacity = max(
                1,
                int(math.ceil(self.capacity_factor * self.top_k * N / self.num_routed)),
            )
        else:
            capacity = N * self.top_k  # effectively unlimited (one pair per slot)

        if compute_aux:
            # Switch balance loss extended to top-k. Compute it on the RAW
            # router logits, not the noisy dispatch path or the bias-corrected
            # clean path. Gumbel is exploration and bias is an external
            # controller; the aux gradient must still push the learned router
            # itself away from collapse. Dispatch below still uses bias+Gumbel
            # top_idx/probs.
            #   f_i = fraction of token-expert pairs routed to expert i.
            #         Count each top-k membership, divide by N*K so sum(f)=1.
            #   p_i = mean softmax prob for expert i (sums to 1).
            #   loss = E * sum(f_i * p_i). Minimum at uniform = 1.0.
            raw_balance_one_hot = F.one_hot(
                raw_balance_top_idx, num_classes=self.num_routed,
            )
            # Compute balance loss in fp32. Under bf16 autocast, f·p can
            # underflow late in training when both are near 1/E (= 0.125 for
            # E=8); fp32 keeps the product and sum precise so the gradient
            # signal survives into long runs.
            raw_balance_f = (
                raw_balance_one_hot.float().sum(dim=(0, 1)) / (N * self.top_k)
            )
            raw_balance_p = raw_router_probs.float().mean(dim=0)
            self.balance_loss = self.num_routed * (
                raw_balance_f * raw_balance_p
            ).sum()

            # Router Z-loss (ST-MoE §3.2): mean_token (logsumexp(logits))^2.
            # Bounds the absolute magnitude of router logits so bf16/fp8
            # softmax exponentials don't overflow, and keeps early softmax
            # distributions flatter so cold experts retain non-zero gradient
            # through LR warmup. Computed on raw router logits (pre-bias,
            # pre-Gumbel) so the penalty acts on the learned router itself.
            # fp32 for the same precision reasons as balance_loss above.
            z = torch.logsumexp(router_logits.float(), dim=-1)  # (N,)
            self.z_loss = (z ** 2).mean()

            # Sequence-wise balance loss (DeepSeek-V3 §5.2). Penalises
            # imbalance INSIDE each individual sequence, complementing the
            # global balance_loss above. Useful at long context (Phase 3
            # seq_len=8192) where one document can dominate one micro-batch
            # even when the global batch averages to balanced. Computed
            # under no_grad would defeat the purpose — we want the per-seq
            # gradient to push the router away from intra-sequence collapse.
            # Uses the same raw (un-noised) routing decisions as
            # balance_loss for a coherent gradient signal.
            seq_one_hot = raw_balance_one_hot.float().view(
                B, S, self.top_k, self.num_routed,
            )
            f_seq = seq_one_hot.sum(dim=(1, 2)) / (S * self.top_k)  # (B, E)
            p_seq = raw_router_probs.float().view(B, S, self.num_routed).mean(
                dim=1,
            )                                                       # (B, E)
            self.seq_balance_loss = self.num_routed * (
                f_seq * p_seq
            ).sum(dim=-1).mean()
        else:
            # Inference fast path: consumers null-check these (OSRTModel's
            # accumulation + the trainer), so None cleanly signals "not
            # computed this forward" — and drops any stale training tensors.
            self.balance_loss = None
            self.z_loss = None
            self.seq_balance_loss = None

        # Dispatch the gated top-k assignment to the routed experts. Two
        # numerically-equivalent (in the no-drop regime) implementations (B4):
        #   loop:    per-expert .nonzero() gather + index_add — correct, but the
        #            data-dependent .nonzero() is the only torch.compile break.
        #   grouped: sort pairs by expert + one grouped GEMM, dropless.
        if self.grouped_gemm:
            if not self.training and N * self.top_k <= 32:
                # Inference small-N (decode) path: capture-safe gather+bmm —
                # torch._grouped_mm is illegal under CUDA-graph capture, and
                # at N*K this small bmm also skips the argsort/scatter setup.
                # Threshold 32 (= b16 decode): the batch-scaling probe showed
                # bmm is throughput POISON past that (tiny GEMVs; b32 sampled
                # decode ran 618 tok/s on bmm vs 3,747 at b128 on grouped) —
                # so batched rollouts use the grouped GEMM, while b<=16
                # interactive decode stays CUDA-graph capturable.
                moe_out, total_dropped = self._dispatch_bmm(
                    x_flat, top_idx, top_probs,
                )
            else:
                moe_out, total_dropped = self._dispatch_grouped(
                    x_flat, top_idx, top_probs,
                )
        else:
            moe_out, total_dropped = self._dispatch_loop(
                x_flat, top_idx, top_probs, capacity,
            )

        moe_out = moe_out.view(B, S, D)

        # Telemetry (detached, CPU-side scalars).
        # These fixes address v4 misdiagnosis:
        #   - "router_entropy" was the entropy of the batch-marginal p vector,
        #     which stays at ln(E) for any well-balanced router even when
        #     per-token routing is razor-sharp. Rename to marginal_entropy
        #     and add per_token_entropy as the real sharpness signal.
        #   - max_prob was reported AFTER top-k renormalisation, so a
        #     uniform top-2 router showed max_prob = 0.5 not 1/E. Report raw.
        #   - Add top_margin = raw top-1 prob - raw top-2 prob, which
        #     directly measures router confidence in its primary pick.
        # Telemetry block — gated so non-logging training steps skip
        # the ~21 .item()/.tolist() CUDA syncs per MoE forward. The
        # training loop sets self.telemetry_enabled = False on
        # non-logging steps via OSRTForCausalLM.set_moe_telemetry().
        # When skipped, the self.last_* attributes retain the values
        # from the previous logging step — that's safe because
        # consumers (_collect_moe_metrics, MoE telemetry
        # block) only read them on logging steps too.
        if not self.telemetry_enabled:
            return shared_out, moe_out
        with torch.no_grad():
            # Dispatch/noisy assignment stats. These keep the existing telemetry
            # semantics: last_expert_fraction and marginal_entropy describe the
            # actual noisy dispatch path while Gumbel exploration is enabled.
            # Computed here (inside the telemetry guard) rather than above so
            # non-logging training steps skip them entirely — f/p/dispatch_one_hot
            # feed ONLY the telemetry below; the Switch balance loss uses the
            # separate raw_balance_* tensors, so this move is bit-identical.
            dispatch_one_hot = F.one_hot(top_idx, num_classes=self.num_routed)
            f = dispatch_one_hot.float().sum(dim=(0, 1)) / (N * self.top_k)
            p = probs.float().mean(dim=0)

            # Per-token entropy — the real sharpness metric. Uniform per-token
            # softmax => ln(E). Sharp routing => much lower. Average over tokens.
            log_probs = torch.log(probs.clamp_min(1e-10))
            per_token_ent = -(probs * log_probs).sum(dim=-1)  # (N,)
            per_token_ent_mean = per_token_ent.mean().item()

            # Marginal entropy (entropy of mean_token p). High = balanced,
            # low = some experts globally never picked. Keep as balance proxy.
            p_log = torch.log(p.clamp_min(1e-10))
            marginal_ent = -(p * p_log).sum().item()

            # Assignment entropy (hard f). Mirrors marginal but over hard picks.
            f_log = torch.log(f.clamp_min(1e-10))
            assign_ent = -(f * f_log).sum().item()

            # Drop rate (across all N*K dispatch opportunities). 0 at inference.
            drop_rate = total_dropped / max(N * self.top_k, 1)

            # Raw top-1 router confidence (before renormalisation).
            # Uniform router gives 1/E; preferences show as > 1/E.
            raw_max = raw_top_probs[:, 0].mean().item()

            # Top-1 vs top-2 margin (raw probs). Large = strong primary pick.
            if self.top_k >= 2:
                top_margin = (raw_top_probs[:, 0] - raw_top_probs[:, 1]).mean().item()
            else:
                top_margin = raw_top_probs[:, 0].mean().item()

            self.last_per_token_entropy[loop_idx] = per_token_ent_mean
            self.last_marginal_entropy[loop_idx] = marginal_ent
            self.last_assignment_entropy[loop_idx] = assign_ent
            self.last_expert_fraction[loop_idx] = f.tolist()
            self.last_drop_rate[loop_idx] = drop_rate
            self.last_raw_max_prob[loop_idx] = raw_max
            self.last_top_margin[loop_idx] = top_margin

            prebias_log_probs = torch.log(raw_router_probs.clamp_min(1e-10))
            prebias_per_token_ent = -(
                raw_router_probs * prebias_log_probs
            ).sum(dim=-1)
            prebias_p = raw_router_probs.float().mean(dim=0)
            prebias_p_log = torch.log(prebias_p.clamp_min(1e-10))
            prebias_marginal_ent = -(prebias_p * prebias_p_log).sum().item()
            prebias_one_hot = F.one_hot(
                raw_balance_top_idx, num_classes=self.num_routed,
            ).to(raw_router_probs.dtype)
            prebias_f = prebias_one_hot.sum(dim=(0, 1)) / (N * self.top_k)
            prebias_f_log = torch.log(prebias_f.clamp_min(1e-10))
            prebias_assign_ent = -(prebias_f * prebias_f_log).sum().item()
            prebias_raw_max = prebias_raw_top_probs[:, 0].mean().item()
            if self.top_k >= 2:
                prebias_top_margin = (
                    prebias_raw_top_probs[:, 0]
                    - prebias_raw_top_probs[:, 1]
                ).mean().item()
            else:
                prebias_top_margin = prebias_raw_top_probs[:, 0].mean().item()

            self.last_prebias_per_token_entropy[loop_idx] = (
                prebias_per_token_ent.mean().item()
            )
            self.last_prebias_marginal_entropy[loop_idx] = prebias_marginal_ent
            self.last_prebias_assignment_entropy[loop_idx] = prebias_assign_ent
            self.last_prebias_expert_fraction[loop_idx] = prebias_f.tolist()
            self.last_prebias_raw_max_prob[loop_idx] = prebias_raw_max
            self.last_prebias_top_margin[loop_idx] = prebias_top_margin

            clean_log_probs = torch.log(clean_probs.clamp_min(1e-10))
            clean_per_token_ent = -(clean_probs * clean_log_probs).sum(dim=-1)
            clean_p = clean_probs.mean(dim=0)
            clean_p_log = torch.log(clean_p.clamp_min(1e-10))
            clean_marginal_ent = -(clean_p * clean_p_log).sum().item()
            clean_one_hot = F.one_hot(
                clean_top_idx, num_classes=self.num_routed,
            ).to(clean_probs.dtype)
            clean_f = clean_one_hot.sum(dim=(0, 1)) / (N * self.top_k)
            clean_f_log = torch.log(clean_f.clamp_min(1e-10))
            clean_assign_ent = -(clean_f * clean_f_log).sum().item()
            clean_raw_max = clean_raw_top_probs[:, 0].mean().item()
            if self.top_k >= 2:
                clean_top_margin = (
                    clean_raw_top_probs[:, 0]
                    - clean_raw_top_probs[:, 1]
                ).mean().item()
            else:
                clean_top_margin = clean_raw_top_probs[:, 0].mean().item()

            self.last_clean_per_token_entropy[loop_idx] = (
                clean_per_token_ent.mean().item()
            )
            self.last_clean_marginal_entropy[loop_idx] = clean_marginal_ent
            self.last_clean_assignment_entropy[loop_idx] = clean_assign_ent
            self.last_clean_expert_fraction[loop_idx] = clean_f.tolist()
            self.last_clean_raw_max_prob[loop_idx] = clean_raw_max
            self.last_clean_top_margin[loop_idx] = clean_top_margin

        # Return (shared, routed) so the Block can apply moe_gate only to
        # the routed contribution. Shared expert stays at full weight.
        return shared_out, moe_out


# ── Recursive Block ─────────────────────────────────────────────────────


@contextmanager
def _balance_accumulation(moe: MoELayer, enabled: bool):
    previous = moe.balance_accum_enabled
    moe.balance_accum_enabled = enabled
    try:
        yield
    finally:
        moe.balance_accum_enabled = previous


@torch.compiler.disable
def _checkpoint_block(block_fn, *args, context_fn):
    # Dynamo's higher-order-op tracer raises NotImplementedError on
    # checkpoint(..., context_fn=...), and torch.utils.checkpoint itself is in
    # Dynamo's skipfiles (so @torch.compiler.disable(recursive=False) still
    # leaves the inner block eager). Compiling each RecursiveBlock explicitly
    # via OSRTModel._compiled_blocks (populated by train.py when compile is
    # enabled) runs both forward and backward recompute inside Inductor while
    # keeping state_dict() keys untouched.
    return gradient_checkpoint(
        block_fn, *args, use_reentrant=False, context_fn=context_fn,
    )


class StaticKVCache:
    """Preallocated post-RoPE/post-norm K/V decode cache ("speed mode").

    The default (latent) cache stores the un-rotated compressed latent and
    grows by torch.cat, recomputing v_from_k + K-norm + RoPE over the ENTIRE
    history every decode step. This cache instead stores the finished K and V
    per effective layer in fixed (B, kv_heads, max_len, head_dim) buffers with
    a DEVICE-side cursor — no cat, no historical recompute, and (crucially)
    static tensor shapes/addresses: the prerequisite for CUDA-graph capture.

    Cost: 2x the latent cache's memory (K and V vs one latent), ~150 MB at
    B=1/ctx-4096 on the v7 preset. Historical K/V are position-frozen, so
    caching them is mathematically exact; bf16 GEMV-vs-GEMM accumulation order
    on the new token's v_from_k differs from the latent path -> gate with
    ppl/logit error, not token identity.

    Decode-only (S=1 steps). Prefill runs the latent path once, then
    RecursiveBlock.write_latent_to_static converts it into these buffers.
    The cursor advances ONCE per model forward (advance()), not per layer.
    """

    def __init__(
        self,
        num_layers: int,
        batch: int,
        kv_heads: int,
        head_dim: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.max_len = max_len
        self.k = [
            torch.zeros(batch, kv_heads, max_len, head_dim,
                        device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.v = [
            torch.zeros(batch, kv_heads, max_len, head_dim,
                        device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        # Number of VALID positions [0, cursor). Device-side: decode indexing
        # (index_copy_/index_select/mask compare) consumes it without a host
        # sync, keeping the step CUDA-graph capturable.
        self.cursor = torch.zeros(1, dtype=torch.long, device=device)
        self.py_cursor: int = 0
        # Fixed position index row for the validity mask (kpos <= cursor-1).
        self.kpos = torch.arange(max_len, device=device)
        # Per-row key validity mask for left-padded batches (1=real, 0=pad).
        self.key_valid = torch.ones(
            batch, 1, 1, max_len, dtype=torch.bool, device=device,
        )
        self.has_left_pad: bool = False
        try:
            from torch._dynamo import mark_static_address
            for t in (*self.k, *self.v, self.cursor, self.kpos, self.key_valid):
                mark_static_address(t)
        except ImportError:  # older torch — static cache still works uncaptured
            pass

    def reset_for_prefill(
        self,
        prompt_len: int,
        attention_mask: Tensor | None = None,
    ) -> None:
        """Reset cursor and key-validity mask in-place after writing prefill K/V."""
        if prompt_len > self.max_len:
            raise ValueError(
                f"prompt_len={prompt_len} exceeds StaticKVCache max_len={self.max_len}"
            )
        self.cursor.fill_(prompt_len)
        self.py_cursor = int(prompt_len)
        self.key_valid.fill_(True)
        if attention_mask is not None:
            B = self.k[0].shape[0]
            if attention_mask.shape[0] != B or attention_mask.shape[1] != prompt_len:
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} does not match "
                    f"(batch={B}, prompt_len={prompt_len})"
                )
            mask_bool = attention_mask.to(device=self.key_valid.device, dtype=torch.bool)
            self.key_valid[:, 0, 0, :prompt_len].copy_(mask_bool)
            self.has_left_pad = not bool(mask_bool.all())
        else:
            self.has_left_pad = False

    def advance(self) -> None:
        """Advance past the token just written. Call once per decode forward."""
        self.cursor += 1
        self.py_cursor += 1

    def layer(self, idx: int) -> "_StaticLayerView":
        return _StaticLayerView(
            k=self.k[idx], v=self.v[idx],
            cursor=self.cursor, kpos=self.kpos, max_len=self.max_len,
            py_cursor=self.py_cursor,
            key_valid=self.key_valid,
            has_left_pad=self.has_left_pad,
        )


class _StaticLayerView(NamedTuple):
    """One effective layer's slice of a StaticKVCache, as _attention sees it."""

    k: Tensor
    v: Tensor
    cursor: Tensor
    kpos: Tensor
    max_len: int
    py_cursor: int = 0
    key_valid: Tensor | None = None
    has_left_pad: bool = False


def _quantize_latent(c: Tensor, kv_quant: str) -> tuple[Tensor, Tensor]:
    """Per-token symmetric quantisation for compressed `c_kv` latents."""
    if kv_quant == "int8":
        scale = c.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        q = (c.float() / scale).round().clamp(-127.0, 127.0).to(torch.int8)
        return q, scale
    if kv_quant == "fp8":
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
        if fp8_dtype is None:
            raise ValueError("torch.float8_e4m3fn is unavailable in this PyTorch build")
        scale = c.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
        q = (c.float() / scale).clamp(-448.0, 448.0).to(fp8_dtype)
        return q, scale
    raise ValueError(f"Unsupported kv_quant={kv_quant!r}; expected None, 'int8', or 'fp8'")


def _dequantize_latent(c_q: Tensor, scale: Tensor, out_dtype: torch.dtype) -> Tensor:
    return (c_q.float() * scale.float()).to(out_dtype)


_SW_BLOCK_MASK_CACHE: dict[tuple[int, int, int, str], object] = {}
_SW_LOGGED: set[tuple[int, int]] = set()
_COMPILED_FLEX_ATTN = None


@torch.compiler.disable
def _get_sw_block_mask(
    seq_len: int, total_len: int, window: int, device: torch.device,
):
    """Build and cache a FlexAttention BlockMask outside Dynamo tracing.

    Uses an exact O((S/128)^2) analytical `BlockMask.from_kv_blocks` builder
    when `seq_len == total_len` (~64 MB at S=262,144 instead of 512 GiB from
    eager `create_block_mask` materialising an S x S grid).
    """
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask

    key = (seq_len, total_len, window, str(device))
    bmask = _SW_BLOCK_MASK_CACHE.get(key)
    if bmask is None:
        def _sw_mask(b, h, q_idx, kv_idx, _w=window):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < _w)

        if seq_len == total_len:
            block_size = 128
            nb = (seq_len + block_size - 1) // block_size
            idx = torch.arange(nb, device=device, dtype=torch.int64)
            q_lo = (idx * block_size).unsqueeze(1)
            q_hi = (q_lo + block_size - 1).clamp_max(seq_len - 1)
            k_lo = (idx * block_size).unsqueeze(0)
            k_hi = (k_lo + block_size - 1).clamp_max(seq_len - 1)

            any_valid = (q_hi >= k_lo) & ((q_lo - k_hi) < window)
            q_full_in = (q_lo + block_size) <= seq_len
            k_full_in = (k_lo + block_size) <= seq_len
            all_valid = (
                (q_lo >= k_hi)
                & ((q_hi - k_lo) < window)
                & q_full_in
                & k_full_in
            )
            partial = any_valid & ~all_valid
            col = torch.arange(nb, device=device, dtype=torch.int32).unsqueeze(0)

            def _pack(mask_2d: Tensor) -> tuple[Tensor, Tensor]:
                counts = mask_2d.sum(dim=-1, dtype=torch.int32)
                order = torch.argsort(
                    mask_2d.to(torch.int8), dim=-1, descending=True, stable=True,
                ).to(torch.int32)
                indices = torch.where(
                    col < counts.unsqueeze(1), order, torch.zeros_like(order),
                )
                return counts.view(1, 1, nb), indices.view(1, 1, nb, nb)

            kv_num, kv_idx = _pack(partial)
            full_num, full_idx = _pack(all_valid)
            bmask = BlockMask.from_kv_blocks(
                kv_num_blocks=kv_num,
                kv_indices=kv_idx,
                full_kv_num_blocks=full_num,
                full_kv_indices=full_idx,
                BLOCK_SIZE=block_size,
                mask_mod=_sw_mask,
                seq_lengths=(seq_len, seq_len),
                compute_q_blocks=True,
            )
        else:
            bmask = create_block_mask(
                _sw_mask, B=None, H=None, Q_LEN=seq_len, KV_LEN=total_len,
                device=device, _compile=True,
            )
        if len(_SW_BLOCK_MASK_CACHE) >= 4:
            _SW_BLOCK_MASK_CACHE.clear()
        _SW_BLOCK_MASK_CACHE[key] = bmask
    log_key = (seq_len, window)
    if log_key not in _SW_LOGGED:
        _SW_LOGGED.add(log_key)
        print(
            f"[sliding_window] FlexAttention BlockMask active "
            f"(S={seq_len}, window={window})",
            flush=True,
        )
    return bmask


def _sliding_window_sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    S: int,
    total_len: int,
    past_len: int,
    window: int,
    gqa: bool,
    key_padding_mask: Tensor | None = None,
) -> Tensor:
    """Causal sliding-window SDPA with O(S) FlexAttention on CUDA when S > window."""
    global _COMPILED_FLEX_ATTN
    if (
        q.is_cuda
        and S > window
        and past_len == 0
        and key_padding_mask is None
    ):
        try:
            from torch.nn.attention.flex_attention import flex_attention

            bmask = _get_sw_block_mask(S, total_len, window, q.device)
            if torch.compiler.is_compiling():
                return flex_attention(
                    q, k, v, block_mask=bmask, enable_gqa=gqa,
                )
            if _COMPILED_FLEX_ATTN is None:
                _COMPILED_FLEX_ATTN = torch.compile(flex_attention)
            return _COMPILED_FLEX_ATTN(q, k, v, block_mask=bmask, enable_gqa=gqa)
        except Exception as exc:  # noqa: BLE001
            if S > 16_384:
                raise RuntimeError(
                    f"FlexAttention sliding-window failed at S={S}, "
                    f"window={window} (refusing to allocate dense O(S^2) mask): "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    neg = torch.finfo(q.dtype).min
    qpos = torch.arange(past_len, total_len, device=q.device).view(S, 1)
    kpos = torch.arange(total_len, device=q.device).view(1, total_len)
    masked = (kpos > qpos) | (kpos <= (qpos - window))
    if key_padding_mask is not None:
        B = q.shape[0]
        pad = (key_padding_mask == 0).view(B, 1, total_len)
        masked_b = masked.view(1, S, total_len) | pad
        self_pos = (kpos == qpos).view(1, S, total_len)
        masked_b = masked_b & ~self_pos
        attn_mask = torch.zeros(
            B, 1, S, total_len, device=q.device, dtype=q.dtype,
        ).masked_fill(masked_b.view(B, 1, S, total_len), neg)
    else:
        attn_mask = torch.zeros(
            S, total_len, device=q.device, dtype=q.dtype,
        ).masked_fill(masked, neg)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, enable_gqa=gqa,
    )


def compute_packed_doc_ids_and_positions(
    input_ids: Tensor, eos_token_id: int,
) -> tuple[Tensor, Tensor]:
    """Derive monotonic per-token document IDs and 0-based per-document positions
    from EOS-delimited packed sequences `(B, S)`.

    An EOS token stays in the document it terminates so that document attends
    cleanly up to EOS; the immediately following token begins a new document at
    position 0 (consecutive pad EOS tokens each form isolated 1-token docs).
    """
    _, S = input_ids.shape
    is_new_doc = F.pad(
        input_ids[:, :-1] == eos_token_id, (1, 0), value=False,
    )
    doc_ids = is_new_doc.cumsum(dim=-1)
    idx = torch.arange(S, device=input_ids.device, dtype=torch.long).unsqueeze(0)
    doc_start = torch.where(
        is_new_doc, idx, torch.zeros_like(idx),
    ).cummax(dim=-1).values
    position_ids = idx - doc_start
    return doc_ids, position_ids


_DOC_BMASK_LOGGED: set[tuple[int, int, int | None]] = set()


@torch.compiler.disable
def _build_doc_block_mask(
    doc_ids: Tensor, window: int | None = None,
):
    """Build an exact O(B * (S/128)^2) FlexAttention BlockMask for packed docs.

    Exploits monotonic non-decreasing `doc_ids` `(B, S)` so block `(i, j)`
    overlap is `d_min[i] <= d_max[j]` and full-block inclusion is
    `d_max[i] == d_min[j]` (zero dense S x S allocation; ~4 MB at B=2, S=64K).
    """
    from torch.nn.attention.flex_attention import BlockMask

    B, S = doc_ids.shape
    block_size = 128
    nb = (S + block_size - 1) // block_size
    idx = torch.arange(nb, device=doc_ids.device, dtype=torch.int64)
    lo = idx * block_size
    hi = (lo + block_size - 1).clamp_max(S - 1)
    q_lo = lo.view(1, nb, 1)
    q_hi = hi.view(1, nb, 1)
    k_lo = lo.view(1, 1, nb)
    k_hi = hi.view(1, 1, nb)
    d_min = doc_ids[:, lo]  # (B, nb)
    d_max = doc_ids[:, hi]  # (B, nb)

    any_valid = (q_hi >= k_lo) & (d_min.unsqueeze(2) <= d_max.unsqueeze(1))
    q_full_in = (q_lo + block_size) <= S
    k_full_in = (k_lo + block_size) <= S
    all_valid = (
        (q_lo >= k_hi)
        & (d_max.unsqueeze(2) == d_min.unsqueeze(1))
        & q_full_in
        & k_full_in
    )
    if window is not None:
        any_valid = any_valid & ((q_lo - k_hi) < window)
        all_valid = all_valid & ((q_hi - k_lo) < window)

    partial = any_valid & ~all_valid
    col = torch.arange(nb, device=doc_ids.device, dtype=torch.int32).view(1, 1, nb)

    def _pack(mask_3d: Tensor) -> tuple[Tensor, Tensor]:
        counts = mask_3d.sum(dim=-1, dtype=torch.int32)
        order = torch.argsort(
            mask_3d.to(torch.int8), dim=-1, descending=True, stable=True,
        ).to(torch.int32)
        indices = torch.where(
            col < counts.unsqueeze(-1), order, torch.zeros_like(order),
        )
        return counts.unsqueeze(1), indices.unsqueeze(1)

    kv_num, kv_idx = _pack(partial)
    full_num, full_idx = _pack(all_valid)

    if window is None:
        def _doc_mask(b, h, q_idx, kv_idx, _d=doc_ids):
            return (q_idx >= kv_idx) & (_d[b, q_idx] == _d[b, kv_idx])
    else:
        def _doc_mask(b, h, q_idx, kv_idx, _d=doc_ids, _w=window):
            return (
                (q_idx >= kv_idx)
                & ((q_idx - kv_idx) < _w)
                & (_d[b, q_idx] == _d[b, kv_idx])
            )

    bmask = BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num,
        kv_indices=kv_idx,
        full_kv_num_blocks=full_num,
        full_kv_indices=full_idx,
        BLOCK_SIZE=block_size,
        mask_mod=_doc_mask,
        seq_lengths=(S, S),
        compute_q_blocks=True,
    )
    log_key = (B, S, window)
    if log_key not in _DOC_BMASK_LOGGED:
        _DOC_BMASK_LOGGED.add(log_key)
        print(
            f"[packed_doc] FlexAttention BlockMask active "
            f"(B={B}, S={S}, window={window})",
            flush=True,
        )
    return bmask


def _doc_packed_sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    doc_ids: Tensor,
    window: int | None,
    gqa: bool,
    doc_bmask=None,
) -> Tensor:
    """Causal document-boundary SDPA (optional sliding window) via FlexAttention."""
    global _COMPILED_FLEX_ATTN
    B, _, S, _ = q.shape
    if q.is_cuda and doc_bmask is not None:
        try:
            from torch.nn.attention.flex_attention import flex_attention

            if torch.compiler.is_compiling():
                return flex_attention(
                    q, k, v, block_mask=doc_bmask, enable_gqa=gqa,
                )
            if _COMPILED_FLEX_ATTN is None:
                _COMPILED_FLEX_ATTN = torch.compile(flex_attention)
            return _COMPILED_FLEX_ATTN(q, k, v, block_mask=doc_bmask, enable_gqa=gqa)
        except Exception as exc:  # noqa: BLE001
            if S > 16_384:
                raise RuntimeError(
                    f"FlexAttention packed-doc failed at S={S}, window={window} "
                    f"(refusing to allocate dense O(S^2) mask): "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    neg = torch.finfo(q.dtype).min
    qpos = torch.arange(S, device=q.device).view(1, S, 1)
    kpos = torch.arange(S, device=q.device).view(1, 1, S)
    masked = (kpos > qpos) | (doc_ids.unsqueeze(2) != doc_ids.unsqueeze(1))
    if window is not None:
        masked = masked | ((qpos - kpos) >= window)
    attn_mask = torch.zeros(
        B, 1, S, S, device=q.device, dtype=q.dtype,
    ).masked_fill(masked.unsqueeze(1), neg)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, enable_gqa=gqa,
    )


class StaticLatentCache:
    """Single-buffer static `c_kv` decode cache (50% KV VRAM + post-attn v_from_k).

    Preserves OSRT's 50% KV-VRAM saving (`1` un-rotated `c_kv` buffer of width
    `kv_heads * head_dim` per effective layer instead of separate `K` and `V`
    buffers) while eliminating `torch.cat` allocations and `O(L)` `v_from_k`
    history recomputation by applying the learned `K -> V` transform (`v_from_k`)
    ONCE after the attention-weighted sum on `S=1`.

    Track LC extensions:
      - `grow_slabs=True`: starts at the smallest slab in `slab_sizes` that fits
        `initial_capacity` (default `4K -> 16K -> 64K -> 256K`) and grows on
        demand via `ensure_capacity(required_len)` so short chats stay tiny while
        long sessions scale seamlessly to `256K`.
      - `kv_quant`: optional `'int8'` or `'fp8'` per-token quantised `c_kv`
        storage (another 2x KV VRAM reduction on edge hardware).
      - `last_loop_kv=True`: allocates one latent slot per physical block instead
        of per effective layer (6x reduction at `recursive_loops=6`).
    """

    DEFAULT_SLAB_SIZES: tuple[int, ...] = (4096, 16384, 65536, 262144)

    def __init__(
        self,
        num_layers: int,
        batch: int,
        kv_heads: int,
        head_dim: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        *,
        grow_slabs: bool = False,
        initial_capacity: int | None = None,
        slab_sizes: tuple[int, ...] = DEFAULT_SLAB_SIZES,
        kv_quant: str | None = None,
        last_loop_kv: bool = False,
    ) -> None:
        if kv_quant not in (None, "int8", "fp8"):
            raise ValueError(
                f"kv_quant must be None, 'int8', or 'fp8', got {kv_quant!r}"
            )
        self.num_layers = num_layers
        self.batch = batch
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.kv_dim = kv_heads * head_dim
        self.device = device
        self.compute_dtype = dtype
        self.kv_quant = kv_quant
        self.last_loop_kv = bool(last_loop_kv)
        self.grow_slabs = bool(grow_slabs)
        self.slab_sizes = tuple(sorted(slab_sizes))
        self.hard_max_len = int(max_len)

        if self.grow_slabs:
            target = initial_capacity if initial_capacity is not None else min(max_len, self.slab_sizes[0])
            alloc_len = self._pick_slab(max(1, int(target)))
        else:
            alloc_len = int(max_len)
        self.max_len = alloc_len

        storage_dtype = self._storage_dtype()
        self.c = [
            torch.zeros(batch, alloc_len, self.kv_dim, device=device, dtype=storage_dtype)
            for _ in range(num_layers)
        ]
        self.c_scale: list[Tensor] | None = (
            [
                torch.ones(batch, alloc_len, 1, device=device, dtype=torch.float32)
                for _ in range(num_layers)
            ]
            if kv_quant is not None
            else None
        )
        self.cursor = torch.zeros(1, dtype=torch.long, device=device)
        self.py_cursor: int = 0
        self._written_len: int = 0
        self.kpos = torch.arange(alloc_len, device=device)
        self.key_valid = torch.ones(
            batch, 1, 1, alloc_len, dtype=torch.bool, device=device,
        )
        self.has_left_pad: bool = False
        if not self.grow_slabs:
            try:
                from torch._dynamo import mark_static_address
                tensors = [*self.c, self.cursor, self.kpos, self.key_valid]
                if self.c_scale is not None:
                    tensors.extend(self.c_scale)
                for t in tensors:
                    mark_static_address(t)
            except ImportError:
                pass

    def _storage_dtype(self) -> torch.dtype:
        if self.kv_quant == "int8":
            return torch.int8
        if self.kv_quant == "fp8":
            fp8_dtype = getattr(torch, "float8_e4m3fn", None)
            if fp8_dtype is None:
                raise ValueError("torch.float8_e4m3fn is unavailable in this PyTorch build")
            return fp8_dtype
        return self.compute_dtype

    def _pick_slab(self, needed: int) -> int:
        for s in self.slab_sizes:
            if s >= needed:
                return min(s, self.hard_max_len) if self.hard_max_len >= needed else s
        return max(needed, self.hard_max_len)

    def ensure_capacity(self, required_len: int) -> None:
        """Grow slab-allocated buffers when `required_len` exceeds current `max_len`."""
        if required_len <= self.max_len:
            return
        if not self.grow_slabs:
            raise ValueError(
                f"StaticLatentCache overflow: required {required_len} > max_len={self.max_len}"
            )
        new_len = self._pick_slab(required_len)
        storage_dtype = self._storage_dtype()
        used = min(self.max_len, max(self.py_cursor, self._written_len))
        new_c: list[Tensor] = []
        for buf in self.c:
            nb = torch.zeros(
                self.batch, new_len, self.kv_dim,
                device=self.device, dtype=storage_dtype,
            )
            if used > 0:
                nb[:, :used] = buf[:, :used]
            new_c.append(nb)
        self.c = new_c
        if self.c_scale is not None:
            new_s: list[Tensor] = []
            for sbuf in self.c_scale:
                ns = torch.ones(
                    self.batch, new_len, 1,
                    device=self.device, dtype=torch.float32,
                )
                if used > 0:
                    ns[:, :used] = sbuf[:, :used]
                new_s.append(ns)
            self.c_scale = new_s
        self.kpos = torch.arange(new_len, device=self.device)
        new_kv = torch.ones(
            self.batch, 1, 1, new_len, dtype=torch.bool, device=self.device,
        )
        if used > 0:
            new_kv[:, :, :, :used] = self.key_valid[:, :, :, :used]
        self.key_valid = new_kv
        self.max_len = new_len

    def reset_for_prefill(
        self,
        prompt_len: int,
        attention_mask: Tensor | None = None,
    ) -> None:
        """Reset cursor and key-validity mask in-place after writing prefill latents."""
        self.ensure_capacity(prompt_len)
        self.cursor.fill_(prompt_len)
        self.py_cursor = int(prompt_len)
        self._written_len = int(prompt_len)
        self.key_valid.fill_(True)
        if attention_mask is not None:
            if attention_mask.shape[0] != self.batch or attention_mask.shape[1] != prompt_len:
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} does not match "
                    f"(batch={self.batch}, prompt_len={prompt_len})"
                )
            mask_bool = attention_mask.to(device=self.key_valid.device, dtype=torch.bool)
            self.key_valid[:, 0, 0, :prompt_len].copy_(mask_bool)
            self.has_left_pad = not bool(mask_bool.all())
        else:
            self.has_left_pad = False

    def write_range(self, layer_idx: int, start: int, end: int, c_val: Tensor) -> None:
        """Write prefill latent slice `(B, end-start, kv_dim)` into `layer_idx`."""
        self.ensure_capacity(end)
        if self.kv_quant is None:
            self.c[layer_idx][:, start:end] = c_val.to(self.compute_dtype)
        else:
            q, scale = _quantize_latent(c_val, self.kv_quant)
            self.c[layer_idx][:, start:end] = q
            assert self.c_scale is not None
            self.c_scale[layer_idx][:, start:end] = scale
        if end > self._written_len:
            self._written_len = int(end)

    def advance(self) -> None:
        """Advance past the token just written. Call once per decode forward."""
        self.cursor += 1
        self.py_cursor += 1

    def carry_forward_range(
        self, start_pos: int, end_pos: int, from_loop: int, num_blocks: int
    ) -> None:
        """Propagate halted token latents from `from_loop` into deeper loop slots."""
        if self.last_loop_kv:
            return
        total_loops = len(self.c) // num_blocks
        for dst_loop in range(from_loop + 1, total_loops):
            for b in range(num_blocks):
                src = from_loop * num_blocks + b
                dst = dst_loop * num_blocks + b
                self.c[dst][:, start_pos:end_pos] = self.c[src][:, start_pos:end_pos]
                if self.c_scale is not None:
                    self.c_scale[dst][:, start_pos:end_pos] = self.c_scale[src][:, start_pos:end_pos]

    def layer(self, idx: int) -> "_StaticLatentView":
        return _StaticLatentView(
            c=self.c[idx],
            cursor=self.cursor,
            kpos=self.kpos,
            max_len=self.max_len,
            py_cursor=self.py_cursor,
            c_scale=self.c_scale[idx] if self.c_scale is not None else None,
            kv_quant=self.kv_quant,
            compute_dtype=self.compute_dtype,
            key_valid=self.key_valid,
            has_left_pad=self.has_left_pad,
        )


class _StaticLatentView(NamedTuple):
    """One effective layer's slice of a StaticLatentCache."""

    c: Tensor
    cursor: Tensor
    kpos: Tensor
    max_len: int
    py_cursor: int = 0
    c_scale: Tensor | None = None
    kv_quant: str | None = None
    compute_dtype: torch.dtype = torch.bfloat16
    key_valid: Tensor | None = None
    has_left_pad: bool = False


class RecursiveBlock(nn.Module):
    """Physical transformer block: attention + MoE (no dense FFN).

    FFN path is:
        shared_expert(x)
        + moe_gate * sum_{(t, k) in top_k} gate_{t,k} * expert_{top_idx[t,k]}(x_t)
    wrapped inside MoELayer. Top-k gates are renormalised so they sum to 1
    per token, and tokens exceeding per-expert capacity are dropped from
    that expert's branch (training only; disabled at inference).
    No parallel dense path — shared expert replaces it.
    """

    def __init__(self, config: OSRTConfig, block_idx: int = 0) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.head_dim
        self.kv_heads = config.num_kv_heads
        self.kv_dim = self.kv_heads * self.head_dim
        self.group_size = self.heads // self.kv_heads
        self.recursive_loops = config.recursive_loops
        self.loop_sliding_window = getattr(config, "loop_sliding_window", None)

        # Attention — GQA with an MLA-style compressed K/V latent.
        #   q_proj:    full query projection (heads × head_dim)
        #   kv_down:   compress the hidden state to a single latent of
        #              kv_dim (= kv_heads × head_dim). THIS is the only
        #              thing cached — un-rotated.
        #   v_from_k:  derive V from that same latent (V = W·c + b). Both
        #              K and V are linear functions of one cached latent,
        #              the same expressivity class as DeepSeek MLA's shared
        #              c_KV, at ~half the cache of storing K and V.
        self.norm_attn = nn.RMSNorm(config.dim)
        self.q_proj = nn.Linear(config.dim, self.heads * self.head_dim, bias=False)
        self.kv_down = nn.Linear(config.dim, self.kv_dim, bias=False)
        self.v_from_k = nn.Linear(self.kv_dim, self.kv_dim, bias=True)
        # QK-Norm: per-head RMSNorm on q and k before RoPE+SDPA. Bounds
        # attention logits so they don't explode in bf16/fp8 — protects
        # the downstream MoE router from inheriting pathological hidden
        # states. Per-head (head_dim) is the standard formulation; sharing
        # the norm parameter across heads keeps the addition lightweight
        # (~head_dim params per block) and matches Gemma2/Chameleon.
        self.norm_q = nn.RMSNorm(config.head_dim)
        self.norm_k = nn.RMSNorm(config.head_dim)
        self.out_proj = nn.Linear(config.dim, config.dim, bias=False)

        # Attention sink (docs/ARCHITECTURE.md §6.6). Per-head learnable sink logits,
        # initialised to zeros (sink_logit=0 ⇒ the sink contributes exp(0)=1 to
        # the denominator). The sink adds an extra term to the softmax
        # denominator only — its "value" is zero, so it never enters the
        # numerator/output:
        #   s_{h,i,j} = exp(z_{h,i,j}) / (Σ_k exp(z_{h,i,k}) + exp(sink[h]))
        # This lets a query's weights sum to < 1 (a head can attend to
        # "nothing" when no key is relevant). The parameter is 1D (heads,) →
        # routed to AdamW by build_param_groups with no change there. None when
        # disabled so the standard SDPA path stays bit-identical.
        self.attention_sink = config.attention_sink
        if config.attention_sink:
            self.sink_logits = nn.Parameter(torch.zeros(self.heads))

        # MoE (shared + routed), pre-norm
        self.norm_moe = nn.RMSNorm(config.dim)
        self.moe = MoELayer(config, moe_seed=block_idx, block_idx=block_idx)

        # Gate on the MoE (routed) branch. Reparameterised through
        # softplus so the EFFECTIVE gate is always > 0:
        #   effective = softplus(moe_gate) = log(1 + exp(moe_gate))
        # The raw parameter is initialised to log(e - 1) ≈ 0.5413 so
        # softplus(raw) ≈ 1.0 at step 0 (matches the previous unbounded
        # 1.0 init). Without this constraint the scalar can drift
        # negative under task gradient and zero out the routed branch
        # entirely, recreating the v4 "dense crutch" failure mode where
        # the always-on shared expert does all the work and routed
        # experts receive no learning signal.
        # Read `effective_moe_gate()` (or compute F.softplus(moe_gate)
        # at use sites) to get the actual gate value.
        self.moe_gate = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))

        # Manifold-Constrained Hyper-Connections (one per sub-block, shared
        # across loop iterations). The block then
        # uses the proven standard single-stream residual.

    def effective_moe_gate(self) -> Tensor:
        return F.softplus(self.moe_gate)

    def _effective_window(self, loop_idx: int) -> int | None:
        """Sliding window applies only to middle loops (1..recursive_loops-2)."""
        if (
            self.loop_sliding_window is not None
            and 0 < loop_idx < self.recursive_loops - 1
        ):
            return self.loop_sliding_window
        return None

    def _attention(
        self,
        x_in: Tensor,
        adapter_a: Tensor,
        adapter_b: Tensor,
        adapter_scale: float,
        rope_cos: Tensor,
        rope_sin: Tensor,
        past_key_value: Tensor | None,
        use_cache: bool,
        key_padding_mask: Tensor | None = None,
        loop_idx: int = 0,
        doc_ids: Tensor | None = None,
        doc_bmask_full=None,
        doc_bmask_sw=None,
    ) -> tuple[Tensor, Tensor | None]:
        """Attention sub-block contribution (pre-residual): GQA + MLA latent.

        Returns (out_proj(attn) + adapter, present_latent). The caller adds it
        into the residual stream.
        """
        window = self._effective_window(loop_idx)
        if isinstance(past_key_value, _StaticLayerView):
            return self._attention_static(
                x_in, adapter_a, adapter_b, adapter_scale,
                rope_cos, rope_sin, past_key_value, window=window,
            )
        if isinstance(past_key_value, _StaticLatentView):
            return self._attention_static_latent(
                x_in, adapter_a, adapter_b, adapter_scale,
                rope_cos, rope_sin, past_key_value, window=window,
            )
        B, S, D = x_in.shape
        h = self.norm_attn(x_in)
        # HRA acts on the NORMALISED input. On the raw residual it was
        # un-normalised multiplicative feedback on the stream (write ∝ ‖x‖,
        # gain grows under Muon): the 2026-09-02 ladder measured every HRA
        # arm's blocks writing 50-300x their input and the stream inflating
        # 1e4 per loop, while the no-HRA arm composed residually (~1x).
        adapter_out = (adapter_scale * (h @ adapter_a @ adapter_b)
                       if adapter_a is not None else 0.0)
        q = self.q_proj(h).view(B, S, self.heads, self.head_dim)
        c_kv_new = self.kv_down(h)            # (B, S, kv_dim) — un-rotated latent

        # The cache holds ONLY the un-rotated latent. K and V are recomputed
        # from the full latent every step: RoPE is positional and V-from-K
        # must operate on un-rotated K, so neither may be cached rotated.
        if past_key_value is not None:
            c_kv = torch.cat([past_key_value, c_kv_new], dim=1)  # (B, L+S, kv_dim)
        else:
            c_kv = c_kv_new
        present_kv = c_kv if use_cache else None
        total_len = c_kv.shape[1]
        past_len = total_len - S

        # Derive K and V from the same latent (both linear in c_kv).
        k = c_kv.view(B, total_len, self.kv_heads, self.head_dim)
        v = self.v_from_k(c_kv).view(B, total_len, self.kv_heads, self.head_dim)

        # QK-Norm before RoPE.
        q = self.norm_q(q)
        k = self.norm_k(k)
        # Queries rotate at the new positions [past_len:total_len]; keys were
        # just rebuilt un-rotated, so they rotate over the whole [0:total_len].
        q = apply_rope(
            q, rope_cos[:, past_len:total_len].to(q.dtype),
            rope_sin[:, past_len:total_len].to(q.dtype),
        )
        k = apply_rope(
            k, rope_cos[:, :total_len].to(k.dtype),
            rope_sin[:, :total_len].to(k.dtype),
        )
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # GQA attention: q has `heads`, k/v have `kv_heads`; enable_gqa lets
        # SDPA broadcast KV groups without materialising repeated heads.
        gqa = self.group_size > 1
        if self.attention_sink:
            # Attention sink (docs/ARCHITECTURE.md §6.6): the sink adds an extra term
            # to the softmax denominator only, which SDPA cannot express. Use
            # the manual path so we can apply the exact log-sum-exp rescale.
            # It honours the key-padding mask (left-padded batches) too.
            attn_out = self._attention_with_sink(
                q, k, v, S, total_len, past_len,
                key_padding_mask=key_padding_mask,
            )
        elif doc_ids is not None and S > 1:
            eff_window = (
                window if (window is not None and total_len > window) else None
            )
            active_bmask = (
                doc_bmask_sw
                if (eff_window is not None and doc_bmask_sw is not None)
                else doc_bmask_full
            )
            attn_out = _doc_packed_sdpa(
                q, k, v, doc_ids, eff_window, gqa, doc_bmask=active_bmask,
            )
        elif window is not None and total_len > window:
            attn_out = _sliding_window_sdpa(
                q, k, v, S, total_len, past_len, window, gqa,
                key_padding_mask=key_padding_mask,
            )
        elif key_padding_mask is not None:
            # Left-padded batch (eval): combine causal + key-padding into one
            # additive mask. RoPE is relative, so left-padding preserves the
            # relative positions among the real (contiguous, right-aligned)
            # tokens — no position_ids fix is needed; we only stop queries from
            # attending to pad KEYS. key_padding_mask is (B, total_len), 1=real.
            neg = torch.finfo(q.dtype).min
            qpos = torch.arange(
                past_len, total_len, device=q.device,
            ).view(S, 1)                                   # query abs positions
            kpos = torch.arange(total_len, device=q.device).view(1, total_len)
            causal = (kpos > qpos)                         # (S, total_len)
            pad = (key_padding_mask == 0).view(B, 1, total_len)  # (B,1,total_len)
            masked = causal.view(1, S, total_len) | pad          # (B, S, total_len)
            # Keep each query's own position unmasked so a pad-query row is
            # never fully masked (all -inf → NaN softmax → poisons the cached
            # latent across the 18 effective layers). Real queries are
            # unaffected: their diagonal is already a real key.
            self_pos = (kpos == qpos).view(1, S, total_len)
            masked = masked & ~self_pos
            attn_mask = torch.zeros(
                B, 1, S, total_len, device=q.device, dtype=q.dtype,
            ).masked_fill(masked.view(B, 1, S, total_len), neg)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, enable_gqa=gqa,
            )
        elif past_len > 0 and S > 1:
            attn_mask = torch.full(
                (S, total_len), float("-inf"), device=q.device, dtype=q.dtype,
            )
            attn_mask = torch.triu(attn_mask, diagonal=1 + past_len)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, enable_gqa=gqa,
            )
        elif S > 1 and q.device.type == "mps":
            # PyTorch 2.10 MPS SDPA has a broken is_causal=True kernel in bf16
            # (max|err| > 3.0 vs CPU fp32); an explicit additive upper-triangular
            # causal mask hits the exact path (max|err| ~ 1.9e-3).
            attn_mask = torch.triu(
                torch.full(
                    (S, total_len), float("-inf"), device=q.device, dtype=q.dtype,
                ),
                diagonal=1,
            )
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, enable_gqa=gqa,
            )
        elif S > 1:
            # Explicit branch instead of is_causal=(S > 1): under
            # torch.compile(dynamic=True) S is a SymInt, so (S > 1) is a
            # SymBool, which SDPA rejects (fullgraph break). The `elif`
            # inserts a shape guard -> two specializations (prefill S>1,
            # decode S==1), each passing a plain Python bool. Same math.
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=gqa,
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=False, enable_gqa=gqa,
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(attn_out) + adapter_out, present_kv

    def _attention_static(
        self,
        x_in: Tensor,
        adapter_a: Tensor,
        adapter_b: Tensor,
        adapter_scale: float,
        rope_cos: Tensor,
        rope_sin: Tensor,
        view: _StaticLayerView,
        window: int | None = None,
    ) -> tuple[Tensor, None]:
        """Single-token decode against a StaticKVCache ("speed mode").

        Computes K/V for the NEW token only (the cached history is finished
        post-norm/post-RoPE K/V — position-frozen, never recomputed), writes
        them at the device-side cursor, and runs SDPA over the fixed-length
        buffer with a validity mask. Static shapes + no host sync: the form
        CUDA-graph capture requires. Assumes S == 1 (generate's decode steps).

        Math note: per-position values equal the latent path exactly; only the
        bf16 accumulation order of the new token's v_from_k (GEMV here vs
        history-wide GEMM there) differs -> gate with ppl/logit error.
        """
        B, S, D = x_in.shape
        h = self.norm_attn(x_in)
        # HRA acts on the NORMALISED input. On the raw residual it was
        # un-normalised multiplicative feedback on the stream (write ∝ ‖x‖,
        # gain grows under Muon): the 2026-09-02 ladder measured every HRA
        # arm's blocks writing 50-300x their input and the stream inflating
        # 1e4 per loop, while the no-HRA arm composed residually (~1x).
        adapter_out = (adapter_scale * (h @ adapter_a @ adapter_b)
                       if adapter_a is not None else 0.0)
        q = self.q_proj(h).view(B, S, self.heads, self.head_dim)
        c_new = self.kv_down(h)                              # (B, 1, kv_dim)

        if x_in.is_cuda:
            pos = view.cursor                                # (1,) device-side
            cos = rope_cos.index_select(1, pos)              # (1, 1, 1, hd)
            sin = rope_sin.index_select(1, pos)
            q = apply_rope(self.norm_q(q), cos, sin)
            k_new = apply_rope(
                self.norm_k(c_new.view(B, S, self.kv_heads, self.head_dim)),
                cos, sin,
            )
            v_new = self.v_from_k(c_new).view(B, S, self.kv_heads, self.head_dim)

            # Write the finished K/V at the cursor (in-place, fixed addresses).
            view.k.index_copy_(2, pos, k_new.transpose(1, 2).to(view.k.dtype))
            view.v.index_copy_(2, pos, v_new.transpose(1, 2).to(view.v.dtype))

            # Validity mask over the whole buffer: keep [0, cursor] (or sliding
            # window (cursor-window, cursor] on middle loops), intersected with
            # per-row left-padding validity. Device-side compare, static shape.
            valid = view.kpos <= pos
            if window is not None:
                valid = valid & (view.kpos > (pos - window))
            mask = valid.view(1, 1, 1, view.max_len)
            if view.key_valid is not None:
                mask = mask & view.key_valid
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2).to(view.k.dtype), view.k, view.v,
                attn_mask=mask, enable_gqa=self.group_size > 1,
            )
        else:
            # MPS / CPU (no CUDA-graph stream capture): slice [start:end] directly so
            # Metal's unmasked FlashAttention GQA kernel runs (14.4x faster on
            # Apple Silicon than masked SDPA over the full preallocated span).
            cur = view.py_cursor
            end = cur + S
            start = max(0, end - window) if window is not None else 0
            cos = rope_cos[:, cur:end]
            sin = rope_sin[:, cur:end]
            q = apply_rope(self.norm_q(q), cos, sin)
            k_new = apply_rope(
                self.norm_k(c_new.view(B, S, self.kv_heads, self.head_dim)),
                cos, sin,
            )
            v_new = self.v_from_k(c_new).view(B, S, self.kv_heads, self.head_dim)
            view.k[:, :, cur:end] = k_new.transpose(1, 2).to(view.k.dtype)
            view.v[:, :, cur:end] = v_new.transpose(1, 2).to(view.v.dtype)
            attn_mask = (
                view.key_valid[:, :, :, start:end]
                if (view.has_left_pad and view.key_valid is not None)
                else None
            )
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2).to(view.k.dtype),
                view.k[:, :, start:end],
                view.v[:, :, start:end],
                attn_mask=attn_mask,
                is_causal=False,
                enable_gqa=self.group_size > 1,
            )
        attn_out = attn_out.transpose(1, 2).reshape(B, S, D).to(x_in.dtype)
        return self.out_proj(attn_out) + adapter_out, None

    def write_latent_to_static(
        self,
        c_kv: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        k_buf: Tensor,
        v_buf: Tensor,
    ) -> None:
        """One-time prefill conversion: latent cache -> finished K/V buffers.

        Applies exactly the latent path's K derivation (norm_k then RoPE over
        [0:L]) and V derivation (v_from_k) to the prefill latent, writing the
        results into a StaticKVCache's per-layer buffers at positions [0, L).
        """
        B, L, _ = c_kv.shape
        k = self.norm_k(c_kv.view(B, L, self.kv_heads, self.head_dim))
        k = apply_rope(k, rope_cos[:, :L], rope_sin[:, :L])
        v = self.v_from_k(c_kv).view(B, L, self.kv_heads, self.head_dim)
        k_buf[:, :, :L] = k.transpose(1, 2).to(k_buf.dtype)
        v_buf[:, :, :L] = v.transpose(1, 2).to(v_buf.dtype)

    def _attention_static_latent(
        self,
        x_in: Tensor,
        adapter_a: Tensor,
        adapter_b: Tensor,
        adapter_scale: float,
        rope_cos: Tensor,
        rope_sin: Tensor,
        view: _StaticLatentView,
        window: int | None = None,
    ) -> tuple[Tensor, None]:
        """Single-token decode against a 50%-VRAM `StaticLatentCache`.

        Stores ONLY `c_kv` (`kv_dim` per token) and commutes the full cross-head
        `v_from_k` (`[kv_dim, kv_dim]`) past the attention sum so `K -> V` runs
        once on `S=1` (`O(1)`) instead of across all `L` cached positions.
        Supports optional `int8`/`fp8` latent storage (`view.kv_quant`) and
        sliding-window masking on middle loops (`window`).
        """
        B, S, D = x_in.shape
        h = self.norm_attn(x_in)
        adapter_out = (adapter_scale * (h @ adapter_a @ adapter_b)
                       if adapter_a is not None else 0.0)
        q = self.q_proj(h).view(B, S, self.heads, self.head_dim)
        cdtype = view.compute_dtype if view.kv_quant is not None else view.c.dtype
        c_new = self.kv_down(h).to(cdtype)

        w_vk = _effective_weight(self.v_from_k).to(cdtype)
        w_vk_t = w_vk.view(self.kv_heads, self.head_dim, self.kv_dim).transpose(1, 2)
        b_vk = (
            self.v_from_k.bias.to(cdtype).view(
                1, self.kv_heads, 1, self.head_dim
            )
            if self.v_from_k.bias is not None
            else None
        )
        scale = 1.0 / math.sqrt(self.head_dim)

        if x_in.is_cuda:
            pos = view.cursor
            cos_q = rope_cos.index_select(1, pos)
            sin_q = rope_sin.index_select(1, pos)
            q_rot = apply_rope(self.norm_q(q), cos_q, sin_q).transpose(1, 2)
            if view.kv_quant is None:
                view.c.index_copy_(1, pos, c_new)
                c_storage = view.c
                c_scale_buf = None
            else:
                q_c, s_c = _quantize_latent(c_new, view.kv_quant)
                view.c.index_copy_(1, pos, q_c)
                assert view.c_scale is not None
                view.c_scale.index_copy_(1, pos, s_c)
                c_storage = view.c
                c_scale_buf = view.c_scale

            q_g = q_rot.to(cdtype).view(
                B, self.kv_heads, self.group_size, self.head_dim
            )
            nk_weight = getattr(self.norm_k, "weight", None)
            if (
                can_use_triton_latent_decode(q_g, c_storage)
                and nk_weight is not None
                and view.key_valid is not None
            ):
                # nn.RMSNorm(eps=None) runs internally in fp32 with finfo(float32).eps
                # even on bf16 inputs; finfo(bfloat16).eps (0.0078) distorts small keys.
                rms_eps = (
                    float(self.norm_k.eps)
                    if getattr(self.norm_k, "eps", None) is not None
                    else float(torch.finfo(torch.float32).eps)
                )
                bar_c = fused_static_latent_decode(
                    q_g,
                    c_storage,
                    c_scale_buf,
                    nk_weight,
                    rope_cos[0, : view.max_len, 0, :],
                    rope_sin[0, : view.max_len, 0, :],
                    pos,
                    view.key_valid.view(B, view.max_len),
                    scale=scale,
                    rms_eps=rms_eps,
                    window=window,
                )
            else:
                c_all = (
                    c_storage
                    if c_scale_buf is None
                    else _dequantize_latent(c_storage, c_scale_buf, cdtype)
                )
                c_view = c_all.view(B, view.max_len, self.kv_heads, self.head_dim)
                k_all = apply_rope(
                    self.norm_k(c_view).to(cdtype),
                    rope_cos[:, : view.max_len].to(cdtype),
                    rope_sin[:, : view.max_len].to(cdtype),
                ).transpose(1, 2)
                k_t = k_all.transpose(-1, -2)
                scores = torch.matmul(q_g, k_t) * scale
                valid = view.kpos <= pos
                if window is not None:
                    valid = valid & (view.kpos > (pos - window))
                valid = valid.view(1, 1, 1, view.max_len)
                if view.key_valid is not None:
                    valid = valid & view.key_valid
                scores = scores.float().masked_fill(~valid, float("-inf"))
                probs = (
                    F.softmax(scores, dim=-1)
                    .to(cdtype)
                    .view(B, self.heads, view.max_len)
                )
                bar_c = torch.bmm(probs, c_all).view(
                    B, self.kv_heads, self.group_size, self.kv_dim
                )
            attn_v = torch.einsum("bgrm,gmk->bgrk", bar_c, w_vk_t)
            if b_vk is not None:
                attn_v = attn_v + b_vk
            attn_out = attn_v.reshape(B, S, D).to(x_in.dtype)
        elif (
            x_in.device.type == "mps"
            and view.kv_quant is None
            and window is None
            and not view.has_left_pad
            and (view.py_cursor + S) <= 384
        ):
            # Below L=384 on eager MPS, a single fused Metal FlashAttention GQA
            # kernel avoids 6 separate Python/Metal kernel dispatches per layer
            # while still reading from the same 50%-VRAM `view.c` latent buffer.
            cur = view.py_cursor
            end = cur + S
            q_rot = apply_rope(
                self.norm_q(q), rope_cos[:, cur:end], rope_sin[:, cur:end]
            ).transpose(1, 2)
            view.c[:, cur:end] = c_new
            c_slice = view.c[:, :end]
            k_slice = apply_rope(
                self.norm_k(c_slice.view(B, end, self.kv_heads, self.head_dim)),
                rope_cos[:, :end],
                rope_sin[:, :end],
            ).transpose(1, 2)
            b_lin = (
                self.v_from_k.bias.to(cdtype)
                if self.v_from_k.bias is not None
                else None
            )
            v_slice = (
                F.linear(c_slice, w_vk, b_lin)
                .view(B, end, self.kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            ao = F.scaled_dot_product_attention(
                q_rot.to(cdtype),
                k_slice.to(cdtype),
                v_slice,
                is_causal=False,
                enable_gqa=self.group_size > 1,
            )
            attn_out = ao.transpose(1, 2).reshape(B, S, D).to(x_in.dtype)
        else:
            cur = view.py_cursor
            end = cur + S
            start = max(0, end - window) if window is not None else 0
            span = end - start
            q_rot = apply_rope(
                self.norm_q(q), rope_cos[:, cur:end], rope_sin[:, cur:end]
            ).transpose(1, 2)
            if view.kv_quant is None:
                view.c[:, cur:end] = c_new
                c_slice = view.c[:, start:end]
            else:
                q_c, s_c = _quantize_latent(c_new, view.kv_quant)
                view.c[:, cur:end] = q_c
                assert view.c_scale is not None
                view.c_scale[:, cur:end] = s_c
                c_slice = _dequantize_latent(
                    view.c[:, start:end], view.c_scale[:, start:end], cdtype,
                )
            k_slice = apply_rope(
                self.norm_k(c_slice.view(B, span, self.kv_heads, self.head_dim)),
                rope_cos[:, start:end],
                rope_sin[:, start:end],
            ).transpose(1, 2)
            q_g = q_rot.to(cdtype).view(
                B, self.kv_heads, self.group_size, self.head_dim
            )
            k_t = k_slice.to(cdtype).transpose(-1, -2)
            scores = torch.matmul(q_g, k_t) * scale
            if view.has_left_pad and view.key_valid is not None:
                scores = scores.float().masked_fill(
                    ~view.key_valid[:, :, :, start:end], float("-inf")
                )
            probs = (
                F.softmax(scores.float(), dim=-1)
                .to(cdtype)
                .view(B, self.heads, span)
            )
            bar_c = torch.bmm(probs, c_slice).view(
                B, self.kv_heads, self.group_size, self.kv_dim
            )
            attn_v = torch.einsum("bgrm,gmk->bgrk", bar_c, w_vk_t)
            if b_vk is not None:
                attn_v = attn_v + b_vk
            attn_out = attn_v.reshape(B, S, D).to(x_in.dtype)

        return self.out_proj(attn_out) + adapter_out, None

    def _attention_with_sink(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        S: int,
        total_len: int,
        past_len: int,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Manual GQA attention with a per-head learnable sink (§6.6/§6.7).

        Exact log-sum-exp rescale of the standard attention output. If `out`
        and `lse = log Σ_k exp(z_{i,k})` are the usual (sink-free) attention
        output and per-query log-sum-exp of the scores, then adding exp(sink[h])
        to the denominator simply multiplies the output by
            Σexp(z) / (Σexp(z) + exp(sink)) = sigmoid(lse - sink[h]),
        because the sink's value is zero and so contributes nothing to the
        numerator. We therefore compute the masked scores, derive `out` and
        `lse` from one softmax/logsumexp, and rescale per head.

        flex_attention(return_lse=True) was investigated as the "flash + lse"
        route but on this target (torch 2.12, CPU) it (a) emits a deprecation
        warning for return_lse, (b) without torch.compile materialises the full
        score matrix anyway (no fused-kernel speedup), and (c) needs a custom
        mask_mod to express GQA broadcasting. The manual path below materialises
        the same score matrix, reuses the EXACT causal masking the SDPA path
        uses, and is fully correct; it is O(S·total_len) in memory per head —
        fine for our sequence lengths and the simplest thing that is provably
        right. Inputs q:(B,heads,S,hd), k/v:(B,kv_heads,total_len,hd).
        """
        B, H, _, hd = q.shape
        # Expand GQA groups so every query head sees its KV head. SDPA does this
        # internally via enable_gqa; here we do it explicitly with
        # repeat_interleave on the kv-head dim (groups of `group_size`).
        if self.group_size > 1:
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        scale = 1.0 / math.sqrt(hd)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B,H,S,total_len)

        # Causal masking — identical semantics to the SDPA path. For the
        # cached-decode case the S query positions occupy [past_len:total_len],
        # so a key j is visible to query i iff j <= past_len + i. With S == 1
        # (single-token decode) all `total_len` keys are visible and no causal
        # mask is needed (matches SDPA's is_causal=False branch). A key-padding
        # mask (left-padded batch, 1 = real) additionally hides pad keys, with
        # each query's own position kept visible so a pad-query row is never
        # fully masked (same rule as the SDPA branch).
        if S > 1 or key_padding_mask is not None:
            row = torch.arange(S, device=scores.device).view(S, 1)
            col = torch.arange(total_len, device=scores.device).view(1, total_len)
            keep = (col <= (past_len + row)).view(1, 1, S, total_len)
            if key_padding_mask is not None:
                real = (key_padding_mask != 0).view(B, 1, 1, total_len)
                self_pos = (col == (past_len + row)).view(1, 1, S, total_len)
                keep = (keep & real) | self_pos
            scores = scores.masked_fill(~keep, float("-inf"))

        # Per-query log-sum-exp of the (masked) scores, then standard softmax.
        # Compute in fp32 for a stable exp/log; the sink rescale is sensitive to
        # the lse magnitude. lse: (B,H,S).
        scores_f = scores.float()
        lse = torch.logsumexp(scores_f, dim=-1)
        attn_weights = torch.softmax(scores_f, dim=-1).to(v.dtype)
        out = torch.matmul(attn_weights, v)  # (B,H,S,hd)

        # Sink rescale: multiply each head's output by sigmoid(lse - sink[h]).
        # sink_logits: (H,) → broadcast over (B,H,S). Done in fp32 then cast.
        sink = self.sink_logits.float().view(1, H, 1)
        rescale = torch.sigmoid(lse - sink).unsqueeze(-1).to(out.dtype)
        return out * rescale

    def _moe(
        self, x_in: Tensor, loop_idx: int, token_ids: Tensor | None = None,
    ) -> Tensor:
        """MoE sub-block contribution (pre-residual): shared + gated routed.

        token_ids (B, S) is forwarded to the MoE layer; it is only consumed when
        this block hash-routes, otherwise ignored."""
        h_shared, h_routed = self.moe(
            self.norm_moe(x_in), loop_idx, token_ids=token_ids,
        )
        return h_shared + self.effective_moe_gate() * h_routed

    def forward(
        self,
        x: Tensor,
        adapter_a: Tensor,
        adapter_b: Tensor,
        adapter_scale: float,
        rope_cos: Tensor,
        rope_sin: Tensor,
        loop_idx: int,
        past_key_value: Tensor | None = None,
        use_cache: bool = False,
        token_ids: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        doc_ids: Tensor | None = None,
        doc_bmask_full=None,
        doc_bmask_sw=None,
    ) -> tuple[Tensor, Tensor | None]:
        """Run attention then MoE. `x` is (B, S, D).

        token_ids (B, S) is the optional input-token tensor used only by
        hash-routing blocks; it defaults to None and is otherwise ignored."""
        f_attn, present_kv = self._attention(
            x, adapter_a, adapter_b, adapter_scale,
            rope_cos, rope_sin, past_key_value, use_cache,
            key_padding_mask=key_padding_mask,
            loop_idx=loop_idx,
            doc_ids=doc_ids,
            doc_bmask_full=doc_bmask_full,
            doc_bmask_sw=doc_bmask_sw,
        )
        x = x + f_attn
        x = x + self._moe(x, loop_idx, token_ids=token_ids)
        return x, present_kv


# ── MTP (Multi-Token Prediction) head ───────────────────────────────────


class MTPHead(nn.Module):
    """A single Multi-Token Prediction head (docs/ARCHITECTURE.md §9.3, §11.4).

    Small projection applied to the FINAL post-norm_out hidden state before
    the WEIGHT-TIED LM head (the embedding) turns it into vocab logits. Head
    k predicts the token at offset +(1+k) — i.e. +2, +3, ... — during
    TRAINING only. These params are an auxiliary objective: they densify the
    training signal (DeepSeek-V3/V4) and are DROPPABLE at deployment, since
    inference/generation only ever uses the main +1 LM head.

    Structure per §9.3: RMSNorm(dim) + Linear(dim, dim, bias=False). The
    caller applies the tied embedding (via F.linear) to project to vocab, so
    no separate vocab matrix lives here.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x_final: Tensor) -> Tensor:
        return self.proj(self.norm(x_final))


# ── Main Model ──────────────────────────────────────────────────────────


class OSRTPreTrainedModel(PreTrainedModel):
    """Base class for OSRT models."""

    config_class = OSRTConfig
    base_model_prefix = "model"
    # Gradient checkpointing is managed internally via the private
    # OSRTModel._osrt_grad_ckpt gate (set by the trainer), NOT HF's mechanism —
    # HF's gradient_checkpointing_enable() is not wired to it. Advertise False
    # so HF doesn't attempt its own (which trips post_init and isn't what runs).
    supports_gradient_checkpointing = False
    # Keep each recursive block intact under device_map="auto" sharding.
    _no_split_modules = ["RecursiveBlock"]
    _skip_keys_device_placement = "past_key_values"

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            custom_std = getattr(module, "_osrt_init_std", None)
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=custom_std if custom_std is not None else std,
            )


class OSRTModel(OSRTPreTrainedModel):
    """Core OSRT model (without LM head)."""

    def __init__(self, config: OSRTConfig) -> None:
        super().__init__(config)
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.dim)

        cos, sin = compute_rope_freqs(
            config.max_position_embeddings,
            config.head_dim,
            config.rope_theta,
            scaling=config.rope_scaling,
            attn_mscale=getattr(config, "attn_mscale", 1.0),
        )
        # persistent=True so the rope tables are saved in the checkpoint and
        # restored by from_pretrained. They're derived from config, but HF's
        # from_pretrained builds the skeleton on the meta device and would
        # otherwise materialise these non-loaded buffers as uninitialised
        # garbage (corrupting RoPE on every reloaded model). ~2MB at the real
        # config — negligible. The on-the-fly recompute path still handles
        # seq_len beyond the cached range.
        self.register_buffer("rope_cos", cos, persistent=True)
        self.register_buffer("rope_sin", sin, persistent=True)

        # Physical blocks with distinct block-idx seeds so experts differ
        # across blocks too (not just within a block).
        self.blocks = nn.ModuleList(
            [RecursiveBlock(config, block_idx=bi) for bi in range(config.num_blocks)]
        )

        # Per-pass low-rank adapters (one pair per effective layer). With
        # use_hra=False the lists are empty and every consumer receives None —
        # the block then runs as a pure shared layer, MoEUT-style.
        self.use_hra = config.use_hra
        total_pairs = (config.num_blocks * config.recursive_loops
                       if config.use_hra else 0)
        self.adapters_a = nn.ParameterList(
            [nn.Parameter(torch.randn(config.dim, config.adapter_rank) * 0.01)
             for _ in range(total_pairs)]
        )
        self.adapters_b = nn.ParameterList(
            [nn.Parameter(torch.zeros(config.adapter_rank, config.dim))
             for _ in range(total_pairs)]
        )
        self.adapter_scale = (
            config.adapter_alpha / config.adapter_rank if config.use_hra else 0.0)

        # Recursive-loop collapse telemetry. Per effective layer (loop × block)
        # we record the relative residual update ||Δx|| / ||x|| and the hidden
        # norm ||x||. A deep loop whose update → 0 has collapsed to a no-op.
        # Gated on telemetry_enabled (set per-step by the trainer, like the MoE
        # telemetry) so the hook never runs on normal compiled steps — keeps the
        # B4 fullgraph clean. Populated by forward; read by _collect_moe_metrics.
        self.telemetry_enabled: bool = True
        n_eff = config.num_blocks * config.recursive_loops
        self.last_loop_update_norm: list[float] = [0.0] * n_eff
        self.last_loop_hidden_norm: list[float] = [0.0] * n_eff

        self.norm_loop = nn.RMSNorm(config.dim)
        self.norm_out = nn.RMSNorm(config.dim)

        # Activation checkpointing for the recursive blocks (training-only;
        # the forward guards it with `self.training and not use_cache`).
        #
        # IMPORTANT: gate on our OWN private attribute, NOT the HF-managed
        # `gradient_checkpointing` name. OSRTModel subclasses PreTrainedModel,
        # which manages `gradient_checkpointing` via gradient_checkpointing_
        # enable()/post_init — setting config.gradient_checkpointing=True makes
        # post_init try to enable it and raise (our model doesn't implement
        # HF's hook) or silently no-op (version-dependent). So checkpointing is
        # OFF at construction and the trainer flips this private gate at
        # runtime (run_training). HF never touches `_osrt_grad_ckpt`.
        self._osrt_grad_ckpt = False
        # Optional list of torch.compile'd RecursiveBlock callables used ONLY
        # on the gradient-checkpointed path (plain list, NOT an nn.ModuleList,
        # so state_dict() / named_parameters() keys remain identical).
        self._compiled_blocks: list | None = None

        # Side-effect storage for per-loop auxiliary LM-head losses.
        # Populated by forward() when aux_loop_loss_weight > 0 and the
        # model is in training mode. Consumed by OSRTForCausalLM
        # to compute the aux loss term, and by the train loop for
        # per-loop logging.
        self.last_intermediate_hiddens: list[Tensor] | None = None

    def _get_rope(
        self, required_seq_len: int, device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        if required_seq_len <= self.rope_cos.shape[1]:
            return (
                self.rope_cos[:, :required_seq_len, :, :],
                self.rope_sin[:, :required_seq_len, :, :],
            )
        rope_cos, rope_sin = compute_rope_freqs(
            required_seq_len,
            self.rope_cos.shape[-1],
            theta=getattr(self.config, "rope_theta", 10000.0),
            device=device,
            scaling=getattr(self.config, "rope_scaling", None),
            attn_mscale=getattr(self.config, "attn_mscale", 1.0),
        )
        return (
            rope_cos[:, :required_seq_len, :, :].to(
                device=self.rope_cos.device, dtype=self.rope_cos.dtype,
            ),
            rope_sin[:, :required_seq_len, :, :].to(
                device=self.rope_sin.device, dtype=self.rope_sin.dtype,
            ),
        )

    def _resolve_num_loops(self, num_loops: int | None) -> int:
        """Validate and resolve the variable loop count (docs/ARCHITECTURE.md §12.2).

        The inference-compute knob: run only the first K of the trained
        recursive_loops. None → recursive_loops (the trained/default count,
        bit-identical to the historical path). Otherwise K must satisfy
        1 <= K <= recursive_loops; the aux-per-loop-LM-head training (§9.2)
        makes those reduced-loop outputs usable. Raises on out-of-range K so a
        caller can't silently run a malformed loop count.
        """
        if num_loops is None:
            return self.config.recursive_loops
        if not (1 <= num_loops <= self.config.recursive_loops):
            raise ValueError(
                f"num_loops must be in [1, recursive_loops="
                f"{self.config.recursive_loops}], got {num_loops}"
            )
        return num_loops

    def forward(
        self,
        input_ids: Tensor | None = None,
        past_key_values: list[Tensor] | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        position_ids: Tensor | None = None,
        doc_ids: Tensor | None = None,
        **kwargs,
    ) -> tuple[
        Tensor, list[Tensor], Tensor, Tensor, Tensor,
        list[Tensor] | None,
    ]:
        """Forward pass.

        Args:
            input_ids: (B, S) token ids. Mutually exclusive with `inputs_embeds`.
            past_key_values: per-effective-layer cached latents, or None.
            use_cache: return the per-layer present latents for decode.
            num_loops: optional variable loop count (docs/ARCHITECTURE.md §12.2).
                None → config.recursive_loops (bit-identical to before). When
                set to K (1 <= K <= recursive_loops) only the first K recursive
                loops run before collapse/norm_out + the LM head — the
                controllable inference-compute knob (fewer loops = faster,
                slightly lower quality). Validated by _resolve_num_loops.
                NOTE: when use_cache is on, the cache is built per effective
                layer = num_blocks * loop; a reduced K writes/reads only the
                first K*num_blocks layers, so a multi-call decode (prefill +
                steps) MUST use the same K throughout or the layer indices stop
                lining up. generate() enforces that by threading one num_loops
                through the whole call.
            inputs_embeds: optional (B, S, D) pre-computed embeddings (e.g. for
                multimodal vision-token splicing). Mutually exclusive with
                `input_ids`.

        Returns:
            (hidden, loop_rms, balance_loss, z_loss, seq_balance_loss, presents)
        Each loss is the SUM across all (num_blocks * loops_run) MoE
        applications. The wrapper normalises by that count.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "OSRTModel.forward requires exactly one of input_ids or inputs_embeds"
            )
        # Resolve the variable loop count (§12.2). When None this is exactly
        # recursive_loops, so every downstream count/index is unchanged.
        n_loops_to_run = self._resolve_num_loops(num_loops)

        if inputs_embeds is not None:
            x = inputs_embeds
            S = inputs_embeds.shape[1]
        else:
            x = self.embedding(input_ids)
            S = input_ids.shape[1]
        # The KV cache holds one latent per effective layer that actually ran.
        # With a reduced loop count K only the first K*num_blocks layers exist,
        # so the cache contract is keyed off the loops we are about to run (==
        # recursive_loops in the default path, so this is unchanged there).
        expected_past_layers = self.config.num_blocks * n_loops_to_run

        # Static ("speed mode") cache: fixed post-RoPE K/V buffers + device
        # cursor. Blocks receive per-layer views; the RoPE span is the whole
        # fixed buffer (static shape). Latent validation does not apply.
        static_cache = (
            past_key_values
            if isinstance(past_key_values, (StaticKVCache, StaticLatentCache))
            else None
        )
        past_length = 0
        if static_cache is not None:
            if S != 1:
                raise ValueError(
                    f"{type(static_cache).__name__} requires single-token decode "
                    f"(S == 1), got S={S}."
                )
            if attention_mask is not None:
                raise ValueError(
                    f"{type(static_cache).__name__} does not support attention_mask "
                    "(left-padded batches)."
                )
            if self.config.attention_sink:
                raise ValueError(
                    f"{type(static_cache).__name__} does not implement the "
                    "attention sink; use cache_impl='latent'."
                )
            n_cached_layers = (
                len(static_cache.k)
                if isinstance(static_cache, StaticKVCache)
                else len(static_cache.c)
            )
            last_loop_kv = bool(getattr(static_cache, "last_loop_kv", False))
            expected_static_layers = (
                self.config.num_blocks if last_loop_kv else expected_past_layers
            )
            if n_cached_layers != expected_static_layers:
                raise ValueError(
                    f"{type(static_cache).__name__} has {n_cached_layers} layers, "
                    f"expected {expected_static_layers}."
                )
        elif past_key_values is not None:
            if len(past_key_values) != expected_past_layers:
                raise ValueError(
                    f"Invalid past_key_values: expected "
                    f"{expected_past_layers} entries, "
                    f"got {len(past_key_values)}."
                )
            for idx, layer_past in enumerate(past_key_values):
                if layer_past is None:
                    continue
                if not isinstance(layer_past, torch.Tensor):
                    raise ValueError(
                        f"past_key_values[{idx}] must be a latent Tensor "
                        f"(B, seq, kv_dim)."
                    )
                layer_len = layer_past.shape[1]
                if past_length == 0:
                    past_length = layer_len
                elif layer_len != past_length:
                    raise ValueError(
                        f"KV cache length mismatch at layer {idx}."
                    )

        required_seq_len = (
            static_cache.max_len if static_cache is not None else past_length + S
        )
        # Pass the FULL-range [0:required_seq_len] cos/sin to each block: K is
        # rebuilt un-rotated from the cached latent and must be rotated over
        # the whole span, while Q is rotated only at its new positions. The
        # block slices each internally from past_len.
        cos, sin = self._get_rope(required_seq_len, x.device)
        if position_ids is not None:
            if past_key_values is not None or use_cache:
                raise ValueError(
                    "Custom position_ids is only supported for uncached "
                    "prefill/training."
                )
            cos = cos[0, :, 0, :][position_ids].unsqueeze(2)
            sin = sin[0, :, 0, :][position_ids].unsqueeze(2)

        doc_bmask_full = None
        doc_bmask_sw = None
        if doc_ids is not None:
            if past_key_values is not None or use_cache or attention_mask is not None:
                raise ValueError(
                    "doc_ids packed attention is only supported for uncached "
                    "training/eval without attention_mask."
                )
            if x.is_cuda and S > 1:
                doc_bmask_full = _build_doc_block_mask(doc_ids, window=None)
                loop_sw = getattr(self.config, "loop_sliding_window", None)
                if loop_sw is not None and S > int(loop_sw):
                    doc_bmask_sw = _build_doc_block_mask(
                        doc_ids, window=int(loop_sw),
                    )

        loop_rms: list[Tensor] = []
        total_balance_loss = torch.tensor(0.0, device=x.device)
        total_z_loss = torch.tensor(0.0, device=x.device)
        total_seq_balance_loss = torch.tensor(0.0, device=x.device)

        # Per-loop aux-loss capture (architecture fix for loop collapse).
        # Enabled when config.aux_loop_loss_weight > 0 and training. We
        # capture the hidden state at the END of each non-final loop
        # (after the 3 blocks, BEFORE norm_loop) so the aux LM head can
        # apply norm_out to it and predict the next token from the
        # intermediate representation. Forces gradient signal into
        # loops 0..N-2 instead of letting loop N-1 absorb everything.
        intermediate_hiddens: list[Tensor] = []
        capture_obs = bool(getattr(self, "capture_loop_hiddens", False))
        capture_obs_grad = bool(
            getattr(self, "capture_loop_hiddens_with_grad", False)
        )
        capture_aux = capture_obs or (
            (
                getattr(self.config, "aux_loop_loss_weight", 0.0) > 0.0
                or getattr(self.config, "loop_improvement_loss_weight", 0.0) > 0.0
            )
            and self.training
        )
        loop_normed_hiddens: list[Tensor] = []

        # Loop dropout (stochastic depth). With probability
        # loop_dropout_prob in training, truncate the loop chain to a
        # random length in [min_loops, n_loops_to_run]. The main task
        # loss then flows from a shorter chain's final output, forcing
        # the truncation point loop to be standalone-useful. Complements
        # the aux loss — aux pushes intermediate loops to predict in
        # parallel, dropout makes their predictions become the actual
        # model output some fraction of the time.
        #
        # NOTE: the ceiling here is the ALREADY-resolved n_loops_to_run
        # (== recursive_loops in the default num_loops=None path, so this
        # is bit-identical to before). The §12.2 inference knob and loop
        # dropout compose cleanly: an explicit num_loops=K caps the chain
        # at K, and dropout may only shorten it further. Dropout is
        # training-only, so an inference forward (model.eval()) always runs
        # exactly the resolved n_loops_to_run.
        if (
            self.training
            and getattr(self.config, "loop_dropout_prob", 0.0) > 0.0
            and random.random() < self.config.loop_dropout_prob
        ):
            min_loops = max(2, getattr(self.config, "loop_dropout_min_loops", 3))
            max_loops = n_loops_to_run
            if max_loops > min_loops:
                n_loops_to_run = random.randint(min_loops, max_loops)

        use_ckpt = self._osrt_grad_ckpt and self.training
        if use_ckpt and (use_cache or past_key_values is not None):
            raise ValueError(
                "KV caching is incompatible with gradient checkpointing."
            )
        presents: list[Tensor] | None = [] if use_cache else None

        for loop in range(n_loops_to_run):
            for block_idx, block in enumerate(self.blocks):
                idx = loop * self.config.num_blocks + block_idx
                adapter_a = self.adapters_a[idx] if self.use_hra else None
                adapter_b = self.adapters_b[idx] if self.use_hra else None
                if static_cache is not None:
                    cache_idx = (
                        block_idx
                        if getattr(static_cache, "last_loop_kv", False)
                        else idx
                    )
                    layer_past = static_cache.layer(cache_idx)
                elif past_key_values is not None:
                    layer_past = past_key_values[idx]
                else:
                    layer_past = None

                # Loop-collapse telemetry: snapshot the residual before this
                # block so we can record how much it changes it. Gated on
                # telemetry_enabled — on normal (compiled) steps this is skipped
                # entirely, so the fullgraph stays clean; on log steps it adds
                # the same .item() breaks the MoE telemetry already does.
                collect_loop = self.telemetry_enabled
                if collect_loop:
                    x_prev = x.detach()

                if use_ckpt:
                    # Run compiled blocks on steady-state steps; fall back to
                    # eager block on rare telemetry logging steps (1/25) whose
                    # .item()/.tolist() reads would otherwise fragment the
                    # compiled block into dozens of throwaway Inductor graphs.
                    call_block = (
                        self._compiled_blocks[block_idx]
                        if (self._compiled_blocks is not None and not self.telemetry_enabled)
                        else block
                    )

                    def _block_fn(
                        _x, _a, _b, _cos, _sin,
                        _block=call_block, _scale=self.adapter_scale, _loop=loop,
                        _tok=input_ids, _mask=attention_mask,
                        _doc=doc_ids, _bm_full=doc_bmask_full,
                        _bm_sw=doc_bmask_sw,
                    ):
                        # token_ids, key_padding_mask, and packed doc masks are
                        # captured as closure defaults — none carry a gradient.
                        return _block(
                            _x, _a, _b, _scale, _cos, _sin, _loop,
                            token_ids=_tok, key_padding_mask=_mask,
                            doc_ids=_doc, doc_bmask_full=_bm_full,
                            doc_bmask_sw=_bm_sw,
                        )[0]

                    def _context_fn(_block=block):
                        return (
                            _balance_accumulation(_block.moe, True),
                            _balance_accumulation(_block.moe, False),
                        )

                    x = _checkpoint_block(
                        _block_fn, x, adapter_a, adapter_b, cos, sin,
                        context_fn=_context_fn,
                    )
                else:
                    x, present_kv = block(
                        x, adapter_a, adapter_b,
                        self.adapter_scale, cos, sin,
                        loop_idx=loop,
                        past_key_value=layer_past,
                        use_cache=use_cache,
                        token_ids=input_ids,
                        key_padding_mask=attention_mask,
                        doc_ids=doc_ids,
                        doc_bmask_full=doc_bmask_full,
                        doc_bmask_sw=doc_bmask_sw,
                    )
                    if presents is not None:
                        presents.append(present_kv)

                if collect_loop:
                    base = x_prev.norm().clamp_min(1e-6)
                    upd = (x.detach() - x_prev).norm()
                    self.last_loop_update_norm[idx] = (upd / base).item()
                    self.last_loop_hidden_norm[idx] = base.item()

                # Accumulate router auxiliary losses (Switch balance,
                # Z-loss, sequence-wise balance). Each is set as a
                # side-effect on the MoE module during forward; the
                # wrapper normalises by the number of MoE applications.
                if block.moe.balance_loss is not None:
                    total_balance_loss = total_balance_loss + block.moe.balance_loss
                if block.moe.z_loss is not None:
                    total_z_loss = total_z_loss + block.moe.z_loss
                if block.moe.seq_balance_loss is not None:
                    total_seq_balance_loss = (
                        total_seq_balance_loss + block.moe.seq_balance_loss
                    )

            # Capture pre-norm_loop hidden for aux-loss computation.
            # Only capture non-final loops of THIS forward pass — under
            # loop dropout, the "final" loop varies per batch. The
            # hidden state at position n_loops_to_run - 1 will feed
            # the main LM head, so no aux for it.
            if capture_aux and loop < n_loops_to_run - 1:
                intermediate_hiddens.append(x)

            loop_rms.append(x.float().pow(2).mean().sqrt())
            if loop < n_loops_to_run - 1:
                x = self.norm_loop(x)
                if capture_obs:
                    loop_normed_hiddens.append(x if capture_obs_grad else x.detach())

        x = self.norm_out(x)
        if capture_obs:
            loop_normed_hiddens.append(x if capture_obs_grad else x.detach())
        # Expose intermediate hiddens to the CausalLM wrapper (and observability
        # probes when `self.capture_loop_hiddens = True`).
        self.last_intermediate_hiddens = (
            intermediate_hiddens if capture_aux else None
        )
        self.last_loop_normed_hiddens = (
            loop_normed_hiddens if capture_obs else None
        )
        return (
            x, loop_rms,
            total_balance_loss, total_z_loss, total_seq_balance_loss,
            presents,
        )

    def set_moe_telemetry(self, enabled: bool) -> None:
        """Toggle per-MoE-layer telemetry calculation in forward.

        When disabled, each MoELayer skips its ~21 .item()/.tolist()
        calls — one CUDA sync each on GPU. The training loops set this
        to False on non-logging steps so MoE diagnostics are only paid
        for when actually consumed.

        Consumers (`_collect_moe_metrics`, the MoE telemetry block,
        `monitoring.moe_health`) read the `block.moe.last_*` lists; on
        disabled steps these retain the previous-step values, but no
        consumer reads them on those steps (all reads are inside
        `if should_log:` guards).
        """
        self.telemetry_enabled = enabled  # gates the loop-collapse hook
        for blk in self.blocks:
            blk.moe.telemetry_enabled = enabled


class OSRTForCausalLM(OSRTPreTrainedModel):
    """OSRT with causal LM head. HF-compatible.

    LM head is weight-tied to embeddings (via F.linear with embedding.weight).
    Saves ~50M params vs untied for 32K×1536 embedding. Matches v4.
    """

    def __init__(self, config: OSRTConfig) -> None:
        super().__init__(config)
        self.model = OSRTModel(config)

        # Multi-Token Prediction heads (docs/ARCHITECTURE.md §9.3, §11.4). Created
        # ONLY when mtp_heads > 0 so the default (0) path is bit-identical:
        # the attribute is an empty ModuleList, adds no params, and the loss
        # block below short-circuits. Head k (0-indexed) predicts the token at
        # offset +(2+k). These are training-time-only params — never used at
        # inference (generate() ignores them) and droppable at deployment.
        self.mtp_heads = nn.ModuleList(
            [MTPHead(config.dim) for _ in range(config.mtp_heads)]
        )

        # HF's post_init walks all nn.Linear and calls _init_weights on them,
        # which would overwrite any orthogonal init done in MoELayer.__init__.
        self.post_init()
        # Apply orthogonal per-expert init AFTER post_init so it survives.
        for block in self.model.blocks:
            block.moe.apply_orthogonal_init()

        # Last-forward loss components (for training-loop logging).
        # These are plain tensors, set during forward. The training loop
        # reads them directly instead of us extending the HF ModelOutput.
        self.last_task_loss: Tensor | None = None
        self.last_balance_loss: Tensor | None = None
        self.last_balance_loss_normalised: Tensor | None = None
        self.last_z_loss: Tensor | None = None
        self.last_z_loss_normalised: Tensor | None = None
        self.last_seq_balance_loss: Tensor | None = None
        self.last_seq_balance_loss_normalised: Tensor | None = None
        # Per-loop aux losses (when aux_loop_loss_weight > 0 + training).
        # Indexed loop 0..N-2 (final loop has no aux). Each entry is the
        # raw CE loss for predicting next-token from that loop's hidden.
        self.last_per_loop_aux_losses: list[Tensor] = []
        self.last_aux_loop_total: Tensor | None = None

        # Optional compiled forward for inference (set by
        # optimize_for_inference). generate()/speculative call self._fwd, which
        # dispatches here when present so compilation is actually EXERCISED on
        # the decode path — self.forward() alone bypasses model.compile()'s
        # __call__ wrapping (dynamo compiles __call__, not a direct .forward()).
        self._compiled_forward = None
        # Separate CUDA-graph decode callable (reduce-overhead, static shapes),
        # used by _fwd ONLY for StaticKVCache steps so prefill's grouped GEMM
        # (capture-unsupported) never enters stream capture.
        self._compiled_decode = None
        # MTP telemetry (when mtp_heads > 0 + training + labels). last_mtp_loss
        # is the detached weighted sum added to the training loss; None when MTP
        # is off or the head contributed nothing. last_mtp_losses holds the
        # detached per-head raw CE values (length == config.mtp_heads).
        self.last_mtp_loss: Tensor | None = None
        self.last_mtp_losses: list[Tensor] = []

    def set_moe_telemetry(self, enabled: bool) -> None:
        """Delegate to OSRTModel.set_moe_telemetry — see docstring there."""
        self.model.set_moe_telemetry(enabled)

    def optimize_for_inference(
        self,
        compile_model: bool = True,
        reduce_overhead: bool = False,
    ) -> "OSRTForCausalLM":
        """Prepare this model for fast generation/eval. Returns self.

        Three steps (measured on midtrain3_final, A100, real generate()):
          1. set_moe_telemetry(False) — drops the ~21 .item()/.tolist() CUDA
             syncs per MoE forward (x18 effective layers). These are training
             collapse-guards; at inference they are pure overhead AND their
             .item() calls graph-break torch.compile.
          2. prepack_expert_weights() per block — value-identical; throughput-
             neutral under fullgraph compile so far (see its docstring), kept
             for the post-CUDA-graph regime. One extra bf16 expert copy.
          3. torch.compile(self.forward, fullgraph=True, dynamic=True) into
             self._compiled_forward. MEASURED end-to-end generate(): decode
             b1 5.0 -> 24.2 tok/s, b32 153 -> 705.6, prefill 196 -> 46 ms.
             QUALITY: held-out math ppl unchanged (2.8827 == 2.8827); greedy
             free-generation is NOT bit-reproducible (bf16 fused-reduction
             reorder flips ~4% of argmax near-ties; max|Δlogit|~0.9). Accepted
             tradeoff — gate on ppl/logit error, not token identity.

        NOT applied automatically — training must keep telemetry ON and stay
        uncompiled. Call this only on a model dedicated to inference. Compiles
        lazily on the first forward of each new (batch, seq) shape; a couple of
        warmup forwards amortise it (a cold fullgraph+dynamic trace of this
        model is tens of minutes; persist the inductor cache across runs).
        `mode="reduce-overhead"` (CUDA graphs) is deliberately NOT used —
        capture fails on the MoE data-dependent ops (needs the static-KV-cache
        refactor first).

        IMPORTANT: compiles self.forward into self._compiled_forward, which
        generate()/speculative dispatch to via self._fwd. A bare self.compile()
        would NOT take effect on the decode path — dynamo wraps __call__, but
        generate() historically called self.forward() directly (bypassing it).
        A CompileCounter test guards that generate() actually compiles.

        Sets the same two dynamo flags the training loop sets (train.py, B4
        grouped-GEMM block): torch._grouped_mm's data-dependent per-expert
        offsets otherwise graph-break on .item()/.tolist() — measured at
        inference as ~432 host syncs/token (18 MoE layers x 3 grouped_mm x 8
        offsets) and ~40 graph segments. With the flags, training verified
        fullgraph compiles with 0 breaks; fullgraph=True here asserts the same
        so any future capture-blocker fails loudly instead of silently
        fragmenting the decode step.
        """
        self.eval()
        self.set_moe_telemetry(False)
        # Prepack routed-expert weights (value-identical; throughput-neutral
        # under fullgraph compile so far — see prepack_expert_weights). Call
        # AFTER load_state_dict; buffers are non-persistent, move with .to().
        for blk in self.model.blocks:
            blk.moe.prepack_expert_weights()
        dev_type = next(self.parameters()).device.type
        if compile_model and dev_type != "mps":
            import torch._dynamo as _dynamo
            _dynamo.config.capture_scalar_outputs = True
            _dynamo.config.capture_dynamic_output_shape_ops = True
            # dynamic=True: the latent cache length grows every token; without
            # it dynamo re-specializes (an expensive unbacked-symint compile)
            # per cache length — measured as a >30 min compile stall on A100.
            # One symbolic graph instead. Handles prefill + latent decode.
            self._compiled_forward = torch.compile(
                self.forward, fullgraph=True, dynamic=True,
            )
            if reduce_overhead:
                # SEPARATE CUDA-graph decode callable, used by _fwd only for
                # StaticKVCache steps (generate(cache_impl="static")). Why
                # separate: prefill contains torch._grouped_mm, whose internal
                # CUDA calls are illegal during stream capture
                # (cudaErrorStreamCaptureUnsupported) — the decode step avoids
                # it via _dispatch_bmm, but a shared reduce-overhead callable
                # would try to capture the prefill graph too and die there.
                # Requirements already in place: static shapes/addresses
                # (StaticKVCache + mark_static_address), device-side cursor,
                # and a decode path with no .item()/sync ops (telemetry off,
                # bmm dispatch) — capture_scalar_outputs=True is harmless here
                # because the flag only matters where scalar reads exist.
                self._compiled_decode = torch.compile(
                    self.forward, fullgraph=True, mode="reduce-overhead",
                )
        return self

    def refresh_packed_expert_weights(self, keep_static: bool = True) -> None:
        """Refresh prepacked bf16 expert buffers in-place after an optimizer step.

        Safe to call between RLVR `opt.step()` and CUDA-graph rollouts: updates
        the exact same static buffer addresses so `_compiled_decode` never
        re-captures its CUDA graph or reads stale expert weights.
        """
        for blk in self.model.blocks:
            blk.moe.prepack_expert_weights(keep_static=keep_static)

    def prepare_for_rlvr_rollouts(
        self,
        batch_size: int,
        max_len: int,
        *,
        cache_impl: str = "static_latent",
        kv_quant: str | None = None,
        compile_model: bool = True,
        reduce_overhead: bool = True,
        num_loops: int | None = None,
    ) -> StaticKVCache | StaticLatentCache:
        """Set up reusable CUDA-graph static cache + static-address expert packs.

        Supports both `cache_impl="static_latent"` (OSRT's true single-buffer
        `c_kv` latent cache, 50% VRAM, fused Triton Flash-Decoding + optional
        `kv_quant='fp8'|'int8'`) and `cache_impl="static"` (materialised
        post-RoPE K/V decode scratchpad). Allocates ONE persistent cache reused
        across every turn and step so CUDA graphs capture ONCE and replay with
        zero re-captures after optimizer updates.
        """
        if cache_impl not in ("static", "static_latent"):
            raise ValueError(
                f"cache_impl must be 'static' or 'static_latent', got {cache_impl!r}"
            )
        self.set_moe_telemetry(False)
        self.refresh_packed_expert_weights(keep_static=True)
        dev = next(self.parameters()).device
        if compile_model and dev.type == "cuda":
            import torch._dynamo as _dynamo

            _dynamo.config.capture_scalar_outputs = True
            _dynamo.config.capture_dynamic_output_shape_ops = True
            _dynamo.config.cache_size_limit = max(
                int(getattr(_dynamo.config, "cache_size_limit", 8)), 32,
            )
            if self._compiled_forward is None:
                self._compiled_forward = torch.compile(
                    self.forward, fullgraph=True, dynamic=True,
                )
            if reduce_overhead and self._compiled_decode is None:
                self._compiled_decode = torch.compile(
                    self.forward, fullgraph=True, mode="reduce-overhead",
                )
        n_loops = self.model._resolve_num_loops(num_loops)
        cache_dtype = torch.bfloat16 if dev.type in ("cuda", "mps") else torch.float32
        if cache_impl == "static_latent":
            use_last_loop = bool(self.config.last_loop_kv)
            n_layers = self.config.num_blocks if use_last_loop else self.config.num_blocks * n_loops
            return StaticLatentCache(
                num_layers=n_layers,
                batch=batch_size,
                kv_heads=self.config.num_kv_heads,
                head_dim=self.config.head_dim,
                max_len=max_len,
                device=dev,
                dtype=cache_dtype,
                grow_slabs=False,
                kv_quant=kv_quant,
                last_loop_kv=use_last_loop,
            )
        return StaticKVCache(
            num_layers=self.config.num_blocks * n_loops,
            batch=batch_size,
            kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            max_len=max_len,
            device=dev,
            dtype=cache_dtype,
        )

    def _prefill_exceeds_sliding_window(self, args: tuple, kwargs: dict) -> bool:
        loop_sw = getattr(self.config, "loop_sliding_window", None)
        if loop_sw is None or kwargs.get("past_key_values") is not None:
            return False
        inp = args[0] if args else kwargs.get("input_ids")
        if inp is None:
            inp = kwargs.get("inputs_embeds")
        return isinstance(inp, Tensor) and inp.ndim >= 2 and inp.shape[1] > int(loop_sw)

    def _fwd(self, *args, **kwargs) -> CausalLMOutputWithPast:
        """Dispatch to the compiled forward when inference-optimized, else the
        eager forward. Decode paths (generate/speculative) call this so
        torch.compile is actually exercised — see optimize_for_inference.

        StaticKVCache steps route to the separate CUDA-graph decode callable
        when present (reduce_overhead=True): prefill's grouped GEMM is illegal
        under stream capture, so the two must not share a compiled callable.
        Prefills exceeding `loop_sliding_window` bypass fullgraph compile so
        `_get_sw_block_mask` (`@torch.compiler.disable`) can build the O(S)
        FlexAttention BlockMask without a Dynamo graph-break failure."""
        if self._compiled_decode is not None and isinstance(
            kwargs.get("past_key_values"), (StaticKVCache, StaticLatentCache)
        ):
            return self._compiled_decode(*args, **kwargs)
        if self._compiled_forward is not None and not self._prefill_exceeds_sliding_window(args, kwargs):
            return self._compiled_forward(*args, **kwargs)
        return self.forward(*args, **kwargs)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embedding

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embedding = value

    def forward(
        self,
        input_ids: Tensor | None = None,
        labels: Tensor | None = None,
        past_key_values: list[Tensor | None] | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        position_ids: Tensor | None = None,
        doc_ids: Tensor | None = None,
        pack_eos_boundaries: bool = False,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """Causal-LM forward.

        num_loops (docs/ARCHITECTURE.md §12.2) is the optional variable-loop
        inference knob: None → config.recursive_loops (bit-identical to the
        historical path); K in [1, recursive_loops] runs only the first K
        recursive loops before norm_out + the (tied) LM head. The aux per-loop
        LM-head training (§9.2) is what makes a reduced K still predictive.
        It is threaded straight into OSRTModel.forward, which validates it and
        keys the KV-cache layer count (num_blocks * K) off it — see the note
        there about keeping K consistent across a cached decode.

        When `pack_eos_boundaries=True` (packed SFT at long `seq_len`), EOS
        delimiters split each packed window into independent documents with
        block-sparse FlexAttention isolation and 0-based per-document RoPE
        positions, and cross-boundary labels after EOS are masked to -100.
        """
        if (
            pack_eos_boundaries
            and input_ids is not None
            and past_key_values is None
            and not use_cache
            and doc_ids is None
            and position_ids is None
        ):
            doc_ids, position_ids = compute_packed_doc_ids_and_positions(
                input_ids, self.config.eos_token_id,
            )
        (
            hidden, loop_rms,
            balance_loss, z_loss, seq_balance_loss,
            presents,
        ) = self.model(
            input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            num_loops=num_loops,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            doc_ids=doc_ids,
        )

        # Fused chunked linear-CE (memory). 0 = off (bit-identical to the
        # F.linear+CE path); > 0 routes the aux/MTP head losses — and, with
        # fused_main_head, the main +1 loss — through osrt.fused_ce so only
        # ~1/chunks of the (N, vocab) logits live at once. Same loss +
        # gradients — tests/test_fused_ce.py. When the main head is fused the
        # forward returns logits=None: the full (tokens, vocab) bf16 logits,
        # their fp32 copy and the saved log-softmax were ~16 GB per 32K-token
        # micro-batch at the v7 vocab. `return_logits=True` opts back in.
        fused_ce_chunks = getattr(self.config, "fused_cross_entropy_chunks", 0)
        fuse_main = (
            labels is not None
            and self.training
            and fused_ce_chunks > 0
            and getattr(self.config, "fused_main_head", True)
            and not kwargs.get("return_logits", False)
        )
        # Weight-tied LM head
        logits = None if fuse_main else F.linear(hidden, self.model.embedding.weight)

        # Reset loss attributes (prevent stale values in eval-without-labels)
        self.last_task_loss = None
        self.last_balance_loss = None
        self.last_balance_loss_normalised = None
        self.last_z_loss = None
        self.last_z_loss_normalised = None
        self.last_seq_balance_loss = None
        self.last_seq_balance_loss_normalised = None
        self.last_per_loop_aux_losses = []
        self.last_aux_loop_total = None
        self.last_mtp_loss = None
        self.last_mtp_losses = []

        loss = None
        if labels is not None:
            shift_labels = labels[..., 1:].contiguous()
            if pack_eos_boundaries and input_ids is not None:
                eos_boundary = input_ids[..., :-1] == self.config.eos_token_id
                shift_labels = shift_labels.masked_fill(eos_boundary, -100)
            if fuse_main:
                task_loss = fused_linear_cross_entropy(
                    hidden[:, :-1, :].reshape(-1, hidden.shape[-1]),
                    self.model.embedding.weight,
                    shift_labels.reshape(-1),
                    real_vocab_size=self.config.real_vocab_size,
                    ignore_index=-100,
                    n_chunks=fused_ce_chunks,
                )
            else:
                shift_logits = logits[..., :-1, :self.config.real_vocab_size]
                shift_logits = shift_logits.contiguous().float()
                task_loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.real_vocab_size),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            # Normalise each aux loss by num MoE applications so the
            # coefficient matches per-layer weight (not per-whole-model sum).
            #
            # Use ACTUAL loops run (len(loop_rms)) rather than the configured
            # depth (self.config.recursive_loops). Under loop_dropout_prob > 0
            # the model truncates the loop chain to a random length and only
            # accumulates per-block losses from the loops that executed —
            # dividing by the configured full depth halves the regularizer
            # exactly on the stochastic-depth batches that need it most. The
            # OSRTModel returns loop_rms whose length always equals the number
            # of loops actually run.
            n_moe_layers = self.config.num_blocks * max(1, len(loop_rms))
            balance_norm = balance_loss / n_moe_layers
            z_norm = z_loss / n_moe_layers
            seq_balance_norm = seq_balance_loss / n_moe_layers

            # Per-loop aux LM-head losses (architecture fix). Captures the
            # hidden state at the END of each non-final loop, applies
            # norm_out + the (weight-tied) LM head, and computes CE
            # against the same shifted labels. Adds gradient signal to
            # intermediate loops 0..N-2.
            #
            # Per-loop weighting: if config.per_loop_aux_weights is set
            # (list of length n_intermediate_loops), each loop's CE is
            # multiplied by its weight before summing. Otherwise all
            # intermediate losses use the uniform aux_loop_loss_weight.
            aux_loop_total = torch.tensor(0.0, device=task_loss.device)
            per_loop_aux: list[Tensor] = []
            intermediate_hiddens = self.model.last_intermediate_hiddens
            aux_weight = getattr(self.config, "aux_loop_loss_weight", 0.0)
            per_loop_weights = getattr(
                self.config, "per_loop_aux_weights", None,
            )
            improv_w = getattr(self.config, "loop_improvement_loss_weight", 0.0)
            if (
                self.training
                and (aux_weight > 0.0 or improv_w > 0.0)
                and intermediate_hiddens
            ):
                for i, h_loop in enumerate(intermediate_hiddens):
                    h_norm = self.model.norm_out(h_loop)
                    if fused_ce_chunks > 0:
                        aux_l = fused_linear_cross_entropy(
                            h_norm[:, :-1, :].reshape(-1, h_norm.shape[-1]),
                            self.model.embedding.weight,
                            shift_labels.reshape(-1),
                            real_vocab_size=self.config.real_vocab_size,
                            ignore_index=-100,
                            n_chunks=fused_ce_chunks,
                        )
                    else:
                        h_logits = F.linear(
                            h_norm, self.model.embedding.weight,
                        )
                        h_shift = h_logits[
                            ..., :-1, :self.config.real_vocab_size
                        ].contiguous().float()
                        aux_l = F.cross_entropy(
                            h_shift.view(-1, self.config.real_vocab_size),
                            shift_labels.view(-1),
                            ignore_index=-100,
                        )
                    per_loop_aux.append(aux_l)
                    # Per-loop scaling. When per_loop_weights is set,
                    # use it (must be at least as long as the captured
                    # intermediates); else uniform weight 1.0 (then
                    # the overall aux_weight multiplies the sum).
                    if (
                        per_loop_weights is not None
                        and i < len(per_loop_weights)
                    ):
                        w = per_loop_weights[i]
                    else:
                        w = 1.0
                    aux_loop_total = aux_loop_total + w * aux_l

            # Multi-Token Prediction loss (docs/ARCHITECTURE.md §9.3, §11.4). For
            # head k = 1..mtp_heads, predict the token at offset +(1+k) from the
            # FINAL hidden state `hidden` (post-norm_out, the same state feeding
            # the main +1 LM head). Each head applies its small RMSNorm+Linear
            # projection, then the WEIGHT-TIED embedding (via F.linear) turns it
            # into vocab logits. The targets are `labels` shifted by (1+k); the
            # tail positions that run off the sequence end are dropped (we slice
            # logits to [:, :T-(1+k), :] and labels to [:, (1+k):]). CE is
            # computed in fp32 with ignore_index=-100 to match the main loss.
            # These MTP-head params are TRAINING-TIME ONLY (droppable at
            # deployment); the loss is added to the total only when training.
            mtp_total = torch.tensor(0.0, device=task_loss.device)
            per_mtp: list[Tensor] = []
            if (
                self.training
                and len(self.mtp_heads) > 0
                and self.config.mtp_loss_weight > 0.0
            ):
                seq_len = labels.shape[-1]
                for k, head in enumerate(self.mtp_heads):
                    offset = k + 2  # head k (0-indexed) → future offset +(2+k)
                    # Skip heads whose target offset runs entirely off the
                    # end of this (short) sequence — no positions to predict.
                    if offset >= seq_len:
                        per_mtp.append(
                            torch.tensor(0.0, device=task_loss.device)
                        )
                        continue
                    head_hidden = head(hidden)
                    if fused_ce_chunks > 0:
                        # Fused chunked linear-CE (memory): same loss/grads.
                        # Logits at position i predict token at i+offset, so the
                        # last `offset` positions have no in-range target → drop.
                        mtp_l = fused_linear_cross_entropy(
                            head_hidden[:, :-offset, :].reshape(
                                -1, head_hidden.shape[-1],
                            ),
                            self.model.embedding.weight,
                            labels[..., offset:].reshape(-1),
                            real_vocab_size=self.config.real_vocab_size,
                            ignore_index=-100,
                            n_chunks=fused_ce_chunks,
                        )
                    else:
                        head_logits = F.linear(
                            head_hidden, self.model.embedding.weight,
                        )
                        # Logits at position i predict token at i+offset, so the
                        # last `offset` positions have no in-range target → drop.
                        m_shift_logits = head_logits[
                            ..., :-offset, :self.config.real_vocab_size
                        ].contiguous().float()
                        m_shift_labels = labels[..., offset:].contiguous()
                        mtp_l = F.cross_entropy(
                            m_shift_logits.view(-1, self.config.real_vocab_size),
                            m_shift_labels.view(-1),
                            ignore_index=-100,
                        )
                    per_mtp.append(mtp_l)
                    mtp_total = mtp_total + mtp_l

            # Total loss: add aux losses ONLY during training. Eval loss must
            # be pure task CE so eval perplexity and held-out comparisons
            # aren't polluted by hyperparameter choices. Training loops that
            # want the aux signals at eval time should read the
            # last_*_normalised attributes instead.
            if self.training:
                regress_pen = torch.tensor(0.0, device=task_loss.device)
                if improv_w > 0.0 and per_loop_aux:
                    seq_losses = [*per_loop_aux, task_loss]
                    for idx_l in range(1, len(seq_losses)):
                        prev_l = seq_losses[idx_l - 1].detach()
                        # Monotonicity hinge: zero gradient when loop idx_l
                        # improves over idx_l-1 by >= 0.01 nats; penalises
                        # stalls or regressions specifically.
                        excess = F.relu(seq_losses[idx_l] - prev_l + 0.01)
                        regress_pen = regress_pen + excess / (prev_l + 1e-8)
                loss = (
                    task_loss
                    + self.config.router_aux_loss_coeff * balance_norm
                    + self.config.router_z_loss_coeff * z_norm
                    + self.config.router_seq_balance_loss_coeff
                    * seq_balance_norm
                    + aux_weight * aux_loop_total
                    + self.config.mtp_loss_weight * mtp_total
                    + improv_w * regress_pen
                )
            else:
                loss = task_loss

            # Stash per-loop aux losses (detached) for telemetry.
            self.last_per_loop_aux_losses = [t.detach() for t in per_loop_aux]
            self.last_aux_loop_total = (
                aux_loop_total.detach() if per_loop_aux else None
            )

            # Stash MTP losses (detached) for telemetry. last_mtp_loss is the
            # weighted sum actually added to the training loss; None when MTP is
            # off or contributed nothing. last_mtp_losses holds the per-head raw
            # (unweighted) CE values, one per head (length == config.mtp_heads).
            self.last_mtp_losses = [t.detach() for t in per_mtp]
            self.last_mtp_loss = (
                (self.config.mtp_loss_weight * mtp_total).detach()
                if per_mtp else None
            )

            # Expose components for logging — always set, regardless of mode.
            self.last_task_loss = task_loss.detach()
            self.last_balance_loss = balance_loss.detach()
            self.last_balance_loss_normalised = balance_norm.detach()
            self.last_z_loss = z_loss.detach()
            self.last_z_loss_normalised = z_norm.detach()
            self.last_seq_balance_loss = seq_balance_loss.detach()
            self.last_seq_balance_loss_normalised = seq_balance_norm.detach()

        # Cast to FloatTensor to satisfy HF's type stubs. The runtime types
        # are correct — logits comes from F.linear on a float hidden state,
        # and loss is a scalar float tensor from cross_entropy.
        return CausalLMOutputWithPast(
            loss=cast("torch.FloatTensor | None", loss),
            logits=cast("torch.FloatTensor", logits),
            past_key_values=presents,
            # The post-norm_out hidden, on request only: the MTP-head drafter
            # in _generate_speculative_mtp projects it through the heads.
            hidden_states=(hidden,) if kwargs.get("output_hidden_states") else None,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 512,
        attention_mask: Tensor | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        eos_token_id: int | None = None,
        stop_token_ids: list[int] | None = None,
        repetition_penalty: float = 1.0,
        num_loops: int | None = None,
        speculative: bool = False,
        spec_draft_tokens: int = 4,
        spec_drafter: str = "loops",
        cache_impl: str = "latent",
        kv_quant: str | None = None,
        last_loop_kv: bool | None = None,
        static_cache: StaticKVCache | StaticLatentCache | None = None,
        **kwargs,
    ) -> Tensor:
        """Autoregressive generation with KV cache.

        cache_impl="static" switches decode to the StaticKVCache "speed mode":
        prefill runs the normal latent path once, is converted into fixed
        post-RoPE K/V buffers, and every decode step then touches only the new
        token (no cat, no history recompute, static shapes — CUDA-graph-ready).
        ~2x cache memory; per-position math identical to "latent" (bf16
        accumulation order differs — gate with ppl, not token identity).
        Unsupported with attention_mask (left-padded batches) or speculative.

        The model's forward already supports past_key_values + use_cache
        (per-effective-layer KV cache, num_blocks x loops entries). This
        method does the prefill + decode loop: one full forward over the
        prompt to seed the cache, then one single-token forward per step
        consuming the cache. That turns O(N) per-step attention cost into
        O(1) and is ~3x faster than the non-cached path for a 256-token
        generation on this architecture.

        Defaults are IFEval-safe (greedy, no repetition penalty). Pass
        temperature>0 to sample; top_p < 1 and top_k > 0 gate the
        sample population. Sampling reuses the standard top-k then
        top-p nucleus filtering pattern.

        Caller is expected to set the model to eval mode if they want
        KV drops disabled at the MoE layer — the training vs inference
        switch happens in MoELayer.forward via self.training, which
        .train(False) toggles.

        num_loops (docs/ARCHITECTURE.md §12.2) selects the variable inference
        loop count: None → config.recursive_loops (full quality, default,
        bit-identical to before); K in [1, recursive_loops] runs only the
        first K loops at every step for a speed/quality trade-off. The SAME
        K is threaded through both the prefill and every decode forward, so
        the MLA cache (num_blocks * K latents per token) stays index-consistent
        across the whole call — mixing loop counts mid-generation would
        misalign the per-effective-layer cache and is therefore not allowed.

        speculative (docs/ARCHITECTURE.md §12.3) gates a greedy speculative-decode
        fast path: draft spec_draft_tokens tokens cheaply at
        config.spec_draft_loops loops, then verify them in ONE forward at the
        full loop count, committing the longest matching greedy prefix plus the
        verifier's correction. Default False keeps the standard decode loop
        below bit-identical. The verifier loop count is the full
        config.recursive_loops (or `num_loops` when set, which also caps the
        draft loops). See _generate_speculative for the (documented,
        NOT distribution-preserving) acceptance rule.

        spec_drafter selects WHAT proposes the draft: "loops" (above) or
        "mtp" — the trained MTP heads (config.mtp_heads >= 1) read off the
        final hidden of the last accepted position, so a round is ONE
        forward over 1 + mtp_heads tokens and commits 1..(1 + mtp_heads)
        tokens. Worst case equals plain greedy; best case (1 + mtp_heads)
        tokens per forward. See _generate_speculative_mtp.
        """
        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id

        # Speculative decoding (§12.3) is a separate, self-contained decode
        # loop. It is a GREEDY throughput optimization, so it only makes sense
        # at temperature 0 (or very low temp); we route to it only when asked.
        if speculative:
            # Speculative decoding is a GREEDY throughput path; it does not
            # implement sampling or padded-batch masking. Reject those args
            # rather than silently ignoring them (finding #6).
            if attention_mask is not None:
                raise ValueError(
                    "speculative=True does not support attention_mask "
                    "(left-padded batches)."
                )
            if temperature > 0 or top_p < 1.0 or top_k > 0:
                raise ValueError(
                    "speculative=True is greedy-only; temperature/top_p/top_k "
                    "are not supported."
                )
            if spec_drafter == "mtp":
                return self._generate_speculative_mtp(
                    input_ids, max_new_tokens, eos_token_id, stop_token_ids,
                    repetition_penalty, num_loops,
                )
            if spec_drafter != "loops":
                raise ValueError(
                    f"spec_drafter must be 'loops' or 'mtp', got {spec_drafter!r}")
            return self._generate_speculative(
                input_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                stop_token_ids=stop_token_ids,
                repetition_penalty=repetition_penalty,
                num_loops=num_loops,
                spec_draft_tokens=spec_draft_tokens,
            )

        # Prefill over the prompt, keeping KV cache for decode.
        # HF's CausalLMOutputWithPast types past_key_values as
        # `Cache | None`, but our forward returns a plain list of
        # per-layer latent tensors. Cast locally so ty/mypy line up.
        PastKV = list[Tensor | None]
        context = input_ids[:, -self.config.max_position_embeddings:]
        # Running key-padding mask over the full cached span. Truncated to match
        # the (possibly truncated) prompt context, then extended by 1 (real)
        # per decode step. None → no padding → existing fast paths, bit-identical.
        attn = None
        if attention_mask is not None:
            attn = attention_mask[:, -self.config.max_position_embeddings:]
            # Only LEFT padding is supported: decode reads logits[:, -1] for
            # every row, so the last prompt position must be a real token in
            # every row. Right-padded rows were silently decoded from a pad
            # position (verified 2026-09-29); HF tokenizers pad right by default.
            if not bool(attn[:, -1].all()):
                raise ValueError(
                    "generate() requires LEFT padding: attention_mask[:, -1] "
                    "must be 1 for every row (tokenizer.padding_side='left')."
                )
        if cache_impl in ("static", "static_latent") and self.config.attention_sink:
            raise ValueError(
                f"cache_impl={cache_impl!r} does not implement the attention sink; "
                "use cache_impl='latent' with attention_sink=True."
            )
        out = self._fwd(
            context, use_cache=True, num_loops=num_loops, attention_mask=attn,
        )
        past_key_values = cast("PastKV | None", out.past_key_values)

        # cache_impl="static" (materialised post-RoPE K/V scratchpad) or
        # "static_latent" (single-buffer c_kv latent cache, 50% VRAM + post-attn v_from_k).
        active_static_cache: StaticKVCache | StaticLatentCache | None = None
        if cache_impl in ("static", "static_latent"):
            latents = cast("list[Tensor]", past_key_values)
            B, prompt_len = context.shape
            max_len = prompt_len + max_new_tokens
            mdl = self.model
            cache_dtype = (
                self.model.embedding.weight.dtype
                if context.device.type in ("cuda", "mps")
                else torch.float32
            )
            if cache_impl == "static_latent":
                use_last_loop = bool(
                    self.config.last_loop_kv
                    if last_loop_kv is None
                    else last_loop_kv
                )
                n_cache_layers = (
                    self.config.num_blocks if use_last_loop else len(latents)
                )
                if static_cache is not None:
                    if (
                        not isinstance(static_cache, StaticLatentCache)
                        or len(static_cache.c) != n_cache_layers
                        or static_cache.batch != B
                        or (not static_cache.grow_slabs and static_cache.max_len < max_len)
                    ):
                        raise ValueError(
                            f"Reusable StaticLatentCache mismatch: expected layers={n_cache_layers} "
                            f"batch={B} max_len>={max_len}"
                        )
                    active_static_cache = static_cache
                else:
                    grow_slabs = max_len > 4096 and self._compiled_decode is None
                    active_static_cache = StaticLatentCache(
                        num_layers=n_cache_layers, batch=B,
                        kv_heads=self.config.num_kv_heads,
                        head_dim=self.config.head_dim,
                        max_len=max_len, device=context.device,
                        dtype=cache_dtype,
                        grow_slabs=grow_slabs,
                        initial_capacity=prompt_len + 64 if grow_slabs else None,
                        kv_quant=kv_quant,
                        last_loop_kv=use_last_loop,
                    )
                src_latents = (
                    latents[-self.config.num_blocks:]
                    if use_last_loop
                    else latents
                )
                for idx, c_kv in enumerate(src_latents):
                    active_static_cache.write_range(idx, 0, prompt_len, c_kv)
                active_static_cache.reset_for_prefill(prompt_len, attention_mask=attn)
            else:
                if static_cache is not None:
                    if (
                        not isinstance(static_cache, StaticKVCache)
                        or len(static_cache.k) != len(latents)
                        or static_cache.k[0].shape[0] != B
                        or static_cache.max_len < max_len
                    ):
                        raise ValueError(
                            f"Reusable StaticKVCache mismatch: expected layers={len(latents)} "
                            f"batch={B} max_len>={max_len}"
                        )
                    active_static_cache = static_cache
                else:
                    active_static_cache = StaticKVCache(
                        num_layers=len(latents), batch=B,
                        kv_heads=self.config.num_kv_heads,
                        head_dim=self.config.head_dim,
                        max_len=max_len, device=context.device,
                        dtype=cache_dtype,
                    )
                cos, sin = mdl._get_rope(active_static_cache.max_len, context.device)
                cos = cos.to(latents[0].dtype)
                sin = sin.to(latents[0].dtype)
                for idx, c_kv in enumerate(latents):
                    blk = mdl.blocks[idx % self.config.num_blocks]
                    blk.write_latent_to_static(
                        c_kv, cos, sin,
                        active_static_cache.k[idx],
                        active_static_cache.v[idx],
                    )
                active_static_cache.reset_for_prefill(prompt_len, attention_mask=attn)
            past_key_values = None  # latents no longer needed
            out.past_key_values = None
            del latents

        # Precompute stop tensor if any
        stop_tensor = None
        if stop_token_ids:
            stop_tensor = torch.tensor(list(stop_token_ids), device=input_ids.device)

        # Per-row finished mask. A row is "finished" once it has ever
        # emitted eos_token_id on any decode step. Once finished, we
        # overwrite its next-token with EOS so downstream callers can
        # cleanly truncate, and we stop updating logits for it.
        batch_size = input_ids.shape[0]
        finished = torch.zeros(
            batch_size, dtype=torch.bool, device=input_ids.device,
        )
        logits_tensor = cast(Tensor, out.logits)
        logits_last = (
            logits_tensor[:, -1, :self.config.real_vocab_size].float()
        )
        # Preallocate the output buffer instead of repeatedly torch.cat-ing
        # a 1-token column onto a growing tensor. The old pattern paid
        # O(prompt + step) memory bandwidth on EVERY decode step. With a
        # 400-token rollout that's ~80,000 copied positions vs the new
        # cost of one preallocation + in-place writes. Cursor tracks the
        # next-write position; we slice generated[:, :cursor] for
        # repetition-penalty / return so the unwritten tail (zero-filled)
        # never leaks into observable output.
        total_len = input_ids.shape[1] + max_new_tokens
        generated = torch.zeros(
            batch_size, total_len,
            dtype=input_ids.dtype, device=input_ids.device,
        )
        generated[:, :input_ids.shape[1]] = input_ids
        cursor = input_ids.shape[1]

        for step_idx in range(max_new_tokens):
            if step_idx > 0:
                # Decode: pass only the newest token + existing cache.
                new_tok = generated[:, cursor - 1:cursor]
                # Don't trim past_key_values when the cache exceeds
                # max_position_embeddings — left-truncating the cache
                # shifts the absolute RoPE indices that the forward
                # derives from past_key_values[idx].shape[1] (the
                # past_length read in OSRTModel.forward), so cached K
                # (rotated at original absolute positions) and the new K
                # (rotated at the post-trim shifted index) end up in
                # different positional bases and attention breaks.
                # The forward already handles required_seq_len > the
                # precomputed RoPE range by recomputing cos/sin on demand
                # (the else-branch of the rope_cos slice), so letting the
                # cache grow naturally is safe. Memory cost grows with generation
                # length; if that becomes a constraint, the right fix
                # is sliding-window with re-rotation, not a naive trim.
                if attn is not None and active_static_cache is None:
                    # New token is always real → append a 1 to the mask so the
                    # cached pad columns stay masked as the span grows.
                    attn = torch.cat(
                        [attn, torch.ones(
                            batch_size, 1, dtype=attn.dtype, device=attn.device,
                        )],
                        dim=1,
                    )
                if active_static_cache is not None:
                    if isinstance(active_static_cache, StaticLatentCache):
                        active_static_cache.ensure_capacity(active_static_cache.py_cursor + 1)
                    out = self._fwd(
                        new_tok,
                        past_key_values=active_static_cache,
                        use_cache=False,
                        num_loops=num_loops,
                    )
                    active_static_cache.advance()
                else:
                    out = self._fwd(
                        new_tok,
                        past_key_values=past_key_values,
                        use_cache=True,
                        num_loops=num_loops,
                        attention_mask=attn,
                    )
                    past_key_values = cast("PastKV | None", out.past_key_values)
                logits_tensor = cast(Tensor, out.logits)
                logits_last = (
                    logits_tensor[:, -1, :self.config.real_vocab_size].float()
                )

            # Repetition penalty (disabled by default). Vectorised so the
            # cost stays O(B*T) on-device instead of O(B*|set|) Python-loop
            # overhead per decode step. gather pulls each previously-seen
            # token's current logit, scales it, and scatters back. When a
            # token id appears multiple times in `generated[b]` the same
            # scaled value is written for every occurrence, so last-write-
            # wins on scatter is safe — semantically identical to the
            # original "apply once per unique id" loop.
            if repetition_penalty != 1.0:
                vocab = logits_last.shape[-1]
                # Slice to the actually-written portion — the preallocated
                # tail (zeros) would otherwise penalise token 0 every step.
                already = generated[:, :cursor]
                gen_clamped = already.clamp(max=vocab - 1)
                in_vocab = (already < vocab)
                score = torch.gather(logits_last, 1, gen_clamped)
                penalised = torch.where(
                    score > 0,
                    score / repetition_penalty,
                    score * repetition_penalty,
                )
                # Where the gathered position was out-of-vocab, write the
                # original score back (no-op) so scatter doesn't corrupt
                # in-vocab logits with garbage from clamped indices.
                penalised = torch.where(in_vocab, penalised, score)
                logits_last = logits_last.clone()
                logits_last.scatter_(1, gen_clamped, penalised)

            if temperature > 0:
                next_logits = logits_last / temperature
                if top_k > 0:
                    topk_vals, _ = torch.topk(
                        next_logits, min(top_k, next_logits.size(-1)),
                    )
                    next_logits[
                        next_logits < topk_vals[:, -1:]
                    ] = float("-inf")
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        next_logits, descending=True,
                    )
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumprobs = torch.cumsum(sorted_probs, dim=-1)
                    sorted_mask = cumprobs - sorted_probs >= top_p
                    sorted_logits[sorted_mask] = float("-inf")
                    next_logits.scatter_(1, sorted_indices, sorted_logits)
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits_last.argmax(dim=-1, keepdim=True)

            # Force already-finished rows to keep emitting EOS so the
            # tensor stays rectangular, their completion is stable, and
            # we stop polluting them with extra tokens.
            if eos_token_id is not None:
                next_token = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_token, eos_token_id),
                    next_token,
                )

            # In-place write into the preallocated buffer (no growing
            # tensor copy). next_token is (B, 1); generated[:, c:c+1] is
            # the matching slice — copy_ keeps the dtype/layout sane.
            generated[:, cursor:cursor + 1].copy_(next_token)
            cursor += 1

            # Per-row termination. A row is finished once it has EVER
            # emitted EOS or any stop_token_id — we track that in
            # `finished` and break only when every row has finished at
            # some point, not only when all rows happen to emit a stop
            # token on the same step.
            #
            # stop_token_ids/stop_tensor lets callers stop on chat-contract
            # markers such as <|/answer|>, <|end_turn|> or <|user|> (ids in
            # osrt.tokenizer_contract). Useful because distilled models often
            # generate additional answer blocks after the first one or try to
            # start a new user turn — stopping on those keeps output clean.
            nt = next_token.squeeze(-1)
            if eos_token_id is not None:
                finished = finished | (nt == eos_token_id)
            if stop_tensor is not None:
                finished = finished | torch.isin(nt, stop_tensor)
            if ((eos_token_id is not None or stop_tensor is not None)
                    and bool(finished.all())):
                break

        # Slice to actually-written length so the preallocated tail
        # (zeros) never leaks into callers.
        return generated[:, :cursor]

    @torch.no_grad()
    def _mtp_drafts(self, hidden_pos: Tensor) -> Tensor:
        """Greedy draft tokens from the MTP heads at ONE position.

        hidden_pos: (B, dim) post-norm_out hidden at the last accepted
        position. Head k predicts the token at offset +(2+k) from that
        position, i.e. the tokens FOLLOWING the verifier's own +1 prediction
        there. Returns (B, mtp_heads) token ids over the real vocab.
        """
        cols = []
        for head in self.mtp_heads:
            logits = F.linear(head(hidden_pos), self.model.embedding.weight)
            logits = logits[:, :self.config.real_vocab_size].float()
            cols.append(logits.argmax(dim=-1, keepdim=True))
        return torch.cat(cols, dim=1)

    def _generate_speculative_mtp(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        eos_token_id: int | None,
        stop_token_ids: list[int] | None,
        repetition_penalty: float,
        num_loops: int | None,
    ) -> Tensor:
        """Greedy self-speculative decoding drafted by the MTP heads.

        Same GREEDY-ONLY contract and the same cache bookkeeping as
        _generate_speculative; the difference is where the draft comes from
        and what a round costs.

        Round r has `pending` (the last committed token, not yet in the cache)
        and drafts d_1..d_K (K = mtp_heads) proposed by the heads at the
        previous round's accepted position. ONE full forward over
        [pending, d_1..d_K] yields the verifier's greedy prediction at every
        position: pred_0 is the token after pending (checked against d_1),
        pred_i against d_{i+1}, and pred_K is the bonus token if all match.
        Commit the matched prefix plus the verifier's token at the first
        mismatch (or the bonus). The next round's drafts are the heads applied
        to the hidden at input position `accept` — the position whose +1
        prediction is the token just committed — so they propose the tokens
        that follow it. No separate draft forward exists: the drafter is a
        projection of a hidden the verifier computed anyway.

        Per forward this commits 1 + a tokens, a in [0, K]: worst case is
        exactly plain greedy, best case 1 + K. With K = 2 that is a 3x ceiling.

        The first round's drafts come from a prefill over the WHOLE prompt:
        its last hidden gives both the first committed token (main head) and
        the heads' proposals for the two after it.

        Statistics land in self.last_spec_stats: rounds, tokens, drafts
        offered/accepted, acceptance rate and tokens per forward.
        """
        if len(self.mtp_heads) == 0:
            raise ValueError(
                "spec_drafter='mtp' needs config.mtp_heads >= 1; this model "
                "has none")
        PastKV = list[Tensor | None]

        def _trunc(past: "PastKV | None", length: int) -> "PastKV | None":
            if past is None or length <= 0:
                return None
            return [None if p is None else p[:, :length, :] for p in past]

        full_loops = self.model._resolve_num_loops(num_loops)
        context = input_ids[:, -self.config.max_position_embeddings:]
        prefix_head = input_ids[:, : input_ids.shape[1] - context.shape[1]]
        batch_size = context.shape[0]
        device = context.device
        K = len(self.mtp_heads)
        stop_tensor = None
        if stop_token_ids:
            stop_tensor = torch.tensor(list(stop_token_ids), device=device)

        def _greedy(logits_row: Tensor, gen: Tensor) -> Tensor:
            logits_last = logits_row[:, :self.config.real_vocab_size].float()
            if repetition_penalty != 1.0:
                full_gen = (
                    torch.cat([prefix_head, gen], dim=1)
                    if prefix_head.shape[1] > 0
                    else gen
                )
                vocab = logits_last.shape[-1]
                gen_clamped = full_gen.clamp(max=vocab - 1)
                in_vocab = (full_gen < vocab)
                score = torch.gather(logits_last, 1, gen_clamped)
                penalised = torch.where(
                    score > 0, score / repetition_penalty, score * repetition_penalty,
                )
                penalised = torch.where(in_vocab, penalised, score)
                logits_last = logits_last.clone()
                logits_last.scatter_(1, gen_clamped, penalised)
            return logits_last.argmax(dim=-1, keepdim=True)

        generated = context.clone()
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        stats = {"rounds": 0, "forwards": 0, "tokens": 0,
                 "drafts_offered": 0, "drafts_accepted": 0}

        # Prefill over the whole prompt: cache covers every prompt token, the
        # last hidden gives the first committed token and the first drafts.
        pf = self._fwd(
            context, use_cache=True, num_loops=full_loops,
            output_hidden_states=True,
        )
        stats["forwards"] += 1
        verify_past = cast("PastKV | None", pf.past_key_values)
        cache_len = context.shape[1]
        last_hidden = cast(tuple, pf.hidden_states)[0][:, -1, :]
        first = _greedy(cast(Tensor, pf.logits)[:, -1, :], generated)
        if eos_token_id is not None:
            finished = finished | (first.squeeze(-1) == eos_token_id)
        if stop_tensor is not None:
            finished = finished | torch.isin(first.squeeze(-1), stop_tensor)
        generated = torch.cat([generated, first], dim=1)
        produced = 1
        stats["tokens"] = 1
        drafts = self._mtp_drafts(last_hidden)  # (B, K)

        while produced < max_new_tokens and not (
            (eos_token_id is not None or stop_tensor is not None)
            and bool(finished.all())
        ):
            pending = generated[:, -1:]
            verify_input = torch.cat([pending, drafts], dim=1)  # (B, K+1)
            vv = self._fwd(
                verify_input, past_key_values=verify_past, use_cache=True,
                num_loops=full_loops, output_hidden_states=True,
            )
            stats["forwards"] += 1
            stats["rounds"] += 1
            verify_past_full = cast("PastKV | None", vv.past_key_values)
            v_logits = cast(Tensor, vv.logits)  # (B, K+1, vocab)
            v_hidden = cast(tuple, vv.hidden_states)[0]  # (B, K+1, dim)
            if repetition_penalty == 1.0:
                verify_preds = v_logits[
                    :, :, :self.config.real_vocab_size].float().argmax(dim=-1)
            else:
                preds, running = [], generated
                for i in range(K + 1):
                    vt = _greedy(v_logits[:, i, :], running)
                    preds.append(vt)
                    running = torch.cat([running, vt], dim=1)
                verify_preds = torch.cat(preds, dim=1)
            all_match = (drafts == verify_preds[:, :K]).all(dim=0)  # (K,)
            mismatches = (~all_match).nonzero(as_tuple=True)[0]
            accept = int(mismatches[0].item()) if mismatches.numel() > 0 else K
            stats["drafts_offered"] += K
            stats["drafts_accepted"] += accept

            new_cols = [drafts[:, i:i + 1] for i in range(accept)]
            new_cols.append(verify_preds[:, accept:accept + 1])
            new_cols = new_cols[:max_new_tokens - produced]
            for col in new_cols:
                if eos_token_id is not None:
                    col = torch.where(finished.unsqueeze(-1),
                                      torch.full_like(col, eos_token_id), col)
                t = col.squeeze(-1)
                if eos_token_id is not None:
                    finished = finished | (t == eos_token_id)
                if stop_tensor is not None:
                    finished = finished | torch.isin(t, stop_tensor)
                generated = torch.cat([generated, col], dim=1)
                produced += 1
                # Stop committing once every row has finished — the plain
                # greedy loop stops at that step, so the outputs match to the
                # token (the remaining columns would only be forced EOS).
                if (
                    (eos_token_id is not None or stop_tensor is not None)
                    and bool(finished.all())
                ):
                    break
            stats["tokens"] = produced

            # Keep the cache through the accepted prefix (+ pending), and take
            # the next drafts from the hidden at the accepted position.
            keep = cache_len + accept + 1
            verify_past = _trunc(verify_past_full, keep)
            cache_len = keep
            drafts = self._mtp_drafts(v_hidden[:, accept, :])

        offered = max(stats["drafts_offered"], 1)
        stats["acceptance_rate"] = stats["drafts_accepted"] / offered
        stats["tokens_per_forward"] = stats["tokens"] / max(stats["forwards"], 1)
        self.last_spec_stats = stats
        max_len = context.shape[1] + max_new_tokens
        trimmed = generated[:, :max_len]
        if prefix_head.shape[1] > 0:
            return torch.cat([prefix_head, trimmed], dim=1)
        return trimmed

    def _generate_speculative(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        eos_token_id: int | None,
        stop_token_ids: list[int] | None,
        repetition_penalty: float,
        num_loops: int | None,
        spec_draft_tokens: int,
    ) -> Tensor:
        """Greedy speculative decoding via a low-loop draft (§12.3).

        ┌──────────────────────────────────────────────────────────────────┐
        │ GREEDY-ONLY / NOT DISTRIBUTION-PRESERVING.                         │
        │                                                                    │
        │ Real speculative *sampling* (Leviathan et al. 2023, Chen et al.    │
        │ 2023) accepts/rejects each drafted token with a probabilistic      │
        │ correction so the emitted sequence is distributed EXACTLY as       │
        │ sampling from the verifier alone. This routine instead accepts the │
        │ longest GREEDY-matching prefix and emits the verifier's greedy     │
        │ argmax on the first mismatch. That is provably identical to plain  │
        │ greedy (temperature 0) decoding from the verifier, but it is NOT a │
        │ valid sampler for temperature > 0 — it is a throughput trick for   │
        │ greedy / very-low-temperature generation only. generate() routes   │
        │ here only when the caller passes speculative=True.                 │
        └──────────────────────────────────────────────────────────────────┘

        Mechanism. The verifier runs the full loop count (num_loops or
        config.recursive_loops); the drafter runs config.spec_draft_loops
        loops, which the aux per-loop LM-head training (§9.2) makes predictive.
        Each round:
          1. DRAFT — autoregressively greedy-decode `D = spec_draft_tokens`
             tokens one at a time at the cheap draft loop count, advancing a
             draft-side MLA cache.
          2. VERIFY — run ONE full-loop forward over the D drafted tokens to
             get the verifier's greedy prediction at each drafted position in
             parallel.
          3. COMMIT — accept a draft while it equals the verifier's greedy
             token. On the first mismatch emit the verifier's token and stop;
             if all D match, additionally emit the verifier's bonus token for
             the position after the block (a free extra token — the hallmark
             speculative speed-up).

        Cache handling. Two independent MLA caches are kept because the cache
        is loop-count-specific (num_blocks * loops latents per token): a draft
        cache at the draft loop count and a verify cache at the full loop
        count. Each is a list of (B, seq, kv_dim) latent tensors, so it can be
        TRUNCATED along the sequence axis. The verifier forward over the draft
        block advances the verify cache by D tokens; the accepted-prefix
        latents are exactly correct (an accepted draft equals the verifier's
        prediction, i.e. the actually-committed token), so we keep them and
        slice off the stale tail past the acceptance point. MoE capacity drops
        are disabled in eval (MoELayer.forward), so the one-shot parallel
        verify reproduces what a token-by-token decode would have produced and
        the acceptance check is exact.
        """
        PastKV = list[Tensor | None]

        def _trunc(past: "PastKV | None", length: int) -> "PastKV | None":
            """Slice every per-layer latent to the first `length` positions
            along the sequence axis (dim=1). The MLA cache is plain tensors,
            so a stale speculative tail is just a view away from being dropped."""
            if past is None or length <= 0:
                return None
            return [
                None if p is None else p[:, :length, :] for p in past
            ]

        # The drafter may not exceed the verifier's loop count. When the caller
        # caps the verifier via num_loops, the draft loop count is min(draft,
        # cap) so the draft never runs MORE compute than the verifier.
        full_loops = self.model._resolve_num_loops(num_loops)
        draft_loops = min(self.config.spec_draft_loops, full_loops)

        context = input_ids[:, -self.config.max_position_embeddings:]
        prefix_head = input_ids[:, : input_ids.shape[1] - context.shape[1]]
        batch_size = context.shape[0]
        device = context.device
        D = spec_draft_tokens

        # Precompute stop tensor if any
        stop_tensor = None
        if stop_token_ids:
            stop_tensor = torch.tensor(list(stop_token_ids), device=device)

        def _greedy(logits_row: Tensor, gen: Tensor) -> Tensor:
            """Greedy next-token from a (B, vocab) logit row, with the same
            optional repetition penalty math as generate() so the two paths
            agree token-for-token at temperature 0."""
            logits_last = logits_row[:, :self.config.real_vocab_size].float()
            if repetition_penalty != 1.0:
                full_gen = (
                    torch.cat([prefix_head, gen], dim=1)
                    if prefix_head.shape[1] > 0
                    else gen
                )
                vocab = logits_last.shape[-1]
                gen_clamped = full_gen.clamp(max=vocab - 1)
                in_vocab = (full_gen < vocab)
                score = torch.gather(logits_last, 1, gen_clamped)
                penalised = torch.where(
                    score > 0,
                    score / repetition_penalty,
                    score * repetition_penalty,
                )
                penalised = torch.where(in_vocab, penalised, score)
                logits_last = logits_last.clone()
                logits_last.scatter_(1, gen_clamped, penalised)
            return logits_last.argmax(dim=-1, keepdim=True)  # (B, 1)

        # CACHE INVARIANT (matches the standard decode loop above):
        #   at the TOP of every round, verify_past / draft_past each cover the
        #   first `cache_len` positions of `generated`, where
        #       cache_len == generated.shape[1] - 1
        #   i.e. the cache holds every committed token EXCEPT the most recent
        #   one, which is the pending input for the round. We prefill over
        #   context[:, :-1] and keep the final prompt token uncached to
        #   establish that invariant.
        prompt_len = context.shape[1]
        generated = context.clone()
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        stats = {
            "rounds": 0,
            "forwards": 0,
            "draft_forwards": 0,
            "tokens": 0,
            "drafts_offered": 0,
            "drafts_accepted": 0,
        }
        if prompt_len > 1:
            seed = context[:, :-1]
            v_out = self._fwd(seed, use_cache=True, num_loops=full_loops)
            verify_past = cast("PastKV | None", v_out.past_key_values)
            d_out = self._fwd(seed, use_cache=True, num_loops=draft_loops)
            draft_past = cast("PastKV | None", d_out.past_key_values)
            stats["forwards"] += 1
            stats["draft_forwards"] += 1
            cache_len = prompt_len - 1
        else:
            # A length-1 prompt has nothing to pre-cache; both caches start
            # empty and the single token is the first pending input.
            verify_past = None
            draft_past = None
            cache_len = 0

        produced = 0
        while produced < max_new_tokens:
            pending = generated[:, -1:]  # the one uncached committed token

            # ── 1. DRAFT D tokens at the cheap loop count ──
            # Each draft forward feeds one token + the draft cache. After the
            # block, draft_past covers cache_len + D positions: the pending
            # token plus drafts 0..D-2 (drafts[D-1] is the last OUTPUT, not yet
            # an input).
            draft_input = pending
            running = generated
            draft_tokens: list[Tensor] = []
            for _ in range(D):
                dd = self._fwd(
                    draft_input, past_key_values=draft_past,
                    use_cache=True, num_loops=draft_loops,
                )
                stats["draft_forwards"] += 1
                draft_past = cast("PastKV | None", dd.past_key_values)
                dtok = _greedy(cast(Tensor, dd.logits)[:, -1, :], running)
                draft_tokens.append(dtok)
                running = torch.cat([running, dtok], dim=1)
                draft_input = dtok
            drafts = torch.cat(draft_tokens, dim=1)  # (B, D)

            # ── 2. VERIFY all D drafts in ONE full-loop forward ──
            # Input is [pending, draft_0, ..., draft_{D-1}] (D + 1 tokens). The
            # verifier's logits at input position i predict the token that
            # follows the i-th input, so:
            #   v_logits[:, i]   for i in 0..D-1  → the verifier's greedy
            #                    proposal for the SAME slot drafts[:, i] fills.
            #   v_logits[:, D]   (fed draft_{D-1}) → the BONUS token that
            #                    follows the whole accepted block.
            # The forward grows verify_past by D + 1 positions; we keep only the
            # accepted prefix's latents (drop the speculative tail).
            verify_input = torch.cat([pending, drafts], dim=1)  # (B, D+1)
            vv = self._fwd(
                verify_input, past_key_values=verify_past,
                use_cache=True, num_loops=full_loops,
            )
            stats["forwards"] += 1
            stats["rounds"] += 1
            verify_past_full = cast("PastKV | None", vv.past_key_values)
            v_logits = cast(Tensor, vv.logits)  # (B, D+1, vocab)

            # verify_preds[:, i] verifies drafts[:, i]; bonus is the D-th.
            if repetition_penalty == 1.0:
                verify_preds = v_logits[
                    :, :D + 1, :self.config.real_vocab_size].float().argmax(dim=-1)
            else:
                verify_preds_list = []
                running = generated
                for i in range(D + 1):
                    vt = _greedy(v_logits[:, i, :], running)
                    verify_preds_list.append(vt)
                    running = torch.cat([running, vt], dim=1)
                verify_preds = torch.cat(verify_preds_list, dim=1)  # (B, D+1)

            # ── 3. COMMIT longest greedy-matching prefix + 1 correction ──
            # accept = number of leading positions where the draft matches the
            # verifier across ALL rows (conservative but correct for B > 1).
            all_match = (drafts == verify_preds[:, :D]).all(dim=0)  # (D,)
            mismatches = (~all_match).nonzero(as_tuple=True)[0]
            accept = int(mismatches[0].item()) if mismatches.numel() > 0 else D
            stats["drafts_offered"] += D
            stats["drafts_accepted"] += accept

            new_cols: list[Tensor] = [drafts[:, i:i + 1] for i in range(accept)]
            # On a mismatch emit the verifier's correction at slot `accept`; on
            # a full accept emit the verifier's bonus token at slot D. Both come
            # straight from verify_preds (which has D + 1 columns).
            new_cols.append(verify_preds[:, accept:accept + 1])

            # Slice to budget limits
            limit = max_new_tokens - produced
            if len(new_cols) > limit:
                new_cols = new_cols[:limit]

            # Mask finished rows so they keep emitting EOS (rectangular tensor),
            # and stop committing once every row has finished so the output
            # matches plain greedy to the token.
            masked_cols = []
            for col in new_cols:
                if eos_token_id is not None:
                    col = torch.where(finished.unsqueeze(-1),
                                      torch.full_like(col, eos_token_id), col)
                masked_cols.append(col)

                t = col.squeeze(-1)
                if eos_token_id is not None:
                    finished = finished | (t == eos_token_id)
                if stop_tensor is not None:
                    finished = finished | torch.isin(t, stop_tensor)
                if (
                    (eos_token_id is not None or stop_tensor is not None)
                    and bool(finished.all())
                ):
                    break

            if masked_cols:
                generated = torch.cat([generated, *masked_cols], dim=1)
                produced += len(masked_cols)

            # Re-establish the cache invariant by truncation alone (no extra
            # forward needed). Both forwards fed inputs through sequence
            # position cache_len + D (verify) / cache_len + D - 1 (draft); an
            # accepted draft equals the verifier's prediction, so the latents
            # the forwards produced for the pending token and drafts 0..accept-1
            # are exactly the committed-token latents. We keep cache positions
            # 0 .. cache_len + accept (length cache_len + accept + 1) and drop
            # the stale speculative tail. The final emitted token (correction or
            # bonus) is deliberately left OUT of the cache — it becomes the next
            # round's pending input. The verify path fed D + 1 inputs (it
            # includes draft_{D-1}), so even a full-accept round has the last
            # accepted draft's latent already cached; the draft path fed only D
            # inputs, so on a full accept its last accepted latent is missing
            # and a single extend re-adds it (rare path).
            keep = cache_len + accept + 1
            verify_past = _trunc(verify_past_full, keep)
            draft_past = _trunc(draft_past, min(keep, cache_len + D))

            # The verify cache is now correct up to `keep`. Bring the draft
            # cache to the same length when a full accept left it one short
            # (draft_{D-1} was never fed as a draft input). cache_len becomes
            # the number of cached positions = keep.
            if draft_past is not None:
                d_have = draft_past[0].shape[1] if draft_past[0] is not None else 0
            else:
                d_have = 0
            if d_have < keep and d_have < generated.shape[1]:
                ext_toks = generated[:, d_have:keep]
                if ext_toks.shape[1] > 0:
                    de = self._fwd(
                        ext_toks, past_key_values=draft_past,
                        use_cache=True, num_loops=draft_loops,
                    )
                    stats["draft_forwards"] += 1
                    draft_past = cast("PastKV | None", de.past_key_values)
            cache_len = keep
            stats["tokens"] = min(produced, max_new_tokens)

            if produced >= max_new_tokens:
                break
            if (
                (eos_token_id is not None or stop_tensor is not None)
                and bool(finished.all())
            ):
                break

        offered = max(stats["drafts_offered"], 1)
        stats["acceptance_rate"] = stats["drafts_accepted"] / offered
        stats["tokens_per_forward"] = stats["tokens"] / max(stats["forwards"], 1)
        self.last_spec_stats = stats
        # An all-accept round can overshoot the budget by one (the bonus
        # token); trim to exactly context + max_new_tokens, then restore any
        # truncated prompt prefix so return shape matches generate().
        max_len = context.shape[1] + max_new_tokens
        trimmed = generated[:, :max_len]
        if prefix_head.shape[1] > 0:
            return torch.cat([prefix_head, trimmed], dim=1)
        return trimmed


# ── HF auto-class registration ───────────────────────────────────────────
# Lets AutoConfig / AutoModelForCausalLM recognise model_type "osrt" whenever
# the osrt package is imported, so `AutoModelForCausalLM.from_pretrained(dir)`
# and `.from_config(cfg)` work without naming the class. register_for_auto_class
# additionally makes save_pretrained write the auto_map into config.json (the
# hook trust_remote_code loading reads). Full trust_remote_code loading WITHOUT
# the package installed also needs self-contained modeling/config files in the
# repo (osrt's cross-module imports — fused_ce, hra, muon — aren't auto-copied);
# that consolidation is a separate follow-up. With the package installed, the
# Auto* path here is fully functional.
try:
    AutoConfig.register("osrt", OSRTConfig)
    AutoModelForCausalLM.register(OSRTConfig, OSRTForCausalLM)
except ValueError:
    pass  # already registered (module re-imported)

OSRTConfig.register_for_auto_class()
OSRTForCausalLM.register_for_auto_class("AutoModelForCausalLM")

