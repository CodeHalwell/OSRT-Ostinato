"""Chunked fused linear-cross-entropy (architecture review item B2).

The OSRT training step projects the hidden state to a 65 536-way vocabulary and
upcasts to fp32 for cross-entropy — once for the main +1 head, once per MTP head,
and once per intermediate per-loop aux head. At seq_len 8192 each such
``(B, S, vocab)`` fp32 logit tensor is multiple GB, and the aux/MTP heads add up
to ~7 of them, dominating activation memory.

``fused_linear_cross_entropy`` computes the identical loss while only ever
materialising one chunk of the ``(N, vocab)`` logits at a time. Each chunk's
linear + cross-entropy is gradient-checkpointed (``use_reentrant=False``), so the
per-chunk logits are recomputed in backward instead of being retained — peak logit
memory drops from O(N·vocab) to O(chunk·vocab). Gradients come straight from
autograd (no hand-written backward), so they are correct by construction.

This is opt-in (a config flag, default off) so the standard path stays
bit-identical; the parity tests in ``tests/test_fused_ce.py`` prove turning it on
does not change the loss or the gradients.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint


@torch.compiler.disable
def fused_linear_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    labels: Tensor,
    real_vocab_size: int,
    ignore_index: int = -100,
    n_chunks: int = 8,
) -> Tensor:
    """Memory-frugal equivalent of::

        F.cross_entropy(
            F.linear(hidden, weight[:real_vocab_size]).float(),
            labels, ignore_index=ignore_index,
        )

    Args:
        hidden: (N, D) hidden states, already flattened and shifted by the caller.
        weight: (vocab_pad, D) tied embedding weight; only the first
            ``real_vocab_size`` rows participate (matches the model's logit slice).
        labels: (N,) long targets, may contain ``ignore_index``.
        real_vocab_size: number of real (non-padding) vocab rows.
        ignore_index: target value to skip (default -100).
        n_chunks: number of row-chunks to split the loss over. More chunks = lower
            peak logit memory, slightly more Python overhead. 1 = no chunking.

    Returns:
        Scalar fp32 loss = mean cross-entropy over non-ignored tokens. An
        all-ignored batch returns a finite ``0.0`` (per-chunk sum-reduction is 0),
        which is safer than ``F.cross_entropy``'s NaN for degenerate micro-batches.
    """
    if hidden.dim() != 2:
        raise ValueError(f"hidden must be (N, D), got {tuple(hidden.shape)}")
    n = hidden.shape[0]
    w = weight[:real_vocab_size]

    valid = (labels != ignore_index).sum()
    denom = valid.clamp_min(1).float()
    total = hidden.new_zeros((), dtype=torch.float32)

    chunk = max(1, math.ceil(n / max(1, n_chunks)))

    def _chunk_ce(h_chunk: Tensor, w_full: Tensor, lbl: Tensor) -> Tensor:
        logits = F.linear(h_chunk, w_full).float()
        return F.cross_entropy(
            logits, lbl, ignore_index=ignore_index, reduction="sum",
        )

    for start in range(0, n, chunk):
        h_c = hidden[start:start + chunk]
        l_c = labels[start:start + chunk]
        if torch.is_grad_enabled() and (h_c.requires_grad or w.requires_grad):
            # Checkpoint so the chunk's logits are recomputed in backward rather
            # than retained — this is what bounds peak memory.
            ce_sum = checkpoint(_chunk_ce, h_c, w, l_c, use_reentrant=False)
        else:
            ce_sum = _chunk_ce(h_c, w, l_c)
        total = total + ce_sum

    return total / denom


@torch.compiler.disable
def fused_linear_log_probs_and_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    mask: Tensor,
    real_vocab_size: int,
    *,
    n_chunks: int = 8,
    max_chunk_tokens: int = 512,
    compute_entropy: bool = True,
) -> tuple[Tensor, Tensor]:
    """Token-filtered, checkpoint-chunked LM-head log-probs and entropy for RLVR.

    Projects ONLY positions where ``mask`` is True (skipping prompt, tool-result,
    and padding tokens completely — 3-5x fewer LM-head FLOPs) and checkpoints
    each chunk's ``(chunk, real_vocab_size)`` fp32 logits so peak LM-head VRAM
    stays < ~200 MB instead of 32+ GiB on batched RLVR trajectories.

    Args:
        hidden: ``(..., D)`` shifted hidden states (``model_hidden[:, :-1, :]``).
        weight: ``(vocab_pad, D)`` LM-head / tied embedding weight.
        targets: ``(...,)`` shifted token ids (``token_ids[:, 1:]``).
        mask: ``(...,)`` bool mask of active generated tokens (e.g. ``m_ans | m_conf``).
        real_vocab_size: number of real (non-padding) vocab rows.
        n_chunks: minimum chunk count over active tokens.
        max_chunk_tokens: hard cap on rows per chunk to bound peak fp32 logit VRAM.
        compute_entropy: when True, also returns mean per-token policy entropy
            over active tokens (detached fp32 scalar for collapse monitoring).

    Returns:
        ``(log_probs, entropy_mean)`` where ``log_probs`` has shape ``targets.shape``
        (fp32, exact log-probabilities on ``mask == True`` and ``0.0`` elsewhere)
        and ``entropy_mean`` is a scalar fp32 tensor.
    """
    orig_shape = targets.shape
    d = hidden.shape[-1]
    h_flat = hidden.reshape(-1, d)
    t_flat = targets.reshape(-1)
    m_flat = mask.reshape(-1).bool()
    n_total = t_flat.shape[0]

    active_idx = torch.nonzero(m_flat, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        zero_lp = hidden.new_zeros(orig_shape, dtype=torch.float32)
        zero_ent = hidden.new_zeros((), dtype=torch.float32)
        return zero_lp, zero_ent

    h_act = h_flat.index_select(0, active_idx)
    t_act = t_flat.index_select(0, active_idx)
    w = weight[:real_vocab_size]
    m_active = int(active_idx.numel())
    chunk = min(max(1, math.ceil(m_active / max(1, n_chunks))), max(1, max_chunk_tokens))

    def _chunk_lp_only(h_c: Tensor, w_full: Tensor, t_c: Tensor) -> Tensor:
        logits = F.linear(h_c, w_full).float()
        log_p = F.log_softmax(logits, dim=-1)
        return log_p.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)

    def _chunk_lp_and_ent(h_c: Tensor, w_full: Tensor, t_c: Tensor) -> tuple[Tensor, Tensor]:
        logits = F.linear(h_c, w_full).float()
        log_p = F.log_softmax(logits, dim=-1)
        lp = log_p.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            ent_sum = -(log_p.detach().exp() * log_p.detach()).sum()
        return lp, ent_sum

    lp_parts: list[Tensor] = []
    ent_total = hidden.new_zeros((), dtype=torch.float32)
    need_grad = torch.is_grad_enabled() and (h_act.requires_grad or w.requires_grad)

    for start in range(0, m_active, chunk):
        h_c = h_act[start : start + chunk]
        t_c = t_act[start : start + chunk]
        if compute_entropy:
            if need_grad:
                lp_c, ent_c = checkpoint(_chunk_lp_and_ent, h_c, w, t_c, use_reentrant=False)
            else:
                lp_c, ent_c = _chunk_lp_and_ent(h_c, w, t_c)
            lp_parts.append(lp_c)
            ent_total = ent_total + ent_c.detach()
        else:
            if need_grad:
                lp_c = checkpoint(_chunk_lp_only, h_c, w, t_c, use_reentrant=False)
            else:
                lp_c = _chunk_lp_only(h_c, w, t_c)
            lp_parts.append(lp_c)

    lp_act = torch.cat(lp_parts, dim=0)
    out_lp = hidden.new_zeros((n_total,), dtype=torch.float32).index_copy(
        0, active_idx, lp_act,
    ).view(orig_shape)
    ent_mean = ent_total / float(m_active) if compute_entropy else hidden.new_zeros((), dtype=torch.float32)
    return out_lp, ent_mean
