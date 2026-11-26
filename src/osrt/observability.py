"""Recursive activation observability: Shared-Basis LoopSAE & LoopCrosscoder.

Exploits OSRT's weight-tied `norm_loop` residual basis across Loops `0..K-1` so
feature index `j` represents the exact same monosemantic direction at every
recurrent step, enabling per-token trajectories `z^(K-1) - z^(0)` and sub-0.05ms
live watchlist monitoring (`master-dataset-and-observability-plan.md` §5).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class LoopSAEOutput:
    recon: Tensor
    top_vals: Tensor
    top_idx: Tensor
    mse_loss: Tensor
    fvu: Tensor


class LoopSAE(nn.Module):
    """Shared-basis Loop-Indexed TopK Sparse Autoencoder over `norm_loop` states."""

    def __init__(
        self,
        d_in: int = 1536,
        n_latents: int = 24_576,
        top_k: int = 64,
        num_loops: int = 6,
    ) -> None:
        super().__init__()
        if top_k < 1 or top_k > n_latents:
            raise ValueError(f"top_k={top_k} must be in 1..{n_latents}")
        self.d_in = d_in
        self.n_latents = n_latents
        self.top_k = top_k
        self.num_loops = num_loops

        self.w_enc = nn.Linear(d_in, n_latents, bias=True)
        self.w_dec = nn.Linear(n_latents, d_in, bias=True)
        self.loop_bias = nn.Parameter(torch.zeros(num_loops, n_latents))

        with torch.no_grad():
            self.normalize_decoder_()
            # Tied transpose init reduces dead latents at step 0.
            self.w_enc.weight.copy_(self.w_dec.weight.t())
            self.w_enc.bias.zero_()
            self.w_dec.bias.zero_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Constrain decoder columns (`[d_in, n_latents]`) to unit L2 norm."""
        norms = self.w_dec.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.w_dec.weight.div_(norms)

    def encode(
        self,
        h: Tensor,
        loop_idx: int = 0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode `h` `(..., d_in)` -> `(top_vals, top_idx, pre_acts)`."""
        if not (0 <= loop_idx < self.num_loops):
            raise ValueError(f"loop_idx={loop_idx} outside 0..{self.num_loops - 1}")
        centered = h - self.w_dec.bias
        pre_acts = F.relu(self.w_enc(centered) + self.loop_bias[loop_idx])
        top_vals, top_idx = torch.topk(pre_acts, k=self.top_k, dim=-1)
        return top_vals, top_idx, pre_acts

    def decode_sparse(self, top_vals: Tensor, top_idx: Tensor) -> Tensor:
        """Decode TopK `(..., K)` latents without a dense `(..., n_latents)` GEMM."""
        lead_shape = top_vals.shape[:-1]
        flat_idx = top_idx.reshape(-1)
        flat_vals = top_vals.reshape(-1, 1)
        # w_dec.weight is (d_in, n_latents); columns are feature directions.
        dirs = self.w_dec.weight.t().index_select(0, flat_idx)  # (N*K, d_in)
        weighted = (dirs * flat_vals).view(*lead_shape, self.top_k, self.d_in)
        return weighted.sum(dim=-2) + self.w_dec.bias

    def forward(self, h: Tensor, loop_idx: int = 0) -> LoopSAEOutput:
        orig_dtype = h.dtype
        hf = h.float()
        top_vals, top_idx, _ = self.encode(hf, loop_idx=loop_idx)
        recon = self.decode_sparse(top_vals, top_idx)
        mse = F.mse_loss(recon, hf)
        total_var = (hf - hf.mean(dim=0, keepdim=True)).pow(2).mean().clamp_min(1e-8)
        fvu = mse / total_var
        return LoopSAEOutput(
            recon=recon.to(orig_dtype),
            top_vals=top_vals,
            top_idx=top_idx,
            mse_loss=mse,
            fvu=fvu,
        )

    @torch.no_grad()
    def trajectory_delta(
        self,
        loop_hiddens: Sequence[Tensor],
        latent_indices: Tensor | None = None,
    ) -> Tensor:
        """Compute `z^(last) - z^(0)` across shared-basis loop states.

        If `latent_indices` `(M,)` is given, projects only those `M` rows;
        otherwise computes the full `(..., n_latents)` pre-TopK ReLU delta.
        """
        if len(loop_hiddens) < 2:
            raise ValueError("trajectory_delta requires at least 2 loop states")
        h0 = loop_hiddens[0].float() - self.w_dec.bias
        h_last = loop_hiddens[-1].float() - self.w_dec.bias
        last_idx = min(len(loop_hiddens) - 1, self.num_loops - 1)
        if latent_indices is not None:
            w_sub = self.w_enc.weight.index_select(0, latent_indices)
            b_sub = self.w_enc.bias.index_select(0, latent_indices)
            lb0 = self.loop_bias[0].index_select(0, latent_indices)
            lbl = self.loop_bias[last_idx].index_select(0, latent_indices)
            z0 = F.relu(F.linear(h0, w_sub, b_sub + lb0))
            zl = F.relu(F.linear(h_last, w_sub, b_sub + lbl))
            return zl - z0
        z0 = F.relu(self.w_enc(h0) + self.loop_bias[0])
        zl = F.relu(self.w_enc(h_last) + self.loop_bias[last_idx])
        return zl - z0


class LoopCrosscoder(nn.Module):
    """Joint multi-loop TopK Crosscoder over stacked `[h^(0), ..., h^(L-1)]`."""

    def __init__(
        self,
        d_in: int = 1536,
        n_latents: int = 24_576,
        top_k: int = 64,
        num_loops: int = 6,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_latents = n_latents
        self.top_k = top_k
        self.num_loops = num_loops

        scale = d_in**-0.5
        self.w_enc = nn.Parameter(torch.randn(num_loops, d_in, n_latents) * scale)
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.w_dec = nn.Parameter(
            self.w_enc.detach().transpose(1, 2).contiguous().clone()
        )
        self.b_dec = nn.Parameter(torch.zeros(num_loops, d_in))

    def forward(self, stacked_hiddens: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Encode `(N, L, d_in)` -> `(recon, top_vals, top_idx, mse)`."""
        if stacked_hiddens.ndim != 3 or stacked_hiddens.shape[1] != self.num_loops:
            raise ValueError(
                f"Expected (N, {self.num_loops}, {self.d_in}), "
                f"got {tuple(stacked_hiddens.shape)}"
            )
        hf = stacked_hiddens.float() - self.b_dec.unsqueeze(0)
        pre = F.relu(torch.einsum("nld,ldm->nm", hf, self.w_enc) + self.b_enc)
        top_vals, top_idx = torch.topk(pre, k=self.top_k, dim=-1)  # (N, K)
        # Sparse gather decode across all L loops: (N, K, L, D) -> (N, L, D)
        w_dec_perm = self.w_dec.permute(1, 0, 2).contiguous()  # (M, L, D)
        dirs = w_dec_perm.index_select(0, top_idx.reshape(-1)).view(
            hf.shape[0],
            self.top_k,
            self.num_loops,
            self.d_in,
        )
        recon = (dirs * top_vals.unsqueeze(-1).unsqueeze(-1)).sum(dim=1) + self.b_dec
        mse = F.mse_loss(recon, stacked_hiddens.float())
        return recon.to(stacked_hiddens.dtype), top_vals, top_idx, mse


class WatchlistMonitor(nn.Module):
    """Sub-0.05ms live encoder probe over `M <= 256` calibrated risk latents."""

    def __init__(
        self,
        w_watch: Tensor,
        b_watch: Tensor,
        b_dec: Tensor,
        loop_bias_watch: Tensor,
        thresholds: Tensor,
        tags: list[str],
    ) -> None:
        super().__init__()
        if len(tags) != w_watch.shape[0]:
            raise ValueError("tags length must equal w_watch.shape[0]")
        self.register_buffer("w_watch", w_watch.float())
        self.register_buffer("b_watch", b_watch.float())
        self.register_buffer("b_dec", b_dec.float())
        self.register_buffer("loop_bias_watch", loop_bias_watch.float())
        self.register_buffer("thresholds", thresholds.float().clamp_min(1e-6))
        self.tags = list(tags)

    @classmethod
    def from_loop_sae(
        cls,
        sae: LoopSAE,
        latent_indices: Sequence[int],
        thresholds: Sequence[float],
        tags: Sequence[str],
    ) -> WatchlistMonitor:
        idx = torch.tensor(
            list(latent_indices), dtype=torch.long, device=sae.w_enc.weight.device
        )
        return cls(
            w_watch=sae.w_enc.weight.detach().index_select(0, idx),
            b_watch=sae.w_enc.bias.detach().index_select(0, idx),
            b_dec=sae.w_dec.bias.detach().clone(),
            loop_bias_watch=sae.loop_bias.detach().index_select(1, idx),
            thresholds=torch.tensor(
                list(thresholds), dtype=torch.float32, device=idx.device
            ),
            tags=list(tags),
        )

    @torch.no_grad()
    def inspect(self, h: Tensor, loop_idx: int = -1) -> dict:
        """Check hidden state `h` `(..., d_in)` against calibrated risk thresholds."""
        li = loop_idx if loop_idx >= 0 else self.loop_bias_watch.shape[0] + loop_idx
        centered = h.float() - self.b_dec
        acts = F.relu(
            F.linear(centered, self.w_watch, self.b_watch + self.loop_bias_watch[li])
        )
        peak_per_latent = acts.reshape(-1, acts.shape[-1]).max(dim=0).values
        ratios = peak_per_latent / self.thresholds
        fired_mask = ratios >= 1.0
        fired_idx = fired_mask.nonzero(as_tuple=True)[0].tolist()
        return {
            "triggered": bool(fired_idx),
            "fired_tags": [self.tags[i] for i in fired_idx],
            "fired_indices": fired_idx,
            "max_ratio": float(ratios.max().item()) if ratios.numel() else 0.0,
        }
