"""Out-of-tree vLLM model plugin for OSRT-Ostinato (`OSRTForCausalLM`).

Registers automatically when `osrt` is installed via the `vllm.general_plugins`
entry point in `pyproject.toml`:

    pip install -e .
    vllm serve ./outputs/hf_export/osrt-v7

Architecture mapping onto vLLM:
  - Exposes `num_blocks * recursive_loops` (18 in v7) distinct
    `vllm.attention.Attention` instances so vLLM's PagedAttention / FP8 KV-cache
    allocator automatically allocates 18 independent KV layers (with
    `per_layer_sliding_window=8192` on middle loops `1..recursive_loops-2` and
    full causal attention on loops `0` and `recursive_loops-1`).
  - Shares the `num_blocks` (3) physical `RecursiveBlock` weights across all
    loops, preserving exact OSRT semantics:
      * MLA-style shared latent `c_kv = kv_down(h)` -> `K = RoPE(RMSNorm(c_kv))`,
        `V = v_from_k(c_kv)`
      * YaRN NTK-by-parts RoPE + `attn_mscale` indexed by vLLM's `positions`
      * Per-loop `loop_embeddings`, fp32 router (`softmax` or `sqrt_softplus`),
        per-loop `router_balance_bias`, `router_bias_in_gates`, `softplus(moe_gate)`
      * Shared expert + routed experts dispatched through vLLM's `fused_experts`
        Triton kernel on CUDA (with exact PyTorch fallback on CPU/tests)
      * Optional per-effective-layer HRA adapters, `norm_loop`, `norm_out`, and
        weight-tied LM head masking padded vocab ids `[real_vocab_size:]` to `-inf`
  - Optional `OSRT_VLLM_NUM_LOOPS` environment variable caps active loops at
    `1..recursive_loops` for adaptive test-time compute.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from osrt.config import OSRTConfig
from osrt.model import _glu_combine, apply_rope, compute_rope_freqs


def register() -> None:
    """Entry point for `vllm.general_plugins`."""
    from transformers import AutoConfig

    try:
        AutoConfig.register("osrt", OSRTConfig, exist_ok=True)
    except TypeError:  # older transformers without exist_ok
        try:
            AutoConfig.register("osrt", OSRTConfig)
        except ValueError:
            pass

    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "OSRTForCausalLM",
        "osrt.vllm_plugin:OSRTvLLMForCausalLM",
    )


def _as_osrt_config(hf_config: Any) -> OSRTConfig:
    if isinstance(hf_config, OSRTConfig):
        return hf_config
    if hasattr(hf_config, "to_dict"):
        d = dict(hf_config.to_dict())
        d.pop("model_type", None)
        d.pop("transformers_version", None)
        return OSRTConfig(**d)
    raise TypeError(f"Unsupported hf_config type: {type(hf_config)!r}")


def _effective_window(cfg: OSRTConfig, loop_idx: int) -> int | None:
    w = getattr(cfg, "loop_sliding_window", None)
    if w is not None and 0 < loop_idx < cfg.recursive_loops - 1:
        return int(w)
    return None


def _try_vllm_fused_experts():
    try:
        from vllm.model_executor.layers.fused_moe import fused_experts

        return fused_experts
    except Exception:  # noqa: BLE001
        return None


class _OSRTvLLMExpertFFN(nn.Module):
    """SwiGLU / SiTU-GLU expert matching `osrt.model.ExpertFFN`."""

    def __init__(
        self,
        dim: int,
        hidden: int,
        *,
        clamp: float | None = None,
        situ: bool = False,
        b_gate: float = 4.0,
        b_up: float = 25.0,
    ) -> None:
        super().__init__()
        hidden = 64 * ((hidden + 63) // 64)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)
        self.clamp = clamp
        self.situ = situ
        self.b_gate = b_gate
        self.b_up = b_up

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(
            _glu_combine(
                self.w_gate(x),
                self.w_up(x),
                clamp=self.clamp,
                situ=self.situ,
                b_gate=self.b_gate,
                b_up=self.b_up,
            )
        )


class _OSRTvLLMMoELayer(nn.Module):
    """Exact OSRT MoE layer with vLLM `fused_experts` CUDA fast path."""

    def __init__(self, cfg: OSRTConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.num_routed = cfg.num_routed_experts
        self.top_k = cfg.top_k_experts
        self.num_loops = cfg.recursive_loops
        self.bias_enabled = cfg.router_balance_bias_enabled
        self.router_affinity = cfg.router_affinity
        self.bias_in_gates = cfg.router_bias_in_gates
        self.swiglu_clamp = cfg.swiglu_clamp
        self.situ_glu = cfg.situ_glu
        self.situ_beta_gate = cfg.situ_beta_gate
        self.situ_beta_up = cfg.situ_beta_up

        self.shared_expert = _OSRTvLLMExpertFFN(
            cfg.dim,
            cfg.shared_expert_hidden,
            clamp=cfg.swiglu_clamp,
            situ=cfg.situ_glu,
            b_gate=cfg.situ_beta_gate,
            b_up=cfg.situ_beta_up,
        )
        self.experts = nn.ModuleList(
            [
                _OSRTvLLMExpertFFN(
                    cfg.dim,
                    cfg.expert_hidden,
                    clamp=cfg.swiglu_clamp,
                    situ=cfg.situ_glu,
                    b_gate=cfg.situ_beta_gate,
                    b_up=cfg.situ_beta_up,
                )
                for _ in range(self.num_routed)
            ]
        )
        self.loop_embeddings = nn.Embedding(self.num_loops, cfg.dim)
        self.router = nn.Linear(cfg.dim, self.num_routed, bias=False)
        self.register_buffer(
            "router_balance_bias",
            torch.zeros(self.num_loops, self.num_routed, dtype=torch.float32),
            persistent=True,
        )
        self._w13_packed: Tensor | None = None
        self._w2_packed: Tensor | None = None

    @torch.no_grad()
    def pack_for_fused_moe(self) -> None:
        """Build or in-place update `(E, 2*H, D)` and `(E, D, H)` stacks.

        Updating in-place preserves tensor addresses for vLLM CUDA graphs
        across online RL weight syncs.
        """
        w_gate = torch.stack([e.w_gate.weight.detach() for e in self.experts], dim=0)
        w_up = torch.stack([e.w_up.weight.detach() for e in self.experts], dim=0)
        w13 = torch.cat([w_gate, w_up], dim=1).contiguous()
        w2 = torch.stack(
            [e.w_down.weight.detach() for e in self.experts],
            dim=0,
        ).contiguous()
        if (
            self._w13_packed is not None
            and self._w13_packed.shape == w13.shape
            and self._w13_packed.device == w13.device
        ):
            self._w13_packed.copy_(w13.to(dtype=self._w13_packed.dtype))
        else:
            self._w13_packed = w13
        if (
            self._w2_packed is not None
            and self._w2_packed.shape == w2.shape
            and self._w2_packed.device == w2.device
        ):
            self._w2_packed.copy_(w2.to(dtype=self._w2_packed.dtype))
        else:
            self._w2_packed = w2

    def _route(self, x: Tensor, loop_idx: int) -> tuple[Tensor, Tensor]:
        """Exact fp32 OSRT routing matching `MoELayer.forward` in eval mode."""
        loop_emb = self.loop_embeddings.weight[loop_idx].unsqueeze(0)
        router_in = (x + loop_emb).float()
        router_logits = F.linear(router_in, self.router.weight.float())

        if self.router_affinity == "sqrt_softplus":
            affinity = torch.sqrt(F.softplus(router_logits))
            if self.bias_enabled:
                clean = (
                    affinity + self.router_balance_bias[loop_idx].unsqueeze(0)
                ).clamp_min(0.0)
            else:
                clean = affinity.clamp_min(0.0)
            probs = clean / clean.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            raw_top, top_idx = probs.topk(self.top_k, dim=-1)
            gate_vals = raw_top if self.bias_in_gates else affinity.gather(-1, top_idx)
        else:
            if self.bias_enabled:
                clean_logits = router_logits + self.router_balance_bias[
                    loop_idx
                ].unsqueeze(0)
            else:
                clean_logits = router_logits
            probs = F.softmax(clean_logits, dim=-1)
            raw_top, top_idx = probs.topk(self.top_k, dim=-1)
            if self.bias_in_gates:
                gate_vals = raw_top
            else:
                gate_vals = F.softmax(router_logits, dim=-1).gather(-1, top_idx)

        top_probs = gate_vals / gate_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return top_idx, top_probs

    def forward(self, x: Tensor, loop_idx: int) -> tuple[Tensor, Tensor]:
        """Returns `(shared_out, routed_out)` for `(T, D)` hidden states."""
        shared_out = self.shared_expert(x)
        top_idx, top_probs = self._route(x, loop_idx)

        use_fused = (
            x.is_cuda
            and self._w13_packed is not None
            and self._w2_packed is not None
            and not self.situ_glu
            and self.swiglu_clamp is None
        )
        fused_fn = _try_vllm_fused_experts() if use_fused else None
        if fused_fn is not None:
            routed_out = fused_fn(
                x,
                self._w13_packed.to(device=x.device, dtype=x.dtype),
                self._w2_packed.to(device=x.device, dtype=x.dtype),
                top_probs.to(torch.float32),
                top_idx.to(torch.int32),
                inplace=False,
            )
            return shared_out, routed_out

        # Exact reference dispatch (CPU, unit tests, or SiTU/clamped experts)
        T, D = x.shape
        routed_out = torch.zeros(T, D, device=x.device, dtype=torch.float32)
        for ei, expert in enumerate(self.experts):
            mask = top_idx == ei
            if not mask.any():
                continue
            tok_idx, rank_idx = mask.nonzero(as_tuple=True)
            exp_out = expert(x[tok_idx]).float()
            gates = top_probs[tok_idx, rank_idx].unsqueeze(-1)
            routed_out.index_add_(0, tok_idx, exp_out * gates)
        return shared_out, routed_out.to(x.dtype)


class _OSRTvLLMPhysicalBlock(nn.Module):
    """One physical OSRT transformer block shared across `recursive_loops`."""

    def __init__(self, cfg: OSRTConfig) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.head_dim
        self.kv_heads = cfg.num_kv_heads
        self.kv_dim = self.kv_heads * self.head_dim

        self.norm_attn = nn.RMSNorm(cfg.dim)
        self.q_proj = nn.Linear(cfg.dim, self.heads * self.head_dim, bias=False)
        self.kv_down = nn.Linear(cfg.dim, self.kv_dim, bias=False)
        self.v_from_k = nn.Linear(self.kv_dim, self.kv_dim, bias=True)
        self.norm_q = nn.RMSNorm(cfg.head_dim)
        self.norm_k = nn.RMSNorm(cfg.head_dim)
        self.out_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)

        self.norm_moe = nn.RMSNorm(cfg.dim)
        self.moe = _OSRTvLLMMoELayer(cfg)
        self.moe_gate = nn.Parameter(torch.tensor(0.541324854612918))

    def forward(
        self,
        x: Tensor,
        *,
        attn_layer: nn.Module,
        rope_cos: Tensor,
        rope_sin: Tensor,
        loop_idx: int,
        adapter_a: Tensor | None = None,
        adapter_b: Tensor | None = None,
        adapter_scale: float = 1.0,
    ) -> Tensor:
        """Apply attention + MoE on flattened `(T, D)` token states."""
        T = x.shape[0]
        h = self.norm_attn(x)
        adapter_out = (
            adapter_scale * (h @ adapter_a @ adapter_b)
            if adapter_a is not None and adapter_b is not None
            else None
        )

        q = self.q_proj(h).view(T, self.heads, self.head_dim)
        c_kv = self.kv_down(h)
        k = c_kv.view(T, self.kv_heads, self.head_dim)
        v = self.v_from_k(c_kv)

        q = self.norm_q(q)
        k = self.norm_k(k)

        # apply_rope expects (B, S, H, D_h); treat flattened tokens as B=1, S=T
        cos_4d = rope_cos.unsqueeze(0)  # (1, T, 1, head_dim)
        sin_4d = rope_sin.unsqueeze(0)
        q = apply_rope(q.unsqueeze(0), cos_4d, sin_4d).squeeze(0).reshape(T, -1)
        k = apply_rope(k.unsqueeze(0), cos_4d, sin_4d).squeeze(0).reshape(T, -1)

        attn_out = attn_layer(q, k, v)
        if attn_out.ndim == 3:
            attn_out = attn_out.reshape(T, -1)
        attn_contrib = self.out_proj(attn_out)
        if adapter_out is not None:
            attn_contrib = attn_contrib + adapter_out
        x = x + attn_contrib

        h_moe = self.norm_moe(x)
        shared_out, routed_out = self.moe(h_moe, loop_idx=loop_idx)
        gate = F.softplus(self.moe_gate).to(routed_out.dtype)
        x = x + shared_out + gate * routed_out
        return x


def _make_vllm_attention(
    cfg: OSRTConfig,
    *,
    cache_config: Any,
    quant_config: Any,
    prefix: str,
    sliding_window: int | None,
) -> nn.Module:
    from vllm.attention import Attention

    kwargs: dict[str, Any] = {
        "num_heads": cfg.heads,
        "head_size": cfg.head_dim,
        "scale": cfg.head_dim**-0.5,
        "num_kv_heads": cfg.num_kv_heads,
        "cache_config": cache_config,
        "quant_config": quant_config,
        "prefix": prefix,
    }
    if sliding_window is not None:
        kwargs["per_layer_sliding_window"] = sliding_window
    return Attention(**kwargs)


class _OSRTvLLMModel(nn.Module):
    """Weight-tied recursive backbone with `num_blocks * recursive_loops` KV layers."""

    def __init__(
        self,
        cfg: OSRTConfig,
        *,
        cache_config: Any = None,
        quant_config: Any = None,
        prefix: str = "model",
        attn_factory: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.config = cfg
        self.num_blocks = cfg.num_blocks
        self.recursive_loops = cfg.recursive_loops
        self.use_hra = cfg.use_hra
        self.adapter_scale = cfg.adapter_alpha / max(cfg.adapter_rank, 1)

        env_loops = os.environ.get("OSRT_VLLM_NUM_LOOPS")
        if env_loops:
            n_loops = int(env_loops)
            if not 1 <= n_loops <= cfg.recursive_loops:
                raise ValueError(
                    f"OSRT_VLLM_NUM_LOOPS must be in [1, {cfg.recursive_loops}], "
                    f"got {n_loops}"
                )
            self.active_loops = n_loops
        else:
            self.active_loops = cfg.recursive_loops

        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(
            [_OSRTvLLMPhysicalBlock(cfg) for _ in range(cfg.num_blocks)]
        )
        self.norm_loop = nn.RMSNorm(cfg.dim)
        self.norm_out = nn.RMSNorm(cfg.dim)

        total_eff = cfg.num_blocks * cfg.recursive_loops
        if self.use_hra:
            self.adapters_a = nn.ParameterList(
                [
                    nn.Parameter(torch.zeros(cfg.dim, cfg.adapter_rank))
                    for _ in range(total_eff)
                ]
            )
            self.adapters_b = nn.ParameterList(
                [
                    nn.Parameter(torch.zeros(cfg.adapter_rank, cfg.dim))
                    for _ in range(total_eff)
                ]
            )
        else:
            self.adapters_a = None
            self.adapters_b = None

        factory = attn_factory or _make_vllm_attention
        self.attn_layers = nn.ModuleList()
        for loop in range(cfg.recursive_loops):
            win = _effective_window(cfg, loop)
            for b in range(cfg.num_blocks):
                eff_idx = loop * cfg.num_blocks + b
                self.attn_layers.append(
                    factory(
                        cfg,
                        cache_config=cache_config,
                        quant_config=quant_config,
                        prefix=f"{prefix}.layers.{eff_idx}.self_attn",
                        sliding_window=win,
                    )
                )

        # Precompute exact YaRN / RoPE table; non-persistent so it never
        # collides with safetensors loading and adapts to any max_pos.
        cos, sin = compute_rope_freqs(
            cfg.max_position_embeddings,
            cfg.head_dim,
            theta=cfg.rope_theta,
            scaling=cfg.rope_scaling,
            attn_mscale=cfg.attn_mscale,
        )
        self.register_buffer(
            "rope_cos", cos.squeeze(0), persistent=False
        )  # (max_pos, 1, D_h)
        self.register_buffer("rope_sin", sin.squeeze(0), persistent=False)

    def _get_rope_for_positions(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        max_pos = int(positions.max().item()) + 1 if positions.numel() > 0 else 1
        if max_pos > self.rope_cos.shape[0]:
            cos, sin = compute_rope_freqs(
                max_pos,
                self.config.head_dim,
                theta=self.config.rope_theta,
                scaling=self.config.rope_scaling,
                attn_mscale=self.config.attn_mscale,
                device=positions.device,
            )
            self.rope_cos = cos.squeeze(0)
            self.rope_sin = sin.squeeze(0)
        elif self.rope_cos.device != positions.device:
            self.rope_cos = self.rope_cos.to(positions.device)
            self.rope_sin = self.rope_sin.to(positions.device)
        pos = positions.long()
        return self.rope_cos.index_select(0, pos), self.rope_sin.index_select(0, pos)

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        x = inputs_embeds if inputs_embeds is not None else self.embedding(input_ids)
        rope_cos, rope_sin = self._get_rope_for_positions(positions)

        for loop in range(self.active_loops):
            for b, block in enumerate(self.blocks):
                eff_idx = loop * self.num_blocks + b
                a_a = self.adapters_a[eff_idx] if self.use_hra else None
                a_b = self.adapters_b[eff_idx] if self.use_hra else None
                x = block(
                    x,
                    attn_layer=self.attn_layers[eff_idx],
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    loop_idx=loop,
                    adapter_a=a_a,
                    adapter_b=a_b,
                    adapter_scale=self.adapter_scale,
                )
            if loop < self.active_loops - 1:
                x = self.norm_loop(x)

        return self.norm_out(x)


class OSRTvLLMForCausalLM(nn.Module):
    """vLLM-compatible causal LM wrapper for `OSRTForCausalLM`."""

    def __init__(
        self,
        vllm_config: Any,
        prefix: str = "",
        *,
        attn_factory: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.config = _as_osrt_config(vllm_config.model_config.hf_config)
        cache_config = getattr(vllm_config, "cache_config", None)
        quant_config = getattr(vllm_config, "quant_config", None)

        model_prefix = f"{prefix}.model" if prefix else "model"
        self.model = _OSRTvLLMModel(
            self.config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=model_prefix,
            attn_factory=attn_factory,
        )
        self._logits_processor = None
        try:
            from vllm.model_executor.layers.logits_processor import LogitsProcessor

            self._logits_processor = LogitsProcessor(self.config.vocab_size)
        except Exception:  # noqa: BLE001
            self._logits_processor = None

    def get_input_embeddings(self, input_ids: Tensor) -> Tensor:
        return self.model.embedding(input_ids)

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        return self.model.embedding(input_ids)

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: Tensor | None = None,
    ) -> Tensor:
        del intermediate_tensors
        return self.model(input_ids, positions, inputs_embeds=inputs_embeds)

    def compute_logits(
        self,
        hidden_states: Tensor,
        sampling_metadata: Any = None,
    ) -> Tensor | None:
        if self._logits_processor is not None and sampling_metadata is not None:
            logits = self._logits_processor(
                self.model.embedding,
                hidden_states,
                sampling_metadata,
            )
        else:
            logits = F.linear(hidden_states, self.model.embedding.weight)
        if logits is not None and self.config.real_vocab_size < self.config.vocab_size:
            logits = logits.clone()
            logits[..., self.config.real_vocab_size :] = float("-inf")
        return logits

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        """Load HF safetensors / PyTorch weights into the physical blocks."""
        params_dict = dict(self.named_parameters())
        buffers_dict = dict(self.named_buffers())
        loaded: set[str] = set()

        for name, loaded_weight in weights:
            clean = name[10:] if name.startswith("_orig_mod.") else name
            if clean.startswith("mtp_heads.") or clean.endswith(
                ("rope_cos", "rope_sin", ".gumbel_tau")
            ):
                continue
            if clean in params_dict:
                param = params_dict[clean]
                weight_loader = getattr(param, "weight_loader", None)
                if callable(weight_loader):
                    weight_loader(param, loaded_weight)
                else:
                    param.data.copy_(
                        loaded_weight.to(device=param.device, dtype=param.dtype)
                    )
                loaded.add(clean)
            elif clean in buffers_dict:
                buf = buffers_dict[clean]
                buf.data.copy_(loaded_weight.to(device=buf.device, dtype=buf.dtype))
                loaded.add(clean)

        for block in self.model.blocks:
            block.moe.pack_for_fused_moe()
        return loaded
