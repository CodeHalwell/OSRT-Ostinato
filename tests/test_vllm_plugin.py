"""End-to-end tests for HF safetensors export and out-of-tree vLLM plugin."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from osrt.config import OSRTConfig
from osrt.model import OSRTForCausalLM
from osrt.vllm_plugin import OSRTvLLMForCausalLM
from scripts.export_hf import export_hf_checkpoint


class _ReferenceCausalAttention(nn.Module):
    """Exact PyTorch causal / sliding-window GQA stand-in for vLLM Attention."""

    def __init__(
        self,
        *,
        num_heads: int,
        head_size: int,
        num_kv_heads: int,
        prefix: str,
        sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.prefix = prefix
        self.sliding_window = sliding_window

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        t = q.shape[0]
        qh = q.view(1, t, self.num_heads, self.head_size).transpose(1, 2)
        kh = k.view(1, t, self.num_kv_heads, self.head_size).transpose(1, 2)
        vh = v.view(1, t, self.num_kv_heads, self.head_size).transpose(1, 2)
        gqa = self.num_heads != self.num_kv_heads
        if self.sliding_window is not None and t > self.sliding_window:
            qpos = torch.arange(t, device=q.device).view(t, 1)
            kpos = torch.arange(t, device=q.device).view(1, t)
            masked = (kpos > qpos) | (kpos <= (qpos - self.sliding_window))
            attn_mask = torch.zeros(t, t, device=q.device, dtype=q.dtype).masked_fill(
                masked,
                torch.finfo(q.dtype).min,
            )
            out = F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=attn_mask, enable_gqa=gqa
            )
        else:
            out = F.scaled_dot_product_attention(
                qh, kh, vh, is_causal=True, enable_gqa=gqa
            )
        return out.transpose(1, 2).contiguous().view(t, self.num_heads * self.head_size)


def _dummy_vllm_config(hf_cfg: OSRTConfig):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(hf_config=hf_cfg),
        cache_config=None,
        quant_config=None,
    )


def _ref_attn_factory(cfg, *, cache_config, quant_config, prefix, sliding_window):
    del cache_config, quant_config
    return _ReferenceCausalAttention(
        num_heads=cfg.heads,
        head_size=cfg.head_dim,
        num_kv_heads=cfg.num_kv_heads,
        prefix=prefix,
        sliding_window=sliding_window,
    )


def _make_mini_config(
    *,
    router_affinity: str,
    bias_in_gates: bool,
    use_hra: bool,
    window: int | None,
) -> OSRTConfig:
    return OSRTConfig(
        dim=64,
        heads=4,
        head_dim=16,
        num_kv_heads=2,
        vocab_size=128,
        real_vocab_size=120,
        num_blocks=2,
        recursive_loops=4,
        use_hra=use_hra,
        adapter_rank=4,
        adapter_alpha=4.0,
        num_routed_experts=6,
        top_k_experts=2,
        expert_hidden=64,
        shared_expert_hidden=128,
        router_affinity=router_affinity,
        router_balance_bias_enabled=True,
        router_balance_mode="quantile",
        router_bias_in_gates=bias_in_gates,
        mtp_heads=1,
        max_position_embeddings=64,
        rope_theta=10_000.0,
        rope_scaling={
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
        },
        loop_sliding_window=window,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        unk_token_id=3,
        think_open_id=4,
        think_close_id=5,
        answer_open_id=6,
        answer_close_id=7,
        user_token_id=8,
        assistant_token_id=9,
        system_token_id=10,
        fim_prefix_id=11,
        fim_middle_id=12,
        fim_suffix_id=13,
    )


@pytest.mark.parametrize(
    "router_affinity,bias_in_gates,use_hra,window",
    [
        ("sqrt_softplus", False, False, 8),
        ("softmax", True, True, 8),
        ("sqrt_softplus", False, True, None),
    ],
)
def test_export_hf_and_vllm_plugin_logit_equivalence(
    tmp_path: Path,
    router_affinity: str,
    bias_in_gates: bool,
    use_hra: bool,
    window: int | None,
) -> None:
    torch.manual_seed(7)
    cfg = _make_mini_config(
        router_affinity=router_affinity,
        bias_in_gates=bias_in_gates,
        use_hra=use_hra,
        window=window,
    )
    ref_model = OSRTForCausalLM(cfg).eval()
    ref_model.set_moe_telemetry(False)

    # Populate router_balance_bias and adapters so routing & HRA paths run.
    with torch.no_grad():
        for blk in ref_model.model.blocks:
            blk.moe.router_balance_bias.uniform_(-0.3, 0.3)
        if use_hra:
            for a, b in zip(ref_model.model.adapters_a, ref_model.model.adapters_b):
                a.normal_(std=0.05)
                b.normal_(std=0.05)

    ckpt_path = tmp_path / "mini.pt"
    torch.save(
        {
            "step": 100,
            "config": cfg.to_dict(),
            "model_state_dict": ref_model.state_dict(),
        },
        ckpt_path,
    )

    export_dir = tmp_path / "hf_out"
    summary = export_hf_checkpoint(
        ckpt_path,
        export_dir,
        tokenizer_path="tokenizer",
        dtype_name="float32",
    )
    assert summary["num_hidden_layers"] == cfg.num_blocks * cfg.recursive_loops
    assert (export_dir / "model.safetensors").is_file()
    assert (export_dir / "config.json").is_file()

    cfg_raw = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_raw["architectures"] == ["OSRTForCausalLM"]
    assert cfg_raw["num_hidden_layers"] == 8
    assert cfg_raw["hidden_size"] == 64
    assert cfg_raw["num_attention_heads"] == 4
    assert cfg_raw["num_key_value_heads"] == 2

    loaded_cfg = OSRTConfig.from_pretrained(str(export_dir))
    assert loaded_cfg.num_hidden_layers == 8
    assert loaded_cfg.loop_sliding_window == window

    tensors = load_file(str(export_dir / "model.safetensors"))
    assert not any(k.startswith("mtp_heads.") for k in tensors)
    assert not any(k.endswith(("rope_cos", "rope_sin")) for k in tensors)

    vllm_model = OSRTvLLMForCausalLM(
        _dummy_vllm_config(loaded_cfg),
        attn_factory=_ref_attn_factory,
    ).eval()
    loaded_names = vllm_model.load_weights(tensors.items())
    assert len(loaded_names) == len(tensors)

    # Confirm 8 distinct KV layers with sliding_window only on middle loops.
    assert len(vllm_model.model.attn_layers) == 8
    expected_windows = (
        [None, None, window, window, window, window, None, None]
        if window is not None
        else [None] * 8
    )
    assert [a.sliding_window for a in vllm_model.model.attn_layers] == expected_windows

    # Run a sequence longer than window (20 > 8) and assert logit equivalence.
    input_ids = torch.randint(0, cfg.real_vocab_size, (1, 20), dtype=torch.long)
    positions = torch.arange(20, dtype=torch.long)

    with torch.no_grad():
        ref_logits = ref_model(input_ids).logits[0]  # (20, 128)
        hidden = vllm_model(input_ids[0], positions)
        vllm_logits = vllm_model.compute_logits(hidden)

    assert vllm_logits.shape == (20, cfg.vocab_size)
    max_diff = (
        (vllm_logits[:, : cfg.real_vocab_size] - ref_logits[:, : cfg.real_vocab_size])
        .abs()
        .max()
        .item()
    )
    assert max_diff < 1e-4, f"max logit diff {max_diff:.6f} exceeded 1e-4"
    # Padded vocab slots must be masked to -inf so vLLM never samples them.
    assert torch.isneginf(vllm_logits[:, cfg.real_vocab_size :]).all()


def test_vllm_plugin_adaptive_num_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(11)
    cfg = _make_mini_config(
        router_affinity="sqrt_softplus",
        bias_in_gates=False,
        use_hra=False,
        window=None,
    )
    ref_model = OSRTForCausalLM(cfg).eval()
    ref_model.set_moe_telemetry(False)

    monkeypatch.setenv("OSRT_VLLM_NUM_LOOPS", "2")
    vllm_model = OSRTvLLMForCausalLM(
        _dummy_vllm_config(cfg),
        attn_factory=_ref_attn_factory,
    ).eval()
    vllm_model.load_weights(ref_model.state_dict().items())
    assert vllm_model.model.active_loops == 2

    input_ids = torch.randint(0, cfg.real_vocab_size, (1, 12), dtype=torch.long)
    positions = torch.arange(12, dtype=torch.long)
    with torch.no_grad():
        ref_logits = ref_model(input_ids, num_loops=2).logits[0]
        vllm_logits = vllm_model.compute_logits(vllm_model(input_ids[0], positions))
    max_diff = (
        (vllm_logits[:, : cfg.real_vocab_size] - ref_logits[:, : cfg.real_vocab_size])
        .abs()
        .max()
        .item()
    )
    assert max_diff < 1e-4
