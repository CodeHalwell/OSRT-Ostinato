"""Unit tests for Track Q (QAT-KD STE wrappers, ternary/int4 packing, export)."""

from __future__ import annotations

import torch

from osrt.config import OSRTConfig
from osrt.model import OSRTForCausalLM
from osrt.quant import (
    QATLinear,
    attach_qat_wrappers,
    dequantize_weight_tensor,
    fake_quant_group_sym,
    fake_quant_ternary,
    pack_ternary_2bit,
    quantize_weight_tensor,
    unpack_ternary_2bit,
)
from scripts.export_quant import (
    dequantise_exported_state_dict,
    export_quantised_state_dict,
)
from scripts.train_qat import compute_qat_kd_loss


def _tiny_cfg(**overrides) -> OSRTConfig:
    base = dict(
        dim=64,
        heads=4,
        head_dim=16,
        num_kv_heads=2,
        vocab_size=128,
        real_vocab_size=120,
        num_blocks=2,
        recursive_loops=3,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=64,
        shared_expert_hidden=64,
        max_position_embeddings=64,
        use_hra=False,
        moe_grouped_gemm=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        unk_token_id=3,
        fim_prefix_id=4,
        fim_middle_id=5,
        fim_suffix_id=6,
        think_open_id=7,
        think_close_id=8,
        answer_open_id=9,
        answer_close_id=10,
        user_token_id=11,
        assistant_token_id=12,
        system_token_id=13,
    )
    base.update(overrides)
    return OSRTConfig(**base)


def test_ternary_pack_roundtrip_and_ste_gradients() -> None:
    codes = torch.randint(-1, 2, (8, 67), dtype=torch.int8)
    packed = pack_ternary_2bit(codes)
    assert packed.dtype == torch.uint8
    assert packed.shape == (8, 17)
    unpacked = unpack_ternary_2bit(packed, last_dim=67)
    assert torch.equal(codes, unpacked)

    w4 = torch.randn(16, 64, requires_grad=True)
    y4 = fake_quant_group_sym(w4, bits=4, group_size=64).sum()
    y4.backward()
    assert w4.grad is not None and torch.allclose(w4.grad, torch.ones_like(w4))

    w2 = torch.randn(16, 64, requires_grad=True)
    y2 = fake_quant_ternary(w2, group_size=64).sum()
    y2.backward()
    assert w2.grad is not None and torch.allclose(w2.grad, torch.ones_like(w2))


def test_quantize_dequantize_weight_schemes() -> None:
    w = torch.randn(32, 128)
    for scheme, max_err in (("int8_ch", 0.02), ("int4_g64", 0.15), ("ternary_g64", 0.65)):
        entry = quantize_weight_tensor(w, scheme=scheme, group_size=64)
        recon = dequantize_weight_tensor(entry)
        rel = (w - recon).norm() / w.norm()
        assert rel < max_err, (scheme, rel.item())


def test_attach_qat_wrappers_grouped_gemm_and_kd_loss() -> None:
    torch.manual_seed(5)
    cfg = _tiny_cfg()
    teacher = OSRTForCausalLM(cfg).eval()
    student = OSRTForCausalLM(cfg)
    student.load_state_dict(teacher.state_dict())

    counts = attach_qat_wrappers(student, mode="q4", group_size=64)
    assert counts["int4_g64"] == 2 * 4 * 3  # 2 blocks x 4 experts x 3 linears
    assert counts["int8_ch"] == 2 * (4 + 3)  # 4 attn + 3 shared_expert per block
    # Routers MUST stay unquantised nn.Linear
    for blk in student.model.blocks:
        assert not isinstance(blk.moe.router, QATLinear)

    teacher.model.capture_loop_hiddens = True
    student.model.capture_loop_hiddens = True
    ids = torch.randint(14, 110, (2, 16))
    with torch.no_grad():
        t_out = teacher(ids)
        t_loops = list(teacher.model.last_loop_normed_hiddens or [])
    s_out = student(ids, return_logits=True)
    s_loops = list(student.model.last_loop_normed_hiddens or [])

    loss, stats = compute_qat_kd_loss(
        s_out.logits, t_out.logits, ids,
        student_loop_hiddens=s_loops,
        teacher_loop_hiddens=t_loops,
        real_vocab_size=cfg.real_vocab_size,
    )
    loss.backward()
    assert stats["loss"] > 0.0 and stats["loop_mse"] >= 0.0
    # Verify gradient flows through grouped-GEMM STE into routed expert weights
    exp_grad = student.model.blocks[0].moe.experts[0].w_gate.weight.grad
    assert exp_grad is not None and exp_grad.abs().sum().item() > 0.0


def test_export_quant_q4_and_q2_shrinks_footprint_and_roundtrips() -> None:
    cfg = _tiny_cfg()
    model = OSRTForCausalLM(cfg).eval()
    sd = model.state_dict()
    bf16_bytes = sum(v.numel() * 2 for k, v in sd.items() if "rope_" not in k)

    packed_q4, man_q4 = export_quantised_state_dict(sd, mode="q4", group_size=64)
    packed_q2, man_q2 = export_quantised_state_dict(sd, mode="q2", group_size=64)
    assert man_q4["total_bytes"] < bf16_bytes * 0.60
    assert man_q2["total_bytes"] < man_q4["total_bytes"]

    rebuilt = dequantise_exported_state_dict(packed_q4, man_q4)
    assert "model.blocks.0.moe.experts.0.w_gate.weight" in rebuilt
    assert rebuilt["model.blocks.0.moe.experts.0.w_gate.weight"].shape == (64, 64)


def test_nvfp4_ste_quantise_export_and_safetensors_roundtrip(tmp_path) -> None:
    from osrt.quant import fake_quant_nvfp4

    torch.manual_seed(7)
    w = torch.randn(32, 128, requires_grad=True)
    y = fake_quant_nvfp4(w, group_size=16).sum()
    y.backward()
    assert w.grad is not None and torch.allclose(w.grad, torch.ones_like(w))

    # NVFP4 (E2M1 + 16-elem E4M3 micro-scales) should beat or match int4_g64 error
    e_fp4 = quantize_weight_tensor(w.detach(), scheme="nvfp4_g16", group_size=16)
    assert e_fp4["data"].dtype == torch.uint8
    assert e_fp4["scale"].dtype == torch.float8_e4m3fn
    assert e_fp4["tensor_scale"].dtype == torch.float32
    recon = dequantize_weight_tensor(e_fp4)
    rel_fp4 = ((w.detach() - recon).norm() / w.detach().norm()).item()
    assert rel_fp4 < 0.14, rel_fp4

    # Full model QAT attachment + export + safetensors roundtrip
    cfg = _tiny_cfg()
    model = OSRTForCausalLM(cfg)
    counts = attach_qat_wrappers(model, mode="nvfp4")
    assert counts["nvfp4_g16"] == 2 * (4 * 3 + 4 + 3)
    for blk in model.model.blocks:
        assert not isinstance(blk.moe.router, QATLinear)

    sd = model.state_dict()
    packed, man = export_quantised_state_dict(sd, mode="nvfp4")
    assert "nvfp4_g16" in man["mb_by_scheme"]
    rebuilt = dequantise_exported_state_dict(packed, man)
    assert torch.allclose(
        rebuilt["model.blocks.0.q_proj.weight"],
        dequantize_weight_tensor(
            quantize_weight_tensor(sd["model.blocks.0.q_proj.weight"], scheme="nvfp4_g16")
        ),
    )

    from safetensors.torch import load_file, save_file
    sf_path = tmp_path / "nvfp4.safetensors"
    save_file(packed, str(sf_path))
    reloaded = load_file(str(sf_path))
    rebuilt_sf = dequantise_exported_state_dict(reloaded, man)
    assert torch.equal(
        rebuilt_sf["model.blocks.0.moe.experts.0.w_gate.weight"],
        rebuilt["model.blocks.0.moe.experts.0.w_gate.weight"],
    )


def test_build_dequant_eval_checkpoint_strict_loads_without_mtp(tmp_path) -> None:
    import json
    from safetensors.torch import save_file

    from osrt.train import load_model_state_or_raise
    from scripts.eval_quant_bundles import build_dequant_eval_checkpoint

    cfg = _tiny_cfg()
    cfg.num_mtp_heads = 2
    model = OSRTForCausalLM(cfg).eval()
    packed, man = export_quantised_state_dict(model.state_dict(), mode="q4", group_size=64)
    w_path = tmp_path / "osrt_v7_q4.safetensors"
    m_path = tmp_path / "osrt_v7_q4_manifest.json"
    out_pt = tmp_path / "dequant_eval.pt"
    save_file(packed, str(w_path))
    m_path.write_text(json.dumps(man), encoding="utf-8")

    build_dequant_eval_checkpoint(w_path, m_path, cfg.to_dict(), out_pt)
    ck = torch.load(out_pt, map_location="cpu", weights_only=False)
    eval_cfg = OSRTConfig.from_dict(ck["config"])
    assert eval_cfg.num_mtp_heads == 0
    eval_model = OSRTForCausalLM(eval_cfg)
    load_model_state_or_raise(
        eval_model, ck["model_state_dict"], context="dequant strict test",
        allow_rope_recompute=True,
    )
