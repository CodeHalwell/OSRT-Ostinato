"""Unit tests for Track LC (256K context, YaRN + mscale, sliding window, slab/quant KV)."""

from __future__ import annotations

import math

import pytest
import torch

from osrt.config import OSRTConfig
from osrt.model import (
    OSRTForCausalLM,
    StaticLatentCache,
    compute_rope_freqs,
    yarn_get_mscale,
)
from osrt.presets import (
    OSRT_V7_LONG_32K,
    OSRT_V7_LONG_128K,
    OSRT_V7_LONG_256K,
    build_config,
)
from osrt.train import load_model_state_or_raise
from osrt.train_config import (
    FullSFTLongConfig,
    LongContext32KConfig,
    LongContext128KConfig,
    LongContext256KConfig,
)
from osrt.train_main import CONFIGS


def _tiny_cfg(**overrides) -> OSRTConfig:
    base = dict(
        dim=64,
        heads=4,
        head_dim=16,
        num_kv_heads=2,
        vocab_size=128,
        real_vocab_size=120,
        num_blocks=2,
        recursive_loops=4,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=64,
        shared_expert_hidden=64,
        max_position_embeddings=64,
        use_hra=False,
        moe_grouped_gemm=False,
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


def test_yarn_rope_freqs_and_mscale() -> None:
    cos_base, sin_base = compute_rope_freqs(seq_len=32, dim=16, theta=10_000.0)
    cos_yarn, sin_yarn = compute_rope_freqs(
        seq_len=32,
        dim=16,
        theta=10_000.0,
        scaling={
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
        },
    )
    expected_mscale = yarn_get_mscale(4.0, 1.0)
    assert math.isclose(expected_mscale, 0.1 * math.log(4.0) + 1.0, rel_tol=1e-6)
    # cos^2 + sin^2 equals mscale^2 everywhere along the sequence
    norm_sq = cos_yarn[0, :, 0, :8].pow(2) + sin_yarn[0, :, 0, :8].pow(2)
    assert torch.allclose(
        norm_sq, torch.full_like(norm_sq, expected_mscale ** 2), atol=1e-5,
    )
    # Explicit attn_mscale multiplies cos/sin cleanly and defaults to bit-identical 1.0
    cos_scaled, sin_scaled = compute_rope_freqs(
        seq_len=32, dim=16, theta=10_000.0, attn_mscale=1.25,
    )
    assert torch.allclose(cos_scaled, cos_base * 1.25, atol=1e-6)
    assert torch.allclose(sin_scaled, sin_base * 1.25, atol=1e-6)


def test_linear_rope_scaling() -> None:
    cos_base, sin_base = compute_rope_freqs(seq_len=16, dim=16, theta=10_000.0)
    cos_lin, sin_lin = compute_rope_freqs(
        seq_len=32, dim=16, theta=10_000.0,
        scaling={"type": "linear", "factor": 2.0},
    )
    # Position 2*t under factor=2 linear interpolation equals position t of base RoPE
    assert torch.allclose(cos_lin[:, 0::2], cos_base, atol=1e-6)
    assert torch.allclose(sin_lin[:, 0::2], sin_base, atol=1e-6)


def test_config_validation_and_fused_ce_alias() -> None:
    cfg = _tiny_cfg(use_fused_ce=True, fused_ce_chunks=32)
    assert cfg.fused_cross_entropy_chunks == 32
    with pytest.raises(ValueError, match="attn_mscale"):
        _tiny_cfg(attn_mscale=0.0)
    with pytest.raises(ValueError, match="loop_sliding_window"):
        _tiny_cfg(loop_sliding_window=0)
    with pytest.raises(ValueError, match="rope_scaling"):
        _tiny_cfg(rope_scaling={"type": "bogus", "factor": 2.0})


def test_loop_sliding_window_middle_loops_and_decode_parity() -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg(loop_sliding_window=4)
    model = OSRTForCausalLM(cfg).eval()
    blk = model.model.blocks[0]
    assert blk._effective_window(0) is None
    assert blk._effective_window(1) == 4
    assert blk._effective_window(2) == 4
    assert blk._effective_window(3) is None

    ids = torch.randint(14, 110, (1, 12))
    full_logits = model(ids).logits

    # Verify cached decode matches full forward under loop_sliding_window=4
    prefill = model(ids[:, :8], use_cache=True)
    lat = StaticLatentCache(
        num_layers=len(prefill.past_key_values),
        batch=1,
        kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        max_len=16,
        device=ids.device,
        dtype=torch.float32,
    )
    for i, c in enumerate(prefill.past_key_values):
        lat.write_range(i, 0, 8, c)
    lat.cursor.fill_(8)
    lat.py_cursor = 8
    for pos in range(8, 12):
        step_out = model(ids[:, pos : pos + 1], past_key_values=lat, use_cache=False)
        lat.advance()
        assert torch.allclose(
            step_out.logits[:, 0, : cfg.real_vocab_size],
            full_logits[:, pos, : cfg.real_vocab_size],
            atol=1e-4,
        )


def test_static_latent_cache_slab_growth_and_int8_quant() -> None:
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    model = OSRTForCausalLM(cfg).eval()
    ids = torch.randint(14, 110, (1, 10))
    full_logits = model(ids).logits

    prefill = model(ids[:, :6], use_cache=True)
    # Slab cache starting at 8 tokens, growing to 16 mid-decode
    slab_cache = StaticLatentCache(
        num_layers=len(prefill.past_key_values),
        batch=1,
        kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        max_len=32,
        device=ids.device,
        dtype=torch.float32,
        grow_slabs=True,
        initial_capacity=6,
        slab_sizes=(8, 16, 32),
    )
    assert slab_cache.max_len == 8
    for i, c in enumerate(prefill.past_key_values):
        slab_cache.write_range(i, 0, 6, c)
    slab_cache.cursor.fill_(6)
    slab_cache.py_cursor = 6

    for pos in range(6, 10):
        slab_cache.ensure_capacity(slab_cache.py_cursor + 1)
        out = model(ids[:, pos : pos + 1], past_key_values=slab_cache, use_cache=False)
        slab_cache.advance()
        assert torch.allclose(
            out.logits[:, 0, : cfg.real_vocab_size],
            full_logits[:, pos, : cfg.real_vocab_size],
            atol=1e-4,
        )
    assert slab_cache.max_len == 16

    # Int8 quantised cache: 4x smaller than fp32, accurate logits
    q_cache = StaticLatentCache(
        num_layers=len(prefill.past_key_values),
        batch=1,
        kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        max_len=16,
        device=ids.device,
        dtype=torch.float32,
        kv_quant="int8",
    )
    assert q_cache.c[0].dtype == torch.int8
    for i, c in enumerate(prefill.past_key_values):
        q_cache.write_range(i, 0, 6, c)
    q_cache.cursor.fill_(6)
    q_cache.py_cursor = 6
    out_q = model(ids[:, 6:7], past_key_values=q_cache, use_cache=False)
    diff = (
        out_q.logits[:, 0, : cfg.real_vocab_size]
        - full_logits[:, 6, : cfg.real_vocab_size]
    ).abs().max().item()
    assert diff < 0.05


def test_last_loop_kv_generate() -> None:
    torch.manual_seed(13)
    cfg = _tiny_cfg(last_loop_kv=True)
    model = OSRTForCausalLM(cfg).eval()
    prompt = torch.randint(14, 110, (1, 8))
    gen = model.generate(
        prompt, max_new_tokens=6, temperature=0.0,
        cache_impl="static_latent", last_loop_kv=True,
    )
    assert gen.shape == (1, 14)


def test_allow_rope_recompute_transfer_8k_to_32k() -> None:
    torch.manual_seed(19)
    cfg_8k = _tiny_cfg(max_position_embeddings=32, rope_theta=10_000.0)
    cfg_32k = _tiny_cfg(
        max_position_embeddings=128,
        rope_theta=500_000.0,
        rope_scaling={"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32},
    )
    src = OSRTForCausalLM(cfg_8k)
    dst = OSRTForCausalLM(cfg_32k)
    expected_cos = dst.model.rope_cos.clone()
    load_model_state_or_raise(
        dst, src.state_dict(), context="8k->32k transfer",
        allow_rope_recompute=True,
    )
    assert dst.model.rope_cos.shape == (1, 128, 1, 16)
    assert torch.equal(dst.model.rope_cos, expected_cos)
    assert torch.equal(dst.model.embedding.weight, src.model.embedding.weight)

    # Strict check still rejects missing real weights
    broken_sd = {k: v for k, v in src.state_dict().items() if k != "model.norm_out.weight"}
    with pytest.raises(RuntimeError, match="key mismatch"):
        load_model_state_or_raise(
            dst, broken_sd, context="broken transfer", allow_rope_recompute=True,
        )


def test_long_context_train_configs_and_presets() -> None:
    for preset, expected_len in (
        (OSRT_V7_LONG_32K, 32_768),
        (OSRT_V7_LONG_128K, 131_072),
        (OSRT_V7_LONG_256K, 262_144),
    ):
        c = build_config(preset)
        assert c.max_position_embeddings == expected_len
        assert c.fused_cross_entropy_chunks >= 16

    for key, cls in (
        ("long_ctx_32k", LongContext32KConfig),
        ("long_ctx_128k", LongContext128KConfig),
        ("long_ctx_256k", LongContext256KConfig),
        ("full_sft_long", FullSFTLongConfig),
    ):
        assert CONFIGS[key] is cls
        cfg = cls()
        cfg.validate()
        assert cfg.total_tokens() > 0

    # Verify all pretrain long-context dataset format keys are valid in TokenStream
    from osrt.data import TokenStream
    ts = TokenStream(
        LongContext32KConfig().phases["long_ctx_32k"]["datasets"],
        seq_len=32_768,
        tok_name="dummy",
        seed=42,
    )
    assert len(ts.dataset_configs) == 16


def test_eval_long_context_builders_and_scorers() -> None:
    from scripts.eval_long_context import (
        make_common_words,
        make_multi_niah,
        make_single_niah,
        make_variable_tracking,
        ngram_repetition_metrics,
        score_ruler_response,
    )

    class _DummyTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text.split())))

    tok = _DummyTok()
    s1 = make_single_niah(tok, 512, 0.5, 42)
    assert s1.expected[0] in s1.prompt
    assert score_ruler_response(f"The key is {s1.expected[0]}.", s1.expected) == 1.0

    s2 = make_multi_niah(tok, 512, 43)
    assert len(s2.expected) == 3
    assert all(code in s2.prompt for code in s2.expected)
    assert math.isclose(score_ruler_response(" ".join(s2.expected[:2]), s2.expected), 2 / 3)

    s3 = make_variable_tracking(tok, 512, 44)
    assert s3.expected[0] in s3.prompt

    s4 = make_common_words(tok, 512, 45)
    assert len(s4.expected) == 3

    rep = ngram_repetition_metrics("a b c d e " * 10, n=5)
    assert rep["distinct_ngram_ratio"] < 0.2
    clean = ngram_repetition_metrics(" ".join(f"w{i}" for i in range(40)), n=5)
    assert clean["distinct_ngram_ratio"] == 1.0


def test_sw_block_mask_analytical_matches_create_block_mask_and_scales_to_256k() -> None:
    from torch.nn.attention.flex_attention import create_block_mask

    from osrt.model import _get_sw_block_mask

    for seq_len, window in ((1000, 300), (2048, 512)):
        ref = create_block_mask(
            lambda b, h, q, k, _w=window: (q >= k) & ((q - k) < _w),
            B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device="cpu",
        )
        got = _get_sw_block_mask(seq_len, seq_len, window, torch.device("cpu"))
        assert torch.equal(got.kv_num_blocks, ref.kv_num_blocks)
        assert torch.equal(got.full_kv_num_blocks, ref.full_kv_num_blocks)
        assert torch.equal(got.q_num_blocks, ref.q_num_blocks)
        assert torch.equal(got.full_q_num_blocks, ref.full_q_num_blocks)
        for r in range(ref.kv_num_blocks.shape[-1]):
            c_p = int(ref.kv_num_blocks[0, 0, r])
            assert torch.equal(got.kv_indices[0, 0, r, :c_p], ref.kv_indices[0, 0, r, :c_p])
            c_f = int(ref.full_kv_num_blocks[0, 0, r])
            assert torch.equal(
                got.full_kv_indices[0, 0, r, :c_f], ref.full_kv_indices[0, 0, r, :c_f],
            )

    # 256K block mask builds in ~64 MB (never materialising a 512 GiB S x S grid)
    bm_256k = _get_sw_block_mask(262_144, 262_144, 8192, torch.device("cpu"))
    nbytes = sum(
        t.numel() * t.element_size()
        for t in (
            bm_256k.kv_num_blocks,
            bm_256k.kv_indices,
            bm_256k.full_kv_num_blocks,
            bm_256k.full_kv_indices,
            bm_256k.q_num_blocks,
            bm_256k.q_indices,
            bm_256k.full_q_num_blocks,
            bm_256k.full_q_indices,
        )
        if t is not None
    )
    assert nbytes < 100 * 1024 * 1024


def test_doc_block_mask_analytical_matches_create_block_mask() -> None:
    from torch.nn.attention.flex_attention import create_block_mask

    from osrt.model import _build_doc_block_mask, compute_packed_doc_ids_and_positions

    eos_id = 2
    for seq_len in (512, 700):
        ids = torch.full((2, seq_len), 15, dtype=torch.long)
        ids[0, [50, 127, 128, 300, 301]] = eos_id
        ids[1, [400]] = eos_id
        doc_ids, pos_ids = compute_packed_doc_ids_and_positions(ids, eos_id)
        assert pos_ids[0, 50].item() == 50
        assert pos_ids[0, 51].item() == 0
        assert pos_ids[0, 128].item() == 0
        assert pos_ids[0, 129].item() == 0
        assert doc_ids[0, 50].item() == 0
        assert doc_ids[0, 51].item() == 1
        for window in (None, 256):
            got = _build_doc_block_mask(doc_ids, window=window)
            if window is None:
                def mm(b, h, q, k, _d=doc_ids):
                    return (q >= k) & (_d[b, q] == _d[b, k])
            else:
                def mm(b, h, q, k, _d=doc_ids, _w=window):
                    return (q >= k) & ((q - k) < _w) & (_d[b, q] == _d[b, k])
            ref = create_block_mask(
                mm, B=2, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device="cpu",
            )
            assert torch.equal(got.kv_num_blocks, ref.kv_num_blocks)
            assert torch.equal(got.full_kv_num_blocks, ref.full_kv_num_blocks)
            for b in range(2):
                for r in range(ref.kv_num_blocks.shape[-1]):
                    cp = int(ref.kv_num_blocks[b, 0, r])
                    assert torch.equal(
                        got.kv_indices[b, 0, r, :cp], ref.kv_indices[b, 0, r, :cp],
                    )
                    cf = int(ref.full_kv_num_blocks[b, 0, r])
                    assert torch.equal(
                        got.full_kv_indices[b, 0, r, :cf],
                        ref.full_kv_indices[b, 0, r, :cf],
                    )

    # 64K B=2 packed block mask stays tiny (<20 MB)
    ids_64k = torch.full((2, 65_536), 15, dtype=torch.long)
    ids_64k[0, 4095::4096] = eos_id
    ids_64k[1, 16_383::16_384] = eos_id
    doc_64k, _ = compute_packed_doc_ids_and_positions(ids_64k, eos_id)
    bm_64k = _build_doc_block_mask(doc_64k, window=8192)
    nbytes = sum(
        t.numel() * t.element_size()
        for t in (
            bm_64k.kv_num_blocks,
            bm_64k.kv_indices,
            bm_64k.full_kv_num_blocks,
            bm_64k.full_kv_indices,
            bm_64k.q_num_blocks,
            bm_64k.q_indices,
            bm_64k.full_q_num_blocks,
            bm_64k.full_q_indices,
        )
        if t is not None
    )
    assert nbytes < 20 * 1024 * 1024


def test_packed_doc_boundary_isolation_rope_reset_and_grad() -> None:
    torch.manual_seed(23)
    cfg = _tiny_cfg(loop_sliding_window=4, max_position_embeddings=64)
    model = OSRTForCausalLM(cfg).eval()
    eos_id = cfg.eos_token_id

    doc_a = torch.tensor([[14, 21, 35, 42, 55, 61]])
    doc_b = torch.tensor([[70, 81, 92, 18, 29, 33, 44]])
    eos = torch.tensor([[eos_id]])
    packed = torch.cat([doc_a, eos, doc_b], dim=1)

    with torch.no_grad():
        logits_a = model(doc_a).logits
        logits_b = model(doc_b).logits
        logits_packed = model(packed, pack_eos_boundaries=True).logits
        logits_unpacked = model(packed, pack_eos_boundaries=False).logits

    assert torch.allclose(
        logits_packed[:, : doc_a.shape[1]], logits_a, atol=1e-5, rtol=1e-5,
    )
    assert torch.allclose(
        logits_packed[:, doc_a.shape[1] + 1 :], logits_b, atol=1e-5, rtol=1e-5,
    )
    # Without doc masking, doc_b differs due to cross-doc attention + shifted RoPE
    assert not torch.allclose(
        logits_unpacked[:, doc_a.shape[1] + 1 :], logits_b, atol=1e-3,
    )

    # Cross-boundary EOS -> doc_b[0] label is masked to -100; grad ckpt works
    model.train()
    model.model._osrt_grad_ckpt = True
    labels_only_boundary = torch.full_like(packed, -100)
    labels_only_boundary[0, doc_a.shape[1] + 1] = packed[0, doc_a.shape[1] + 1]
    labels_with_inner = labels_only_boundary.clone()
    labels_with_inner[0, doc_a.shape[1] + 2] = packed[0, doc_a.shape[1] + 2]
    out_with_inner = model(packed, labels=labels_with_inner, pack_eos_boundaries=True)
    assert torch.isfinite(out_with_inner.loss)
    out_with_inner.loss.backward()
    assert model.model.embedding.weight.grad is not None
    assert torch.isfinite(model.model.embedding.weight.grad).all()

    # Unified 64K FullSFTV2Config sanity
    from osrt.train_config import FullSFTV2Config

    sft_cfg = FullSFTV2Config()
    sft_cfg.validate()
    assert sft_cfg.pack_doc_boundaries is True
    assert sft_cfg.phases["sft"]["seq_len"] == 65_536
    assert len(sft_cfg.phases["sft"]["datasets"]) == 31
    assert sft_cfg.total_tokens() == 3_000 * 262_144
