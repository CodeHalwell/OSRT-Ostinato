"""StaticKVCache ("speed mode") — fixed post-RoPE K/V decode buffers.

Guards the equivalence that makes it shippable: generate(cache_impl="static")
must produce the same tokens as the latent-cache path (fp32 CPU: the GEMV vs
GEMM accumulation difference is far below argmax-flip scale on a tiny model).
GPU bf16 equivalence is gated separately via held-out ppl (per reviewer:
mathematically equivalent, not bit-identical).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_model import tiny_config  # noqa: E402

from osrt.model import OSRTForCausalLM, StaticKVCache, StaticLatentCache  # noqa: E402


def _model(**over):
    torch.manual_seed(0)
    return OSRTForCausalLM(tiny_config(**over)).eval()


def _gen(model, ids, impl, n=12):
    with torch.no_grad():
        out = model.generate(
            ids, max_new_tokens=n, temperature=0.0, cache_impl=impl,
        )
    return out[0, ids.shape[1]:].tolist()


def test_static_generate_matches_latent():
    model = _model()
    ids = torch.randint(0, 512, (1, 8), generator=torch.Generator().manual_seed(1))
    assert _gen(model, ids, "latent") == _gen(model, ids, "static")


def test_static_generate_matches_latent_batched():
    model = _model()
    ids = torch.randint(0, 512, (3, 8), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        a = model.generate(ids, max_new_tokens=10, temperature=0.0,
                           cache_impl="latent")
        b = model.generate(ids, max_new_tokens=10, temperature=0.0,
                           cache_impl="static")
    assert torch.equal(a, b)


def test_static_generate_matches_latent_reduced_loops():
    # num_loops < recursive_loops changes the effective layer count — the
    # static cache must key off the same resolved count as the latent path.
    model = _model()
    ids = torch.randint(0, 512, (1, 8), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        a = model.generate(ids, max_new_tokens=8, temperature=0.0,
                           num_loops=1, cache_impl="latent")
        b = model.generate(ids, max_new_tokens=8, temperature=0.0,
                           num_loops=1, cache_impl="static")
    assert torch.equal(a, b)


def test_static_and_static_latent_match_latent_left_padded_and_reusable():
    model = _model()
    g = torch.Generator().manual_seed(7)
    # 3 rows with distinct real lengths (left-padded to 10):
    # row 0: 4 pad + 6 real, row 1: 0 pad + 10 real, row 2: 2 pad + 8 real
    ids = torch.randint(1, 512, (3, 10), generator=g)
    ids[0, :4] = 0
    ids[2, :2] = 0
    mask = torch.ones(3, 10, dtype=torch.long)
    mask[0, :4] = 0
    mask[2, :2] = 0

    with torch.no_grad():
        ref = model.generate(
            ids, max_new_tokens=8, attention_mask=mask,
            temperature=0.0, cache_impl="latent",
        )
        out_static = model.generate(
            ids, max_new_tokens=8, attention_mask=mask,
            temperature=0.0, cache_impl="static",
        )
        out_latent = model.generate(
            ids, max_new_tokens=8, attention_mask=mask,
            temperature=0.0, cache_impl="static_latent",
        )
    assert torch.equal(ref, out_static)
    assert torch.equal(ref, out_latent)

    # Reusable caches across two different prompt lengths / masks keep identical addresses
    for impl in ("static", "static_latent"):
        cache = model.prepare_for_rlvr_rollouts(
            batch_size=3, max_len=32, cache_impl=impl, compile_model=False,
        )
        ptr_before = cache.k[0].data_ptr() if impl == "static" else cache.c[0].data_ptr()
        with torch.no_grad():
            r1 = model.generate(
                ids, max_new_tokens=8, attention_mask=mask,
                temperature=0.0, cache_impl=impl, static_cache=cache,
            )
            ids2 = torch.randint(1, 512, (3, 6), generator=g)
            mask2 = torch.ones(3, 6, dtype=torch.long)
            mask2[1, :3] = 0
            ref2 = model.generate(
                ids2, max_new_tokens=6, attention_mask=mask2,
                temperature=0.0, cache_impl="latent",
            )
            r2 = model.generate(
                ids2, max_new_tokens=6, attention_mask=mask2,
                temperature=0.0, cache_impl=impl, static_cache=cache,
            )
        ptr_after = cache.k[0].data_ptr() if impl == "static" else cache.c[0].data_ptr()
        assert ptr_before == ptr_after
        assert torch.equal(r1, ref)
        assert torch.equal(r2, ref2)

    # Right-padded batches must still be rejected
    bad_mask = torch.ones(3, 10, dtype=torch.long)
    bad_mask[0, -1] = 0
    try:
        with torch.no_grad():
            model.generate(
                ids, max_new_tokens=4, attention_mask=bad_mask,
                cache_impl="static_latent",
            )
        raise AssertionError("expected ValueError on right-padded batch")
    except ValueError:
        pass


def test_rlvr_inplace_expert_prepack_keeps_static_addresses():
    model = _model()
    moe = model.model.blocks[0].moe
    model.refresh_packed_expert_weights(keep_static=True)
    ptr_g = moe._packed_w_gate.data_ptr()
    ptr_gu = moe._packed_w_gate_up.data_ptr()
    ptr_d = moe._packed_w_down.data_ptr()

    # Switching to train() keeps static buffers alive (for CUDA graphs), while
    # gradients still flow through live expert parameters.
    model.train()
    assert moe._packed_w_gate is not None
    assert moe._packed_w_gate.data_ptr() == ptr_g

    before_val = moe._packed_w_gate.clone()
    with torch.no_grad():
        moe.experts[0].w_gate.weight.add_(0.25)

    model.eval()
    model.refresh_packed_expert_weights(keep_static=True)
    assert moe._packed_w_gate.data_ptr() == ptr_g
    assert moe._packed_w_gate_up.data_ptr() == ptr_gu
    assert moe._packed_w_down.data_ptr() == ptr_d
    assert not torch.equal(before_val, moe._packed_w_gate)


def test_triton_latent_guard_and_fake_op_and_int8_left_pad():
    from osrt.triton_latent_attn import (
        can_use_triton_latent_decode,
        fused_static_latent_decode,
    )

    # CPU tensors must cleanly fall back (never launch Triton on CPU)
    q_cpu = torch.randn(2, 4, 6, 64, dtype=torch.bfloat16)
    c_cpu = torch.randn(2, 128, 256, dtype=torch.bfloat16)
    assert can_use_triton_latent_decode(q_cpu, c_cpu) is False

    # FakeTensor shape registration must work under torch.compile/meta tracing
    with torch.device("meta"):
        q_m = torch.empty(2, 4, 6, 64, dtype=torch.bfloat16)
        c_m = torch.empty(2, 128, 256, dtype=torch.bfloat16)
        nk_m = torch.empty(64, dtype=torch.bfloat16)
        cos_m = torch.empty(128, 64, dtype=torch.bfloat16)
        sin_m = torch.empty(128, 64, dtype=torch.bfloat16)
        cur_m = torch.empty(1, dtype=torch.long)
        kv_m = torch.empty(2, 128, dtype=torch.bool)
        out_m = fused_static_latent_decode(
            q_m, c_m, None, nk_m, cos_m, sin_m, cur_m, kv_m,
            scale=0.125, rms_eps=1e-5, window=64,
        )
    assert out_m.shape == (2, 4, 6, 256)
    assert out_m.dtype == torch.bfloat16

    # Quantised StaticLatentCache (int8) must work with left-padded batches + prepare_for_rlvr_rollouts
    model = _model()
    g = torch.Generator().manual_seed(13)
    ids = torch.randint(1, 512, (2, 8), generator=g)
    ids[0, :3] = 0
    mask = torch.ones(2, 8, dtype=torch.long)
    mask[0, :3] = 0
    cache_q = model.prepare_for_rlvr_rollouts(
        batch_size=2, max_len=24, cache_impl="static_latent",
        kv_quant="int8", compile_model=False,
    )
    with torch.no_grad():
        out_q = model.generate(
            ids, max_new_tokens=6, attention_mask=mask,
            temperature=0.0, cache_impl="static_latent",
            kv_quant="int8", static_cache=cache_q,
        )
    assert out_q.shape == (2, 14)


def test_bmm_dispatch_matches_grouped():
    """The capture-safe small-N bmm dispatch must match _dispatch_grouped
    (same experts, same gates) — it replaces it at inference decode because
    torch._grouped_mm is illegal under CUDA-graph stream capture."""
    torch.manual_seed(0)
    from test_model import tiny_config as _tc

    from osrt.model import MoELayer
    moe = MoELayer(_tc(moe_grouped_gemm=True)).eval()
    x_flat = torch.randn(4, moe.dim)
    logits = torch.randn(4, moe.num_routed)
    top_probs, top_idx = torch.softmax(logits, -1).topk(moe.top_k, dim=-1)
    top_probs = top_probs / top_probs.sum(-1, keepdim=True)

    out_bmm, _ = moe._dispatch_bmm(x_flat, top_idx, top_probs)
    out_grp, _ = moe._dispatch_grouped(x_flat, top_idx, top_probs)
    assert torch.allclose(out_bmm, out_grp, atol=1e-5, rtol=1e-5)

    # And with prepacked weights (the intended inference configuration).
    # prepack rounds weights to bf16 — on GPU the grouped path casts to bf16
    # too (identical), but this CPU fp32 reference didn't, so compare at
    # bf16-rounding tolerance.
    moe.prepack_expert_weights()
    out_packed, _ = moe._dispatch_bmm(x_flat, top_idx, top_probs)
    assert torch.allclose(out_packed, out_grp, atol=3e-2, rtol=3e-2)


def test_static_cache_cursor_device_side():
    cache = StaticKVCache(
        num_layers=2, batch=1, kv_heads=2, head_dim=8, max_len=16,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    cache.cursor.fill_(3)
    cache.advance()
    assert cache.cursor.item() == 4
    view = cache.layer(1)
    assert view.k is cache.k[1] and view.cursor is cache.cursor


def test_static_latent_generate_matches_latent():
    model = _model()
    ids = torch.randint(0, 512, (1, 8), generator=torch.Generator().manual_seed(1))
    assert _gen(model, ids, "latent") == _gen(model, ids, "static_latent")


def test_static_latent_generate_matches_latent_batched():
    model = _model()
    ids = torch.randint(0, 512, (3, 8), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        a = model.generate(ids, max_new_tokens=10, temperature=0.0,
                           cache_impl="latent")
        b = model.generate(ids, max_new_tokens=10, temperature=0.0,
                           cache_impl="static_latent")
    assert torch.equal(a, b)


def test_static_latent_generate_matches_latent_reduced_loops():
    model = _model()
    ids = torch.randint(0, 512, (1, 8), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        a = model.generate(ids, max_new_tokens=8, temperature=0.0,
                           num_loops=1, cache_impl="latent")
        b = model.generate(ids, max_new_tokens=8, temperature=0.0,
                           num_loops=1, cache_impl="static_latent")
    assert torch.equal(a, b)


def test_static_latent_uses_half_vram_and_carry_forward():
    kv = StaticKVCache(
        num_layers=6, batch=2, kv_heads=4, head_dim=16, max_len=32,
        device=torch.device("cpu"), dtype=torch.bfloat16,
    )
    lat = StaticLatentCache(
        num_layers=6, batch=2, kv_heads=4, head_dim=16, max_len=32,
        device=torch.device("cpu"), dtype=torch.bfloat16,
    )
    kv_bytes = sum(t.numel() * t.element_size() for t in (*kv.k, *kv.v))
    lat_bytes = sum(t.numel() * t.element_size() for t in lat.c)
    assert lat_bytes * 2 == kv_bytes

    lat.c[0][:, 2:5] = 7.0
    lat.c[1][:, 2:5] = 9.0
    lat.carry_forward_range(2, 5, from_loop=0, num_blocks=2)
    assert (lat.c[2][:, 2:5] == 7.0).all() and (lat.c[4][:, 2:5] == 7.0).all()
    assert (lat.c[3][:, 2:5] == 9.0).all() and (lat.c[5][:, 2:5] == 9.0).all()
