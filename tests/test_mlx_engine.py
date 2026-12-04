"""Exact numerical parity & kernel tests for OSRT Apple Silicon MLX single-latent engine."""

from __future__ import annotations

import pytest
import torch

mx = pytest.importorskip("mlx.core")

from osrt.config import OSRTConfig  # noqa: E402
from osrt.mlx_engine import OSRTMLXEngine  # noqa: E402
from osrt.model import OSRTForCausalLM  # noqa: E402


def _make_cfg(*, sliding_window: int | None = None, max_pos: int = 512) -> OSRTConfig:
    return OSRTConfig(
        dim=64,
        heads=4,
        head_dim=16,
        num_kv_heads=2,
        vocab_size=256,
        real_vocab_size=240,
        num_blocks=2,
        recursive_loops=3,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=64,
        shared_expert_hidden=64,
        max_position_embeddings=max_pos,
        loop_sliding_window=sliding_window,
        use_hra=False,
        situ_glu=True,
        moe_grouped_gemm=False,
        router_affinity="sqrt_softplus",
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )


def test_mlx_single_latent_exact_parity_with_pytorch_prefill_and_decode() -> None:
    torch.manual_seed(42)
    cfg = _make_cfg(sliding_window=8)
    pt_model = OSRTForCausalLM(cfg).eval()
    pt_model.set_moe_telemetry(False)

    # Give non-zero router balance bias so loop-specific bias math is tested too
    with torch.no_grad():
        for blk in pt_model.model.blocks:
            blk.moe.router_balance_bias.uniform_(-0.2, 0.2)

    mlx_engine = OSRTMLXEngine.from_torch_state_dict(
        cfg, pt_model.state_dict(), dtype=mx.float32, quant_bits=0, max_rope_len=128,
    )

    prompt = [5, 19, 3, 44, 71, 12, 88, 9, 101, 22, 64, 15]
    # 1. PyTorch reference: prefill + 6 greedy decode steps
    pt_ids = torch.tensor([prompt], dtype=torch.long)
    with torch.no_grad():
        out = pt_model(pt_ids, use_cache=True)
        pt_logits_list = [out.logits[0, -1, : cfg.real_vocab_size].clone()]
        past = out.past_key_values
        cur = int(pt_logits_list[-1].argmax().item())
        pt_tokens = [cur]
        for _ in range(5):
            out = pt_model(torch.tensor([[cur]], dtype=torch.long), past_key_values=past, use_cache=True)
            pt_logits_list.append(out.logits[0, -1, : cfg.real_vocab_size].clone())
            past = out.past_key_values
            cur = int(pt_logits_list[-1].argmax().item())
            pt_tokens.append(cur)

    # 2. MLX single-latent KDV Metal kernel: prefill + 6 greedy decode steps
    cache = mlx_engine.make_cache(batch_size=1)
    lg = mlx_engine.step(mx.array([prompt], dtype=mx.int32), cache)
    mx.eval(lg)
    mlx_logits_list = [torch.from_numpy(lg[0].tolist() and __import__("numpy").array(lg[0], dtype="float32"))]
    cur_m = int(mx.argmax(lg[0]).item())
    mlx_tokens = [cur_m]
    for _ in range(5):
        lg = mlx_engine.step(mx.array([[cur_m]], dtype=mx.int32), cache)
        mx.eval(lg)
        mlx_logits_list.append(torch.from_numpy(__import__("numpy").array(lg[0], dtype="float32")))
        cur_m = int(mx.argmax(lg[0]).item())
        mlx_tokens.append(cur_m)

    assert mlx_tokens == pt_tokens, f"Token mismatch: {mlx_tokens} vs {pt_tokens}"
    for i, (pt_l, mx_l) in enumerate(zip(pt_logits_list, mlx_logits_list, strict=True)):
        max_diff = float((pt_l - mx_l).abs().max().item())
        assert max_diff < 2e-3, f"Step {i} max logit diff={max_diff:.5f}"

    # Also verify bfloat16 matches PyTorch top-1 without rms_eps distortion
    mlx_bf16 = OSRTMLXEngine.from_torch_state_dict(
        cfg, pt_model.state_dict(), dtype=mx.bfloat16, quant_bits=0, max_rope_len=128,
    )
    assert mlx_bf16.rms_eps <= 1e-5
    c_bf = mlx_bf16.make_cache(batch_size=1)
    lg_bf = mlx_bf16.step(mx.array([prompt], dtype=mx.int32), c_bf)
    mx.eval(lg_bf)
    assert int(mx.argmax(lg_bf[0]).item()) == pt_tokens[0]


def test_mlx_splitk_long_decode_and_int8_latent_cache_parity() -> None:
    """Verify Split-K Metal path (L=280 > 256) and INT8 latent quantisation."""
    torch.manual_seed(7)
    cfg = _make_cfg(sliding_window=None, max_pos=512)
    pt_model = OSRTForCausalLM(cfg).eval()
    pt_model.set_moe_telemetry(False)

    prompt = [int((i * 17 + 3) % 200) + 3 for i in range(280)]
    with torch.no_grad():
        out = pt_model(torch.tensor([prompt], dtype=torch.long), use_cache=True)
        tok0 = int(out.logits[0, -1, : cfg.real_vocab_size].argmax().item())
        out2 = pt_model(torch.tensor([[tok0]], dtype=torch.long), past_key_values=out.past_key_values, use_cache=True)
        pt_dec_logits = out2.logits[0, -1, : cfg.real_vocab_size]

    engine = OSRTMLXEngine.from_torch_state_dict(
        cfg, pt_model.state_dict(), dtype=mx.float32, quant_bits=0, max_rope_len=512,
    )
    # Full precision Split-K
    c_fp = engine.make_cache(batch_size=1, kv_quant=None, step_alloc=64)
    lg0 = engine.step(mx.array([prompt], dtype=mx.int32), c_fp)
    lg1 = engine.step(mx.array([[tok0]], dtype=mx.int32), c_fp)
    mx.eval(lg0, lg1)
    mx_dec = torch.from_numpy(__import__("numpy").array(lg1[0], dtype="float32"))
    assert float((pt_dec_logits - mx_dec).abs().max().item()) < 2e-3

    # INT8 latent cache Split-K
    c_i8 = engine.make_cache(batch_size=1, kv_quant="int8", step_alloc=64)
    _ = engine.step(mx.array([prompt], dtype=mx.int32), c_i8)
    lg1_i8 = engine.step(mx.array([[tok0]], dtype=mx.int32), c_i8)
    mx.eval(lg1_i8)
    mx_dec_i8 = torch.from_numpy(__import__("numpy").array(lg1_i8[0], dtype="float32"))
    cos_sim = float(torch.nn.functional.cosine_similarity(pt_dec_logits.unsqueeze(0), mx_dec_i8.unsqueeze(0)).item())
    assert cos_sim > 0.995, f"INT8 latent cosine similarity too low: {cos_sim:.5f}"


def test_mlx_multi_warp_head_dim_64_exact_parity_and_determinism() -> None:
    """Verify head_dim=64 (2 Metal SIMD groups) has zero tg_sq/tg_red warp race."""
    torch.manual_seed(123)
    cfg = OSRTConfig(
        dim=256,
        heads=4,
        head_dim=64,
        num_kv_heads=2,
        vocab_size=256,
        real_vocab_size=240,
        num_blocks=2,
        recursive_loops=2,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=128,
        shared_expert_hidden=128,
        max_position_embeddings=1024,
        loop_sliding_window=None,
        use_hra=False,
        situ_glu=True,
        moe_grouped_gemm=False,
        router_affinity="sqrt_softplus",
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    pt_model = OSRTForCausalLM(cfg).eval()
    pt_model.set_moe_telemetry(False)

    prompt = [int((i * 29 + 7) % 200) + 3 for i in range(600)]
    with torch.no_grad():
        out = pt_model(torch.tensor([prompt], dtype=torch.long), use_cache=True)
        past = out.past_key_values
        tok = int(out.logits[0, -1, : cfg.real_vocab_size].argmax().item())
        pt_seq = [tok]
        pt_dec = []
        for _ in range(4):
            out = pt_model(torch.tensor([[tok]], dtype=torch.long), past_key_values=past, use_cache=True)
            past = out.past_key_values
            lg = out.logits[0, -1, : cfg.real_vocab_size].clone()
            pt_dec.append(lg)
            tok = int(lg.argmax().item())
            pt_seq.append(tok)

    engine = OSRTMLXEngine.from_torch_state_dict(
        cfg, pt_model.state_dict(), dtype=mx.float32, quant_bits=0, max_rope_len=1024,
    )
    # Run 3 times to catch any nondeterministic threadgroup race
    prev_run_lgs: list[torch.Tensor] | None = None
    for _run in range(3):
        cache = engine.make_cache(batch_size=1)
        lg = engine.step(mx.array([prompt], dtype=mx.int32), cache)
        mx.eval(lg)
        tok = int(mx.argmax(lg[0]).item())
        mx_seq = [tok]
        cur_lgs: list[torch.Tensor] = []
        for step_i in range(4):
            lg = engine.step(mx.array([[tok]], dtype=mx.int32), cache)
            mx.eval(lg)
            mx_lg = torch.from_numpy(__import__("numpy").array(lg[0], dtype="float32"))
            diff = float((pt_dec[step_i] - mx_lg).abs().max().item())
            assert diff < 5e-3, f"head_dim=64 decode step {step_i} max_diff={diff:.5f}"
            cur_lgs.append(mx_lg)
            tok = int(mx.argmax(lg[0]).item())
            mx_seq.append(tok)
        assert mx_seq == pt_seq, f"head_dim=64 seq mismatch: {mx_seq} vs {pt_seq}"
        if prev_run_lgs is not None:
            for s_i, (a, b) in enumerate(zip(prev_run_lgs, cur_lgs, strict=True)):
                assert torch.equal(a, b), f"Nondeterministic Metal decode at step {s_i}"
        prev_run_lgs = cur_lgs


def test_mlx_q4_quantized_moe_and_streaming_generate() -> None:
    torch.manual_seed(11)
    cfg = _make_cfg(sliding_window=8)
    pt_model = OSRTForCausalLM(cfg).eval()
    pt_model.set_moe_telemetry(False)

    engine_q4 = OSRTMLXEngine.from_torch_state_dict(
        cfg, pt_model.state_dict(), dtype=mx.bfloat16, quant_bits=4, group_size=64, max_rope_len=128,
    )
    stats: dict = {}
    out_ids = list(
        engine_q4.generate_stream(
            [5, 11, 23, 37],
            max_new_tokens=12,
            temperature=0.0,
            stop_ids={999999},
            stats_out=stats,
        )
    )
    assert len(out_ids) == 12
    assert stats["stats"].generated_tokens == 12
    assert stats["stats"].decode_tok_s > 0


def test_mlx_prefix_cache_and_windowed_chunked_prefill_parity() -> None:
    """Verify prefix KV reuse & windowed chunked prefill match cold PyTorch."""
    torch.manual_seed(99)
    cfg = _make_cfg(sliding_window=8, max_pos=256)
    pt_model = OSRTForCausalLM(cfg).eval()
    pt_model.set_moe_telemetry(False)

    eng = OSRTMLXEngine.from_torch_state_dict(
        cfg, pt_model.state_dict(), dtype=mx.float32, quant_bits=0, max_rope_len=256,
    )
    prefix = [int((i * 13 + 5) % 200) + 3 for i in range(40)]
    turn1 = prefix + [10, 11, 12]
    turn2 = prefix + [10, 11, 12, 20, 21, 22, 23]

    # Cold reference for turn2 via PyTorch
    with torch.no_grad():
        out = pt_model(torch.tensor([turn2], dtype=torch.long), use_cache=True)
        past = out.past_key_values
        tok = int(out.logits[0, -1, : cfg.real_vocab_size].argmax().item())
        pt_toks = [tok]
        for _ in range(5):
            out = pt_model(torch.tensor([[tok]], dtype=torch.long), past_key_values=past, use_cache=True)
            past = out.past_key_values
            tok = int(out.logits[0, -1, : cfg.real_vocab_size].argmax().item())
            pt_toks.append(tok)

    # Turn 1 populates prefix cache; Turn 2 reuses prefix across sliding window!
    _ = list(eng.generate_stream(turn1, max_new_tokens=4, temperature=0.0, stop_ids={999999}))
    assert eng._prefix_cache is not None and len(eng._prefix_tokens) == len(turn1) + 3
    mx_toks = list(eng.generate_stream(turn2, max_new_tokens=6, temperature=0.0, stop_ids={999999}))
    assert mx_toks == pt_toks, f"Prefix-reused tokens mismatch: {mx_toks} vs {pt_toks}"


def test_unified_openai_server_mlx_and_parsing(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from transformers import AutoTokenizer

    from osrt.serving import (
        OSRTUnifiedEngine,
        create_openai_app,
        parse_osrt_assistant_output,
    )

    parsed = parse_osrt_assistant_output(
        '<|think|>Need calendar.<|/think|><|tool_call|>{"name": "get_weather", "arguments": {"city": "London"}}<|/tool_call|><|end_turn|>'
    )
    assert parsed["reasoning_content"] == "Need calendar."
    assert parsed["tool_calls"][0]["function"]["name"] == "get_weather"

    parsed_ans = parse_osrt_assistant_output(
        "<|think|>6 * 7 = 42.<|/think|><|answer|>42<|/answer|><|end_turn|>"
    )
    assert parsed_ans["content"] == "42"
    assert parsed_ans["reasoning_content"] == "6 * 7 = 42."

    tok = AutoTokenizer.from_pretrained("tokenizer")
    real = len(tok)
    cfg = OSRTConfig(
        dim=64,
        heads=4,
        head_dim=16,
        num_kv_heads=2,
        vocab_size=((real + 127) // 128) * 128,
        real_vocab_size=real,
        num_blocks=1,
        recursive_loops=2,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=64,
        shared_expert_hidden=64,
        max_position_embeddings=256,
        use_hra=False,
        situ_glu=True,
        moe_grouped_gemm=False,
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = OSRTForCausalLM(cfg).eval()
    ckpt_p = tmp_path / "tiny.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": model.state_dict()}, ckpt_p)

    engine = OSRTUnifiedEngine(
        ckpt_path=ckpt_p,
        tokenizer_path="tokenizer",
        backend="mlx",
        quant_bits=4,
        kv_quant="int8",
        max_len=256,
    )
    client = TestClient(create_openai_app(engine))
    assert client.get("/health").json()["kv_cache"] == "single_latent_kdv"
    assert client.get("/v1/models").json()["data"][0]["id"] == "osrt-ostinato-v7"

    resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0.0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["osrt_stats"]["backend"] == "mlx"
    assert body["usage"]["completion_tokens"] >= 1

    stream_resp = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}], "max_tokens": 6, "stream": True, "stream_options": {"include_usage": True}},
    )
    assert stream_resp.status_code == 200
    assert "data: [DONE]" in stream_resp.text

    # Verify incremental SSE parser splits <|think|>, <|tool_call|>, and <|answer|> cleanly
    from osrt.serving import _OSRTStreamParser

    sp = _OSRTStreamParser()
    raw_seq = '<|think|>Plan.<|/think|><|tool_call|>{"name": "read", "arguments": {"path": "a.py"}}<|/tool_call|><|answer|>Done<|/answer|><|end_turn|>'
    emitted = []
    for i in range(0, len(raw_seq), 5):
        emitted.extend(sp.feed(raw_seq[i : i + 5]))
    emitted.extend(sp.feed("", flush=True))
    assert sp.saw_tool_call
    assert "".join(d.get("reasoning_content", "") for d in emitted) == "Plan."
    assert "".join(d.get("content", "") for d in emitted) == "Done"
    tcs = [tc for d in emitted for tc in d.get("tool_calls", [])]
    assert len(tcs) == 1 and tcs[0]["function"]["name"] == "read"

    # Unclosed <|tool_call|> must flush even when final feed("", flush=True) has empty buf
    sp_unclosed = _OSRTStreamParser()
    assert sp_unclosed.feed('<|tool_call|>{"name": "read", "arguments": {"path": "x"}}') == []
    flushed = sp_unclosed.feed("", flush=True)
    assert sp_unclosed.saw_tool_call and flushed[0]["tool_calls"][0]["function"]["name"] == "read"

    # Multi-turn tool history encodes with RLVR contract (no <|end_turn|> before <|tool_result|>)
    ids_tool = engine.encode_chat(
        [
            {"role": "user", "content": "Read a.py"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "print(1)"},
        ],
        tools=[{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}],
    )
    decoded_prompt = engine.tokenizer.decode(ids_tool, skip_special_tokens=False)
    assert "<|/tool_call|><|tool_result|>print(1)<|/tool_result|><|assistant|>" in decoded_prompt


def _pt_greedy(pt_model: OSRTForCausalLM, prompt: list[int], n_new: int) -> list[int]:
    real_vocab = pt_model.config.real_vocab_size
    with torch.no_grad():
        out = pt_model(torch.tensor([prompt], dtype=torch.long), use_cache=True)
        past = out.past_key_values
        tok = int(out.logits[0, -1, :real_vocab].argmax().item())
        seq = [tok]
        for _ in range(n_new - 1):
            out = pt_model(torch.tensor([[tok]], dtype=torch.long), past_key_values=past, use_cache=True)
            past = out.past_key_values
            tok = int(out.logits[0, -1, :real_vocab].argmax().item())
            seq.append(tok)
    return seq


def test_mlx_chunk_multiples_and_len_suffix_one_parity() -> None:
    """Verify exact chunk_sz=512 multiples, 513 (S=1 tail chunk), and len(suffix)==1 prefix hits."""
    torch.manual_seed(17)
    cfg = _make_cfg(sliding_window=128, max_pos=1024)
    pt_model = OSRTForCausalLM(cfg).eval()
    pt_model.set_moe_telemetry(False)

    eng = OSRTMLXEngine.from_torch_state_dict(
        cfg, pt_model.state_dict(), dtype=mx.float32, quant_bits=0, max_rope_len=1024,
    )
    p512 = [int((i * 19 + 5) % 200) + 3 for i in range(512)]
    p513 = p512 + [77]

    # Exact chunk multiple (512)
    mx_512 = list(eng.generate_stream(p512, max_new_tokens=4, temperature=0.0, stop_ids={999999}))
    assert mx_512 == _pt_greedy(pt_model, p512, 4)

    # Prefix-hit with len(suffix) == 1 (exact same 512 prompt -> common=511, suffix=[p512[-1]])
    mx_same = list(eng.generate_stream(p512, max_new_tokens=4, temperature=0.0, stop_ids={999999}))
    assert mx_same == mx_512

    # Prefix-hit extending by 1 token (513 -> common=512, suffix=[77], hits S==1 Metal decode!)
    mx_513_hit = list(eng.generate_stream(p513, max_new_tokens=4, temperature=0.0, stop_ids={999999}))
    pt_513 = _pt_greedy(pt_model, p513, 4)
    assert mx_513_hit == pt_513

    # Cold 513 (chunk 0 = 512, chunk 1 = 1 -> hits S==1 Metal decode during prefill!)
    eng._prefix_cache = None
    eng._prefix_tokens = []
    mx_513_cold = list(eng.generate_stream(p513, max_new_tokens=4, temperature=0.0, stop_ids={999999}))
    assert mx_513_cold == pt_513


def test_mlx_multi_chunk_sliding_window_boundary_and_early_close() -> None:
    """Verify multi-chunk sliding-window crossing and safe early generator close while async_eval runs."""
    torch.manual_seed(31)
    cfg = _make_cfg(sliding_window=96, max_pos=1024)
    pt_model = OSRTForCausalLM(cfg).eval()
    pt_model.set_moe_telemetry(False)

    eng = OSRTMLXEngine.from_torch_state_dict(
        cfg, pt_model.state_dict(), dtype=mx.float32, quant_bits=0, max_rope_len=1024,
    )
    # 600 tokens spans chunk 0 (0..512) and chunk 1 (512..600) across window=96
    p600 = [int((i * 23 + 11) % 200) + 3 for i in range(600)]
    stats: dict = {}
    gen = eng.generate_stream(p600, max_new_tokens=16, temperature=0.0, stop_ids={999999}, stats_out=stats)
    first_two = [next(gen), next(gen)]
    gen.close()

    assert "stats" in stats and stats["stats"].generated_tokens == 2
    assert eng._prefix_cache is not None
    assert eng._prefix_cache.offset == len(eng._prefix_tokens)
    assert first_two == _pt_greedy(pt_model, p600, 2)

    # Next turn reuses prefix from the early-closed stream and crosses another window boundary
    p700 = p600 + [int((i * 7 + 9) % 200) + 3 for i in range(100)]
    mx_700 = list(eng.generate_stream(p700, max_new_tokens=5, temperature=0.0, stop_ids={999999}))
    assert mx_700 == _pt_greedy(pt_model, p700, 5)

    # Aborted prefill must never leave a corrupted prefix cache behind
    orig_step = eng.step

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated prefill abort")

    eng.step = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated prefill abort"):
        list(eng.generate_stream(p700 + [1, 2, 3], max_new_tokens=2))
    eng.step = orig_step  # type: ignore[method-assign]
    assert eng._prefix_cache is None and eng._prefix_tokens == []
