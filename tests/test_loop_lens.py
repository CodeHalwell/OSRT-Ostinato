"""Unit tests for zero-feedback per-loop token readout (scripts/loop_lens.py)."""

from __future__ import annotations

import torch

from osrt.config import OSRTConfig
from osrt.model import OSRTForCausalLM
from scripts.loop_lens import _format_trace_table, trace_loop_generation


class _MiniTok:
    eos_token_id = 2

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if skip_special_tokens and int(i) == self.eos_token_id:
                continue
            out.append(f"t{int(i)}")
        return " ".join(out)


def _tiny_model() -> OSRTForCausalLM:
    cfg = OSRTConfig(
        vocab_size=128,
        real_vocab_size=120,
        dim=64,
        heads=4,
        kv_heads=2,
        head_dim=16,
        num_blocks=2,
        recursive_loops=4,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=64,
        shared_expert_hidden=64,
        max_position_embeddings=128,
        use_hra=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(0)
    return OSRTForCausalLM(cfg).eval()


def test_loop_lens_is_strictly_zero_feedback_and_matches_generate() -> None:
    """Capturing per-loop readouts must not alter the model's generated tokens
    or leave `capture_loop_hiddens` enabled afterwards."""
    model = _tiny_model()
    tok = _MiniTok()
    prompt = torch.tensor([[5, 11, 23, 37, 41]], dtype=torch.long)

    baseline = model.generate(
        prompt, max_new_tokens=8, temperature=0.0, stop_token_ids=[2],
    )
    baseline_new = [
        int(x) for x in baseline[0, prompt.shape[1]:].tolist() if int(x) != 2
    ]

    trace = trace_loop_generation(
        model, tok, prompt, max_new_tokens=8, temperature=0.0, top_k=3,
        stop_token_ids=[2],
    )
    assert model.model.capture_loop_hiddens is False
    assert trace["generated_ids"] == baseline_new
    assert trace["n_loops"] == 4
    assert len(trace["steps"]) >= len(baseline_new)

    for step in trace["steps"]:
        assert len(step["loops"]) == 4
        assert step["loops"][0]["kl_from_prev"] == 0.0
        assert step["loops"][0]["flipped"] is False
        assert step["loops"][-1]["top1_id"] == step["chosen_id"]
        assert step["loops"][-1]["matches_final"] is True
        for lp in step["loops"]:
            assert 0.0 <= lp["top1_prob"] <= 1.0
            assert lp["kl_from_prev"] >= 0.0
            assert len(lp["topk"]) == 3

    assert trace["summary"]["agree_with_final_by_loop"]["L4"] == 1.0
    table = _format_trace_table(trace)
    assert "L1" in table and "L4" in table and "dKL_last" in table
