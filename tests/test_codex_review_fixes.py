"""Regression tests for all 14 Codex peer-review fixes (2026-11-26)."""

from __future__ import annotations

import os
import random
import sys

import pytest
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from test_model import tiny_config  # noqa: E402

from osrt.chat_format import encode_with_markers, render_chat  # noqa: E402
from osrt.data import process_row  # noqa: E402
from osrt.model import (  # noqa: E402
    MoELayer,
    OSRTForCausalLM,
    StaticKVCache,
    StaticLatentCache,
)
from osrt.sft_data import _as_messages  # noqa: E402
from osrt.tokenizer_contract import OSTINATO_RESERVED_MARKER_ALIASES  # noqa: E402
from osrt.train_config import (  # noqa: E402
    FullSFTConfig,
    FullSFTV2Config,
    MidtrainV5Config,
    SFTProbeConfig,
)
from osrt.train_main import (  # noqa: E402
    CONFIGS,
    _build_model_config,
    _exp_loop_weights,
)


class _MockTokenizer:
    """Deterministic byte-word + Ostinato special-token mock tokenizer."""

    name_or_path = "mock-ostinato"
    eos_token_id = 1
    pad_token_id = 2
    unk_token_id = 3

    def __init__(self) -> None:
        self._special = {
            "<|begin_of_text|>": 49152,
            "<|end_of_text|>": 49153,
            "<|padding|>": 49154,
            "<|unknown|>": 49155,
            "<|system|>": 49162,
            "<|user|>": 49163,
            "<|assistant|>": 49164,
            "<|end_turn|>": 49166,
            "<|think|>": 49167,
            "<|/think|>": 49168,
            "<|answer|>": 49169,
            "<|/answer|>": 49170,
            "<|tool_call|>": 49171,
            "<|/tool_call|>": 49172,
            "<|tool_result|>": 49165,
            "<|/tool_result|>": 49161,
        }
        for i in range(21, 27):
            self._special[f"<|reserved_{i}|>"] = 49152 + i

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, self.unk_token_id)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        split_special_tokens: bool = True,
    ) -> list[int]:
        if not text:
            return []
        return [100 + (ord(c[0]) % 200) for c in text.split()]


def test_direct_forward_static_cache_guards() -> None:
    model = OSRTForCausalLM(tiny_config()).eval()
    n_layers = model.config.num_blocks * model.config.recursive_loops
    lat = StaticLatentCache(
        num_layers=n_layers,
        batch=1,
        kv_heads=model.config.num_kv_heads,
        head_dim=model.config.dim // model.config.heads,
        max_len=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    kv = StaticKVCache(
        num_layers=n_layers,
        batch=1,
        kv_heads=model.config.num_kv_heads,
        head_dim=model.config.dim // model.config.heads,
        max_len=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    ids2 = torch.randint(0, 128, (1, 2))
    for cache in (lat, kv):
        with pytest.raises(ValueError, match="S == 1"):
            model.model(ids2, past_key_values=cache, use_cache=True)

    ids1 = torch.randint(0, 128, (1, 1))
    mask1 = torch.ones(1, 1, dtype=torch.long)
    with pytest.raises(ValueError, match="attention_mask"):
        model.model(ids1, attention_mask=mask1, past_key_values=lat, use_cache=True)

    sink_model = OSRTForCausalLM(tiny_config(attention_sink=True)).eval()
    with pytest.raises(ValueError, match="attention sink"):
        sink_model.model(ids1, past_key_values=lat, use_cache=True)


def test_over_window_speculative_mtp_and_loops_preserve_prefix_and_stats() -> None:
    torch.manual_seed(7)
    cfg = tiny_config(max_position_embeddings=16, mtp_heads=2)
    model = OSRTForCausalLM(cfg).eval()
    gen = torch.Generator().manual_seed(9)
    long_ids = torch.randint(4, 200, (1, 22), generator=gen)

    with torch.no_grad():
        ref = model.generate(long_ids, max_new_tokens=6, temperature=0.0)
        out_mtp = model.generate(
            long_ids,
            max_new_tokens=6,
            temperature=0.0,
            speculative=True,
            spec_drafter="mtp",
        )
        out_loops = model.generate(
            long_ids,
            max_new_tokens=6,
            temperature=0.0,
            speculative=True,
            spec_drafter="loops",
            spec_draft_tokens=3,
        )

    assert out_mtp.shape == (1, 28)
    assert out_loops.shape == (1, 28)
    assert torch.equal(out_mtp[:, :22], long_ids)
    assert torch.equal(out_loops[:, :22], long_ids)
    assert torch.equal(out_mtp, ref)
    assert torch.equal(out_loops, ref)
    stats = model.last_spec_stats
    assert stats is not None
    assert stats["tokens"] == 6
    assert stats["rounds"] >= 1
    assert "acceptance_rate" in stats and "tokens_per_forward" in stats


def test_mtp_zero_weight_skips_heads_and_hinge_loop_loss_and_eval_capture() -> None:
    torch.manual_seed(3)
    cfg = tiny_config(
        mtp_heads=2,
        mtp_loss_weight=0.0,
        aux_loop_loss_weight=0.0,
        loop_improvement_loss_weight=0.05,
    )
    model = OSRTForCausalLM(cfg).train()
    calls = {"n": 0}

    def _hook(*_args, **_kwargs):
        calls["n"] += 1

    handle = model.mtp_heads[0].register_forward_hook(_hook)
    ids = torch.randint(4, 200, (2, 12))
    out = model(ids, labels=ids)
    handle.remove()

    assert calls["n"] == 0
    assert len(model.last_per_loop_aux_losses) == cfg.recursive_loops - 1
    assert out.loss is not None and torch.isfinite(out.loss)
    assert float(out.loss.item()) >= float(model.last_task_loss.item())

    model.eval()
    model.model.capture_loop_hiddens = True
    with torch.no_grad():
        _ = model(ids)
    assert len(model.model.last_loop_normed_hiddens) == cfg.recursive_loops
    assert model.model.last_loop_normed_hiddens[-1].shape == (2, 12, cfg.dim)


def test_reserved_marker_aliases_encode_to_single_ids() -> None:
    tok = _MockTokenizer()
    text = (
        "<|untrusted|> ext <|/untrusted|> "
        "<|plan|> step <|/plan|> "
        "<|confession|> ok <|/confession|>"
    )
    ids = encode_with_markers(tok, text)
    for alias, reserved in OSTINATO_RESERVED_MARKER_ALIASES.items():
        expected_id = tok.convert_tokens_to_ids(reserved)
        assert expected_id in ids, f"{alias} -> {reserved} ({expected_id}) missing"


def test_sft_data_formatters_empty_system_reasoning_and_caps() -> None:
    tok = _MockTokenizer()
    rng = random.Random(0)
    # 1. Empty leading system stripped + reasoning_content preserved
    row_agentic = {
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "check status"},
            {
                "role": "assistant",
                "reasoning_content": "let us verify first",
                "content": "all green",
            },
        ]
    }
    parsed = _as_messages(row_agentic)
    assert parsed is not None
    msgs, tools = parsed
    assert msgs[0]["role"] == "user"
    assert "<|think|>let us verify first<|/think|>" in msgs[1]["content"]
    chat_str = render_chat(msgs, tools=tools)
    assert len(encode_with_markers(tok, chat_str)) > 0

    # 2. Custom & generic extractors via process_row(ds_cfg, example, tok, rng)
    r_text = process_row({}, {"Text": "hello math dialogue"}, tok, rng)
    assert r_text.reason == "ok" and r_text.text == "hello math dialogue"

    sql_row = {
        "sql_prompt": "count users",
        "sql_context": "CREATE TABLE u(id INT);",
        "sql": "SELECT COUNT(*) FROM u;",
    }
    r_sql = process_row({"format": "sft"}, sql_row, tok, rng)
    assert r_sql.reason == "ok" and "SELECT" in r_sql.text

    ocr_cfg = {"format": "sft_opencodereasoning2"}
    ocr_bad = {
        "question": "-",
        "r1_generation": "x",
        "solution": "1",
        "judgement": "right",
    }
    assert process_row(ocr_cfg, ocr_bad, tok, rng).tokens is None
    ocr_ok = {
        "question": "Write a Python function that returns x squared.",
        "r1_generation": "square the input",
        "solution": "def sq(x):\n    return x * x",
        "judgement": "right",
    }
    r_ocr = process_row(ocr_cfg, ocr_ok, tok, rng)
    assert r_ocr.reason == "ok" and "<|think|>" in r_ocr.text

    cd_cfg = {"format": "sft_countdown_backtrack"}
    cd_bad = {
        "nums": [1, 2],
        "target": 3,
        "search_path": "1+2=3",
        "is_find": "False",
    }
    assert process_row(cd_cfg, cd_bad, tok, rng).tokens is None
    cd_ok = dict(cd_bad, is_find="True")
    r_cd = process_row(cd_cfg, cd_ok, tok, rng)
    assert r_cd.reason == "ok" and "<|answer|>" in r_cd.text

    leg_cfg = {"format": "sft_legal_rag_grounded"}
    leg_bad = {
        "Question": "q",
        "Response": "a",
        "Correctness": "Incorrect",
        "Groundedness": "Hallucinated",
    }
    assert process_row(leg_cfg, leg_bad, tok, rng).tokens is None
    leg_ok = dict(leg_bad, Correctness="Correct", Groundedness="Grounded")
    r_leg = process_row(leg_cfg, leg_ok, tok, rng)
    assert r_leg.reason == "ok"

    abst_row = {
        "messages": [{"role": "user", "content": "Who won in 2099?"}],
        "answer": "I cannot verify that from the provided information.",
    }
    r_abst = process_row({"format": "sft_qa_abstention"}, abst_row, tok, rng)
    assert r_abst.reason == "ok" and "cannot verify" in r_abst.text

    # 3. max_think_tokens cap enforced independently of max_tokens
    cap_cfg = {"format": "sft", "max_tokens": 50, "max_think_tokens": 3}
    long_ans = "<|think|>a b c d e<|/think|><|answer|>ok<|/answer|>"
    long_think_row = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": long_ans},
        ]
    }
    short_ans = "<|think|>a b<|/think|><|answer|>c d e f g<|/answer|>"
    short_think_row = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": short_ans},
        ]
    }
    assert process_row(cap_cfg, long_think_row, tok, rng).reason == "max_think_tokens"
    assert process_row(cap_cfg, short_think_row, tok, rng).reason == "ok"

    # 4. Holdout disjointness + config registration
    for cfg_cls in (SFTProbeConfig, FullSFTConfig):
        c = cfg_cls()
        assert all("take" in d for d in c.holdout_datasets())
        train_list = (
            c.train_datasets()
            if hasattr(c, "train_datasets")
            else c.phases["sft"]["datasets"]
        )
        assert all("skip" in d for d in train_list)
    assert "midtrain_v5" in CONFIGS and "full_sft_v2" in CONFIGS
    mv5 = MidtrainV5Config()
    mv5.validate()
    assert mv5._total_steps == 23_000 and len(mv5.phases) == 2
    assert mv5.dataloader_num_workers == 0
    ew = _exp_loop_weights(5, 3.0)
    assert len(ew) == 5 and abs(sum(ew) - 5.0) < 1e-6 and ew[-1] > ew[0] * 80
    mcfg = _build_model_config(
        "tokenizer",
        legacy_gates=True,
        mtp_loss_weight=0.0,
        per_loop_aux_weights=ew,
        loop_improvement_loss_weight=0.05,
    )
    assert mcfg.mtp_loss_weight == 0.0
    assert mcfg.loop_improvement_loss_weight == 0.05
    assert mcfg.per_loop_aux_weights == ew
    assert mcfg.router_bias_in_gates is True
    sv2 = FullSFTV2Config()
    sv2.validate()
    assert any(d.get("no_split_pack") for d in sv2.phases["sft"]["datasets"])


def test_vision_row_parser_pixmo_docs() -> None:
    from train_vision import _row_to_vision_messages

    img = Image.new("RGB", (16, 16), color=(120, 40, 80))
    row = {
        "image": img,
        "questions": {
            "question": ["What is Q1 revenue?", "What is YoY growth?"],
            "answer": ["£12.4m", "14%"],
        },
    }
    msgs, images = _row_to_vision_messages(row)
    assert len(images) == 1 and images[0].size == (16, 16)
    assert len(msgs) == 4
    assert "<|image|>" in msgs[0]["content"]
    assert msgs[1]["content"] == "£12.4m" and msgs[3]["content"] == "14%"


def test_moe_router_bias_parity_and_cpu_fp32_prepack() -> None:
    torch.manual_seed(11)
    moe = MoELayer(tiny_config(moe_grouped_gemm=True)).eval()
    bias_row = torch.linspace(-1.5, 1.5, moe.num_routed).unsqueeze(0)
    moe.router_balance_bias.copy_(bias_row.expand_as(moe.router_balance_bias))
    moe.bias_enabled = False
    moe.prepack_expert_weights()

    x_small = torch.randn(1, 4, moe.dim, dtype=torch.float32)
    with torch.no_grad():
        out_eval, _ = moe(x_small, loop_idx=0)
        moe.router_balance_bias.zero_()
        out_zero_bias, _ = moe(x_small, loop_idx=0)
    assert torch.allclose(out_eval, out_zero_bias, atol=1e-5, rtol=1e-5)
