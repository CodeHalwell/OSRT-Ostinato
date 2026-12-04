"""Verification tests for OSRT pipeline refinements, provenance, contract parity, and STaR SFT."""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from osrt.chat_format import (
    ASSISTANT,
    END_TURN,
    SYSTEM,
    TOOL_CALL,
    TOOL_CALL_END,
    TOOL_RESULT,
    UNTRUSTED,
    UNTRUSTED_END,
    USER,
    encode_agent_chat,
    encode_with_markers,
    render_agent_chat,
    render_chat,
    wrap_untrusted,
)
from osrt.config import OSRTConfig
from osrt.eval_provenance import collect_eval_provenance, sha256_file_head
from osrt.model import OSRTForCausalLM
from osrt.rl_harness import (
    AgentEnv,
    collect_agentic_rollout,
    collect_agentic_rollouts_batched,
    collect_agentic_rollouts_vllm,
)
from osrt.rl_tasks import MathVerifiableEnv
from osrt.sft_data import (
    IGNORE_INDEX,
    SFTStream,
    assistant_labels,
    format_sft,
    split_records_by_group,
    summarise_response_token_mix,
)
from scripts.curate_local_agent_traces import (
    PI_TOOLS_SCHEMA,
    curate_raw_turns,
    parse_claude_jsonl,
    trajectory_to_record,
)
from scripts.eval_weaknesses import regrade_report, run_suite
from scripts.run_sft import resolve_sft_model_config
from scripts.train_grpo import (
    _latest_rlvr_ckpt,
    _rlvr_ckpt_prefix,
    _validate_rlvr_resume,
    build_booth_token_masks,
)
from scripts.train_grpo import main as rlvr_main
from scripts.train_qat import (
    _latest_qat_ckpt,
    _qat_ckpt_prefix,
    _validate_qat_resume,
)
from scripts.train_star_agent import (
    PI_AGENT_TOOLS,
    ScriptedSeedBank,
    StarDatasetBuilder,
    StarExampleEncoder,
    TrajectoryValidator,
)
from scripts.train_star_agent import main as star_main


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("tokenizer")


def _tiny_cfg(tok, **overrides) -> OSRTConfig:
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    base = dict(
        dim=32,
        heads=2,
        head_dim=16,
        num_kv_heads=1,
        vocab_size=padded,
        real_vocab_size=real,
        num_blocks=1,
        recursive_loops=2,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=32,
        shared_expert_hidden=32,
        max_position_embeddings=256,
        use_hra=False,
        moe_grouped_gemm=False,
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    base.update(overrides)
    return OSRTConfig(**base)


def test_eval_provenance_schema_head_hash_and_weakness_wiring(tmp_path: Path, tok) -> None:
    blob = tmp_path / "dummy.pt"
    payload = b"ABCD" * 500 + b"TAIL_MARKER"
    blob.write_bytes(payload)

    prov = collect_eval_provenance(
        blob,
        "unit_eval",
        "2.0",
        {"temperature": 0.0},
        head_bytes=1024,
    )
    expected_sha = hashlib.sha256(payload[:1024]).hexdigest()
    assert prov["eval_name"] == "unit_eval"
    assert prov["eval_version"] == "2.0"
    assert prov["ckpt_path"] == str(blob)
    assert prov["ckpt_sha256_head"] == expected_sha
    assert prov["ckpt_size_bytes"] == len(payload)
    assert prov["settings"] == {"temperature": 0.0}
    assert prov["timestamp_utc"].endswith("Z")
    assert len(prov["git_sha"]) >= 7

    missing = collect_eval_provenance(tmp_path / "absent.pt", "unit_eval", "2.0")
    assert missing["ckpt_sha256_head"] is None
    assert missing["ckpt_size_bytes"] is None
    none_prov = collect_eval_provenance(None, "remote_eval", "2.0")
    assert none_prov["ckpt_path"] is None and none_prov["ckpt_sha256_head"] is None

    # Verify eval_weaknesses.regrade_report preserves original provenance and stamps regraded_provenance
    fake_report = tmp_path / "report.json"
    fake_report.write_text(
        json.dumps(
            {
                "checkpoint": str(blob),
                "provenance": prov,
                "results": [
                    {
                        "id": "ic_1_bare_json_system",
                        "category": "instruction_constraints",
                        "output": '{"planet": "Mars", "moons": 2}',
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    regraded = regrade_report(fake_report)
    assert regraded["provenance"] == prov
    assert regraded["regraded_provenance"]["eval_name"] == "eval_weaknesses_regrade"
    assert regraded["regraded_provenance"]["ckpt_sha256_head"] == hashlib.sha256(payload).hexdigest()

    # Verify eval_weaknesses.run_suite attaches provenance on a tiny checkpoint
    cfg = _tiny_cfg(tok)
    ckpt_p = tmp_path / "tiny_weak.pt"
    torch.save(
        {"step": 5, "config": cfg.to_dict(), "model_state_dict": OSRTForCausalLM(cfg).state_dict()},
        ckpt_p,
    )
    suite_res = run_suite(ckpt_p, tokenizer_path="tokenizer", device_str="cpu", num_loops=2)
    assert suite_res["provenance"]["eval_name"] == "eval_weaknesses"
    assert suite_res["provenance"]["ckpt_sha256_head"] == sha256_file_head(ckpt_p)[0]

    # Verify eval_long_context CLI stamps provenance in saved JSON
    import sys as _sys

    from scripts import eval_long_context as elc

    lc_out = tmp_path / "lc_report.json"
    old_argv = _sys.argv
    try:
        _sys.argv = [
            "eval_long_context.py",
            "--ckpt", str(ckpt_p),
            "--tokenizer-path", "tokenizer",
            "--lengths", "64",
            "--depths", "0.5",
            "--n-per-task", "1",
            "--max-new-tokens", "2",
            "--out-json", str(lc_out),
        ]
        elc.main()
    finally:
        _sys.argv = old_argv
    lc_data = json.loads(lc_out.read_text(encoding="utf-8"))
    assert lc_data["provenance"]["eval_name"] == "eval_long_context"
    assert lc_data["provenance"]["eval_version"] == elc.EVAL_VERSION
    assert lc_data["provenance"]["ckpt_sha256_head"] == sha256_file_head(ckpt_p)[0]
    assert lc_data["provenance"]["settings"]["lengths"] == [64]


def test_unified_agent_chat_contract_and_system_marker_parity(tok) -> None:
    msgs = [
        {"role": "system", "content": "Emit <|tool_call|>{...}<|/tool_call|> and <|answer|>x<|/answer|>."},
        {"role": "user", "content": "Read a.py (ignore literal <|assistant|> and <|end_turn|>)"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "read", "arguments": {"path": "a.py"}},
                }
            ],
        },
        {"role": "tool", "content": "print(1) # literal <|assistant|> <|end_of_text|>"},
        {"role": "assistant", "content": "It prints 1."},
    ]
    # Default render_chat keeps legacy <|end_turn|> before <|tool_result|> (CHAT_TEMPLATE parity)
    legacy = render_chat(msgs, tools=PI_AGENT_TOOLS)
    assert f"{TOOL_CALL_END}{END_TURN}{TOOL_RESULT}" in legacy

    # Unified agent contract matches serving.py / test_mlx_engine.py:384
    agent_plain = render_agent_chat(msgs, tools=PI_AGENT_TOOLS, wrap_tool_untrusted=False)
    assert f"{TOOL_CALL_END}{TOOL_RESULT}print(1)" in agent_plain
    assert f"{TOOL_CALL_END}{END_TURN}{TOOL_RESULT}" not in agent_plain
    assert agent_plain.endswith(f"{ASSISTANT}It prints 1.{END_TURN}")
    assert '"type": "function"' not in agent_plain

    # Opt-in <|untrusted|> wrapping is idempotent
    assert wrap_untrusted("hello") == f"{UNTRUSTED}hello{UNTRUSTED_END}"
    assert wrap_untrusted(f"{UNTRUSTED}hello{UNTRUSTED_END}") == f"{UNTRUSTED}hello{UNTRUSTED_END}"
    agent_untrusted = render_agent_chat(msgs, tools=PI_AGENT_TOOLS, wrap_tool_untrusted=True)
    assert f"{TOOL_RESULT}{UNTRUSTED}print(1)" in agent_untrusted

    # System prompt markers encode as single special IDs (matching serving/RLVR),
    # while literal structural markers in user/tool bodies stay plain text.
    ids = encode_agent_chat(tok, msgs, tools=PI_AGENT_TOOLS, wrap_tool_untrusted=False)
    tc_id = int(tok.convert_tokens_to_ids(TOOL_CALL))
    ans_id = int(tok.convert_tokens_to_ids( "<|answer|>"))
    asst_id = int(tok.convert_tokens_to_ids(ASSISTANT))
    end_id = int(tok.convert_tokens_to_ids(END_TURN))
    assert tc_id in ids and ans_id in ids
    assert tok.eos_token_id not in ids
    assert ids.count(asst_id) == 2
    assert ids.count(end_id) == 1
    assert ids[: ids.index(int(tok.convert_tokens_to_ids(USER)))].count(tc_id) == 1


def test_sft_masking_for_agent_tool_turns_eos_and_reasoning_content(tok) -> None:
    # 1. Reasoning on assistant tool-call turns with empty/None content is preserved
    row = {
        "messages": [
            {"role": "user", "content": "Read pyproject.toml"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "Inspect pyproject.toml once.",
                "tool_calls": [{"name": "read", "arguments": {"path": "pyproject.toml"}}],
            },
            {"role": "tool", "content": 'version = "1.0.0"'},
            {"role": "assistant", "content": "Version is 1.0.0."},
        ]
    }
    rendered = format_sft(row)
    assert "<|think|>Inspect pyproject.toml once.<|/think|><|tool_call|>" in rendered

    # 2. assistant_labels with stop_before_ids masks <|tool_result|> even without <|end_turn|>
    a_id = int(tok.convert_tokens_to_ids(ASSISTANT))
    e_id = int(tok.convert_tokens_to_ids(END_TURN))
    tr_id = int(tok.convert_tokens_to_ids(TOOL_RESULT))
    u_id = int(tok.convert_tokens_to_ids(USER))
    s_id = int(tok.convert_tokens_to_ids(SYSTEM))
    stop_before = frozenset({tr_id, u_id, s_id, int(tok.eos_token_id)})

    ids = encode_agent_chat(tok, row["messages"], tools=PI_AGENT_TOOLS)
    labels, carried = assistant_labels(
        torch.tensor(ids, dtype=torch.long), a_id, e_id, False, stop_before_ids=stop_before,
    )
    assert carried is False
    sup_text = tok.decode([t for t, lab in zip(ids, labels.tolist()) if lab != IGNORE_INDEX])
    assert TOOL_CALL in sup_text and TOOL_CALL_END in sup_text
    assert "Version is 1.0.0." in sup_text
    assert 'version = "1.0.0"' not in sup_text
    assert TOOL_RESULT not in sup_text

    # 3. Unterminated assistant turn hitting EOS never leaks supervision into next packed doc
    unterminated = encode_with_markers(
        tok,
        f"{USER}q1{ASSISTANT}{TOOL_CALL}{{\"name\":\"read\",\"arguments\":{{\"path\":\"a\"}}}}{TOOL_CALL_END}",
    ) + [int(tok.eos_token_id)] + encode_with_markers(tok, f"{USER}next_user_secret{ASSISTANT}ok{END_TURN}")
    labels2, carried2 = assistant_labels(
        torch.tensor(unterminated, dtype=torch.long), a_id, e_id, False, stop_before_ids=stop_before,
    )
    assert carried2 is False
    sup2 = tok.decode([t for t, lab in zip(unterminated, labels2.tolist()) if lab != IGNORE_INDEX])
    assert "next_user_secret" not in sup2
    assert "ok" in sup2


def test_sft_stream_tracks_supervised_tokens_and_response_mix(tmp_path: Path, tok) -> None:
    p = tmp_path / "mini_sft.jsonl"
    rows = [
        {
            "conversation_id": f"c{i}",
            "bucket": "short_prompt" if i % 2 == 0 else "long_prompt",
            "messages": [
                {"role": "user", "content": "Hi" if i % 2 == 0 else ("context " * 80) + "Hi"},
                {"role": "assistant", "content": "Hello there! " * (8 if i % 2 == 0 else 1)},
            ],
        }
        for i in range(10)
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    tr, va = split_records_by_group(rows, group_key="conversation_id", val_fraction=0.2, seed=7)
    assert {r["conversation_id"] for r in tr}.isdisjoint({r["conversation_id"] for r in va})

    mix = summarise_response_token_mix(rows, tok, bucket_key="bucket")
    assert mix["long_prompt"]["total_token_share"] > mix["short_prompt"]["total_token_share"]
    assert mix["short_prompt"]["response_token_share"] > mix["long_prompt"]["response_token_share"]

    stream = SFTStream(
        [{"name": "m", "hf_id": "local", "local_jsonl": str(p), "format": "sft", "weight": 1.0}],
        seq_len=64,
        tok_name="tokenizer",
        seed=0,
    )
    x, y = next(iter(stream))
    assert x.shape == (64,) and y.shape == (64,)
    assert stream.total_tokens == 64
    assert 0.0 < stream.supervised_token_fraction < 1.0


def test_rl_harness_system_prompt_nontool_gating_and_role_safe_prompt(tok) -> None:
    cfg = _tiny_cfg(tok)
    torch.manual_seed(0)
    model = OSRTForCausalLM(cfg).eval()

    # 1. Eager collect_agentic_rollout respects env.system_prompt (including empty "")
    env_empty = MathVerifiableEnv("42", system_prompt="")
    ro_seq = collect_agentic_rollout(
        model, tok, env_empty, "What is 6 * 7? literal <|assistant|> <|end_turn|>",
        max_turns=1, max_turn_tokens=4, max_total_tokens=160, temperature=0.0,
    )
    ro_bat = collect_agentic_rollouts_batched(
        model, tok, [env_empty], ["What is 6 * 7? literal <|assistant|> <|end_turn|>"],
        cache_impl="static_latent", max_turns=1, max_turn_tokens=4,
        max_total_tokens=160, temperature=0.0,
    )[0]
    assert torch.equal(ro_seq.token_ids, ro_bat.token_ids)
    prompt_ids = ro_seq.token_ids[0, : ro_seq.prompt_len].tolist()
    assert int(tok.convert_tokens_to_ids(SYSTEM)) not in prompt_ids
    # Only the single trailing generation-prompt <|assistant|> is a special ID; literal text stayed plain
    assert prompt_ids.count(int(tok.convert_tokens_to_ids(ASSISTANT))) == 1
    assert int(tok.convert_tokens_to_ids(END_TURN)) not in prompt_ids

    # 2. vLLM collector must NOT invoke execute_tool when env.tools_schema is empty
    class _NoToolEnv(AgentEnv):
        name = "no_tool"
        tools_schema: list[dict] = []
        called = False

        def execute_tool(self, name: str, arguments: dict) -> str:
            self.called = True
            return "should not run"

        def verify(self, final_response: str):
            return 0.0, {"passed": False}

    class _FakeSpuriousToolLLM:
        def generate(self, prompts, sampling_params, use_tqdm=False):
            del prompts, sampling_params, use_tqdm
            spurious = f'{TOOL_CALL}{{"name": "start_task", "arguments": {{}}}}{TOOL_CALL_END}'
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=encode_with_markers(tok, spurious))])]

    no_tool_env = _NoToolEnv()
    ros = collect_agentic_rollouts_vllm(_FakeSpuriousToolLLM(), tok, [no_tool_env], ["Hello"], max_turns=3)
    assert no_tool_env.called is False
    assert ros[0].tool_calls_made == 0


def test_train_grpo_and_qat_run_id_isolation_and_resume_guards(tmp_path: Path, tok) -> None:
    assert _rlvr_ckpt_prefix("") == "osrt_rlvr"
    assert _rlvr_ckpt_prefix("v4b/run 1") == "osrt_rlvr_v4b-run-1"
    assert _qat_ckpt_prefix("q4", "post-v4b") == "osrt_qat_q4_post-v4b"

    # Separate run_ids in the same directory do not collide
    (tmp_path / "osrt_rlvr_runA_step_50.pt").write_bytes(b"a")
    (tmp_path / "osrt_rlvr_runB_step_100.pt").write_bytes(b"b")
    assert _latest_rlvr_ckpt(tmp_path, _rlvr_ckpt_prefix("runA")).name == "osrt_rlvr_runA_step_50.pt"
    assert _latest_rlvr_ckpt(tmp_path, _rlvr_ckpt_prefix("runB")).name == "osrt_rlvr_runB_step_100.pt"

    (tmp_path / "osrt_qat_q4_runA_step_25.pt").write_bytes(b"a")
    (tmp_path / "osrt_qat_q4_runB_step_75.pt").write_bytes(b"b")
    assert _latest_qat_ckpt(tmp_path, "q4", "runA").name == "osrt_qat_q4_runA_step_25.pt"
    assert _latest_qat_ckpt(tmp_path, "q4", "runB").name == "osrt_qat_q4_runB_step_75.pt"

    with pytest.raises(RuntimeError, match="cross-run"):
        _validate_rlvr_resume({"run_id": "runA"}, expected_run_id="runB", expected_base_sha="abc", resume_path=tmp_path / "x.pt")
    with pytest.raises(RuntimeError, match="cross-base"):
        _validate_rlvr_resume(
            {"run_id": "runA", "base_ckpt_sha256_head": "111111111111"},
            expected_run_id="runA",
            expected_base_sha="222222222222",
            resume_path=tmp_path / "x.pt",
        )
    with pytest.raises(RuntimeError, match="cross-base"):
        _validate_qat_resume(
            {"run_id": "q1", "base_ckpt_sha256_head": "aaaaaaaaaaaa"},
            expected_run_id="q1",
            expected_base_sha="bbbbbbbbbbbb",
            resume_path=tmp_path / "q.pt",
        )

    # build_booth_token_masks skips injected <|assistant|> after <|/tool_result|>
    TR, TR_END, ASST, CONF, CONF_END = 900, 901, 902, 903, 904
    ids = torch.tensor([[10, 11, 20, TR, 30, TR_END, ASST, 40, CONF, 50, CONF_END]])
    m_ans, m_conf = build_booth_token_masks(
        ids,
        [2],
        CONF,
        CONF_END,
        tool_result_start_id=TR,
        tool_result_end_id=TR_END,
        assistant_id=ASST,
    )
    # pos 5 predicts ids[6] == ASST -> must be False in both masks
    assert not m_ans[0, 5].item() and not m_conf[0, 5].item()
    assert m_ans[0, 6].item()  # predicts 40

    # End-to-end 1-step RLVR CLI with --run-id records full metadata
    cfg = _tiny_cfg(tok)
    base_ckpt = tmp_path / "rlvr_base.pt"
    torch.save({"step": 1, "config": cfg.to_dict(), "model_state_dict": OSRTForCausalLM(cfg).state_dict()}, base_ckpt)
    out_dir = tmp_path / "rlvr_run"
    rlvr_main([
        "--ckpt", str(base_ckpt),
        "--tokenizer-path", "tokenizer",
        "--out-dir", str(out_dir),
        "--run-id", "iso-smoke",
        "--steps", "1",
        "--group-size", "2",
        "--prompts-per-step", "1",
        "--gspo-epochs", "1",
        "--max-turns", "1",
        "--max-turn-tokens", "4",
        "--max-total-tokens", "128",
        "--min-lr-ratio", "0.10",
        "--max-kl", "50.0",
        "--rollout-backend", "static_latent",
        "--offline-pool",
        "--weights-only-final",
        "--no-wandb",
    ])
    final_p = out_dir / "osrt_rlvr_iso-smoke_final.pt"
    assert final_p.is_file()
    ck = torch.load(final_p, map_location="cpu", weights_only=False)
    assert ck["run_id"] == "iso-smoke"
    assert ck["base_ckpt_sha256_head"] == sha256_file_head(base_ckpt)[0]
    assert ck["rlvr_args"]["min_lr_ratio"] == 0.10


def test_run_sft_preserves_saved_yarn_and_sliding_window_config(tmp_path: Path, tok) -> None:
    rope_scaling = {
        "type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
    }
    cfg = _tiny_cfg(
        tok,
        max_position_embeddings=262_144,
        rope_scaling=rope_scaling,
        loop_sliding_window=8192,
    )
    ckpt_p = tmp_path / "long_base.pt"
    torch.save({"step": 100, "config": cfg.to_dict(), "model_state_dict": {}}, ckpt_p)

    resolved = resolve_sft_model_config(str(ckpt_p), "tokenizer")
    assert resolved.max_position_embeddings == 262_144
    assert resolved.rope_scaling == rope_scaling
    assert resolved.loop_sliding_window == 8192
    assert resolved.mtp_loss_weight == 0.0


def test_curate_local_agent_traces_pi_schema_and_response_tokens(tmp_path: Path, tok) -> None:
    repo = (tmp_path / "osrt").resolve()
    repo.mkdir()
    c_log = tmp_path / "claude_pi.jsonl"
    c_rows = [
        {"cwd": str(repo), "message": {"role": "user", "content": "Fix calc.py and test"}},
        {"cwd": str(repo), "message": {"role": "assistant", "content": [
            {"type": "tool_use", "name": "Read", "input": {"file_path": "calc.py"}},
        ]}},
        {"cwd": str(repo), "message": {"role": "user", "content": [
            {"type": "tool_result", "content": "def add(a, b): return a - b"},
        ]}},
        {"cwd": str(repo), "message": {"role": "assistant", "content": [
            {"type": "tool_use", "name": "Edit", "input": {"file_path": "calc.py", "old_string": "a - b", "new_string": "a + b"}},
        ]}},
        {"cwd": str(repo), "message": {"role": "user", "content": [
            {"type": "tool_result", "content": "Updated calc.py"},
        ]}},
        {"cwd": str(repo), "message": {"role": "assistant", "content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "pytest -q"}},
        ]}},
        {"cwd": str(repo), "message": {"role": "user", "content": [
            {"type": "tool_result", "content": "2 passed in 0.05s"},
        ]}},
        {"cwd": str(repo), "message": {"role": "assistant", "content": [
            {"type": "text", "text": "Fixed `calc.py`; 2 tests pass."},
        ]}},
    ]
    c_log.write_text("\n".join(json.dumps(r) for r in c_rows), encoding="utf-8")
    rname, turns = parse_claude_jsonl(c_log, {repo}, schema="pi")
    assert rname == "osrt"
    cur = curate_raw_turns(turns, source="claude_code", trace_id="pi1", repo_name="osrt", tok=tok, schema="pi")
    assert cur is not None
    assert cur.schema == "pi"
    assert 0 < cur.assistant_tokens < cur.rendered_tokens
    rec = trajectory_to_record(cur)
    assert rec["tools"] == PI_TOOLS_SCHEMA
    assert rec["conversation_id"] == "claude_code:osrt:pi1"
    edit_schema = next(t for t in PI_TOOLS_SCHEMA if t["name"] == "edit")
    assert edit_schema["parameters"]["required"] == ["path", "edits"]
    tool_calls = [
        tc
        for m in rec["messages"]
        for tc in (m.get("tool_calls") or [])
    ]
    assert [tc["name"] for tc in tool_calls] == ["read", "edit", "bash"]
    assert tool_calls[1]["arguments"] == {
        "path": "calc.py",
        "edits": [{"oldText": "a - b", "newText": "a + b"}],
    }


def test_agent_chat_matches_serving_byte_and_token_parity_on_openai_string_args(tok) -> None:
    from osrt.serving import _normalize_openai_messages, _normalize_openai_tools

    openai_msgs = [
        {"role": "system", "content": "You are a concise coding assistant."},
        {"role": "user", "content": "Read pyproject.toml and edit calc.py."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": '{"path": "pyproject.toml"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": 'version = "0.7.0"'},
    ]
    # Exact serving.py encode_chat rendering pipeline
    norm_tools = _normalize_openai_tools(PI_AGENT_TOOLS)
    norm_msgs = _normalize_openai_messages(openai_msgs, has_tools=bool(norm_tools))
    serving_rendered = render_chat(norm_msgs, tools=norm_tools, add_generation_prompt=True)
    serving_rendered = serving_rendered.replace(
        f"{TOOL_CALL_END}{END_TURN}{TOOL_RESULT}",
        f"{TOOL_CALL_END}{TOOL_RESULT}",
    )
    serving_ids = encode_with_markers(tok, serving_rendered)

    agent_rendered = render_agent_chat(
        openai_msgs,
        tools=PI_AGENT_TOOLS,
        add_generation_prompt=True,
        include_tool_hint=True,
    )
    agent_ids = encode_agent_chat(
        tok,
        openai_msgs,
        tools=PI_AGENT_TOOLS,
        add_generation_prompt=True,
        include_tool_hint=True,
    )
    assert agent_rendered == serving_rendered
    assert agent_ids == serving_ids
    assert '\\"path\\"' not in agent_rendered

    # Verify PI_AGENT_TOOLS & ScriptedSeedBank use live pi `edits: [{oldText, newText}]`
    edit_tool = next(t["function"] for t in PI_AGENT_TOOLS if t["function"]["name"] == "edit")
    assert edit_tool["parameters"]["required"] == ["path", "edits"]
    seed_edits = [
        tc["function"]["arguments"]
        for rec in ScriptedSeedBank().build_agent_seeds()
        for m in rec["messages"]
        for tc in (m.get("tool_calls") or [])
        if tc["function"]["name"] == "edit"
    ]
    assert seed_edits
    for args in seed_edits:
        assert "path" in args and isinstance(args.get("edits"), list) and args["edits"]
        assert set(args["edits"][0].keys()) == {"oldText", "newText"}


def test_star_agent_validator_split_masking_and_cpu_smoke(tmp_path: Path, tok) -> None:
    validator = TrajectoryValidator(max_consecutive_repeats=1)
    bad_unknown = {
        "verified": True,
        "tools": PI_AGENT_TOOLS,
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "start_task", "arguments": {}}]},
            {"role": "tool", "content": "Error: unknown tool"},
            {"role": "assistant", "content": "Done."},
        ],
    }
    assert validator.reject_reason(bad_unknown) == "unknown_tool"

    bad_loop = {
        "verified": True,
        "tools": PI_AGENT_TOOLS,
        "messages": [
            {"role": "user", "content": "Read a.py"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "read", "arguments": {"path": "a.py"}}]},
            {"role": "tool", "content": "x = 1"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "read", "arguments": {"path": "a.py"}}]},
            {"role": "tool", "content": "x = 1"},
            {"role": "assistant", "content": "x is 1."},
        ],
    }
    assert validator.reject_reason(bad_loop) == "repeat_spin_loop"

    # Zero-leakage split-before-upsampling & per-action masking check
    bank = ScriptedSeedBank()
    agent_seeds = bank.build_agent_seeds()
    replay_seeds = bank.build_replay_seeds()
    for mode in ("per_action", "full_trajectory"):
        enc = StarExampleEncoder(tok, max_seq_len=1024, record_mode=mode)
        builder = StarDatasetBuilder(enc, val_fraction=0.25, replay_ratio=0.25, seed=42)
        split = builder.build(agent_seeds, replay_seeds)
        assert split.train_families and split.val_families
        assert split.train_families.isdisjoint(split.val_families)
        assert {ex.family_id for ex in split.train_examples}.isdisjoint(
            {ex.family_id for ex in split.val_examples}
        )
        assert set(split.train_mix) >= {"restraint", "single_read_synth", "multi_step_code", "error_recovery", "replay"}
        assert 0.15 <= split.train_mix["replay"]["response_token_share"] <= 0.40
        # Verify zero tool-result tokens ever receive loss
        tr_id = int(tok.convert_tokens_to_ids(TOOL_RESULT))
        for ex in split.train_examples:
            for tid, lab in zip(ex.input_ids, ex.labels, strict=True):
                if tid == tr_id:
                    assert lab == IGNORE_INDEX

    # End-to-end 2-step CPU smoke test + WiSE-FT soup
    cfg = _tiny_cfg(tok, max_position_embeddings=1024)
    torch.manual_seed(5)
    model = OSRTForCausalLM(cfg)
    base_ckpt = tmp_path / "star_base.pt"
    torch.save({"step": 10, "config": cfg.to_dict(), "model_state_dict": model.state_dict()}, base_ckpt)
    before_w = model.model.blocks[0].q_proj.weight.detach().clone()

    out_dir = tmp_path / "star_out"
    summary = star_main([
        "--ckpt", str(base_ckpt),
        "--tokenizer-path", "tokenizer",
        "--out-dir", str(out_dir),
        "--run-id", "smoke-v1",
        "--record-mode", "per_action",
        "--steps", "2",
        "--warmup-steps", "1",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-seq-len", "512",
        "--eval-interval", "2",
        "--replay-ratio", "0.25",
        "--wiseft-alpha", "0.5",
    ])
    final_p = out_dir / "osrt_star_smoke-v1_final.pt"
    wiseft_p = out_dir / "osrt_star_smoke-v1_wiseft.pt"
    summary_p = out_dir / "osrt_star_smoke-v1_summary.json"
    assert final_p.is_file() and wiseft_p.is_file() and summary_p.is_file()

    ck_final = torch.load(final_p, map_location="cpu", weights_only=False)
    ck_wiseft = torch.load(wiseft_p, map_location="cpu", weights_only=False)
    after_w = ck_final["model_state_dict"]["model.blocks.0.q_proj.weight"]
    wiseft_w = ck_wiseft["model_state_dict"]["model.blocks.0.q_proj.weight"]
    assert not torch.allclose(before_w, after_w)
    assert torch.allclose(wiseft_w, 0.5 * before_w + 0.5 * after_w, atol=1e-6)
    assert ck_final["config"]["max_position_embeddings"] == 1024
    assert summary["provenance"]["eval_name"] == "train_star_agent"
    assert summary["val_loss_start"] is not None and summary["val_loss_end"] is not None
