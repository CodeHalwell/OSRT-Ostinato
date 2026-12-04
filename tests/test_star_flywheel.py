"""Tests for the disjoint STaR training task bank, scripted seeds, self-STaR collector, and replay pool."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoTokenizer

from osrt.agent_harness_eval import (
    BUCKETS,
    PI_OPENAI_TOOLS,
    AgentModelBackend,
    HarnessTask,
    ModelTurnResponse,
    ParsedToolCall,
    SandboxWorkspace,
    build_default_tasks,
)
from osrt.chat_format import encode_agent_chat
from osrt.star_task_bank import (
    DEFAULT_BUCKET_COUNTS,
    assert_disjoint_from_eval,
    build_general_replay_records,
    build_star_training_tasks,
    generate_scripted_star_seeds,
)
from scripts import collect_star_rollouts as collector_cli
from scripts.train_star_agent import (
    StarDatasetBuilder,
    StarExampleEncoder,
    TrajectoryValidator,
    load_jsonl_records,
)


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("tokenizer")


def test_task_bank_size_buckets_and_hard_disjointness() -> None:
    tasks = build_star_training_tasks(seed=42)
    assert len(tasks) >= 200
    assert len(tasks) == sum(DEFAULT_BUCKET_COUNTS.values())

    counts: dict[str, int] = {}
    for t in tasks:
        counts[t.bucket] = counts.get(t.bucket, 0) + 1
    assert counts == DEFAULT_BUCKET_COUNTS
    assert len({t.task_id for t in tasks}) == len(tasks)

    # Hard disjointness vs 40 held-out eval tasks
    eval_tasks = build_default_tasks()
    assert len(eval_tasks) == 40
    assert {t.task_id for t in tasks}.isdisjoint({t.task_id for t in eval_tasks})
    assert {t.user_prompt for t in tasks}.isdisjoint({t.user_prompt for t in eval_tasks})
    assert {t.user_prompt.strip().lower() for t in tasks}.isdisjoint(
        {t.user_prompt.strip().lower() for t in eval_tasks}
    )

    # Negative check: assert_disjoint_from_eval must fail on overlapping task_id or user_prompt
    bad_id = HarnessTask(
        task_id=eval_tasks[0].task_id,
        bucket="restraint",
        title="colliding id",
        user_prompt="Completely distinct prompt text.",
        system_prompt="sys",
        initial_files={},
        verifier=eval_tasks[0].verifier,
    )
    with pytest.raises(AssertionError, match="overlaps held-out"):
        assert_disjoint_from_eval([bad_id])

    bad_prompt = HarnessTask(
        task_id="star_fake_collision",
        bucket="restraint",
        title="colliding prompt",
        user_prompt=eval_tasks[0].user_prompt,
        system_prompt="sys",
        initial_files={},
        verifier=eval_tasks[0].verifier,
    )
    with pytest.raises(AssertionError, match="overlaps held-out"):
        assert_disjoint_from_eval([bad_prompt])

    # Fast structural & workspace-path sanity check across all 210 tasks
    for t in tasks:
        assert t.task_id.startswith("star_")
        assert t.user_prompt.strip()
        assert t.system_prompt.strip()
        assert isinstance(t.initial_files, dict)
        for rel_path, content in t.initial_files.items():
            assert not Path(rel_path).is_absolute()
            assert ".." not in Path(rel_path).parts
            assert isinstance(content, str) and content

    # Seed parameterisation produces distinct randomised instances while remaining disjoint
    tasks_s100 = build_star_training_tasks(seed=100)
    tasks_s200 = build_star_training_tasks(seed=200)
    diffs = sum(1 for a, b in zip(tasks_s100, tasks_s200, strict=True) if a.initial_files != b.initial_files)
    assert diffs >= 40


def test_noisy_context_token_budget_under_osrt_tokenizer(tok) -> None:
    tasks = build_star_training_tasks(seed=42)
    noisy_tasks = [t for t in tasks if t.bucket == "noisy_context"]
    assert len(noisy_tasks) == 30

    for t in noisy_tasks:
        sys_toks = len(tok.encode(t.system_prompt, add_special_tokens=False))
        assert 2000 <= sys_toks <= 5500, f"{t.task_id} had {sys_toks} system tokens"

    # Also verify restraint & single_read_synth include both lean and 2K-5K noisy prompts
    for bucket in ("restraint", "single_read_synth"):
        b_tasks = [t for t in tasks if t.bucket == bucket]
        lean = [t for t in b_tasks if len(t.system_prompt) < 1000]
        noisy = [t for t in b_tasks if len(t.system_prompt) >= 1000]
        assert len(lean) >= 10 and len(noisy) >= 10
        for t in noisy:
            sys_toks = len(tok.encode(t.system_prompt, add_special_tokens=False))
            assert 2000 <= sys_toks <= 5000, f"{t.task_id} had {sys_toks} system tokens"

    # Verify full encoded noisy_context trajectories fit comfortably under max_seq_len=8192
    sample_noisy = [noisy_tasks[0], noisy_tasks[10], noisy_tasks[20], noisy_tasks[-1]]
    recs, stats = generate_scripted_star_seeds(sample_noisy, seed=42)
    assert stats["kept"] == len(sample_noisy)
    encoder = StarExampleEncoder(tok, max_seq_len=8192, record_mode="per_action")
    for rec in recs:
        full_ids = encode_agent_chat(tok, rec["messages"], tools=rec["tools"], include_tool_hint=True)
        assert len(full_ids) < 7200
        encoded = encoder.encode_record(rec)
        assert encoded and all(ex.response_tokens > 0 for ex in encoded)


def _inspect_scripted_record_evidence(records: list[dict[str, Any]]) -> tuple[int, int, int]:
    edit_calls = 0
    pytest_outputs = 0
    real_errors = 0
    for rec in records:
        assert rec["verified"] is True
        assert rec["tools"] == PI_OPENAI_TOOLS
        for msg in rec["messages"]:
            if msg["role"] == "tool":
                body = msg["content"]
                pytest_outputs += int("passed in" in body)
                real_errors += int(
                    body.startswith("Error:") or "FAILED" in body or "Command exited with code" in body
                )
            edit_calls += _assert_valid_tool_calls(msg.get("tool_calls") or [])
    return edit_calls, pytest_outputs, real_errors


def _assert_valid_tool_calls(tool_calls: list[dict[str, Any]]) -> int:
    edits_seen = 0
    for tc in tool_calls:
        fn = tc["function"]
        assert fn["name"] in ("read", "bash", "edit", "write")
        if fn["name"] == "edit":
            edits_seen += 1
            edits = fn["arguments"]["edits"]
            assert isinstance(edits, list) and len(edits) >= 1
            assert set(edits[0].keys()) == {"oldText", "newText"}
    return edits_seen


def test_scripted_seeds_real_sandbox_execution_and_validator() -> None:
    # 25 tasks = 5 per bucket across all 5 buckets
    selected = build_star_training_tasks(seed=42, num_tasks=25)
    assert len(selected) == 25
    assert {t.bucket for t in selected} == set(BUCKETS)

    # Confirm a multi_step_code task genuinely fails before any edit
    code_spec = next(t for t in selected if t.bucket == "multi_step_code")
    with SandboxWorkspace(code_spec.initial_files) as sb:
        out, is_err = sb.execute_tool("bash", {"command": "pytest -q"})
        assert is_err is True, f"Expected initial buggy code to fail pytest, got: {out}"

    records, stats = generate_scripted_star_seeds(selected, seed=42)
    assert stats["attempted"] == 25
    assert stats["kept"] == 25
    assert stats["keep_rate"] == 1.0
    assert stats["rejections"] == {}

    validator = TrajectoryValidator(max_consecutive_repeats=1)
    kept, rejected = validator.filter_records(records)
    assert len(kept) == 25
    assert rejected == {}

    edit_calls, pytest_outputs, real_errors = _inspect_scripted_record_evidence(records)
    assert edit_calls >= 3
    assert pytest_outputs >= 5
    assert real_errors >= 2


def test_collect_star_rollouts_scripted_cli_and_dataset_builder(tmp_path: Path, tok) -> None:
    traj_path = tmp_path / "scripted.jsonl"
    replay_path = tmp_path / "replay.jsonl"
    stats_path = tmp_path / "stats.json"

    # Verify CLI parser accepts both --tokenizer and --tokenizer-path + Modal flags
    parser = collector_cli.build_arg_parser()
    parsed = parser.parse_args([
        "--mode", "scripted",
        "--tokenizer-path", "tokenizer",
        "--backend", "cpu",
        "--max-len", "8192",
        "--compile-cuda",
        "--num-tasks", "10",
        "--samples-per-task", "4",
        "--temperature", "0.6",
        "--max-turns", "6",
        "--max-tokens", "512",
        "--seed", "42",
    ])
    assert parsed.tokenizer == "tokenizer"
    assert parsed.max_len == 8192
    assert parsed.compile_cuda is True

    # End-to-end scripted CLI without --ckpt
    rc = collector_cli.main([
        "--mode", "scripted",
        "--num-tasks", "10",
        "--seed", "42",
        "--out-trajectories", str(traj_path),
        "--out-replay", str(replay_path),
        "--out-stats", str(stats_path),
        "--quiet",
    ])
    assert rc == 0
    assert traj_path.is_file() and replay_path.is_file() and stats_path.is_file()

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["mode"] == "scripted"
    assert stats["total_trajectories_written"] == 10
    assert stats["replay_records"] >= 150
    assert stats["scripted"]["keep_rate"] == 1.0

    # Directly load emitted JSONLs into train_star_agent.StarDatasetBuilder
    agent_recs = load_jsonl_records([str(traj_path)], default_bucket="agent")
    replay_recs = load_jsonl_records([str(replay_path)], default_bucket="replay")
    encoder = StarExampleEncoder(tok, max_seq_len=8192, record_mode="per_action")
    builder = StarDatasetBuilder(encoder, val_fraction=0.25, replay_ratio=0.25, seed=42)
    split = builder.build(agent_recs, replay_recs)
    assert split.train_examples and split.val_examples
    assert split.train_families.isdisjoint(split.val_families)
    assert split.rejection_counts == {}


class _MockSelfStarBackend(AgentModelBackend):
    """Emits controlled mix of unknown-tool, spin-loop, wrong-answer, and clean passing rollouts."""

    def __init__(self, target_path: str, expected_answer: str) -> None:
        self.target_path = target_path
        self.expected_answer = expected_answer
        self._episode_idx = -1
        self._turn = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> ModelTurnResponse:
        del tools, max_tokens, temperature
        # Detect start of a new episode (system + user only)
        if len(messages) == 2:
            self._episode_idx += 1
            self._turn = 0
        else:
            self._turn += 1

        mode = self._episode_idx % 5
        if mode == 0:
            # Unknown tool call -> MUST BE REJECTED
            if self._turn == 0:
                return ModelTurnResponse(
                    content=None,
                    tool_calls=[ParsedToolCall("c1", "start_task", {}, "{}")],
                )
            return ModelTurnResponse(content=self.expected_answer)

        if mode == 1:
            # Duplicate repeat read spin loop -> MUST BE REJECTED
            if self._turn in (0, 1):
                args = {"path": self.target_path}
                return ModelTurnResponse(
                    content=None,
                    tool_calls=[ParsedToolCall(f"c{self._turn}", "read", args, json.dumps(args))],
                )
            return ModelTurnResponse(content=self.expected_answer)

        if mode == 2:
            # Wrong answer (fails verifier) -> MUST BE REJECTED
            if self._turn == 0:
                args = {"path": self.target_path}
                return ModelTurnResponse(
                    content=None,
                    tool_calls=[ParsedToolCall("c_ok", "read", args, json.dumps(args))],
                )
            return ModelTurnResponse(content="The port is 99999 and nothing matches.")

        # Modes 3 and 4: Clean passing rollout (mode 4 duplicates mode 3 -> deduplicated!)
        if self._turn == 0:
            args = {"path": self.target_path}
            return ModelTurnResponse(
                content=None,
                reasoning_content=f"Read `{self.target_path}` once.",
                tool_calls=[ParsedToolCall("c_good", "read", args, json.dumps(args))],
            )
        return ModelTurnResponse(content=self.expected_answer)


def test_self_star_rejection_sampling_filters_violations_and_deduplicates(tmp_path: Path) -> None:
    read_tasks = build_star_training_tasks(seed=42, buckets=["single_read_synth"], num_tasks=1)
    spec = read_tasks[0]
    target_path = next(iter(spec.initial_files.keys()))
    file_text = spec.initial_files[target_path]
    # Build an answer guaranteed to contain every fact in the file
    answer = f"Read `{target_path}`: {file_text.strip()}"

    backend = _MockSelfStarBackend(target_path=target_path, expected_answer=answer)
    traj_out = tmp_path / "self_star.jsonl"
    stats_out = tmp_path / "self_star_stats.json"

    parser = collector_cli.build_arg_parser()
    args = parser.parse_args([
        "--mode", "self_star",
        "--bucket", "single_read_synth",
        "--num-tasks", "1",
        "--samples-per-task", "5",
        "--temperature", "0.6",
        "--seed", "42",
        "--out-trajectories", str(traj_out),
        "--out-stats", str(stats_out),
        "--quiet",
    ])
    summary = collector_cli.run_collection(args, injected_backend=backend)
    ss = summary["self_star"]
    assert ss["attempted_episodes"] == 5
    assert ss["passed_episodes"] == 2
    assert ss["zero_violation_passed"] == 2
    assert ss["kept_deduplicated"] == 1
    assert ss["keep_rate"] == 0.2
    assert ss["rejection_reasons"]["unknown_tool_calls"] == 1
    assert ss["rejection_reasons"]["repeat_tool_calls"] == 1
    assert ss["rejection_reasons"]["failed_verifier"] == 1
    assert ss["rejection_reasons"]["duplicate_trace"] == 1
    assert ss["by_bucket"]["single_read_synth"]["kept"] == 1

    # Verify written JSONL record passes TrajectoryValidator and preserves reasoning
    rows = [json.loads(line) for line in traj_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    rec = rows[0]
    assert TrajectoryValidator().reject_reason(rec) is None
    assert rec["source"] == "self_star"
    assert rec["verified"] is True
    assert rec["tools"] == PI_OPENAI_TOOLS
    asst_tool_msg = next(m for m in rec["messages"] if m.get("tool_calls"))
    assert "<|think|>" in (asst_tool_msg.get("content") or "")

    # Verify --mode both combines scripted + self_star cleanly, and missing --ckpt errors
    both_out = tmp_path / "both.jsonl"
    both_args = parser.parse_args([
        "--mode", "both",
        "--bucket", "single_read_synth",
        "--num-tasks", "1",
        "--samples-per-task", "5",
        "--seed", "42",
        "--out-trajectories", str(both_out),
        "--quiet",
    ])
    both_summary = collector_cli.run_collection(
        both_args,
        injected_backend=_MockSelfStarBackend(target_path=target_path, expected_answer=answer),
    )
    assert both_summary["scripted"]["kept"] == 1
    assert both_summary["self_star"]["kept_deduplicated"] == 1
    assert both_summary["total_trajectories_written"] == 2

    with pytest.raises(SystemExit) as exc_info:
        collector_cli.main(["--mode", "self_star", "--num-tasks", "1", "--quiet"])
    assert exc_info.value.code == 2


def test_general_replay_pool_diversity_compilation_and_local_pack_sampling(tmp_path: Path) -> None:
    # Standalone replay generation (without relying on external local packs)
    standalone = build_general_replay_records(seed=42, local_pack_paths=[])
    assert len(standalone) >= 150

    validator = TrajectoryValidator(max_consecutive_repeats=1)
    kept, rej = validator.filter_records(standalone)
    assert len(kept) == len(standalone)
    assert rej == {}

    eval_prompts = {t.user_prompt.strip().lower() for t in build_default_tasks()}
    code_checked = 0
    for rec in standalone:
        assert rec["bucket"] == "replay"
        assert rec["verified"] is True
        assert rec["tools"] is None
        for m in rec["messages"]:
            if m["role"] == "user":
                assert m["content"].strip().lower() not in eval_prompts
        if rec["conversation_id"].startswith("replay_py_"):
            body = rec["messages"][-1]["content"]
            match = re.search(r"```python\n(.*?)```", body, re.DOTALL)
            assert match is not None
            compile(match.group(1), rec["conversation_id"], "exec")
            code_checked += 1
    assert code_checked >= 40

    # Local pack sampling merges valid rows and drops malformed rows cleanly
    mock_pack = tmp_path / "mock_pack.jsonl"
    mock_rows = [
        {"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}]},
        {"messages": [{"role": "user", "content": "Broken row without assistant"}]},
        {"messages": [{"role": "user", "content": "Say ok."}, {"role": "assistant", "content": "ok"}]},
    ]
    mock_pack.write_text("\n".join(json.dumps(r) for r in mock_rows) + "\n", encoding="utf-8")
    with_pack = build_general_replay_records(seed=42, local_pack_paths=[mock_pack], target_count=200)
    assert len(with_pack) == len(standalone) + 2
