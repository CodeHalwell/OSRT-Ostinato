"""Unit tests for scripts/curate_local_agent_traces.py."""

from __future__ import annotations

import json
from pathlib import Path

from osrt.chat_format import UNTRUSTED, UNTRUSTED_END, render_chat
from scripts.curate_local_agent_traces import (
    CANONICAL_TOOLS_SCHEMA,
    cap_tool_output,
    curate_raw_turns,
    is_cwd_allowed,
    is_path_blocked,
    parse_claude_jsonl,
    parse_codex_jsonl,
    scrub_text,
)


def test_confidentiality_guards_block_work_paths_and_content(tmp_path: Path) -> None:
    personal = (tmp_path / "osrt").resolve()
    personal.mkdir()
    work = (tmp_path / "synextra-api").resolve()
    work.mkdir()
    allowed = {personal}

    assert is_path_blocked("/Users/danielhalwell/.claude-work/projects/foo")
    assert is_path_blocked("/Users/danielhalwell/PythonProjects/movera-vf")
    assert is_path_blocked("/Users/danielhalwell/synextra-service")
    assert not is_path_blocked(str(personal))

    assert is_cwd_allowed(str(personal), allowed)
    assert is_cwd_allowed(str(personal / "src"), allowed)
    assert not is_cwd_allowed(str(work), allowed)
    assert not is_cwd_allowed(None, allowed)

    # Blocked content fails closed even inside an allowed personal repo
    turns = [
        {"role": "user", "content": "Inspect the Synextra client schema"},
        {"role": "assistant", "thinking": "", "content": "", "tool_calls": [{"name": "run_shell", "arguments": {"command": "pytest"}}]},
        {"role": "tool", "content": "1 passed in 0.2s"},
        {"role": "assistant", "thinking": "", "content": "Done.", "tool_calls": []},
    ]
    assert curate_raw_turns(turns, source="test", trace_id="1", repo_name="osrt") is None


def test_secret_and_path_scrubbing_and_output_cap() -> None:
    raw = (
        "HF_TOKEN=hf_abcdefghijklmnopqrstuvwxyz123456 "
        "sk-ant-api03-abcdefghijklmnopqrstuvwxyz1234 "
        "email daniel@example.org at /Users/danielhalwell/osrt/src/osrt/model.py"
    )
    cleaned = scrub_text(raw)
    assert "hf_abcdef" not in cleaned
    assert "sk-ant-" not in cleaned
    assert "daniel@example.org" not in cleaned
    assert "/Users/danielhalwell" not in cleaned
    assert "/workspace/osrt/src/osrt/model.py" in cleaned

    long_out = ("HEAD_" * 400) + ("MID_" * 1000) + ("TAIL_" * 500)
    capped = cap_tool_output(long_out, head_tokens=100, tail_tokens=200)
    assert "truncated" in capped
    assert capped.startswith("HEAD_")
    assert capped.endswith("TAIL_")


def test_curate_keeps_bounded_error_recovery_and_renders_canonical_chat() -> None:
    turns = [
        {"role": "user", "content": "Fix the bug in foo.py and run pytest."},
        {"role": "assistant", "thinking": "Run pytest first to reproduce.", "content": "", "tool_calls": [{"name": "run_shell", "arguments": {"command": "pytest -q"}}]},
        {"role": "tool", "content": "Traceback (most recent call last):\nAssertionError: 1 != 2\nCommand exited with code 1."},
        {"role": "assistant", "thinking": "Patch return value in foo.py.", "content": "", "tool_calls": [{"name": "edit_file", "arguments": {"path": "foo.py", "target": "return 1", "replacement": "return 2"}}]},
        {"role": "tool", "content": "Made 1 replacement in foo.py"},
        {"role": "assistant", "thinking": "Re-run pytest to verify.", "content": "", "tool_calls": [{"name": "run_shell", "arguments": {"command": "pytest -q"}}]},
        {"role": "tool", "content": "3 passed in 0.14s\nCommand exited with code 0."},
        {"role": "assistant", "thinking": "", "content": "Fixed `foo.py`; all 3 tests pass.", "tool_calls": []},
    ]
    cur = curate_raw_turns(turns, source="claude_code", trace_id="ok1", repo_name="osrt")
    assert cur is not None
    assert cur.verified is True
    assert cur.tool_turns == 3
    assert cur.error_recoveries == 1
    rendered = render_chat(cur.messages, tools=CANONICAL_TOOLS_SCHEMA)
    assert "<|tool_call|>" in rendered
    assert f"<|tool_result|>{UNTRUSTED}" in rendered
    assert f"{UNTRUSTED_END}<|/tool_result|>" in rendered

    # Unverified dead-end spin (>3 consecutive errors) is rejected
    spin_turns = [
        {"role": "user", "content": "Fix foo.py"},
        {"role": "assistant", "thinking": "", "content": "", "tool_calls": [{"name": "run_shell", "arguments": {"command": "pytest"}}]},
        {"role": "tool", "content": "Error: failed 1"},
        {"role": "assistant", "thinking": "", "content": "", "tool_calls": [{"name": "run_shell", "arguments": {"command": "pytest"}}]},
        {"role": "tool", "content": "Error: failed 2"},
        {"role": "assistant", "thinking": "", "content": "", "tool_calls": [{"name": "run_shell", "arguments": {"command": "pytest"}}]},
        {"role": "tool", "content": "Error: failed 3"},
        {"role": "assistant", "thinking": "", "content": "", "tool_calls": [{"name": "run_shell", "arguments": {"command": "pytest"}}]},
        {"role": "tool", "content": "Error: failed 4"},
        {"role": "assistant", "thinking": "", "content": "Giving up.", "tool_calls": []},
    ]
    assert curate_raw_turns(spin_turns, source="claude_code", trace_id="spin", repo_name="osrt") is None


def test_parse_claude_and_codex_jsonl(tmp_path: Path) -> None:
    repo = (tmp_path / "osrt").resolve()
    repo.mkdir()
    allowed = {repo}

    c_log = tmp_path / "claude.jsonl"
    c_rows = [
        {"cwd": str(repo), "message": {"role": "user", "content": "Check tests"}},
        {"cwd": str(repo), "message": {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Run pytest."},
            {"type": "tool_use", "name": "Bash", "input": {"command": "pytest -q"}},
        ]}},
        {"cwd": str(repo), "message": {"role": "user", "content": [
            {"type": "tool_result", "content": "5 passed in 0.4s"},
        ]}},
        {"cwd": str(repo), "message": {"role": "assistant", "content": [
            {"type": "text", "text": "All 5 tests passed."},
        ]}},
    ]
    c_log.write_text("\n".join(json.dumps(r) for r in c_rows))
    rname, turns = parse_claude_jsonl(c_log, allowed)
    assert rname == "osrt"
    cur = curate_raw_turns(turns, source="claude_code", trace_id="c1", repo_name=rname)
    assert cur is not None and cur.verified

    x_log = tmp_path / "codex.jsonl"
    x_rows = [
        {"payload": {"cwd": str(repo), "type": "message", "role": "user", "content": [{"text": "Run tests"}]}},
        {"payload": {"cwd": str(repo), "type": "function_call", "name": "shell", "arguments": json.dumps({"command": "pytest"})}},
        {"payload": {"cwd": str(repo), "type": "function_call_output", "output": "2 passed in 0.1s"}},
        {"payload": {"cwd": str(repo), "type": "message", "role": "assistant", "content": [{"text": "2 tests passed."}]}},
    ]
    x_log.write_text("\n".join(json.dumps(r) for r in x_rows))
    rname2, turns2 = parse_codex_jsonl(x_log, allowed)
    assert rname2 == "osrt"
    cur2 = curate_raw_turns(turns2, source="codex", trace_id="x1", repo_name=rname2)
    assert cur2 is not None and cur2.verified
