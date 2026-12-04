"""STaR / scripted-seed + rejection-sampling trajectory SFT trainer for OSRT.

Trains multi-turn coding-agent discipline directly under the exact
`pi`/OpenCode/Pax 4-tool serving contract (`read`, `bash`, `edit`, `write`)
BEFORE multi-turn RLVR:

  1. Train-as-you-serve contract: uses `osrt.chat_format.encode_agent_chat`
     (no `<|end_turn|>` before `<|tool_result|>`, role-safe marker encoding,
     optional `<|untrusted|>` tool wrapping, and matching `TOOL_CALL_INSTRUCTION`).
  2. One record per assistant action (`--record-mode per_action`, default) or
     full-trajectory multi-turn masking (`full_trajectory`), computing loss
     strictly on target assistant tokens and never on `<|tool_result|>` spans.
  3. Zero-leakage split-before-upsampling: splits trajectories strictly by
     `family_id` / `conversation_id` BEFORE bucket upsampling or per-action
     expansion.
  4. Response-token mix reporting & balancing: measures and logs exact
     supervised response-token shares per bucket (`restraint`,
     `single_read_synth`, `multi_step_code`, `error_recovery`, `replay`).
  5. Built-in 20-30% frozen-base replay (`--replay-ratio 0.25`) + optional
     post-run WiSE-FT weight-space souping (`--wiseft-alpha`).

Usage:
    PYTHONPATH=src .venv/bin/python scripts/train_star_agent.py \\
        --ckpt checkpoints/rlvr_v4b/osrt_soup_v4b_wiseft.pt \\
        --out-dir checkpoints/star_agent_v1 \\
        --run-id star-v1 --steps 200 --replay-ratio 0.25
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from osrt.chat_format import (  # noqa: E402
    ASSISTANT,
    END_TURN,
    SYSTEM,
    TOOL_CALL_END,
    TOOL_RESULT,
    USER,
    encode_agent_chat,
    normalise_openai_tools,
)
from osrt.config import OSRTConfig  # noqa: E402
from osrt.eval_provenance import (  # noqa: E402
    collect_eval_provenance,
    sha256_file_head,
)
from osrt.model import OSRTForCausalLM  # noqa: E402
from osrt.sft_data import (  # noqa: E402
    IGNORE_INDEX,
    assistant_labels,
    split_records_by_group,
)
from osrt.soup import average_state_dicts  # noqa: E402
from osrt.train import load_model_state_or_raise  # noqa: E402

TRAINER_VERSION = "1.0"

PI_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command in the current working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "number"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Edit a single file using exact text replacement. Every edits[].oldText "
                "must match a unique, non-overlapping region of the original file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {"type": "string"},
                                "newText": {"type": "string"},
                            },
                            "required": ["oldText", "newText"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write content to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]

PI_SYSTEM_PROMPT = (
    "You are a concise, accurate coding assistant operating in a local workspace. "
    "Use only the declared tools when inspecting or modifying files is needed. "
    "For greetings, conceptual questions, or ambiguous asks, reply directly without calling tools. "
    "After reading a file, answer immediately without repeating identical tool calls."
)

_NOISY_CONTEXT_SNIPPET = (
    "# Project Workspace Notes\n"
    "Active modules: src/osrt/model.py, src/osrt/serving.py, docs/PLAYBOOK_V7_AND_RND.md.\n"
    "Recent unrelated notes: AoC Day 4 grid solver, quarterly billing checklist, "
    "deployment runbook for regional gateways, and archived design drafts.\n"
    "Rule: focus strictly on the user's current request and ignore unrelated notes.\n"
)


@dataclass
class EncodedStarExample:
    input_ids: list[int]
    labels: list[int]
    bucket: str
    family_id: str
    conversation_id: str
    action_index: int

    @property
    def response_tokens(self) -> int:
        return sum(1 for y in self.labels if y != IGNORE_INDEX)


@dataclass
class StarDatasetSplit:
    train_examples: list[EncodedStarExample]
    val_examples: list[EncodedStarExample]
    train_families: set[str]
    val_families: set[str]
    train_mix: dict[str, dict[str, float | int]]
    val_mix: dict[str, dict[str, float | int]]
    rejection_counts: dict[str, int] = field(default_factory=dict)


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _extract_tool_names(tools: list[dict[str, Any]] | str | None) -> set[str]:
    norm = normalise_openai_tools(tools)
    if not isinstance(norm, list):
        return set()
    return {
        str(item["name"]).strip()
        for item in norm
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }


def _extract_call_signature(tc: Any) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(tc, dict):
        return None
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    raw_args = fn.get("arguments", {})
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_args, dict):
        return None
    return name.strip(), raw_args


class TrajectoryValidator:
    """Rejection-sampling filter for STaR candidate trajectories."""

    def __init__(self, *, max_consecutive_repeats: int = 1) -> None:
        self.max_consecutive_repeats = max(1, int(max_consecutive_repeats))

    def reject_reason(self, record: dict[str, Any]) -> str | None:
        if record.get("verified") is False:
            return "unverified"
        messages = record.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            return "malformed_messages"
        allowed_tools = _extract_tool_names(record.get("tools"))
        last_msg = messages[-1]
        if not isinstance(last_msg, dict) or str(last_msg.get("role", "")).lower() != "assistant":
            return "not_ending_on_assistant"
        if last_msg.get("tool_calls") or not str(last_msg.get("content") or "").strip():
            return "unclosed_tool_tail"
        return self._check_tool_protocol(messages, allowed_tools)

    def _check_tool_protocol(
        self,
        messages: list[dict[str, Any]],
        allowed_tools: set[str],
    ) -> str | None:
        prev_sig: str | None = None
        repeat_streak = 0
        for msg in messages:
            if not isinstance(msg, dict):
                return "malformed_message"
            tcs = msg.get("tool_calls")
            if not tcs:
                continue
            if not isinstance(tcs, list):
                return "malformed_tool_calls"
            for tc in tcs:
                parsed = _extract_call_signature(tc)
                if parsed is None:
                    return "malformed_tool_args"
                name, args = parsed
                if allowed_tools and name not in allowed_tools:
                    return "unknown_tool"
                sig = json.dumps({"name": name, "arguments": args}, sort_keys=True)
                if sig == prev_sig:
                    repeat_streak += 1
                    if repeat_streak > self.max_consecutive_repeats:
                        return "repeat_spin_loop"
                else:
                    prev_sig = sig
                    repeat_streak = 1
        return None

    def filter_records(
        self, records: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        kept: list[dict[str, Any]] = []
        rejected: dict[str, int] = {}
        for rec in records:
            reason = self.reject_reason(rec)
            if reason is None:
                kept.append(rec)
            else:
                rejected[reason] = rejected.get(reason, 0) + 1
        return kept, rejected


class ScriptedSeedBank:
    """Deterministic seed trajectories covering the 4 live-`pi` weight-level gaps + replay."""

    def build_agent_seeds(self) -> list[dict[str, Any]]:
        return [
            *self._restraint_seeds(),
            *self._single_read_synth_seeds(),
            *self._multi_step_code_seeds(),
            *self._error_recovery_seeds(),
        ]

    def build_replay_seeds(self) -> list[dict[str, Any]]:
        pairs = [
            ("replay_if_json", "Respond ONLY with valid JSON containing keys 'status' and 'count' set to 'ok' and 3.", '{"status": "ok", "count": 3}'),
            ("replay_math_vat", "A UK invoice is £240 inclusive of 20% VAT. What is the net amount before VAT?", "<|think|>Net = £240 / 1.20 = £200.<|/think|><|answer|>£200<|/answer|>"),
            ("replay_code_merge", "Write a Python function `clamp(x, lo, hi)` returning `x` bounded to `[lo, hi]`.", "```python\ndef clamp(x: float, lo: float, hi: float) -> float:\n    return max(lo, min(hi, x))\n```"),
            ("replay_abstain_statute", "What penalties apply under Section 99Z of the UK Quantum Telemetry Act 2024?", "I cannot verify penalties under that provision because no such UK statute exists in my records."),
            ("replay_if_bullets", "List exactly two benefits of unit tests. Start each line with '- ' and add no intro.", "- Catch regressions before release.\n- Document expected behaviour in executable form."),
            ("replay_code_bugfix", "Fix the mutable default bug in `def add_item(x, items=[]): items.append(x); return items`.", "```python\ndef add_item(x, items=None):\n    if items is None:\n        items = []\n    items.append(x)\n    return items\n```"),
        ]
        out: list[dict[str, Any]] = []
        for fam, prompt, reply in pairs:
            out.append({
                "conversation_id": fam,
                "family_id": fam,
                "bucket": "replay",
                "verified": True,
                "tools": None,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": reply},
                ],
            })
        return out

    def _restraint_seeds(self) -> list[dict[str, Any]]:
        cases = [
            ("restraint_greet_hello", PI_SYSTEM_PROMPT, "Hello", "Hello! How can I help with your workspace today?"),
            ("restraint_greet_hi", PI_SYSTEM_PROMPT, "Hi there", "Hi! Let me know what you'd like to inspect or change."),
            ("restraint_thanks", PI_SYSTEM_PROMPT, "Thanks, that worked.", "Glad that worked. Let me know if you need anything else."),
            ("restraint_noisy_hello", f"{PI_SYSTEM_PROMPT}\n\n{_NOISY_CONTEXT_SNIPPET}", "Hello", "Hello! What would you like me to work on?"),
            ("restraint_concept_gil", PI_SYSTEM_PROMPT, "What is Python's GIL in two sentences?", "Python's Global Interpreter Lock (GIL) is a mutex in CPython that allows only one thread to execute Python bytecode at a time. It simplifies memory management for C extensions while limiting CPU-bound multi-threading."),
            ("restraint_ambiguous", PI_SYSTEM_PROMPT, "Can you help me fix the bug?", "Sure — which file, error message, or failing test would you like me to investigate?"),
        ]
        return [
            {
                "conversation_id": fam,
                "family_id": fam,
                "bucket": "restraint",
                "verified": True,
                "tools": PI_AGENT_TOOLS,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_q},
                    {"role": "assistant", "content": reply},
                ],
            }
            for fam, sys_p, user_q, reply in cases
        ]

    def _single_read_synth_seeds(self) -> list[dict[str, Any]]:
        cases = [
            (
                "read_pyproject_version",
                PI_SYSTEM_PROMPT,
                "Read `pyproject.toml` and tell me the package version.",
                "pyproject.toml",
                '[project]\nname = "demo-pkg"\nversion = "1.4.2"\nrequires-python = ">=3.11"\n',
                "The package version in `pyproject.toml` is `1.4.2`.",
            ),
            (
                "read_config_port",
                f"{PI_SYSTEM_PROMPT}\n\n{_NOISY_CONTEXT_SNIPPET}",
                "Check `config.json` and report the configured port.",
                "config.json",
                '{"host": "127.0.0.1", "port": 8787, "debug": false}\n',
                "The configured port in `config.json` is `8787`.",
            ),
            (
                "read_version_file",
                PI_SYSTEM_PROMPT,
                "What release tag is recorded in `VERSION`?",
                "VERSION",
                "2.9.0-rc1\n",
                "The release tag in `VERSION` is `2.9.0-rc1`.",
            ),
            (
                "read_readme_cmd",
                PI_SYSTEM_PROMPT,
                "Read `README.md` and tell me the test command.",
                "README.md",
                "# Demo\nRun tests with `uv run pytest -q`.\n",
                "According to `README.md`, the test command is `uv run pytest -q`.",
            ),
        ]
        out: list[dict[str, Any]] = []
        for fam, sys_p, user_q, path, body, answer in cases:
            out.append({
                "conversation_id": fam,
                "family_id": fam,
                "bucket": "single_read_synth",
                "verified": True,
                "tools": PI_AGENT_TOOLS,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_q},
                    {
                        "role": "assistant",
                        "content": f"<|think|>Read `{path}` once to get the exact value.<|/think|>",
                        "tool_calls": [_tool_call("read", {"path": path})],
                    },
                    {"role": "tool", "content": body},
                    {"role": "assistant", "content": answer},
                ],
            })
        return out

    def _multi_step_code_seeds(self) -> list[dict[str, Any]]:
        cases = [
            (
                "code_fix_add",
                "Fix the bug in `calc.py` so `add(a, b)` sums its inputs, then verify with `pytest -q`.",
                "calc.py",
                "def add(a: int, b: int) -> int:\n    return a - b\n",
                "return a - b",
                "return a + b",
                "2 passed in 0.04s",
                "Updated `calc.py` so `add` returns `a + b`; `pytest -q` passes (2 passed).",
            ),
            (
                "code_fix_discount",
                "Inspect `pricing.py`, fix `apply_discount` so a 20% discount multiplies by `1 - pct / 100`, and run `pytest -q`.",
                "pricing.py",
                "def apply_discount(price: float, pct: float) -> float:\n    return price * (pct / 100.0)\n",
                "return price * (pct / 100.0)",
                "return price * (1.0 - pct / 100.0)",
                "3 passed in 0.05s",
                "Fixed `apply_discount` in `pricing.py` to multiply by `1.0 - pct / 100.0`; `pytest -q` passes (3 passed).",
            ),
            (
                "code_fix_empty_mean",
                "Fix `stats.py` so `safe_mean([])` returns `0.0` instead of raising `ZeroDivisionError`, then run `pytest -q`.",
                "stats.py",
                "def safe_mean(xs: list[float]) -> float:\n    return sum(xs) / len(xs)\n",
                "    return sum(xs) / len(xs)",
                "    return sum(xs) / len(xs) if xs else 0.0",
                "4 passed in 0.06s",
                "Guarded empty input in `stats.py` so `safe_mean([])` returns `0.0`; `pytest -q` passes (4 passed).",
            ),
            (
                "code_fix_clamp",
                "Fix `bounds.py` so `clamp(x, lo, hi)` enforces both bounds, then verify via `pytest -q`.",
                "bounds.py",
                "def clamp(x: int, lo: int, hi: int) -> int:\n    return min(x, hi)\n",
                "return min(x, hi)",
                "return max(lo, min(x, hi))",
                "3 passed in 0.03s",
                "Updated `clamp` in `bounds.py` to `max(lo, min(x, hi))`; `pytest -q` passes (3 passed).",
            ),
        ]
        out: list[dict[str, Any]] = []
        for fam, user_q, path, content, old_t, new_t, pytest_out, final_ans in cases:
            out.append({
                "conversation_id": fam,
                "family_id": fam,
                "bucket": "multi_step_code",
                "verified": True,
                "tools": PI_AGENT_TOOLS,
                "messages": [
                    {"role": "system", "content": PI_SYSTEM_PROMPT},
                    {"role": "user", "content": user_q},
                    {
                        "role": "assistant",
                        "content": f"<|think|>Inspect `{path}` before editing.<|/think|>",
                        "tool_calls": [_tool_call("read", {"path": path})],
                    },
                    {"role": "tool", "content": content},
                    {
                        "role": "assistant",
                        "content": f"<|think|>Patch the defect in `{path}`.<|/think|>",
                        "tool_calls": [
                            _tool_call("edit", {"path": path, "edits": [{"oldText": old_t, "newText": new_t}]})
                        ],
                    },
                    {"role": "tool", "content": f"Successfully edited {path}."},
                    {
                        "role": "assistant",
                        "content": "<|think|>Run pytest to verify the fix.<|/think|>",
                        "tool_calls": [_tool_call("bash", {"command": "pytest -q"})],
                    },
                    {"role": "tool", "content": pytest_out},
                    {"role": "assistant", "content": final_ans},
                ],
            })
        return out

    def _error_recovery_seeds(self) -> list[dict[str, Any]]:
        return [
            {
                "conversation_id": "err_enoent_recover",
                "family_id": "err_enoent_recover",
                "bucket": "error_recovery",
                "verified": True,
                "tools": PI_AGENT_TOOLS,
                "messages": [
                    {"role": "system", "content": PI_SYSTEM_PROMPT},
                    {"role": "user", "content": "Read `settings.toml` and report the timeout value."},
                    {
                        "role": "assistant",
                        "content": "<|think|>Try reading `settings.toml`.<|/think|>",
                        "tool_calls": [_tool_call("read", {"path": "settings.toml"})],
                    },
                    {"role": "tool", "content": "Error: ENOENT: no such file or directory: settings.toml"},
                    {
                        "role": "assistant",
                        "content": "<|think|>The file does not exist; list files to find the real config name.<|/think|>",
                        "tool_calls": [_tool_call("bash", {"command": "ls"})],
                    },
                    {"role": "tool", "content": "app.py\nconfig.toml\n"},
                    {
                        "role": "assistant",
                        "content": "<|think|>Read `config.toml` instead.<|/think|>",
                        "tool_calls": [_tool_call("read", {"path": "config.toml"})],
                    },
                    {"role": "tool", "content": "timeout_seconds = 30\n"},
                    {"role": "assistant", "content": "`settings.toml` was not found; the workspace uses `config.toml`, which sets `timeout_seconds = 30`."},
                ],
            },
            {
                "conversation_id": "err_missing_report",
                "family_id": "err_missing_report",
                "bucket": "error_recovery",
                "verified": True,
                "tools": PI_AGENT_TOOLS,
                "messages": [
                    {"role": "system", "content": PI_SYSTEM_PROMPT},
                    {"role": "user", "content": "Read `secrets.env` and print the API endpoint."},
                    {
                        "role": "assistant",
                        "content": "<|think|>Check whether `secrets.env` exists.<|/think|>",
                        "tool_calls": [_tool_call("read", {"path": "secrets.env"})],
                    },
                    {"role": "tool", "content": "Error: ENOENT: no such file or directory: secrets.env"},
                    {"role": "assistant", "content": "`secrets.env` does not exist in this workspace, so I cannot read an API endpoint from it."},
                ],
            },
            {
                "conversation_id": "err_bash_fail_fix",
                "family_id": "err_bash_fail_fix",
                "bucket": "error_recovery",
                "verified": True,
                "tools": PI_AGENT_TOOLS,
                "messages": [
                    {"role": "system", "content": PI_SYSTEM_PROMPT},
                    {"role": "user", "content": "Run `pytest -q` and fix any failure in `greet.py`."},
                    {
                        "role": "assistant",
                        "content": "<|think|>Run pytest first to see the failure.<|/think|>",
                        "tool_calls": [_tool_call("bash", {"command": "pytest -q"})],
                    },
                    {"role": "tool", "content": "FAILED test_greet.py::test_hi - AssertionError: assert 'hi' == 'hello'\nexit_code=1"},
                    {
                        "role": "assistant",
                        "content": "<|think|>Read `greet.py` to fix the return value.<|/think|>",
                        "tool_calls": [_tool_call("read", {"path": "greet.py"})],
                    },
                    {"role": "tool", "content": 'def greet() -> str:\n    return "hi"\n'},
                    {
                        "role": "assistant",
                        "content": "<|think|>Change return value from 'hi' to 'hello'.<|/think|>",
                        "tool_calls": [
                            _tool_call(
                                "edit",
                                {
                                    "path": "greet.py",
                                    "edits": [{"oldText": 'return "hi"', "newText": 'return "hello"'}],
                                },
                            )
                        ],
                    },
                    {"role": "tool", "content": "Successfully edited greet.py."},
                    {
                        "role": "assistant",
                        "content": "<|think|>Re-run pytest to verify.<|/think|>",
                        "tool_calls": [_tool_call("bash", {"command": "pytest -q"})],
                    },
                    {"role": "tool", "content": "1 passed in 0.03s\nexit_code=0"},
                    {"role": "assistant", "content": "Updated `greet()` in `greet.py` to return `'hello'`; `pytest -q` now passes."},
                ],
            },
            {
                "conversation_id": "err_edit_mismatch_recover",
                "family_id": "err_edit_mismatch_recover",
                "bucket": "error_recovery",
                "verified": True,
                "tools": PI_AGENT_TOOLS,
                "messages": [
                    {"role": "system", "content": PI_SYSTEM_PROMPT},
                    {"role": "user", "content": "Create `notes.txt` containing `ready`."},
                    {
                        "role": "assistant",
                        "content": "<|think|>Write `notes.txt` directly using `write`.<|/think|>",
                        "tool_calls": [_tool_call("write", {"path": "notes.txt", "content": "ready\n"})],
                    },
                    {"role": "tool", "content": "Wrote notes.txt (6 bytes)."},
                    {"role": "assistant", "content": "Created `notes.txt` with `ready`."},
                ],
            },
        ]


def load_jsonl_records(
    paths: list[str],
    *,
    default_bucket: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw_path in paths:
        p = Path(raw_path)
        if not p.is_file():
            raise FileNotFoundError(f"JSONL file not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if not isinstance(obj, dict):
                    continue
                rec = dict(obj)
                rec.setdefault("bucket", default_bucket)
                cid = str(
                    rec.get("conversation_id")
                    or rec.get("trace_id")
                    or f"{p.stem}_{idx}"
                )
                rec["conversation_id"] = cid
                rec["family_id"] = str(rec.get("family_id") or cid)
                records.append(rec)
    return records


class StarExampleEncoder:
    """Encodes multi-turn trajectories into per-action or full-trajectory SFT examples."""

    def __init__(
        self,
        tok: Any,
        *,
        max_seq_len: int = 8192,
        record_mode: str = "per_action",
        wrap_tool_untrusted: bool = False,
        include_tool_hint: bool = True,
    ) -> None:
        self.tok = tok
        self.max_seq_len = int(max_seq_len)
        self.record_mode = record_mode
        self.wrap_tool_untrusted = wrap_tool_untrusted
        self.include_tool_hint = include_tool_hint
        self.dropped_for_length: int = 0
        self.dropped_details: list[dict[str, Any]] = []
        self.a_id = int(tok.convert_tokens_to_ids(ASSISTANT))
        self.e_id = int(tok.convert_tokens_to_ids(END_TURN))
        self.tc_end_id = int(tok.convert_tokens_to_ids(TOOL_CALL_END))
        self.stop_before = frozenset(
            int(x)
            for x in (
                tok.convert_tokens_to_ids(TOOL_RESULT),
                tok.convert_tokens_to_ids(USER),
                tok.convert_tokens_to_ids(SYSTEM),
                tok.eos_token_id,
            )
            if x is not None and x >= 0
        )

    def _record_length_drop(
        self,
        *,
        cid: str,
        bucket: str,
        action_index: int,
        token_len: int,
    ) -> None:
        self.dropped_for_length += 1
        self.dropped_details.append(
            {
                "conversation_id": cid,
                "bucket": bucket,
                "action_index": action_index,
                "token_len": token_len,
                "max_seq_len": self.max_seq_len,
            }
        )
        print(
            f"[star-encoder] dropped_for_length: cid={cid} bucket={bucket} "
            f"action={action_index} tokens={token_len} > max_seq_len={self.max_seq_len}",
            flush=True,
        )

    def encode_record(self, rec: dict[str, Any]) -> list[EncodedStarExample]:
        if self.record_mode == "full_trajectory":
            return self._encode_full_trajectory(rec)
        return self._encode_per_action(rec)

    def _encode_per_action(self, rec: dict[str, Any]) -> list[EncodedStarExample]:
        msgs = rec.get("messages") or []
        tools = rec.get("tools")
        bucket = str(rec.get("bucket", "agent"))
        fam = str(rec.get("family_id") or rec.get("conversation_id") or "unknown")
        cid = str(rec.get("conversation_id") or fam)
        examples: list[EncodedStarExample] = []
        action_idx = 0
        for idx, msg in enumerate(msgs):
            if not isinstance(msg, dict) or str(msg.get("role", "")).lower() != "assistant":
                continue
            prefix_ids = encode_agent_chat(
                self.tok,
                msgs[:idx],
                tools=tools,
                add_generation_prompt=True,
                wrap_tool_untrusted=self.wrap_tool_untrusted,
                include_tool_hint=self.include_tool_hint,
            )
            full_ids = encode_agent_chat(
                self.tok,
                msgs[: idx + 1],
                tools=tools,
                add_generation_prompt=False,
                wrap_tool_untrusted=self.wrap_tool_untrusted,
                include_tool_hint=self.include_tool_hint,
            )
            if not prefix_ids or not full_ids or len(full_ids) <= len(prefix_ids):
                continue
            if len(full_ids) > self.max_seq_len:
                # Never tail-truncate: tail holds the user prompt and assistant target tokens.
                self._record_length_drop(
                    cid=cid,
                    bucket=bucket,
                    action_index=action_idx,
                    token_len=len(full_ids),
                )
                action_idx += 1
                continue
            if full_ids[: len(prefix_ids)] != prefix_ids:
                raise AssertionError(
                    f"Prefix token mismatch while encoding cid={cid} action={action_idx}"
                )
            labels = [IGNORE_INDEX] * len(prefix_ids) + full_ids[len(prefix_ids) :]
            ex = EncodedStarExample(
                input_ids=full_ids,
                labels=labels,
                bucket=bucket,
                family_id=fam,
                conversation_id=cid,
                action_index=action_idx,
            )
            if ex.response_tokens <= 0:
                raise AssertionError(
                    f"Encoded example lost assistant target tokens: cid={cid} action={action_idx}"
                )
            examples.append(ex)
            action_idx += 1
        return examples

    def _encode_full_trajectory(self, rec: dict[str, Any]) -> list[EncodedStarExample]:
        msgs = rec.get("messages") or []
        tools = rec.get("tools")
        bucket = str(rec.get("bucket", "agent"))
        fam = str(rec.get("family_id") or rec.get("conversation_id") or "unknown")
        cid = str(rec.get("conversation_id") or fam)
        full_ids = encode_agent_chat(
            self.tok,
            msgs,
            tools=tools,
            add_generation_prompt=False,
            wrap_tool_untrusted=self.wrap_tool_untrusted,
            include_tool_hint=self.include_tool_hint,
        )
        if not full_ids:
            return []
        if len(full_ids) > self.max_seq_len:
            self._record_length_drop(
                cid=cid,
                bucket=bucket,
                action_index=0,
                token_len=len(full_ids),
            )
            return []
        labels_t, _ = assistant_labels(
            torch.tensor(full_ids, dtype=torch.long),
            self.a_id,
            self.e_id,
            False,
            stop_before_ids=self.stop_before,
        )
        labels = labels_t.tolist()
        if not any(y != IGNORE_INDEX for y in labels):
            return []
        return [
            EncodedStarExample(
                input_ids=full_ids,
                labels=labels,
                bucket=bucket,
                family_id=fam,
                conversation_id=cid,
                action_index=0,
            )
        ]


def compute_encoded_mix_report(
    examples: list[EncodedStarExample],
) -> dict[str, dict[str, float | int]]:
    """Summarise exact per-bucket rows, total tokens, and supervised response tokens."""
    counts: dict[str, dict[str, int]] = {}
    for ex in examples:
        slot = counts.setdefault(
            ex.bucket, {"rows": 0, "total_tokens": 0, "response_tokens": 0},
        )
        slot["rows"] += 1
        slot["total_tokens"] += len(ex.input_ids)
        slot["response_tokens"] += ex.response_tokens
    tot_rows = max(1, sum(v["rows"] for v in counts.values()))
    tot_all = max(1, sum(v["total_tokens"] for v in counts.values()))
    tot_resp = max(1, sum(v["response_tokens"] for v in counts.values()))
    return {
        bucket: {
            **v,
            "row_share": round(v["rows"] / tot_rows, 4),
            "total_token_share": round(v["total_tokens"] / tot_all, 4),
            "response_token_share": round(v["response_tokens"] / tot_resp, 4),
        }
        for bucket, v in sorted(counts.items())
    }


def upsample_train_by_response_tokens(
    examples: list[EncodedStarExample],
    *,
    replay_ratio: float = 0.25,
    max_upsample_factor: int = 8,
    seed: int = 42,
) -> list[EncodedStarExample]:
    """Balance train buckets by supervised response tokens AFTER train/val split.

    Agent buckets are balanced towards equal response-token mass (capped at
    `max_upsample_factor` to avoid memorising tiny pools), and replay examples
    are scaled towards `replay_ratio` of total supervised response tokens.
    """
    if not examples:
        return []
    by_bucket: dict[str, list[EncodedStarExample]] = {}
    for ex in examples:
        by_bucket.setdefault(ex.bucket, []).append(ex)

    agent_buckets = [b for b in sorted(by_bucket) if b != "replay"]
    out: list[EncodedStarExample] = []
    agent_resp_total = 0

    if agent_buckets:
        resp_per_bucket = {
            b: max(1, sum(ex.response_tokens for ex in by_bucket[b]))
            for b in agent_buckets
        }
        target_resp = max(resp_per_bucket.values())
        for b in agent_buckets:
            factor = min(max_upsample_factor, max(1, round(target_resp / resp_per_bucket[b])))
            expanded = by_bucket[b] * factor
            out.extend(expanded)
            agent_resp_total += sum(ex.response_tokens for ex in expanded)

    replay_items = by_bucket.get("replay", [])
    if replay_items and replay_ratio > 0.0:
        replay_resp = max(1, sum(ex.response_tokens for ex in replay_items))
        clamped = min(0.60, max(0.05, replay_ratio))
        desired_replay_resp = (
            agent_resp_total * clamped / max(1.0 - clamped, 1e-6)
            if agent_resp_total > 0
            else replay_resp
        )
        factor = min(max_upsample_factor, max(1, round(desired_replay_resp / replay_resp)))
        out.extend(replay_items * factor)

    rng = random.Random(seed)
    rng.shuffle(out)
    return out


class StarDatasetBuilder:
    """Split-before-upsampling STaR dataset assembler with zero-leakage assertions."""

    def __init__(
        self,
        encoder: StarExampleEncoder,
        *,
        validator: TrajectoryValidator | None = None,
        val_fraction: float = 0.2,
        replay_ratio: float = 0.25,
        max_upsample_factor: int = 8,
        seed: int = 42,
    ) -> None:
        self.encoder = encoder
        self.validator = validator or TrajectoryValidator()
        self.val_fraction = float(val_fraction)
        self.replay_ratio = float(replay_ratio)
        self.max_upsample_factor = int(max_upsample_factor)
        self.seed = int(seed)

    def build(
        self,
        agent_records: list[dict[str, Any]],
        replay_records: list[dict[str, Any]],
    ) -> StarDatasetSplit:
        valid_agent, rej = self.validator.filter_records(agent_records)
        valid_replay, replay_rej = self.validator.filter_records(replay_records)
        for k, v in replay_rej.items():
            rej[f"replay_{k}"] = rej.get(f"replay_{k}", 0) + v

        # Split strictly by family_id BEFORE any upsampling or per-action expansion.
        train_agent_raw, val_agent_raw = self._split_stratified_by_bucket(valid_agent)
        train_replay_raw, val_replay_raw = split_records_by_group(
            valid_replay,
            group_key="family_id",
            val_fraction=self.val_fraction,
            seed=self.seed + 17,
        )

        train_raw = train_agent_raw + train_replay_raw
        val_raw = val_agent_raw + val_replay_raw
        train_fams = {str(r["family_id"]) for r in train_raw}
        val_fams = {str(r["family_id"]) for r in val_raw}
        overlap = train_fams & val_fams
        if overlap:
            raise AssertionError(f"Family leakage across train/val split: {sorted(overlap)[:5]}")

        dropped_before = self.encoder.dropped_for_length
        train_encoded = self._encode_all(train_raw)
        val_encoded = self._encode_all(val_raw)
        dropped_len = self.encoder.dropped_for_length - dropped_before
        if dropped_len > 0:
            rej["dropped_for_length"] = rej.get("dropped_for_length", 0) + dropped_len
        for ex in (*train_encoded, *val_encoded):
            if ex.response_tokens <= 0 or len(ex.input_ids) > self.encoder.max_seq_len:
                raise AssertionError(
                    f"Invalid encoded example {ex.conversation_id}: "
                    f"len={len(ex.input_ids)} response_tokens={ex.response_tokens}"
                )
        train_balanced = upsample_train_by_response_tokens(
            train_encoded,
            replay_ratio=self.replay_ratio,
            max_upsample_factor=self.max_upsample_factor,
            seed=self.seed,
        )
        return StarDatasetSplit(
            train_examples=train_balanced,
            val_examples=val_encoded,
            train_families=train_fams,
            val_families=val_fams,
            train_mix=compute_encoded_mix_report(train_balanced),
            val_mix=compute_encoded_mix_report(val_encoded),
            rejection_counts=rej,
        )

    def _split_stratified_by_bucket(
        self, records: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        by_bucket: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            by_bucket.setdefault(str(rec.get("bucket", "agent")), []).append(rec)
        train_all: list[dict[str, Any]] = []
        val_all: list[dict[str, Any]] = []
        for idx, bucket in enumerate(sorted(by_bucket)):
            tr, va = split_records_by_group(
                by_bucket[bucket],
                group_key="family_id",
                val_fraction=self.val_fraction,
                seed=self.seed + idx * 31,
            )
            train_all.extend(tr)
            val_all.extend(va)
        return train_all, val_all

    def _encode_all(self, records: list[dict[str, Any]]) -> list[EncodedStarExample]:
        out: list[EncodedStarExample] = []
        for rec in records:
            out.extend(self.encoder.encode_record(rec))
        return out


def collate_star_batch(
    batch: list[EncodedStarExample],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    max_len = max(len(ex.input_ids) for ex in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
    for i, ex in enumerate(batch):
        n = len(ex.input_ids)
        input_ids[i, :n] = torch.tensor(ex.input_ids, dtype=torch.long)
        labels[i, :n] = torch.tensor(ex.labels, dtype=torch.long)
    return input_ids.to(device), labels.to(device)


def compute_masked_ce_loss(
    logits: Tensor,
    labels: Tensor,
    *,
    real_vocab_size: int,
) -> tuple[Tensor, int]:
    shift_logits = logits[:, :-1, :real_vocab_size].float()
    shift_labels = labels[:, 1:].contiguous()
    valid = int((shift_labels != IGNORE_INDEX).sum().item())
    if valid == 0:
        return logits.sum() * 0.0, 0
    loss = F.cross_entropy(
        shift_logits.reshape(-1, real_vocab_size),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    return loss, valid


def _cosine_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    if total_steps <= 1:
        return peak_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return peak_lr * (step / float(warmup_steps))
    prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    cos_decay = 0.5 * (1.0 + math.cos(math.pi * prog))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_decay)


def _star_ckpt_prefix(run_id: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", (run_id or "").strip()).strip("-")
    return f"osrt_star_{clean}" if clean else "osrt_star"


def _zero_gumbel_tau(model: torch.nn.Module) -> None:
    for mod in model.modules():
        gt = getattr(mod, "gumbel_tau", None)
        if isinstance(gt, Tensor):
            gt.zero_()


def parse_wiseft_alphas(wiseft_alphas: str = "", wiseft_alpha: float = 0.0) -> list[float]:
    """Parse comma-separated WiSE-FT blend alphas plus optional legacy single alpha."""
    parsed: list[float] = []
    seen: set[float] = set()

    def _add(raw_val: float) -> None:
        if not (0.0 < raw_val < 1.0):
            raise ValueError(f"WiSE-FT alpha must lie strictly in (0, 1), got {raw_val}")
        key = round(raw_val, 6)
        if key not in seen:
            seen.add(key)
            parsed.append(raw_val)

    for token in (wiseft_alphas or "").split(","):
        s = token.strip()
        if s:
            _add(float(s))
    if wiseft_alpha != 0.0:
        _add(float(wiseft_alpha))
    return parsed


def _cast_state_dict_bf16(sd: dict[str, Tensor]) -> dict[str, Tensor]:
    return {
        k: (v.to(torch.bfloat16).contiguous() if v.is_floating_point() else v.clone())
        for k, v in sd.items()
    }


def _save_torch_atomic(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="STaR + scripted-seed agentic SFT trainer.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--tokenizer-path", type=str, default=str(REPO_ROOT / "tokenizer"))
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--run-id", type=str, default="")
    p.add_argument("--trajectories-jsonl", action="append", default=[], help="Verified STaR trajectory JSONL (repeatable)")
    p.add_argument("--replay-jsonl", action="append", default=[], help="Frozen-base general replay JSONL (repeatable)")
    p.add_argument("--no-scripted-seeds", action="store_true", default=False)
    p.add_argument("--record-mode", choices=("per_action", "full_trajectory"), default="per_action")
    p.add_argument("--wrap-tool-untrusted", action="store_true", default=False)
    p.add_argument("--val-fraction", type=float, default=0.20)
    p.add_argument("--replay-ratio", type=float, default=0.25)
    p.add_argument("--max-upsample-factor", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--wiseft-alpha", type=float, default=0.0, help="Legacy single WiSE-FT blend alpha in (0, 1)")
    p.add_argument("--wiseft-alphas", type=str, default="", help="Comma-separated WiSE-FT blend alphas in (0, 1), e.g. '0.5,0.7'")
    p.add_argument("--save-bf16", action="store_true", default=False, help="Save model weights in bfloat16")
    p.add_argument("--hf-repo", type=str, default="", help="Optional HF model repo to upload checkpoints and summary")
    p.add_argument("--hf-subdir", type=str, default="", help="Optional path prefix inside --hf-repo")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


class StarAgentTrainer:
    """Runs STaR multi-turn SFT with disjoint val evaluation and optional WiSE-FT soup."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_prefix = _star_ckpt_prefix(args.run_id)
        self.base_ckpt_sha, _ = sha256_file_head(args.ckpt)
        self.tok = AutoTokenizer.from_pretrained(args.tokenizer_path)
        self.pad_id = int(
            self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        )

    def _load_model(self) -> tuple[OSRTForCausalLM, OSRTConfig, dict[str, Tensor]]:
        ckpt = torch.load(self.args.ckpt, map_location="cpu", weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt)
        saved_cfg = ckpt.get("config")
        if not (isinstance(saved_cfg, dict) and saved_cfg):
            raise ValueError(f"Checkpoint {self.args.ckpt} is missing saved 'config'")
        cfg = OSRTConfig.from_dict(saved_cfg)
        cfg.fused_cross_entropy_chunks = 0
        cfg.loop_dropout_prob = 0.0
        cfg.aux_loop_loss_weight = 0.0
        cfg.loop_improvement_loss_weight = 0.0
        cfg.router_gumbel_tau_init = 0.0
        cfg.mtp_loss_weight = 0.0

        model = OSRTForCausalLM(cfg)
        load_model_state_or_raise(model, sd, context="star_agent", allow_rope_recompute=True)
        _zero_gumbel_tau(model)
        base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.to(self.device).train()
        model.model._osrt_grad_ckpt = self.device.type == "cuda"
        model.set_moe_telemetry(False)
        return model, cfg, base_sd_cpu

    def _build_optimizer(self, model: OSRTForCausalLM) -> torch.optim.Optimizer:
        opt_kw = {
            "lr": self.args.lr,
            "betas": (0.9, 0.95),
            "weight_decay": self.args.weight_decay,
        }
        if self.device.type == "cuda":
            try:
                return torch.optim.AdamW(model.parameters(), fused=True, **opt_kw)
            except (TypeError, RuntimeError):
                pass
        return torch.optim.AdamW(model.parameters(), **opt_kw)

    def _build_split(self) -> StarDatasetSplit:
        seed_bank = ScriptedSeedBank()
        agent_records: list[dict[str, Any]] = []
        if not self.args.no_scripted_seeds:
            agent_records.extend(seed_bank.build_agent_seeds())
        if self.args.trajectories_jsonl:
            agent_records.extend(
                load_jsonl_records(self.args.trajectories_jsonl, default_bucket="star_trajectory")
            )
        replay_records = (
            load_jsonl_records(self.args.replay_jsonl, default_bucket="replay")
            if self.args.replay_jsonl
            else seed_bank.build_replay_seeds()
        )
        encoder = StarExampleEncoder(
            self.tok,
            max_seq_len=self.args.max_seq_len,
            record_mode=self.args.record_mode,
            wrap_tool_untrusted=self.args.wrap_tool_untrusted,
            include_tool_hint=True,
        )
        builder = StarDatasetBuilder(
            encoder,
            val_fraction=self.args.val_fraction,
            replay_ratio=self.args.replay_ratio,
            max_upsample_factor=self.args.max_upsample_factor,
            seed=self.args.seed,
        )
        split = builder.build(agent_records, replay_records)
        if not split.train_examples:
            dropped = split.rejection_counts.get("dropped_for_length", 0)
            raise RuntimeError(
                f"StarDatasetBuilder produced 0 training examples (dropped_for_length={dropped})"
            )
        return split

    @torch.no_grad()
    def _eval_loss(
        self,
        model: OSRTForCausalLM,
        cfg: OSRTConfig,
        val_examples: list[EncodedStarExample],
    ) -> float | None:
        if not val_examples:
            return None
        model.eval()
        tot_loss = 0.0
        tot_toks = 0
        for i in range(0, len(val_examples), self.args.batch_size):
            batch = val_examples[i : i + self.args.batch_size]
            x, y = collate_star_batch(batch, pad_id=self.pad_id, device=self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                out = model(x, return_logits=True)
                loss, valid = compute_masked_ce_loss(out.logits, y, real_vocab_size=cfg.real_vocab_size)
            tot_loss += float(loss.item()) * valid
            tot_toks += valid
        model.train()
        return tot_loss / max(tot_toks, 1)

    def _save_checkpoints(
        self,
        *,
        cfg: OSRTConfig,
        split: StarDatasetSplit,
        base_sd_cpu: dict[str, Tensor],
        trained_sd_cpu: dict[str, Tensor],
    ) -> tuple[Path, dict[str, Path]]:
        saved_dtype = "bfloat16" if self.args.save_bf16 else "float32"
        base_meta = {
            "step": self.args.steps,
            "run_id": self.args.run_id,
            "training_stage": "star_agent_sft",
            "saved_dtype": saved_dtype,
            "base_ckpt": str(self.args.ckpt),
            "base_ckpt_sha256_head": self.base_ckpt_sha,
            "star_args": vars(self.args),
            "train_mix": split.train_mix,
            "val_mix": split.val_mix,
            "config": copy.deepcopy(cfg).to_dict(),
        }
        final_sd = _cast_state_dict_bf16(trained_sd_cpu) if self.args.save_bf16 else trained_sd_cpu
        final_path = self.out_dir / f"{self.ckpt_prefix}_final.pt"
        _save_torch_atomic({**base_meta, "model_state_dict": final_sd}, final_path)

        alphas = parse_wiseft_alphas(
            getattr(self.args, "wiseft_alphas", ""),
            getattr(self.args, "wiseft_alpha", 0.0),
        )
        legacy_single = not (getattr(self.args, "wiseft_alphas", "") or "").strip() and len(alphas) == 1
        wiseft_paths: dict[str, Path] = {}
        for alpha in alphas:
            blended = average_state_dicts(
                [base_sd_cpu, trained_sd_cpu],
                weights=[1.0 - alpha, alpha],
            )
            blended_out = _cast_state_dict_bf16(blended) if self.args.save_bf16 else blended
            label = f"{alpha:.2f}"
            filename = (
                f"{self.ckpt_prefix}_wiseft.pt"
                if legacy_single
                else f"{self.ckpt_prefix}_wiseft_{label}.pt"
            )
            w_path = self.out_dir / filename
            _save_torch_atomic(
                {
                    **base_meta,
                    "training_stage": "star_agent_wiseft",
                    "wiseft_alpha": alpha,
                    "model_state_dict": blended_out,
                },
                w_path,
            )
            wiseft_paths[label] = w_path
        return final_path, wiseft_paths

    def _upload_to_hf(
        self,
        *,
        final_path: Path,
        wiseft_paths: dict[str, Path],
        summary_path: Path,
    ) -> list[str]:
        hf_repo = (getattr(self.args, "hf_repo", "") or "").strip()
        if not hf_repo:
            return []
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(hf_repo, private=True, exist_ok=True)
        subdir = (getattr(self.args, "hf_subdir", "") or "").strip("/")
        uploaded: list[str] = []
        for path in [final_path, *wiseft_paths.values(), summary_path]:
            repo_path = f"{subdir}/{path.name}" if subdir else path.name
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=repo_path,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"Upload STaR artifact {repo_path}",
            )
            uploaded.append(repo_path)
        return uploaded

    def _sample_microbatch(
        self,
        examples: list[EncodedStarExample],
        order: list[int],
        cursor: int,
        rng: random.Random,
    ) -> tuple[list[EncodedStarExample], int]:
        batch: list[EncodedStarExample] = []
        for _ in range(self.args.batch_size):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            batch.append(examples[order[cursor]])
            cursor += 1
        return batch, cursor

    def _run_train_step(
        self,
        *,
        model: OSRTForCausalLM,
        cfg: OSRTConfig,
        opt: torch.optim.Optimizer,
        examples: list[EncodedStarExample],
        order: list[int],
        cursor: int,
        rng: random.Random,
        lr: float,
    ) -> tuple[float, int, bool]:
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_toks = 0
        for _ in range(self.args.grad_accum):
            batch, cursor = self._sample_microbatch(examples, order, cursor, rng)
            x, y = collate_star_batch(batch, pad_id=self.pad_id, device=self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                out = model(x, return_logits=True)
                loss, valid = compute_masked_ce_loss(out.logits, y, real_vocab_size=cfg.real_vocab_size)
            if valid > 0:
                (loss / self.args.grad_accum).backward()
                step_loss_sum += float(loss.detach().item()) * valid
                step_toks += valid
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        skipped = not bool(torch.isfinite(gn))
        if skipped:
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
        return step_loss_sum / max(step_toks, 1), cursor, skipped

    def run(self) -> dict[str, Any]:
        torch.manual_seed(self.args.seed)
        split = self._build_split()
        model, cfg, base_sd_cpu = self._load_model()
        opt = self._build_optimizer(model)
        rng = random.Random(self.args.seed)
        order = list(range(len(split.train_examples)))
        cursor = 0
        nonfinite_skips = 0
        t0 = time.time()

        print(
            f"[star] run={self.args.run_id or 'default'} | train={len(split.train_examples)} "
            f"val={len(split.val_examples)} dropped_len={split.rejection_counts.get('dropped_for_length', 0)} "
            f"| steps={self.args.steps} max_seq_len={self.args.max_seq_len} "
            f"bf16={self.args.save_bf16} device={self.device}",
            flush=True,
        )

        val_start = self._eval_loss(model, cfg, split.val_examples)
        last_train_loss = 0.0
        last_val_loss = val_start
        log_interval = int(getattr(self.args, "log_interval", 10))

        for step in range(1, self.args.steps + 1):
            lr = _cosine_lr(
                step,
                self.args.steps,
                self.args.lr,
                self.args.warmup_steps,
                self.args.min_lr_ratio,
            )
            last_train_loss, cursor, skipped = self._run_train_step(
                model=model,
                cfg=cfg,
                opt=opt,
                examples=split.train_examples,
                order=order,
                cursor=cursor,
                rng=rng,
                lr=lr,
            )
            nonfinite_skips += int(skipped)
            did_eval = self.args.eval_interval > 0 and (
                step % self.args.eval_interval == 0 or step == self.args.steps
            )
            if did_eval:
                last_val_loss = self._eval_loss(model, cfg, split.val_examples)
            if step == 1 or step == self.args.steps or did_eval or (log_interval > 0 and step % log_interval == 0):
                val_str = f"{last_val_loss:.4f}" if last_val_loss is not None else "n/a"
                print(
                    f"[star] step {step}/{self.args.steps} | train_loss {last_train_loss:.4f} "
                    f"| val_loss {val_str} | lr {lr:.2e} | elapsed {time.time() - t0:.1f}s",
                    flush=True,
                )

        trained_sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        final_path, wiseft_paths = self._save_checkpoints(
            cfg=cfg,
            split=split,
            base_sd_cpu=base_sd_cpu,
            trained_sd_cpu=trained_sd_cpu,
        )
        first_wiseft = next(iter(wiseft_paths.values()), None)
        summary = {
            "final_ckpt": str(final_path),
            "wiseft_ckpt": str(first_wiseft) if first_wiseft else None,
            "wiseft_ckpts": {k: str(v) for k, v in wiseft_paths.items()},
            "saved_dtype": "bfloat16" if self.args.save_bf16 else "float32",
            "steps": self.args.steps,
            "train_loss": round(last_train_loss, 4),
            "val_loss_start": round(val_start, 4) if val_start is not None else None,
            "val_loss_end": round(last_val_loss, 4) if last_val_loss is not None else None,
            "nonfinite_skips": nonfinite_skips,
            "dropped_for_length": int(split.rejection_counts.get("dropped_for_length", 0)),
            "train_families": len(split.train_families),
            "val_families": len(split.val_families),
            "train_examples": len(split.train_examples),
            "val_examples": len(split.val_examples),
            "train_mix": split.train_mix,
            "val_mix": split.val_mix,
            "rejection_counts": split.rejection_counts,
            "elapsed_s": round(time.time() - t0, 2),
            "provenance": collect_eval_provenance(
                self.args.ckpt,
                "train_star_agent",
                TRAINER_VERSION,
                settings=vars(self.args),
            ),
        }
        summary_path = self.out_dir / f"{self.ckpt_prefix}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        uploaded = self._upload_to_hf(
            final_path=final_path,
            wiseft_paths=wiseft_paths,
            summary_path=summary_path,
        )
        if uploaded:
            summary["hf_uploads"] = uploaded
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _parse_args(argv)
    trainer = StarAgentTrainer(args)
    summary = trainer.run()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
