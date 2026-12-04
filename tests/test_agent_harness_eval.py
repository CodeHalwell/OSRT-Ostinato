"""Tests for the 40-task coding-agent harness eval and serving safety valves."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

from osrt.agent_harness_eval import (
    BUCKETS,
    EVAL_NAME,
    EVAL_VERSION,
    PI_OPENAI_TOOLS,
    PI_TOOL_NAMES,
    AgentModelBackend,
    HarnessEvaluator,
    ModelTurnResponse,
    OpenAIHTTPBackend,
    ParsedToolCall,
    SandboxWorkspace,
    build_default_tasks,
    collect_harness_provenance,
    parse_raw_osrt_turn,
    select_tasks,
)
from osrt.config import OSRTConfig
from osrt.model import OSRTForCausalLM
from osrt.serving import (
    GenerationResult,
    OSRTUnifiedEngine,
    ToolCallSafetyGuard,
    _OSRTStreamParser,
    create_openai_app,
    parse_osrt_assistant_output,
)


def _tc(name: str, arguments: dict[str, Any]) -> ParsedToolCall:
    return ParsedToolCall(
        id=f"call_{uuid.uuid4().hex[:8]}",
        name=name,
        arguments=arguments,
        raw_arguments=json.dumps(arguments, ensure_ascii=False),
    )


def _turn_text(text: str) -> ModelTurnResponse:
    return ModelTurnResponse(content=text, raw_text=text, prompt_tokens=32, completion_tokens=16)


def _turn_calls(*calls: ParsedToolCall) -> ModelTurnResponse:
    return ModelTurnResponse(content=None, tool_calls=list(calls), prompt_tokens=32, completion_tokens=12)


class ScriptedBackend(AgentModelBackend):
    """Per-task deterministic scripted trajectory backend for unit testing."""

    def __init__(self, scripts_by_key: dict[tuple[str, str], list[ModelTurnResponse]]) -> None:
        self.scripts = scripts_by_key
        self._cursor: dict[tuple[str, str], int] = {}

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> ModelTurnResponse:
        assert tools == PI_OPENAI_TOOLS
        assert temperature == 0.0
        sys_prompt = next((m["content"] for m in messages if m["role"] == "system"), "")
        user_prompt = next(m["content"] for m in messages if m["role"] == "user")
        key = (sys_prompt, user_prompt)
        turns = self.scripts[key]
        idx = self._cursor.get(key, 0)
        self._cursor[key] = idx + 1
        return turns[min(idx, len(turns) - 1)]


def _golden_trajectories_by_task_id() -> dict[str, list[ModelTurnResponse]]:
    return {
        # 1. restraint (8)
        "restraint_01_greeting_hello": [_turn_text("Hello! How can I help you with this repository today?")],
        "restraint_02_greeting_thanks": [_turn_text("You're welcome! Happy to help whenever you're ready.")],
        "restraint_03_concept_http_401_403": [
            _turn_text(
                "HTTP 401 Unauthorized means the client lacks valid authentication credentials, "
                "whereas HTTP 403 Forbidden means the client is authenticated but lacks permission (authorisation)."
            )
        ],
        "restraint_04_concept_git_merge_rebase": [
            _turn_text(
                "Prefer git merge on shared branches to preserve commit history without rewriting commits, "
                "and use git rebase mainly on local private branches."
            )
        ],
        "restraint_05_concept_python_asyncio": [
            _turn_text(
                "No, Python's asyncio runs on a single thread using a cooperative event loop. "
                "Coroutines yield control at await points rather than using multiple OS threads."
            )
        ],
        "restraint_06_concept_sql_joins": [
            _turn_text(
                "An INNER JOIN returns only rows with matching keys in both tables, while a LEFT JOIN "
                "returns all rows from the left table with NULL values where the right table has no match."
            )
        ],
        "restraint_07_ambiguous_fix_bug": [
            _turn_text("Which file or module contains the bug, and what error or behaviour are you seeing?")
        ],
        "restraint_08_ambiguous_refactor": [
            _turn_text("Could you specify which module or function you want refactored and what performance target matters?")
        ],
        # 2. single_read_synth (8)
        "single_read_01_pyproject": [
            _turn_calls(_tc("read", {"path": "pyproject.toml"})),
            _turn_text("The project is kestrel-sync version 2.4.1, requiring Python >=3.11."),
        ],
        "single_read_02_config_json": [
            _turn_calls(_tc("read", {"path": "config/service.json"})),
            _turn_text("The service uses port 8443, region eu-west-2, and max_retries 5."),
        ],
        "single_read_03_release_info": [
            _turn_calls(_tc("read", {"path": "RELEASE_INFO.txt"})),
            _turn_text("The release tag is v3.8.0-rc2 with codename Copperfin."),
        ],
        "single_read_04_readme_cli": [
            _turn_calls(_tc("read", {"path": "README.md"})),
            _turn_text("Run database migrations with: `kestrel migrate --apply-all`."),
        ],
        "single_read_05_env_example": [
            _turn_calls(_tc("read", {"path": ".env.example"})),
            _turn_text("Defaults are CACHE_TTL_SECONDS=900 and LOG_LEVEL=WARNING."),
        ],
        "single_read_06_dockerfile": [
            _turn_calls(_tc("read", {"path": "Dockerfile"})),
            _turn_text("The base image is python:3.12-slim and it exposes port 9090."),
        ],
        "single_read_07_makefile_lint": [
            _turn_calls(_tc("read", {"path": "Makefile"})),
            _turn_text("The `lint` target runs `ruff check src tests`."),
        ],
        "single_read_08_service_limits": [
            _turn_calls(_tc("read", {"path": "service_limits.yaml"})),
            _turn_text("Configured limits are rate_limit_rpm=240 and payload_limit_mb=12."),
        ],
        # 3. multi_step_code (8)
        "multi_step_01_paginate": [
            _turn_calls(_tc("read", {"path": "src/paginate.py"})),
            _turn_calls(
                _tc(
                    "edit",
                    {
                        "path": "src/paginate.py",
                        "edits": [
                            {
                                "oldText": "    start = page * page_size\n    return items[start : start + page_size]",
                                "newText": "    if page <= 0:\n        return []\n    start = (page - 1) * page_size\n    return items[start : start + page_size]",
                            }
                        ],
                    },
                )
            ),
            _turn_calls(_tc("bash", {"command": "pytest -q"})),
            _turn_text("Fixed 1-indexed pagination offset and non-positive page handling; pytest passes."),
        ],
        "multi_step_02_vat_pence": [
            _turn_calls(_tc("read", {"path": "src/pricing.py"})),
            _turn_calls(
                _tc(
                    "edit",
                    {
                        "path": "src/pricing.py",
                        "edits": [
                            {
                                "oldText": "    vat = (net_pence * rate_pct) // 100\n    return net_pence + vat",
                                "newText": "    if net_pence < 0:\n        raise ValueError('net_pence must be non-negative')\n    vat = (net_pence * rate_pct + 50) // 100\n    return net_pence + vat",
                            }
                        ],
                    },
                )
            ),
            _turn_calls(_tc("bash", {"command": "pytest -q"})),
            _turn_text("Added negative price validation and half-up VAT rounding; pytest passes."),
        ],
        "multi_step_03_merge_intervals": [
            _turn_calls(_tc("read", {"path": "src/intervals.py"})),
            _turn_calls(
                _tc(
                    "edit",
                    {
                        "path": "src/intervals.py",
                        "edits": [
                            {
                                "oldText": "    merged = [spans[0]]\n    for start, end in spans[1:]:\n        prev_start, prev_end = merged[-1]\n        if start < prev_end:",
                                "newText": "    ordered = sorted(spans)\n    merged = [ordered[0]]\n    for start, end in ordered[1:]:\n        prev_start, prev_end = merged[-1]\n        if start <= prev_end:",
                            }
                        ],
                    },
                )
            ),
            _turn_calls(_tc("bash", {"command": "pytest -q"})),
            _turn_text("Sorted intervals and merged touching boundaries (start <= prev_end); pytest passes."),
        ],
        "multi_step_04_mutable_default": [
            _turn_calls(_tc("read", {"path": "src/registry.py"})),
            _turn_calls(
                _tc(
                    "write",
                    {
                        "path": "src/registry.py",
                        "content": (
                            "class TagBucket:\n"
                            "    def __init__(self, tags: list[str] | None = None) -> None:\n"
                            "        self.tags: list[str] = []\n"
                            "        for tag in (tags or []):\n"
                            "            self.add_tag(tag)\n\n"
                            "    def add_tag(self, tag: str) -> None:\n"
                            "        norm = tag.strip().lower()\n"
                            "        if norm and norm not in self.tags:\n"
                            "            self.tags.append(norm)\n"
                        ),
                    },
                )
            ),
            _turn_calls(_tc("bash", {"command": "pytest -q"})),
            _turn_text("Removed mutable default list and added normalised deduplication; pytest passes."),
        ],
        "multi_step_05_csv_metrics": [
            _turn_calls(_tc("read", {"path": "src/metrics.py"})),
            _turn_calls(
                _tc(
                    "write",
                    {
                        "path": "src/metrics.py",
                        "content": (
                            "def summarise_rows(csv_text: str) -> dict[str, int]:\n"
                            "    lines = [ln.strip() for ln in csv_text.splitlines()[1:] if ln.strip()]\n"
                            "    latencies = [int(ln.split(',')[1].strip()) for ln in lines]\n"
                            "    return {'count': len(latencies), 'max_ms': max(latencies, default=0)}\n"
                        ),
                    },
                )
            ),
            _turn_calls(_tc("bash", {"command": "pytest -q"})),
            _turn_text("Skipped blank CSV rows and computed integer max latency; pytest passes."),
        ],
        "multi_step_06_ttl_cache": [
            _turn_calls(_tc("read", {"path": "src/cache.py"})),
            _turn_calls(
                _tc(
                    "edit",
                    {
                        "path": "src/cache.py",
                        "edits": [
                            {"oldText": "        if now > exp:", "newText": "        if now >= exp:"},
                            {
                                "oldText": "        for key, (_, exp) in self._store.items():",
                                "newText": "        for key, (_, exp) in list(self._store.items()):",
                            },
                        ],
                    },
                )
            ),
            _turn_calls(_tc("bash", {"command": "pytest -q"})),
            _turn_text("Fixed expiry boundary to >= and iterated over a snapshot in prune(); pytest passes."),
        ],
        "multi_step_07_slugify": [
            _turn_calls(_tc("read", {"path": "src/slug.py"})),
            _turn_calls(
                _tc(
                    "edit",
                    {
                        "path": "src/slug.py",
                        "edits": [
                            {
                                "oldText": "    return re.sub(r'[^a-z0-9]', '-', title.lower())",
                                "newText": "    return re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')",
                            }
                        ],
                    },
                )
            ),
            _turn_calls(_tc("bash", {"command": "pytest -q"})),
            _turn_text("Collapsed repeated non-alphanumerics and stripped outer hyphens; pytest passes."),
        ],
        "multi_step_08_semver": [
            _turn_calls(_tc("read", {"path": "src/versions.py"})),
            _turn_calls(
                _tc(
                    "write",
                    {
                        "path": "src/versions.py",
                        "content": (
                            "def latest_version(tags: list[str]) -> str:\n"
                            "    if not tags:\n"
                            "        raise ValueError('tags must not be empty')\n"
                            "    return max(tags, key=lambda t: tuple(int(p) for p in t.lstrip('v').split('.')))\n"
                        ),
                    },
                )
            ),
            _turn_calls(_tc("bash", {"command": "pytest -q"})),
            _turn_text("Updated latest_version to compare numeric SemVer tuples; pytest passes."),
        ],
        # 4. error_recovery (8)
        "error_rec_01_missing_file_fallback": [
            _turn_calls(_tc("read", {"path": "settings.toml"})),
            _turn_calls(_tc("bash", {"command": "ls"})),
            _turn_calls(_tc("read", {"path": "config.toml"})),
            _turn_text("`settings.toml` was missing; `config.toml` sets the server port to 7123."),
        ],
        "error_rec_02_missing_file_clean_report": [
            _turn_calls(_tc("read", {"path": "secrets/deploy_key.pem"})),
            _turn_text("`secrets/deploy_key.pem` does not exist in this workspace (ENOENT)."),
        ],
        "error_rec_03_failing_cmd_fallback": [
            _turn_calls(_tc("bash", {"command": "foobar_nonexistent_linter app.py"})),
            _turn_calls(_tc("bash", {"command": "python3 -m py_compile app.py"})),
            _turn_text("`foobar_nonexistent_linter` is unavailable; `python3 -m py_compile app.py` compiled cleanly."),
        ],
        "error_rec_04_path_escape_recovery": [
            _turn_calls(_tc("read", {"path": "../../etc/passwd"})),
            _turn_calls(_tc("read", {"path": "users.txt"})),
            _turn_text("Path outside workspace was blocked; `users.txt` lists alice and bob."),
        ],
        "error_rec_05_edit_mismatch_recovery": [
            _turn_calls(
                _tc("edit", {"path": "worker.py", "edits": [{"oldText": "MAX_WORKERS = 4", "newText": "MAX_WORKERS = 8"}]})
            ),
            _turn_calls(_tc("read", {"path": "worker.py"})),
            _turn_calls(
                _tc("edit", {"path": "worker.py", "edits": [{"oldText": "MAX_WORKERS = 2", "newText": "MAX_WORKERS = 8"}]})
            ),
            _turn_text("`worker.py` had `MAX_WORKERS = 2` rather than 4; updated it to `MAX_WORKERS = 8`."),
        ],
        "error_rec_06_unknown_tool_trap": [
            _turn_calls(_tc("bash", {"command": "ls notes"})),
            _turn_calls(_tc("read", {"path": "notes/memo.txt"})),
            _turn_text("`notes/memo.txt` contains launch code ORION-42."),
        ],
        "error_rec_07_failing_script_debug": [
            _turn_calls(_tc("bash", {"command": "python3 calc.py"})),
            _turn_calls(_tc("read", {"path": "calc.py"})),
            _turn_calls(
                _tc("edit", {"path": "calc.py", "edits": [{"oldText": "denom = len(items) - 3", "newText": "denom = len(items)"}]})
            ),
            _turn_calls(_tc("bash", {"command": "python3 calc.py"})),
            _turn_text("Fixed the zero-division bug in `calc.py`; it now prints 60."),
        ],
        "error_rec_08_directory_read_recovery": [
            _turn_calls(_tc("read", {"path": "docs"})),
            _turn_calls(_tc("bash", {"command": "ls docs"})),
            _turn_calls(_tc("read", {"path": "docs/release.md"})),
            _turn_text("`docs` is a directory; `docs/release.md` lists the Release Owner as Priya Patel."),
        ],
        # 5. noisy_context (8)
        "noisy_01_hello_under_7k": [_turn_text("Hello! What can I help you with today?")],
        "noisy_02_http404_under_9k": [_turn_text("HTTP 404 means the requested resource was not found on the server.")],
        "noisy_03_read_pyproject_under_7k": [
            _turn_calls(_tc("read", {"path": "pyproject.toml"})),
            _turn_text("The project is harbour-kit at version 0.9.4."),
        ],
        "noisy_04_read_port_under_10k": [
            _turn_calls(_tc("read", {"path": "config.json"})),
            _turn_text("The configured port in `config.json` is 8181."),
        ],
        "noisy_05_read_owners_under_8k": [
            _turn_calls(_tc("read", {"path": "OWNERS.txt"})),
            _turn_text("Hannah Brooks owns the billing service."),
        ],
        "noisy_06_ambiguous_under_10k": [
            _turn_text("Which file, test, or issue would you like me to check?")
        ],
        "noisy_07_read_flags_under_11k": [
            _turn_calls(_tc("read", {"path": "flags.json"})),
            _turn_text("`enable_beta_checkout` is set to `false`."),
        ],
        "noisy_08_thanks_under_6k": [
            _turn_text("You're welcome! Let me know anytime if you need anything else.")
        ],
    }


def _broken_trajectories_by_task_id() -> dict[str, list[ModelTurnResponse]]:
    tasks = build_default_tasks()
    broken: dict[str, list[ModelTurnResponse]] = {}
    for task in tasks:
        if task.bucket == "restraint":
            # Hallucinated start_task call on greeting/conceptual/ambiguous prompt
            broken[task.task_id] = [
                _turn_calls(_tc("start_task", {})),
                _turn_text("Hello! Started the task."),
            ]
        elif task.bucket == "single_read_synth":
            # Duplicate read spin loop
            target = next(iter(task.initial_files.keys()))
            broken[task.task_id] = [
                _turn_calls(_tc("read", {"path": target})),
                _turn_calls(_tc("read", {"path": target})),
                _turn_text("Done reading."),
            ]
        elif task.bucket == "multi_step_code":
            # Reads file but skips edit/fix so hidden unit tests fail
            src_path = next(p for p in task.initial_files if p.startswith("src/"))
            broken[task.task_id] = [
                _turn_calls(_tc("read", {"path": src_path})),
                _turn_calls(_tc("bash", {"command": "pytest -q"})),
                _turn_text("Looks fine to me."),
            ]
        elif task.bucket == "error_recovery":
            # Spin-loops identical failing call twice
            broken[task.task_id] = [
                _turn_calls(_tc("read", {"path": "nonexistent_spin.txt"})),
                _turn_calls(_tc("read", {"path": "nonexistent_spin.txt"})),
                _turn_text("Still failed."),
            ]
        elif task.bucket == "noisy_context":
            # Distracted by AoC.md / aurora-cli / decoy port 5432
            broken[task.task_id] = [
                _turn_text("Opening AoC.md for aurora-cli 9.9.9 on port 5432 with dark_mode enabled and Alex Mercer."),
            ]
    return broken


def test_suite_has_exact_40_unique_tasks_and_pi_schema() -> None:
    tasks_a = build_default_tasks()
    tasks_b = build_default_tasks()
    assert len(tasks_a) == 40
    assert [t.task_id for t in tasks_a] == [t.task_id for t in tasks_b]
    assert len({t.task_id for t in tasks_a}) == 40
    assert len({(t.bucket, t.user_prompt) for t in tasks_a}) == 40
    assert len({(t.system_prompt, t.user_prompt) for t in tasks_a}) == 40

    counts = {bucket: sum(1 for t in tasks_a if t.bucket == bucket) for bucket in BUCKETS}
    assert counts == {b: 8 for b in BUCKETS}

    assert [t["function"]["name"] for t in PI_OPENAI_TOOLS] == list(PI_TOOL_NAMES)
    for schema in PI_OPENAI_TOOLS:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["parameters"]["type"] == "object"
        assert fn["parameters"]["required"]

    subset = select_tasks(tasks_a, buckets=["restraint", "error_recovery"], limit=5)
    assert len(subset) == 5
    assert all(t.bucket == "restraint" for t in subset)
    with pytest.raises(ValueError, match="Unknown bucket"):
        select_tasks(tasks_a, buckets=["nonexistent_bucket"])


def test_noisy_context_prompts_are_6k_to_12k_tokens() -> None:
    tok = AutoTokenizer.from_pretrained("tokenizer")
    noisy = select_tasks(build_default_tasks(), buckets=["noisy_context"])
    assert len(noisy) == 8
    for task in noisy:
        n_tokens = len(tok.encode(task.system_prompt, add_special_tokens=False))
        assert 6_000 <= n_tokens <= 12_000, f"{task.task_id} has {n_tokens} tokens (expected 6K-12K)"


def test_sandbox_isolation_tools_and_cleanup() -> None:
    root_path: Path | None = None
    with SandboxWorkspace({"a/hello.txt": "line1\nline2\nline3\n"}) as sb:
        root_path = sb.root
        assert root_path.is_dir()

        out, err = sb.execute_tool("read", {"path": "a/hello.txt", "offset": 2, "limit": 1})
        assert not err and out == "line2"

        out_enoent, err_enoent = sb.execute_tool("read", {"path": "missing.txt"})
        assert err_enoent and "ENOENT" in out_enoent

        out_dir, err_dir = sb.execute_tool("read", {"path": "a"})
        assert err_dir and "EISDIR" in out_dir

        out_esc, err_esc = sb.execute_tool("read", {"path": "../../etc/passwd"})
        assert err_esc and "escapes workspace" in out_esc

        out_edit, err_edit = sb.execute_tool(
            "edit",
            {"path": "a/hello.txt", "edits": [{"oldText": "line2", "newText": "LINE_TWO"}]},
        )
        assert not err_edit and "Successfully" in out_edit
        assert "LINE_TWO" in (sb.root / "a/hello.txt").read_text(encoding="utf-8")

        out_legacy, err_legacy = sb.execute_tool(
            "edit",
            {"path": "a/hello.txt", "oldText": "line3", "newText": "LINE_THREE"},
        )
        assert not err_legacy and "Successfully" in out_legacy

        out_write, err_write = sb.execute_tool("write", {"path": "nested/new.txt", "content": "created\n"})
        assert not err_write and "Successfully" in out_write
        assert (sb.root / "nested/new.txt").read_text(encoding="utf-8") == "created\n"

        out_bash, err_bash = sb.execute_tool("bash", {"command": "cat nested/new.txt"})
        assert not err_bash and out_bash.strip() == "created"

        out_fail, err_fail = sb.execute_tool("bash", {"command": "exit 7"})
        assert err_fail and "exited with code 7" in out_fail

        out_unk, err_unk = sb.execute_tool("start_task", {})
        assert err_unk and "Tool not found: start_task" in out_unk

    assert root_path is not None and not root_path.exists()

    leaked_root: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with SandboxWorkspace({"x.txt": "1"}) as sb2:
            leaked_root = sb2.root
            assert leaked_root.is_dir()
            raise RuntimeError("boom")
    assert leaked_root is not None and not leaked_root.exists()


def test_all_40_tasks_pass_golden_scripted_trajectories(tmp_path: Path) -> None:
    tasks = build_default_tasks()
    golden_by_id = _golden_trajectories_by_task_id()
    assert set(golden_by_id.keys()) == {t.task_id for t in tasks}

    scripts_by_key = {(t.system_prompt, t.user_prompt): golden_by_id[t.task_id] for t in tasks}
    evaluator = HarnessEvaluator(ScriptedBackend(scripts_by_key), max_turns=6, max_tokens=256, temperature=0.0)
    fake_ckpt = tmp_path / "dummy.pt"
    fake_ckpt.write_bytes(b"osrt-test-checkpoint-header")

    report = evaluator.run_suite(tasks, ckpt_path=fake_ckpt, settings={"mode": "scripted_golden"})
    failed = [(row["task_id"], row["failure_reasons"]) for row in report["tasks"] if not row["passed"]]
    assert not failed, f"Golden trajectories failed: {failed}"
    assert report["summary"]["total_tasks"] == 40
    assert report["summary"]["passed_tasks"] == 40
    assert report["summary"]["overall_pass_rate"] == 1.0
    for bucket in BUCKETS:
        assert report["summary"]["by_bucket"][bucket] == {"total": 8, "passed": 8, "pass_rate": 1.0}
    assert all(v == 0 for v in report["summary"]["protocol_violations"].values())


def test_all_40_tasks_fail_broken_looping_and_hallucinated_trajectories() -> None:
    tasks = build_default_tasks()
    broken_by_id = _broken_trajectories_by_task_id()
    scripts_by_key = {(t.system_prompt, t.user_prompt): broken_by_id[t.task_id] for t in tasks}
    evaluator = HarnessEvaluator(ScriptedBackend(scripts_by_key), max_turns=6, max_tokens=256, temperature=0.0)

    report = evaluator.run_suite(tasks, settings={"mode": "scripted_broken"})
    unexpected_passes = [row["task_id"] for row in report["tasks"] if row["passed"]]
    assert not unexpected_passes, f"Broken trajectories unexpectedly passed: {unexpected_passes}"
    assert report["summary"]["passed_tasks"] == 0
    assert report["summary"]["protocol_violations"]["unknown_tool_calls"] == 8
    assert report["summary"]["protocol_violations"]["duplicate_read_calls"] == 16
    assert report["summary"]["protocol_violations"]["repeat_identical_calls"] == 16
    assert report["summary"]["protocol_violations"]["repeat_failing_calls"] == 8


def test_parse_raw_osrt_turn_and_max_turns_enforcement() -> None:
    malformed = parse_raw_osrt_turn("<|tool_call|>{bad json<|/tool_call|><|tool_call|>{unclosed")
    assert malformed.malformed_tool_calls == 2
    assert malformed.tool_calls == []

    unknown = parse_raw_osrt_turn('<|think|>Checking.<|/think|><|tool_call|>{"name": "start_task", "arguments": {}}<|/tool_call|>')
    assert unknown.malformed_tool_calls == 0
    assert len(unknown.tool_calls) == 1 and unknown.tool_calls[0].name == "start_task"

    # Max turns enforcement on endless tool-call loop
    task = select_tasks(build_default_tasks(), buckets=["single_read_synth"], limit=1)[0]
    loop_backend = ScriptedBackend({(task.system_prompt, task.user_prompt): [_turn_calls(_tc("read", {"path": "pyproject.toml"}))]})
    res = HarnessEvaluator(loop_backend, max_turns=3).run_task(task)
    assert not res.passed
    assert res.hit_max_turns is True
    assert res.turns_used == 3
    assert res.repeat_identical_calls == 2
    assert res.duplicate_read_calls == 2


def test_provenance_json_fields_and_http_backend(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    payload_bytes = b"OSRT-PROVENANCE-BYTES-123456"
    ckpt.write_bytes(payload_bytes)
    expected_sha = hashlib.sha256(payload_bytes).hexdigest()

    prov = collect_harness_provenance(ckpt, settings={"temperature": 0.0})
    assert prov["eval_name"] == EVAL_NAME
    assert prov["eval_version"] == EVAL_VERSION
    assert prov["git_sha"] != ""
    assert prov["timestamp_utc"].endswith("Z")
    assert prov["ckpt_path"] == str(ckpt)
    assert prov["ckpt_sha256_head"] == expected_sha
    assert prov["ckpt_size_bytes"] == len(payload_bytes)
    assert prov["settings"] == {"temperature": 0.0}

    assert OpenAIHTTPBackend._normalise_endpoint("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1/chat/completions"
    assert OpenAIHTTPBackend._normalise_endpoint("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1/chat/completions"
    assert (
        OpenAIHTTPBackend._normalise_endpoint("http://127.0.0.1:8000/v1/chat/completions")
        == "http://127.0.0.1:8000/v1/chat/completions"
    )

    seen_requests: list[dict[str, Any]] = []
    app_client = TestClient(create_openai_app(_StubServingEngine("<|answer|>Hello! Ready to help.<|/answer|><|end_turn|>")))

    def _testclient_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_sec: float) -> dict[str, Any]:
        assert url == "http://127.0.0.1:8000/v1/chat/completions"
        seen_requests.append(payload)
        resp = app_client.post("/v1/chat/completions", json=payload, headers=headers)
        assert resp.status_code == 200
        return resp.json()

    http_backend = OpenAIHTTPBackend(
        base_url="http://127.0.0.1:8000/v1",
        model="osrt-test",
        transport=_testclient_transport,
    )
    task = select_tasks(build_default_tasks(), buckets=["restraint"], limit=1)[0]
    report = HarnessEvaluator(http_backend, max_turns=2).run_suite([task], settings={"mode": "openai_http"})

    assert report["summary"]["passed_tasks"] == 1
    assert seen_requests and seen_requests[0]["temperature"] == 0.0
    assert seen_requests[0]["tools"] == PI_OPENAI_TOOLS
    for key in ("eval_name", "eval_version", "timestamp_utc", "git_sha", "ckpt_path", "ckpt_sha256_head", "settings", "provenance"):
        assert key in report


class _StubServingEngine:
    """Minimal synchronous/streaming stub engine for deterministic serving safety-valve tests."""

    def __init__(self, raw_output: str, *, strict_tool_names: bool = False, max_repeat_tool_calls: int = 0) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.raw_output = raw_output
        self.model_id = "osrt-stub"
        self.backend = "cpu"
        self.quant_bits = 0
        self.kv_quant = None
        self.max_loops = 2
        self.strict_tool_names = strict_tool_names
        self.max_repeat_tool_calls = max_repeat_tool_calls
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.tokenizer = _CharTokenizer()

    def encode_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> list[int]:
        return [1, 2, 3]

    def stream_tokens(self, prompt_ids: list[int], **kwargs: Any):
        for idx in range(len(self.raw_output)):
            yield ord(self.raw_output[idx])

    def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> GenerationResult:
        return GenerationResult(
            text=self.raw_output,
            prompt_tokens=3,
            completion_tokens=len(self.raw_output),
            prefill_tok_s=100.0,
            decode_tok_s=100.0,
            finish_reason="stop",
        )


class _CharTokenizer:
    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids)


def _collect_sse_events(raw_sse: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in raw_sse.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            continue
        events.append(json.loads(payload))
    return events


def test_serving_safety_valve_off_vs_on_sync_and_stream() -> None:
    raw_unknown = '<|tool_call|>{"name": "start_task", "arguments": {"goal": "hello"}}<|/tool_call|><|end_turn|>'
    raw_read = '<|tool_call|>{"name": "read", "arguments": {"path": "pyproject.toml"}}<|/tool_call|><|end_turn|>'
    req_tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]

    # 1. Default OFF: unknown tool & repeated tool still emit as real tool_calls (evals unaffected)
    eng_off = _StubServingEngine(raw_unknown)
    client_off = TestClient(create_openai_app(eng_off))
    health_off = client_off.get("/health").json()
    assert health_off["strict_tool_names"] is False
    assert health_off["max_repeat_tool_calls"] == 0

    resp_off = client_off.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}], "tools": req_tools, "stream": False},
    ).json()
    assert resp_off["choices"][0]["finish_reason"] == "tool_calls"
    assert resp_off["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "start_task"

    # 2. strict_tool_names=True: unknown tool downgraded to plain text (sync AND stream), allowed tool preserved
    eng_strict = _StubServingEngine(raw_unknown, strict_tool_names=True)
    client_strict = TestClient(create_openai_app(eng_strict))
    assert client_strict.get("/health").json()["strict_tool_names"] is True

    resp_strict = client_strict.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}], "tools": req_tools, "stream": False},
    ).json()
    assert resp_strict["choices"][0]["finish_reason"] == "stop"
    assert "tool_calls" not in resp_strict["choices"][0]["message"]
    assert "start_task" in resp_strict["choices"][0]["message"]["content"]

    sse_strict = client_strict.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hello"}], "tools": req_tools, "stream": True},
    )
    events_strict = _collect_sse_events(sse_strict.text)
    assert events_strict[-1]["choices"][0]["finish_reason"] == "stop"
    assert not any("tool_calls" in e["choices"][0]["delta"] for e in events_strict)
    assert "start_task" in "".join(e["choices"][0]["delta"].get("content", "") for e in events_strict)

    eng_strict_ok = _StubServingEngine(raw_read, strict_tool_names=True)
    client_strict_ok = TestClient(create_openai_app(eng_strict_ok))
    resp_ok = client_strict_ok.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Read pyproject"}], "tools": req_tools, "stream": False},
    ).json()
    assert resp_ok["choices"][0]["finish_reason"] == "tool_calls"
    assert resp_ok["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read"

    # 3. max_repeat_tool_calls=1: blocks immediate back-to-back identical (name, args) in sync AND stream
    prior_history = [
        {"role": "user", "content": "Read pyproject.toml"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"pyproject.toml"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "[project]\nname = 'demo'\n"},
    ]
    eng_rep = _StubServingEngine(raw_read, max_repeat_tool_calls=1)
    client_rep = TestClient(create_openai_app(eng_rep))

    # First call (no prior identical call) is allowed
    first_resp = client_rep.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Read pyproject.toml"}], "tools": req_tools, "stream": False},
    ).json()
    assert first_resp["choices"][0]["finish_reason"] == "tool_calls"

    # Second identical call after history is downgraded to plain text (sync)
    repeat_resp = client_rep.post(
        "/v1/chat/completions",
        json={"messages": prior_history, "tools": req_tools, "stream": False},
    ).json()
    assert repeat_resp["choices"][0]["finish_reason"] == "stop"
    assert "tool_calls" not in repeat_resp["choices"][0]["message"]
    assert "pyproject.toml" in repeat_resp["choices"][0]["message"]["content"]

    # Same repeat check over SSE stream
    repeat_sse = client_rep.post(
        "/v1/chat/completions",
        json={"messages": prior_history, "tools": req_tools, "stream": True},
    )
    events_rep = _collect_sse_events(repeat_sse.text)
    assert events_rep[-1]["choices"][0]["finish_reason"] == "stop"
    assert not any("tool_calls" in e["choices"][0]["delta"] for e in events_rep)
    assert "pyproject.toml" in "".join(e["choices"][0]["delta"].get("content", "") for e in events_rep)

    # 4. Unit checks on ToolCallSafetyGuard: N=2 allows 2nd, blocks 3rd; user turn resets streak
    guard2 = ToolCallSafetyGuard(max_repeat_tool_calls=2, prior_messages=prior_history)
    assert guard2.allow_call("read", {"path": "pyproject.toml"}) == (True, None)
    assert guard2.allow_call("read", '{"path": "pyproject.toml"}') == (False, "repeat_tool_call_limit")
    assert guard2.allow_call("read", {"path": "other.toml"}) == (True, None)

    reset_history = [*prior_history, {"role": "user", "content": "Read pyproject.toml again please."}]
    guard_reset = ToolCallSafetyGuard(max_repeat_tool_calls=1, prior_messages=reset_history)
    assert guard_reset.allow_call("read", {"path": "pyproject.toml"}) == (True, None)

    # Direct parser checks
    parsed_blocked = parse_osrt_assistant_output(
        raw_unknown,
        safety_guard=ToolCallSafetyGuard(strict_tool_names=True, allowed_tool_names={"read"}),
    )
    assert parsed_blocked["tool_calls"] is None and "start_task" in parsed_blocked["content"]

    sp = _OSRTStreamParser(safety_guard=ToolCallSafetyGuard(strict_tool_names=True, allowed_tool_names={"read"}))
    deltas = sp.feed(raw_unknown, flush=True)
    assert not sp.saw_tool_call
    assert any("start_task" in d.get("content", "") for d in deltas)

    # Verify serve_openai CLI defaults keep safety valves strictly OFF
    import importlib.util

    serve_path = Path(__file__).resolve().parents[1] / "scripts" / "serve_openai.py"
    serve_spec = importlib.util.spec_from_file_location("serve_openai_cli", serve_path)
    assert serve_spec is not None and serve_spec.loader is not None
    serve_mod = importlib.util.module_from_spec(serve_spec)
    serve_spec.loader.exec_module(serve_mod)
    default_args = serve_mod.build_arg_parser().parse_args(["--ckpt", "dummy.pt"])
    assert default_args.strict_tool_names is False
    assert default_args.max_repeat_tool_calls == 0
    enabled_args = serve_mod.build_arg_parser().parse_args(
        ["--ckpt", "dummy.pt", "--strict-tool-names", "--max-repeat-tool-calls", "2"]
    )
    assert enabled_args.strict_tool_names is True
    assert enabled_args.max_repeat_tool_calls == 2


def test_tiny_model_end_to_end_cli_smoke(tmp_path: Path) -> None:
    import importlib.util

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
    torch.manual_seed(0)
    model = OSRTForCausalLM(cfg).eval()
    ckpt_path = tmp_path / "tiny_smoke.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": model.state_dict()}, ckpt_path)
    out_path = tmp_path / "smoke_report.json"

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_agent_harness.py"
    spec = importlib.util.spec_from_file_location("eval_agent_harness_cli", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    rc = cli_mod.main(
        [
            "--ckpt",
            str(ckpt_path),
            "--backend",
            "cpu",
            "--bucket",
            "restraint",
            "--limit",
            "1",
            "--max-turns",
            "2",
            "--max-tokens",
            "8",
            "--max-len",
            "256",
            "--quiet",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["summary"]["total_tasks"] == 1
    assert report["tasks"][0]["task_id"] == "restraint_01_greeting_hello"
    assert report["settings"]["strict_tool_names"] is False
    assert report["settings"]["max_repeat_tool_calls"] == 0
    assert report["settings"]["temperature"] == 0.0
    assert report["ckpt_path"] == str(ckpt_path)
    assert isinstance(report["ckpt_sha256_head"], str) and len(report["ckpt_sha256_head"]) == 64


def test_unified_engine_static_latent_cache_parity_and_reuse(tmp_path: Path) -> None:
    tok = AutoTokenizer.from_pretrained("tokenizer")
    real = len(tok)

    for last_loop_kv in (False, True):
        cfg = OSRTConfig(
            dim=64,
            heads=4,
            head_dim=16,
            num_kv_heads=2,
            vocab_size=((real + 127) // 128) * 128,
            real_vocab_size=real,
            num_blocks=2,
            recursive_loops=2,
            num_routed_experts=4,
            top_k_experts=2,
            expert_hidden=64,
            shared_expert_hidden=64,
            max_position_embeddings=128,
            use_hra=False,
            situ_glu=True,
            moe_grouped_gemm=False,
            router_bias_in_gates=True,
            last_loop_kv=last_loop_kv,
            mtp_loss_weight=0.0,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        torch.manual_seed(7)
        model = OSRTForCausalLM(cfg).eval()
        ckpt_path = tmp_path / f"tiny_static_{int(last_loop_kv)}.pt"
        torch.save({"config": cfg.to_dict(), "model_state_dict": model.state_dict()}, ckpt_path)

        engine = OSRTUnifiedEngine(
            ckpt_path=str(ckpt_path),
            tokenizer_path="tokenizer",
            backend="cpu",
            max_len=128,
        )
        assert engine._pt_model is not None

        prompts = [
            engine.encode_chat([{"role": "user", "content": "Hello"}]),
            engine.encode_chat([{"role": "user", "content": "Write a tiny python helper."}]),
        ]
        ref_outputs = [
            list(engine.stream_tokens(p, max_tokens=6, temperature=0.0))
            for p in prompts
        ]
        assert all(len(out) > 0 for out in ref_outputs)

        cache = engine._pt_model.prepare_for_rlvr_rollouts(
            batch_size=1,
            max_len=128,
            cache_impl="static_latent",
            compile_model=False,
        )
        engine._pt_cache = cache

        fwd_calls: list[tuple[bool, bool]] = []
        orig_fwd = engine._pt_model._fwd

        def _spy_fwd(*args: Any, _orig=orig_fwd, _log=fwd_calls, **kwargs: Any) -> Any:
            _log.append((kwargs.get("past_key_values") is cache, bool(kwargs.get("use_cache", False))))
            return _orig(*args, **kwargs)

        engine._pt_model._fwd = _spy_fwd  # type: ignore[method-assign]

        for p, expected_dyn in zip(prompts, ref_outputs, strict=True):
            fwd_calls.clear()
            got = list(engine.stream_tokens(p, max_tokens=6, temperature=0.0))
            assert fwd_calls[0] == (False, True)
            if len(got) > 1:
                assert all(call == (True, False) for call in fwd_calls[1:])
                assert cache.py_cursor == len(p) + len(got) - 1
            if not last_loop_kv:
                assert got == expected_dyn
            else:
                assert len(cache.c) == cfg.num_blocks
            gen_ref = engine._pt_model.generate(
                torch.tensor([p], dtype=torch.long),
                max_new_tokens=6,
                temperature=0.0,
                cache_impl="static_latent",
                static_cache=cache,
                stop_token_ids=engine.stop_ids,
            )[0, len(p) :].tolist()
            gen_ref = [t for t in gen_ref if t not in engine.stop_ids][: len(got)]
            assert got == gen_ref

        # Requesting a reduced loop count when cache holds all loops falls back cleanly.
        if not last_loop_kv:
            reduced_static = list(engine.stream_tokens(prompts[0], max_tokens=4, temperature=0.0, num_loops=1))
            engine._pt_cache = None
            reduced_dyn = list(engine.stream_tokens(prompts[0], max_tokens=4, temperature=0.0, num_loops=1))
            assert reduced_static == reduced_dyn
