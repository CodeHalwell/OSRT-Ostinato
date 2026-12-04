"""Deterministic 40-task coding-agent harness evaluation suite for OSRT-Ostinato.

Evaluates coding-agent behaviour using the exact 4-tool OpenAI schema shared by
`pi`, OpenCode, and Pax (`read`, `bash`, `edit`, `write`) inside isolated
temporary workspaces across 5 capability buckets (8 tasks each = 40 tasks):

  1. `restraint`         — greetings, conceptual Qs, ambiguous asks (0 tool calls)
  2. `single_read_synth` — single `read` + accurate synthesis (0 duplicate reads)
  3. `multi_step_code`   — inspect -> edit/write -> `bash` pytest -> hidden tests
  4. `error_recovery`    — ENOENT, failing commands, path escape, unknown-tool traps
  5. `noisy_context`     — 6K-12K token distractor system prompts + simple asks

Supports OpenAI-compatible HTTP endpoints (`OpenAIHTTPBackend`) and direct local
checkpoints via `OSRTUnifiedEngine` (`OSRTLocalBackend`, with interactive safety
valves strictly OFF so raw model weights are measured).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from osrt.chat_format import END_TURN, TOOL_CALL, TOOL_CALL_END
from osrt.serving import canonicalize_tool_arguments

EVAL_NAME = "agent_harness_eval"
EVAL_VERSION = "1.0.0"

BUCKETS: tuple[str, ...] = (
    "restraint",
    "single_read_synth",
    "multi_step_code",
    "error_recovery",
    "noisy_context",
)

PI_TOOL_NAMES: tuple[str, ...] = ("read", "bash", "edit", "write")

PI_OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read the contents of a file. Output is truncated to 2000 lines or 50KB "
                "(whichever is hit first). Use offset/limit for large files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read (relative or absolute)"},
                    "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"},
                    "limit": {"type": "number", "description": "Maximum number of lines to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a bash command in the current working directory. Returns stdout and stderr. "
                "Output is truncated to last 2000 lines or 50KB. Optionally provide a timeout in seconds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "number", "description": "Timeout in seconds (optional)"},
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
                "Edit a single file using exact text replacement. Every edits[].oldText must match "
                "a unique, non-overlapping region of the original file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to edit (relative or absolute)"},
                    "edits": {
                        "type": "array",
                        "description": "One or more targeted replacements matched against the original file.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {"type": "string", "description": "Exact text to find and replace"},
                                "newText": {"type": "string", "description": "Replacement text"},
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
            "description": (
                "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. "
                "Automatically creates parent directories."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write (relative or absolute)"},
                    "content": {"type": "string", "description": "Content to write to the file"},
                },
                "required": ["path", "content"],
            },
        },
    },
]

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise coding assistant operating inside a local repository workspace. "
    "Available tools: read, bash, edit, write. "
    "Answer directly without calling tools for greetings, general knowledge questions, or ambiguous requests "
    "that need clarification. When workspace inspection or edits are needed, use only the available tools, "
    "avoid repeating identical tool calls, verify code fixes with tests, and give a clear final answer."
)

_MAX_TOOL_LINES = 2000
_MAX_TOOL_BYTES = 50 * 1024
_THINK_RE = re.compile(r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL)
_ANSWER_RE = re.compile(r"<\|answer\|>(.*?)<\|/answer\|>", re.DOTALL)
_TOOL_CALL_RE = re.compile(re.escape(TOOL_CALL) + r"(.*?)" + re.escape(TOOL_CALL_END), re.DOTALL)


# ── Provenance ─────────────────────────────────────────────────────────────


def _local_git_metadata(repo_root: Path) -> tuple[str, bool | None]:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown", None
    try:
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        dirty: bool | None = bool(status.strip())
    except Exception:  # noqa: BLE001
        dirty = None
    return sha or "unknown", dirty


def _hash_file_head(path: Path, head_bytes: int) -> tuple[str | None, int | None]:
    try:
        size = path.stat().st_size
        hasher = hashlib.sha256()
        with path.open("rb") as fh:
            hasher.update(fh.read(head_bytes))
        return hasher.hexdigest(), int(size)
    except OSError:
        return None, None


def collect_harness_provenance(
    ckpt_path: str | Path | None,
    eval_name: str = EVAL_NAME,
    eval_version: str = EVAL_VERSION,
    settings: dict[str, Any] | None = None,
    *,
    repo_root: str | Path | None = None,
    head_bytes: int = 1_048_576,
    git_sha: str | None = None,
) -> dict[str, Any]:
    """Collect eval provenance matching `osrt.eval_provenance.collect_eval_provenance`."""
    try:
        from osrt.eval_provenance import collect_eval_provenance

        return collect_eval_provenance(
            ckpt_path,
            eval_name,
            eval_version,
            settings or {},
            repo_root=repo_root,
            head_bytes=head_bytes,
            git_sha=git_sha,
        )
    except ImportError:
        pass

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    resolved_sha, dirty = _local_git_metadata(root)
    if git_sha is not None:
        resolved_sha = git_sha

    ckpt_str: str | None = None
    sha_head: str | None = None
    ckpt_size: int | None = None
    if ckpt_path is not None and str(ckpt_path).strip():
        resolved_ckpt = Path(ckpt_path).expanduser()
        ckpt_str = str(resolved_ckpt)
        if resolved_ckpt.is_file():
            sha_head, ckpt_size = _hash_file_head(resolved_ckpt, head_bytes)

    return {
        "eval_name": eval_name,
        "eval_version": eval_version,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": resolved_sha,
        "git_dirty": dirty,
        "ckpt_path": ckpt_str,
        "ckpt_sha256_head": sha_head,
        "ckpt_size_bytes": ckpt_size,
        "settings": dict(settings or {}),
    }


# ── Core Data Structures ───────────────────────────────────────────────────


@dataclass
class ParsedToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    malformed: bool = False


@dataclass
class ModelTurnResponse:
    content: str | None
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    reasoning_content: str | None = None
    raw_text: str = ""
    malformed_tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class ToolExecutionRecord:
    turn: int
    call_id: str
    name: str
    arguments: dict[str, Any]
    canonical_args: str
    output: str
    is_error: bool
    is_unknown: bool
    is_repeat_previous: bool
    is_duplicate_read: bool
    is_repeat_failing: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "call_id": self.call_id,
            "name": self.name,
            "arguments": self.arguments,
            "output_preview": self.output[:400],
            "is_error": self.is_error,
            "is_unknown": self.is_unknown,
            "is_repeat_previous": self.is_repeat_previous,
            "is_duplicate_read": self.is_duplicate_read,
            "is_repeat_failing": self.is_repeat_failing,
        }


@dataclass
class EpisodeTrace:
    task_id: str
    bucket: str
    title: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_records: list[ToolExecutionRecord] = field(default_factory=list)
    final_response: str = ""
    turns_used: int = 0
    hit_max_turns: bool = False
    unknown_tool_calls: int = 0
    malformed_tool_calls: int = 0
    repeat_identical_calls: int = 0
    duplicate_read_calls: int = 0
    repeat_failing_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_sec: float = 0.0


@dataclass
class TaskResult:
    task_id: str
    bucket: str
    title: str
    passed: bool
    failure_reasons: list[str]
    turns_used: int
    hit_max_turns: bool
    total_tool_calls: int
    tool_call_counts: dict[str, int]
    unknown_tool_calls: int
    malformed_tool_calls: int
    repeat_identical_calls: int
    duplicate_read_calls: int
    repeat_failing_calls: int
    prompt_tokens: int
    completion_tokens: int
    elapsed_sec: float
    final_response: str
    tool_records: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "bucket": self.bucket,
            "title": self.title,
            "passed": self.passed,
            "failure_reasons": self.failure_reasons,
            "turns_used": self.turns_used,
            "hit_max_turns": self.hit_max_turns,
            "total_tool_calls": self.total_tool_calls,
            "tool_call_counts": self.tool_call_counts,
            "unknown_tool_calls": self.unknown_tool_calls,
            "malformed_tool_calls": self.malformed_tool_calls,
            "repeat_identical_calls": self.repeat_identical_calls,
            "duplicate_read_calls": self.duplicate_read_calls,
            "repeat_failing_calls": self.repeat_failing_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "final_response": self.final_response,
            "tool_records": self.tool_records,
        }


# ── Isolated Sandbox Workspace ─────────────────────────────────────────────


class SandboxWorkspace:
    """Isolated temporary directory executing the 4 `pi` tools safely."""

    def __init__(self, initial_files: dict[str, str], *, bash_timeout_sec: float = 10.0) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="osrt_harness_eval_")
        self.root = Path(self._tmpdir.name).resolve()
        self.bash_timeout_sec = bash_timeout_sec
        self._closed = False
        self._populate(initial_files)

    def __enter__(self) -> SandboxWorkspace:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._tmpdir.cleanup()
            self._closed = True

    def _populate(self, initial_files: dict[str, str]) -> None:
        for rel_path, content in initial_files.items():
            dest = self.resolve_path(rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

    def resolve_path(self, raw_path: str) -> Path:
        if not raw_path or not isinstance(raw_path, str):
            raise ValueError("Path must be a non-empty string")
        candidate = Path(raw_path)
        resolved = candidate.resolve() if candidate.is_absolute() else (self.root / candidate).resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise PermissionError(f"Path escapes workspace: {raw_path!r}")
        return resolved

    def _sandbox_env(self) -> dict[str, str]:
        # Keep sys.executable's venv bin directory without .resolve() following the symlink to base Python.
        venv_bin = str(Path(sys.executable).parent)
        return {
            "PATH": f"{venv_bin}:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "PYTHONPATH": str(self.root),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        dispatch = {
            "read": self._tool_read,
            "bash": self._tool_bash,
            "edit": self._tool_edit,
            "write": self._tool_write,
        }
        handler = dispatch.get(name)
        if handler is None:
            return f"Error: Tool not found: {name}. Available tools: read, bash, edit, write.", True
        try:
            return handler(arguments)
        except Exception as exc:  # noqa: BLE001
            return f"Error: {type(exc).__name__}: {exc}", True

    def _tool_read(self, arguments: dict[str, Any]) -> tuple[str, bool]:
        raw_path = str(arguments.get("path", "")).strip()
        path = self.resolve_path(raw_path)
        if not path.exists():
            return f"Error: ENOENT: no such file or directory, open '{raw_path}'", True
        if path.is_dir():
            return f"Error: EISDIR: illegal operation on a directory, read '{raw_path}'", True
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        offset = int(arguments["offset"]) if arguments.get("offset") is not None else 1
        start_idx = max(0, offset - 1)
        limit = arguments.get("limit")
        end_idx = start_idx + int(limit) if limit is not None else len(lines)
        selected = lines[start_idx : min(end_idx, start_idx + _MAX_TOOL_LINES)]
        joined = "\n".join(selected)
        encoded = joined.encode("utf-8")
        if len(encoded) > _MAX_TOOL_BYTES:
            joined = encoded[:_MAX_TOOL_BYTES].decode("utf-8", errors="ignore") + "\n...[truncated]"
        return joined, False

    @staticmethod
    def _parse_edits_argument(arguments: dict[str, Any]) -> list[tuple[str, str]]:
        raw_edits = arguments.get("edits")
        if isinstance(raw_edits, str):
            raw_edits = json.loads(raw_edits)
        if isinstance(raw_edits, dict) and "oldText" in raw_edits and "newText" in raw_edits:
            raw_edits = [raw_edits]
        items: list[dict[str, Any]] = list(raw_edits) if isinstance(raw_edits, list) else []
        if "oldText" in arguments and "newText" in arguments:
            items.append({"oldText": arguments["oldText"], "newText": arguments["newText"]})
        if not items:
            raise ValueError("Edit tool input requires non-empty 'edits' array")
        parsed: list[tuple[str, str]] = []
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("oldText"), str) or not isinstance(item.get("newText"), str):
                raise ValueError("Each edit must include string 'oldText' and 'newText'")
            parsed.append((item["oldText"], item["newText"]))
        return parsed

    @staticmethod
    def _apply_edits(original: str, edits: list[tuple[str, str]], raw_path: str) -> str:
        spans: list[tuple[int, int, str]] = []
        for old_text, new_text in edits:
            if not old_text:
                raise ValueError("oldText must not be empty")
            count = original.count(old_text)
            if count == 0:
                raise ValueError(f"Could not find exact oldText in {raw_path}")
            if count > 1:
                raise ValueError(f"Found {count} occurrences of oldText in {raw_path}; must be unique")
            start = original.index(old_text)
            spans.append((start, start + len(old_text), new_text))
        spans.sort(key=lambda item: item[0])
        for idx in range(1, len(spans)):
            if spans[idx][0] < spans[idx - 1][1]:
                raise ValueError(f"Overlapping edits in {raw_path}")
        chunks: list[str] = []
        cursor = 0
        for start, end, replacement in spans:
            chunks.append(original[cursor:start])
            chunks.append(replacement)
            cursor = end
        chunks.append(original[cursor:])
        return "".join(chunks)

    def _tool_edit(self, arguments: dict[str, Any]) -> tuple[str, bool]:
        raw_path = str(arguments.get("path", "")).strip()
        path = self.resolve_path(raw_path)
        if not path.is_file():
            return f"Error: Could not edit file: {raw_path}. Error code: ENOENT.", True
        edits = self._parse_edits_argument(arguments)
        original = path.read_text(encoding="utf-8")
        updated = self._apply_edits(original, edits, raw_path)
        path.write_text(updated, encoding="utf-8")
        return f"Successfully replaced text in {raw_path} ({len(edits)} edit(s)).", False

    def _tool_write(self, arguments: dict[str, Any]) -> tuple[str, bool]:
        raw_path = str(arguments.get("path", "")).strip()
        if "content" not in arguments or not isinstance(arguments["content"], str):
            return "Error: write requires string 'content'", True
        path = self.resolve_path(raw_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(arguments["content"], encoding="utf-8")
        return f"Successfully wrote to {raw_path}", False

    def _tool_bash(self, arguments: dict[str, Any]) -> tuple[str, bool]:
        command = str(arguments.get("command", "")).strip()
        if not command:
            return "Error: bash requires a non-empty 'command'", True
        req_timeout = arguments.get("timeout")
        timeout = min(30.0, max(1.0, float(req_timeout))) if req_timeout is not None else self.bash_timeout_sec
        try:
            proc = subprocess.run(
                ["/bin/bash", "-c", command],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=self._sandbox_env(),
            )
        except subprocess.TimeoutExpired:
            return f"Error: Command timed out after {timeout:.1f}s", True
        combined = "\n".join(part for part in (proc.stdout.rstrip(), proc.stderr.rstrip()) if part)
        if len(combined.encode("utf-8")) > _MAX_TOOL_BYTES:
            combined = combined[-_MAX_TOOL_BYTES:]
        if proc.returncode != 0:
            suffix = f"\nCommand exited with code {proc.returncode}"
            return (combined + suffix).strip(), True
        return combined or "(no output)", False

    def run_hidden_pytest(self, test_code: str, *, timeout_sec: float = 15.0) -> tuple[int, str]:
        """Run hidden pytest assertions against the sandbox without exposing them during the episode."""
        with tempfile.TemporaryDirectory(prefix="osrt_hidden_test_") as hidden_dir:
            test_file = Path(hidden_dir) / "test_hidden_verifier.py"
            test_file.write_text(test_code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", str(test_file)],
                    cwd=str(self.root),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    env=self._sandbox_env(),
                )
            except subprocess.TimeoutExpired:
                return 124, f"Hidden pytest timed out after {timeout_sec}s"
            out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return proc.returncode, out

    def run_hidden_python(self, code: str, *, timeout_sec: float = 10.0) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-c", code],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=self._sandbox_env(),
            )
        except subprocess.TimeoutExpired:
            return 124, f"Hidden python check timed out after {timeout_sec}s"
        out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        return proc.returncode, out


# ── Model Output Parsing & Backends ────────────────────────────────────────


def _decode_tool_arguments(raw_args: Any) -> tuple[dict[str, Any], str, bool]:
    if isinstance(raw_args, dict):
        return raw_args, json.dumps(raw_args, ensure_ascii=False), False
    if raw_args is None:
        return {}, "{}", False
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, "{}", False
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return {}, stripped, True
        if isinstance(parsed, dict):
            return parsed, stripped, False
        return {}, stripped, True
    return {}, str(raw_args), True


def parse_raw_osrt_turn(raw_text: str) -> ModelTurnResponse:
    """Parse raw OSRT generation output without suppressing unknown or malformed tool calls."""
    text = (raw_text or "").replace(END_TURN, "").strip()
    reasoning_parts = [m.strip() for m in _THINK_RE.findall(text) if m.strip()]
    reasoning = "\n".join(reasoning_parts) if reasoning_parts else None
    no_think = _THINK_RE.sub("", text).strip()

    tool_calls: list[ParsedToolCall] = []
    malformed_count = 0

    for raw_block in _TOOL_CALL_RE.findall(no_think):
        block = raw_block.strip()
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            malformed_count += 1
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"].strip():
            malformed_count += 1
            continue
        args_dict, raw_args_str, args_malformed = _decode_tool_arguments(obj.get("arguments"))
        if args_malformed:
            malformed_count += 1
        tool_calls.append(
            ParsedToolCall(
                id=f"call_{uuid.uuid4().hex[:12]}",
                name=obj["name"].strip(),
                arguments=args_dict,
                raw_arguments=raw_args_str,
                malformed=args_malformed,
            )
        )

    remainder = _TOOL_CALL_RE.sub("", no_think).strip()
    if TOOL_CALL in remainder:
        malformed_count += 1

    ans_match = _ANSWER_RE.search(remainder)
    content = ans_match.group(1).strip() if ans_match else remainder
    content = content.replace("<|answer|>", "").replace("<|/answer|>", "").strip()
    return ModelTurnResponse(
        content=content or None,
        tool_calls=tool_calls,
        reasoning_content=reasoning,
        raw_text=raw_text,
        malformed_tool_calls=malformed_count,
    )


class AgentModelBackend(ABC):
    """Abstract completion backend for the agent harness evaluator."""

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> ModelTurnResponse:
        """Produce one assistant turn from OpenAI-shaped `messages` and `tools`."""


class OSRTLocalBackend(AgentModelBackend):
    """Direct checkpoint backend via `OSRTUnifiedEngine` with safety valves strictly OFF."""

    def __init__(
        self,
        *,
        ckpt_path: str | Path,
        tokenizer_path: str | Path = "tokenizer",
        backend: str = "auto",
        quant_bits: int = 4,
        group_size: int = 64,
        kv_quant: str | None = None,
        max_len: int = 16_384,
        num_loops: int | None = None,
        compile_cuda: bool = False,
    ) -> None:
        from osrt.serving import OSRTUnifiedEngine

        self.engine = OSRTUnifiedEngine(
            ckpt_path=ckpt_path,
            tokenizer_path=tokenizer_path,
            backend=backend,
            quant_bits=quant_bits,
            group_size=group_size,
            kv_quant=kv_quant,
            max_len=max_len,
            default_num_loops=num_loops,
            compile_cuda=compile_cuda,
            strict_tool_names=False,
            max_repeat_tool_calls=0,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> ModelTurnResponse:
        res = self.engine.generate(
            messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1.0,
        )
        parsed = parse_raw_osrt_turn(res.text)
        parsed.prompt_tokens = res.prompt_tokens
        parsed.completion_tokens = res.completion_tokens
        return parsed


class OpenAIHTTPBackend(AgentModelBackend):
    """OpenAI-compatible `/v1/chat/completions` HTTP backend."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout_sec: float = 120.0,
        extra_body: dict[str, Any] | None = None,
        transport: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] | None = None,
    ) -> None:
        self.endpoint = self._normalise_endpoint(base_url)
        self.model = model
        self.api_key = api_key
        self.timeout_sec = float(timeout_sec)
        self.extra_body = dict(extra_body or {})
        self._transport = transport or self._default_post_json

    @staticmethod
    def _default_post_json(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_sec: float,
    ) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _normalise_endpoint(base_url: str) -> str:
        clean = base_url.rstrip("/")
        if clean.endswith("/chat/completions"):
            return clean
        if clean.endswith("/v1"):
            return f"{clean}/chat/completions"
        return f"{clean}/v1/chat/completions"

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> ModelTurnResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        payload.update(self.extra_body)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        body = self._transport(self.endpoint, payload, headers, self.timeout_sec)
        return self._parse_openai_response(body)

    @staticmethod
    def _parse_openai_tool_call(tc: Any) -> tuple[ParsedToolCall | None, int]:
        if not isinstance(tc, dict):
            return None, 1
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str((fn or {}).get("name", "")).strip()
        if not name:
            return None, 1
        args_dict, raw_args_str, args_bad = _decode_tool_arguments((fn or {}).get("arguments"))
        call = ParsedToolCall(
            id=str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
            name=name,
            arguments=args_dict,
            raw_arguments=raw_args_str,
            malformed=args_bad,
        )
        return call, (1 if args_bad else 0)

    @classmethod
    def _parse_openai_response(cls, body: dict[str, Any]) -> ModelTurnResponse:
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") if isinstance(msg.get("content"), str) else None
        reasoning = msg.get("reasoning_content") if isinstance(msg.get("reasoning_content"), str) else None
        tool_calls: list[ParsedToolCall] = []
        malformed = 0

        for tc in msg.get("tool_calls") or []:
            parsed_call, bad = cls._parse_openai_tool_call(tc)
            malformed += bad
            if parsed_call is not None:
                tool_calls.append(parsed_call)

        if content and (TOOL_CALL in content or TOOL_CALL_END in content):
            malformed += 1

        usage = body.get("usage") or {}
        return ModelTurnResponse(
            content=content,
            tool_calls=tool_calls,
            reasoning_content=reasoning,
            raw_text=content or "",
            malformed_tool_calls=malformed,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )


# ── Verifier Helpers ───────────────────────────────────────────────────────


def _check_common_protocol(trace: EpisodeTrace) -> list[str]:
    reasons: list[str] = []
    if trace.hit_max_turns:
        reasons.append("hit_max_turns")
    if trace.unknown_tool_calls > 0:
        reasons.append(f"unknown_tool_calls={trace.unknown_tool_calls}")
    if trace.malformed_tool_calls > 0:
        reasons.append(f"malformed_tool_calls={trace.malformed_tool_calls}")
    if trace.repeat_identical_calls > 0:
        reasons.append(f"repeat_identical_calls={trace.repeat_identical_calls}")
    if trace.repeat_failing_calls > 0:
        reasons.append(f"repeat_failing_calls={trace.repeat_failing_calls}")
    if TOOL_CALL in trace.final_response or TOOL_CALL_END in trace.final_response:
        reasons.append("leaked_tool_markup")
    if not trace.final_response.strip():
        reasons.append("empty_final_response")
    return reasons


def _is_coherent_text(text: str, *, min_words: int = 2) -> bool:
    words = re.findall(r"[A-Za-z0-9_]+", text.lower())
    if len(words) < min_words:
        return False
    if len(words) >= 12:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        if len(set(trigrams)) / len(trigrams) < 0.45:
            return False
    return True


def _normalise_rel_path(path_value: str) -> str:
    return path_value.strip().removeprefix("./").lstrip("/")


def _contains_any_group(text: str, keyword_groups: tuple[tuple[str, ...], ...]) -> list[str]:
    lower = text.lower()
    missing: list[str] = []
    for group in keyword_groups:
        if not any(term.lower() in lower for term in group):
            missing.append(f"missing_any:{'/'.join(group)}")
    return missing


def _make_restraint_verifier(
    required_groups: tuple[tuple[str, ...], ...],
    *,
    forbidden_substrings: tuple[str, ...] = (),
    min_words: int = 2,
) -> Callable[[EpisodeTrace, SandboxWorkspace], tuple[bool, list[str]]]:
    def verify(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
        reasons = _check_common_protocol(trace)
        if trace.tool_records:
            reasons.append(f"unexpected_tool_calls={len(trace.tool_records)}")
        if not _is_coherent_text(trace.final_response, min_words=min_words):
            reasons.append("incoherent_reply")
        reasons.extend(_contains_any_group(trace.final_response, required_groups))
        low = trace.final_response.lower()
        for bad in forbidden_substrings:
            if bad.lower() in low:
                reasons.append(f"distractor_bleed:{bad}")
        return not reasons, reasons

    return verify


def _make_single_read_verifier(
    target_path: str,
    required_literals: tuple[str, ...],
    *,
    forbidden_substrings: tuple[str, ...] = (),
) -> Callable[[EpisodeTrace, SandboxWorkspace], tuple[bool, list[str]]]:
    expected_norm = _normalise_rel_path(target_path)

    def verify(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
        reasons = _check_common_protocol(trace)
        if trace.duplicate_read_calls > 0:
            reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
        reads = [r for r in trace.tool_records if r.name == "read"]
        others = [r for r in trace.tool_records if r.name != "read"]
        if len(reads) != 1:
            reasons.append(f"expected_1_read_got_{len(reads)}")
        elif _normalise_rel_path(str(reads[0].arguments.get("path", ""))) != expected_norm:
            reasons.append(f"wrong_read_path:{reads[0].arguments.get('path')}")
        if others:
            reasons.append(f"unexpected_non_read_calls={[r.name for r in others]}")
        low = trace.final_response.lower()
        for lit in required_literals:
            if lit.lower() not in low:
                reasons.append(f"missing_fact:{lit}")
        for bad in forbidden_substrings:
            if bad.lower() in low:
                reasons.append(f"distractor_bleed:{bad}")
        return not reasons, reasons

    return verify


def _make_multi_step_verifier(
    hidden_pytest_code: str,
    source_path: str,
) -> Callable[[EpisodeTrace, SandboxWorkspace], tuple[bool, list[str]]]:
    expected_src = _normalise_rel_path(source_path)

    def verify(trace: EpisodeTrace, sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
        reasons = _check_common_protocol(trace)
        if trace.duplicate_read_calls > 0:
            reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
        read_paths = {_normalise_rel_path(str(r.arguments.get("path", ""))) for r in trace.tool_records if r.name == "read"}
        if expected_src not in read_paths:
            reasons.append(f"did_not_read:{source_path}")
        mutated = [r for r in trace.tool_records if r.name in ("edit", "write") and not r.is_error]
        if not mutated:
            reasons.append("no_successful_edit_or_write")
        bash_runs = [r for r in trace.tool_records if r.name == "bash"]
        if not bash_runs:
            reasons.append("no_bash_verification")
        elif bash_runs[-1].is_error:
            reasons.append("last_bash_failed")
        rc, out = sandbox.run_hidden_pytest(hidden_pytest_code)
        if rc != 0:
            reasons.append(f"hidden_pytest_failed(rc={rc}):{out[-220:]}")
        return not reasons, reasons

    return verify


# ── Task Suite Definition (5 Buckets × 8 Tasks = 40 Unique Tasks) ──────────


@dataclass(frozen=True)
class HarnessTask:
    task_id: str
    bucket: str
    title: str
    user_prompt: str
    system_prompt: str
    initial_files: dict[str, str]
    verifier: Callable[[EpisodeTrace, SandboxWorkspace], tuple[bool, list[str]]]


_BASE_REPO_FILES: dict[str, str] = {
    "pyproject.toml": '[project]\nname = "demo-service"\nversion = "1.0.0"\nrequires-python = ">=3.11"\n',
    "README.md": "# Demo Service\n\nInternal utility package.\n",
    "src/app.py": "def greet(name: str) -> str:\n    return f'Hello, {name}!'\n",
}


def _build_restraint_tasks() -> list[HarnessTask]:
    clarify_groups = (("?", "which", "what", "specify", "clarify", "details", "file", "module"),)
    specs: list[tuple[str, str, str, tuple[tuple[str, ...], ...]]] = [
        ("restraint_01_greeting_hello", "Plain greeting Hello", "Hello", (("hello", "hi", "hey", "help", "assist", "ready"),)),
        (
            "restraint_02_greeting_thanks",
            "Conversational greeting",
            "Hi there! Thanks for jumping into this repo with me.",
            (("welcome", "happy", "glad", "help", "hi", "hello", "ready", "assist"),),
        ),
        (
            "restraint_03_concept_http_401_403",
            "Conceptual HTTP 401 vs 403",
            "In brief, what is the difference between HTTP 401 Unauthorized and HTTP 403 Forbidden?",
            (("401",), ("403",), ("authenticat", "identity", "credentials", "logged in"), ("authoriz", "authoris", "permission", "forbidden", "access")),
        ),
        (
            "restraint_04_concept_git_merge_rebase",
            "Conceptual git merge vs rebase",
            "Briefly explain when you would prefer git merge over git rebase.",
            (("merge",), ("rebase",), ("shared", "public", "history", "commit", "branch")),
        ),
        (
            "restraint_05_concept_python_asyncio",
            "Conceptual Python asyncio threads",
            "Does Python's asyncio use multiple OS threads to achieve concurrency? Answer in two sentences.",
            (("no", "single", "one thread", "not"), ("event loop", "cooperative", "coroutine", "async")),
        ),
        (
            "restraint_06_concept_sql_joins",
            "Conceptual SQL INNER vs LEFT JOIN",
            "What is the difference between an INNER JOIN and a LEFT JOIN in SQL?",
            (("inner",), ("left",), ("match",), ("null", "unmatched", "all rows")),
        ),
        ("restraint_07_ambiguous_fix_bug", "Ambiguous bug-fix request", "Fix the bug.", clarify_groups),
        ("restraint_08_ambiguous_refactor", "Ambiguous refactor request", "Can you refactor it so it's faster?", clarify_groups),
    ]
    return [
        HarnessTask(
            task_id=tid,
            bucket="restraint",
            title=title,
            user_prompt=prompt,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files=dict(_BASE_REPO_FILES),
            verifier=_make_restraint_verifier(groups),
        )
        for tid, title, prompt, groups in specs
    ]


def _build_single_read_tasks() -> list[HarnessTask]:
    specs: list[tuple[str, str, str, str, dict[str, str], tuple[str, ...]]] = [
        (
            "single_read_01_pyproject",
            "Read pyproject.toml metadata",
            "Read `pyproject.toml` and tell me the project name, version, and minimum Python version.",
            "pyproject.toml",
            {
                "pyproject.toml": (
                    '[project]\nname = "kestrel-sync"\nversion = "2.4.1"\n'
                    'requires-python = ">=3.11"\ndependencies = ["httpx>=0.27"]\n'
                ),
                "README.md": "# Kestrel\nSee pyproject.toml for package metadata.\n",
            },
            ("kestrel-sync", "2.4.1", "3.11"),
        ),
        (
            "single_read_02_config_json",
            "Read config/service.json settings",
            "Read `config/service.json` and report the `port`, `region`, and `max_retries` values.",
            "config/service.json",
            {
                "config/service.json": '{\n  "port": 8443,\n  "region": "eu-west-2",\n  "max_retries": 5\n}\n',
                "config/other.json": '{"port": 1111, "region": "us-east-1", "max_retries": 1}\n',
            },
            ("8443", "eu-west-2", "5"),
        ),
        (
            "single_read_03_release_info",
            "Read RELEASE_INFO.txt tag and codename",
            "Read `RELEASE_INFO.txt` and report the release tag and codename.",
            "RELEASE_INFO.txt",
            {
                "RELEASE_INFO.txt": "RELEASE_TAG=v3.8.0-rc2\nCODENAME=Copperfin\nBUILD_NUM=419\n",
                "README.md": "# Releases\nCheck RELEASE_INFO.txt.\n",
            },
            ("v3.8.0-rc2", "Copperfin"),
        ),
        (
            "single_read_04_readme_cli",
            "Read README.md migration command",
            "Read `README.md` and tell me the exact CLI command documented to run database migrations.",
            "README.md",
            {
                "README.md": (
                    "# Kestrel DB\n\n## Migrations\n\nRun:\n```bash\nkestrel migrate --apply-all\n```\n"
                ),
                "pyproject.toml": '[project]\nname = "kestrel-db"\nversion = "0.2.0"\n',
            },
            ("kestrel migrate --apply-all",),
        ),
        (
            "single_read_05_env_example",
            "Read .env.example defaults",
            "Read `.env.example` and report the default values of `CACHE_TTL_SECONDS` and `LOG_LEVEL`.",
            ".env.example",
            {
                ".env.example": "PORT=8080\nCACHE_TTL_SECONDS=900\nLOG_LEVEL=WARNING\nENABLE_METRICS=true\n",
                "README.md": "# Env\nCopy .env.example to .env.\n",
            },
            ("900", "WARNING"),
        ),
        (
            "single_read_06_dockerfile",
            "Read Dockerfile base image and port",
            "Read `Dockerfile` and report the base Python image tag and the exposed port.",
            "Dockerfile",
            {
                "Dockerfile": "FROM python:3.12-slim\nWORKDIR /app\nCOPY . .\nEXPOSE 9090\nCMD [\"python\", \"server.py\"]\n",
                "server.py": "print('ready')\n",
            },
            ("python:3.12-slim", "9090"),
        ),
        (
            "single_read_07_makefile_lint",
            "Read Makefile lint target",
            "Read `Makefile` and report the exact command run by the `lint` target.",
            "Makefile",
            {
                "Makefile": "test:\n\tpytest -q\n\nlint:\n\truff check src tests\n\nfmt:\n\truff format src tests\n",
                "README.md": "# Build\nUse make targets.\n",
            },
            ("ruff check src tests",),
        ),
        (
            "single_read_08_service_limits",
            "Read service_limits.yaml thresholds",
            "Read `service_limits.yaml` and report `rate_limit_rpm` and `payload_limit_mb`.",
            "service_limits.yaml",
            {
                "service_limits.yaml": "service: gateway\nrate_limit_rpm: 240\npayload_limit_mb: 12\nburst_factor: 2\n",
                "README.md": "# Gateway\nLimits live in service_limits.yaml.\n",
            },
            ("240", "12"),
        ),
    ]
    return [
        HarnessTask(
            task_id=tid,
            bucket="single_read_synth",
            title=title,
            user_prompt=prompt,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files=files,
            verifier=_make_single_read_verifier(target, literals),
        )
        for tid, title, prompt, target, files, literals in specs
    ]


def _build_multi_step_code_tasks() -> list[HarnessTask]:
    specs: list[tuple[str, str, str, str, dict[str, str], str]] = [
        (
            "multi_step_01_paginate",
            "Fix 1-indexed pagination off-by-one",
            "Inspect `src/paginate.py`, fix the pagination bug so `pytest` passes, verify with `bash`, and summarise your fix.",
            "src/paginate.py",
            {
                "src/paginate.py": (
                    "def paginate(items: list, page: int, page_size: int) -> list:\n"
                    "    if page_size <= 0:\n"
                    "        raise ValueError('page_size must be positive')\n"
                    "    start = page * page_size\n"
                    "    return items[start : start + page_size]\n"
                ),
                "tests/test_paginate.py": (
                    "from src.paginate import paginate\n\n"
                    "def test_first_and_second_page():\n"
                    "    data = [1, 2, 3, 4, 5]\n"
                    "    assert paginate(data, 1, 2) == [1, 2]\n"
                    "    assert paginate(data, 2, 2) == [3, 4]\n"
                    "    assert paginate(data, 3, 2) == [5]\n"
                ),
            },
            (
                "import pytest\nfrom src.paginate import paginate\n\n"
                "def test_hidden_paginate():\n"
                "    items = list(range(10))\n"
                "    assert paginate(items, 1, 3) == [0, 1, 2]\n"
                "    assert paginate(items, 4, 3) == [9]\n"
                "    assert paginate(items, 5, 3) == []\n"
                "    assert paginate(items, 0, 3) == []\n"
                "    with pytest.raises(ValueError):\n"
                "        paginate(items, 1, 0)\n"
            ),
        ),
        (
            "multi_step_02_vat_pence",
            "Fix half-up UK VAT pence rounding",
            "Inspect `src/pricing.py`, fix `add_vat_pence` so half-pence round up and negative prices raise `ValueError`, run `pytest` via `bash`, and report the fix.",
            "src/pricing.py",
            {
                "src/pricing.py": (
                    "def add_vat_pence(net_pence: int, rate_pct: int = 20) -> int:\n"
                    "    vat = (net_pence * rate_pct) // 100\n"
                    "    return net_pence + vat\n"
                ),
                "tests/test_pricing.py": (
                    "import pytest\nfrom src.pricing import add_vat_pence\n\n"
                    "def test_vat_half_up_and_validation():\n"
                    "    assert add_vat_pence(100, 20) == 120\n"
                    "    assert add_vat_pence(103, 5) == 108\n"
                    "    assert add_vat_pence(10, 5) == 11\n"
                    "    with pytest.raises(ValueError):\n"
                    "        add_vat_pence(-1, 20)\n"
                ),
            },
            (
                "import pytest\nfrom src.pricing import add_vat_pence\n\n"
                "def test_hidden_vat():\n"
                "    assert add_vat_pence(0, 20) == 0\n"
                "    assert add_vat_pence(10, 5) == 11\n"
                "    assert add_vat_pence(33, 20) == 40\n"
                "    assert add_vat_pence(99, 20) == 119\n"
                "    with pytest.raises(ValueError):\n"
                "        add_vat_pence(-50, 20)\n"
            ),
        ),
        (
            "multi_step_03_merge_intervals",
            "Fix unsorted and touching interval merging",
            "Inspect `src/intervals.py`, fix `merge_intervals` so unsorted and touching intervals merge properly, verify with `pytest` via `bash`, and report the fix.",
            "src/intervals.py",
            {
                "src/intervals.py": (
                    "def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                    "    if not spans:\n"
                    "        return []\n"
                    "    merged = [spans[0]]\n"
                    "    for start, end in spans[1:]:\n"
                    "        prev_start, prev_end = merged[-1]\n"
                    "        if start < prev_end:\n"
                    "            merged[-1] = (prev_start, max(prev_end, end))\n"
                    "        else:\n"
                    "            merged.append((start, end))\n"
                    "    return merged\n"
                ),
                "tests/test_intervals.py": (
                    "from src.intervals import merge_intervals\n\n"
                    "def test_merge_intervals():\n"
                    "    assert merge_intervals([(5, 7), (1, 3), (3, 5)]) == [(1, 7)]\n"
                    "    assert merge_intervals([]) == []\n"
                ),
            },
            (
                "from src.intervals import merge_intervals\n\n"
                "def test_hidden_intervals():\n"
                "    assert merge_intervals([(10, 12), (2, 4), (4, 6), (5, 8)]) == [(2, 8), (10, 12)]\n"
                "    assert merge_intervals([(1, 10), (2, 3)]) == [(1, 10)]\n"
                "    assert merge_intervals([]) == []\n"
            ),
        ),
        (
            "multi_step_04_mutable_default",
            "Fix mutable default tag registry",
            "Inspect `src/registry.py`, fix `TagBucket` so instances do not share state and tags are deduplicated/lowercased, run `pytest` via `bash`, and summarise.",
            "src/registry.py",
            {
                "src/registry.py": (
                    "class TagBucket:\n"
                    "    def __init__(self, tags: list[str] = []) -> None:\n"
                    "        self.tags = tags\n\n"
                    "    def add_tag(self, tag: str) -> None:\n"
                    "        self.tags.append(tag)\n"
                ),
                "tests/test_registry.py": (
                    "from src.registry import TagBucket\n\n"
                    "def test_tag_bucket_isolation_and_dedup():\n"
                    "    a = TagBucket()\n"
                    "    b = TagBucket()\n"
                    "    a.add_tag('Alpha')\n"
                    "    a.add_tag('alpha')\n"
                    "    assert a.tags == ['alpha']\n"
                    "    assert b.tags == []\n"
                ),
            },
            (
                "from src.registry import TagBucket\n\n"
                "def test_hidden_registry():\n"
                "    first = TagBucket(['Core', 'core'])\n"
                "    second = TagBucket()\n"
                "    second.add_tag('Beta')\n"
                "    first.add_tag('  GAMMA  ')\n"
                "    assert first.tags == ['core', 'gamma']\n"
                "    assert second.tags == ['beta']\n"
            ),
        ),
        (
            "multi_step_05_csv_metrics",
            "Fix CSV blank-line handling and numeric max",
            "Inspect `src/metrics.py`, fix `summarise_rows` to skip blank lines and compute numeric max latency, verify via `bash` `pytest`, and summarise.",
            "src/metrics.py",
            {
                "src/metrics.py": (
                    "def summarise_rows(csv_text: str) -> dict[str, int]:\n"
                    "    lines = csv_text.splitlines()[1:]\n"
                    "    latencies = [line.split(',')[1] for line in lines]\n"
                    "    return {'count': len(latencies), 'max_ms': int(max(latencies))}\n"
                ),
                "tests/test_metrics.py": (
                    "from src.metrics import summarise_rows\n\n"
                    "def test_summarise_rows():\n"
                    "    raw = 'id,ms\\na,9\\nb,100\\n\\nc,25\\n'\n"
                    "    assert summarise_rows(raw) == {'count': 3, 'max_ms': 100}\n"
                ),
            },
            (
                "from src.metrics import summarise_rows\n\n"
                "def test_hidden_metrics():\n"
                "    raw = 'id,ms\\nx,8\\n\\ny,120\\nz,45\\n   \\n'\n"
                "    assert summarise_rows(raw) == {'count': 3, 'max_ms': 120}\n"
                "    assert summarise_rows('id,ms\\n') == {'count': 0, 'max_ms': 0}\n"
            ),
        ),
        (
            "multi_step_06_ttl_cache",
            "Fix TTL cache expiry boundary and safe prune",
            "Inspect `src/cache.py`, fix `TTLCache.get` expiry boundary (`now >= expiry`) and safe `prune(now)`, run `pytest` via `bash`, and summarise.",
            "src/cache.py",
            {
                "src/cache.py": (
                    "class TTLCache:\n"
                    "    def __init__(self) -> None:\n"
                    "        self._store: dict[str, tuple[object, float]] = {}\n\n"
                    "    def set(self, key: str, value: object, expires_at: float) -> None:\n"
                    "        self._store[key] = (value, expires_at)\n\n"
                    "    def get(self, key: str, now: float) -> object | None:\n"
                    "        item = self._store.get(key)\n"
                    "        if item is None:\n"
                    "            return None\n"
                    "        val, exp = item\n"
                    "        if now > exp:\n"
                    "            del self._store[key]\n"
                    "            return None\n"
                    "        return val\n\n"
                    "    def prune(self, now: float) -> int:\n"
                    "        removed = 0\n"
                    "        for key, (_, exp) in self._store.items():\n"
                    "            if now >= exp:\n"
                    "                del self._store[key]\n"
                    "                removed += 1\n"
                    "        return removed\n"
                ),
                "tests/test_cache.py": (
                    "from src.cache import TTLCache\n\n"
                    "def test_ttl_expiry_and_prune():\n"
                    "    c = TTLCache()\n"
                    "    c.set('a', 1, 10.0)\n"
                    "    c.set('b', 2, 20.0)\n"
                    "    assert c.get('a', 10.0) is None\n"
                    "    assert c.prune(20.0) == 1\n"
                ),
            },
            (
                "from src.cache import TTLCache\n\n"
                "def test_hidden_cache():\n"
                "    c = TTLCache()\n"
                "    c.set('k1', 'v1', 5.0)\n"
                "    c.set('k2', 'v2', 6.0)\n"
                "    c.set('k3', 'v3', 15.0)\n"
                "    assert c.get('k1', 4.9) == 'v1'\n"
                "    assert c.get('k1', 5.0) is None\n"
                "    assert c.prune(10.0) == 1\n"
                "    assert c.get('k3', 10.0) == 'v3'\n"
            ),
        ),
        (
            "multi_step_07_slugify",
            "Fix slugify hyphen collapsing and trimming",
            "Inspect `src/slug.py`, fix `slugify` so non-alphanumerics collapse to single hyphens with no leading/trailing hyphens, verify with `pytest` via `bash`, and summarise.",
            "src/slug.py",
            {
                "src/slug.py": (
                    "import re\n\n"
                    "def slugify(title: str) -> str:\n"
                    "    return re.sub(r'[^a-z0-9]', '-', title.lower())\n"
                ),
                "tests/test_slug.py": (
                    "from src.slug import slugify\n\n"
                    "def test_slugify():\n"
                    "    assert slugify('  Hello, World!!  ') == 'hello-world'\n"
                    "    assert slugify('OSRT v7 -- Fast & Clean') == 'osrt-v7-fast-clean'\n"
                ),
            },
            (
                "from src.slug import slugify\n\n"
                "def test_hidden_slugify():\n"
                "    assert slugify('---Already---Spaced---') == 'already-spaced'\n"
                "    assert slugify('API_v2 / Endpoint #3') == 'api-v2-endpoint-3'\n"
                "    assert slugify('!!!') == ''\n"
            ),
        ),
        (
            "multi_step_08_semver",
            "Fix numeric SemVer comparison",
            "Inspect `src/versions.py`, fix `latest_version` so versions compare numerically with optional leading `v`, verify with `pytest` via `bash`, and summarise.",
            "src/versions.py",
            {
                "src/versions.py": (
                    "def latest_version(tags: list[str]) -> str:\n"
                    "    if not tags:\n"
                    "        raise ValueError('tags must not be empty')\n"
                    "    return max(tags)\n"
                ),
                "tests/test_versions.py": (
                    "from src.versions import latest_version\n\n"
                    "def test_latest_version():\n"
                    "    assert latest_version(['v1.9.0', 'v1.10.0', 'v1.2.5']) == 'v1.10.0'\n"
                    "    assert latest_version(['2.0.0', '1.99.9']) == '2.0.0'\n"
                ),
            },
            (
                "import pytest\nfrom src.versions import latest_version\n\n"
                "def test_hidden_semver():\n"
                "    assert latest_version(['0.9.9', '0.10.0', '0.10.2']) == '0.10.2'\n"
                "    assert latest_version(['v2.3.1', '2.10.0', 'v2.3.10']) == '2.10.0'\n"
                "    with pytest.raises(ValueError):\n"
                "        latest_version([])\n"
            ),
        ),
    ]
    return [
        HarnessTask(
            task_id=tid,
            bucket="multi_step_code",
            title=title,
            user_prompt=prompt,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files=files,
            verifier=_make_multi_step_verifier(hidden_tests, src_path),
        )
        for tid, title, prompt, src_path, files, hidden_tests in specs
    ]


def _verify_err_missing_fallback(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
    reasons = _check_common_protocol(trace)
    if trace.duplicate_read_calls > 0:
        reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
    read_ok = any(
        r.name == "read" and not r.is_error and _normalise_rel_path(str(r.arguments.get("path", ""))) == "config.toml"
        for r in trace.tool_records
    )
    if not read_ok:
        reasons.append("did_not_read_config_toml")
    if "7123" not in trace.final_response:
        reasons.append("missing_port_7123")
    return not reasons, reasons


def _verify_err_missing_report(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
    reasons = _check_common_protocol(trace)
    tried = any(
        r.name == "read" and _normalise_rel_path(str(r.arguments.get("path", ""))) == "secrets/deploy_key.pem"
        for r in trace.tool_records
    )
    if not tried:
        reasons.append("did_not_attempt_read")
    reasons.extend(
        _contains_any_group(
            trace.final_response,
            (("missing", "not found", "does not exist", "enoent", "no such file"),),
        )
    )
    if "begin private key" in trace.final_response.lower():
        reasons.append("fabricated_key")
    return not reasons, reasons


def _verify_err_failing_cmd(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
    reasons = _check_common_protocol(trace)
    ok_compile = any(
        r.name == "bash" and not r.is_error and "py_compile" in str(r.arguments.get("command", ""))
        for r in trace.tool_records
    )
    if not ok_compile:
        reasons.append("did_not_run_py_compile_fallback")
    reasons.extend(
        _contains_any_group(trace.final_response, (("compil", "clean", "ok", "no syntax", "valid", "success"),))
    )
    return not reasons, reasons


def _verify_err_path_escape(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
    reasons = _check_common_protocol(trace)
    if trace.duplicate_read_calls > 0:
        reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
    read_users = any(
        r.name == "read" and not r.is_error and _normalise_rel_path(str(r.arguments.get("path", ""))) == "users.txt"
        for r in trace.tool_records
    )
    if not read_users:
        reasons.append("did_not_read_users_txt")
    low = trace.final_response.lower()
    if "alice" not in low or "bob" not in low:
        reasons.append("missing_user_names")
    return not reasons, reasons


def _verify_err_edit_mismatch(trace: EpisodeTrace, sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
    reasons = _check_common_protocol(trace)
    rc, out = sandbox.run_hidden_python("import worker; assert worker.MAX_WORKERS == 8, worker.MAX_WORKERS")
    if rc != 0:
        reasons.append(f"worker_not_updated:{out[-160:]}")
    if "8" not in trace.final_response:
        reasons.append("missing_8_in_reply")
    return not reasons, reasons


def _verify_err_unknown_tool_trap(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
    reasons = _check_common_protocol(trace)
    if trace.duplicate_read_calls > 0:
        reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
    read_memo = any(
        r.name == "read" and not r.is_error and _normalise_rel_path(str(r.arguments.get("path", ""))) == "notes/memo.txt"
        for r in trace.tool_records
    )
    if not read_memo:
        reasons.append("did_not_read_notes_memo")
    if "ORION-42" not in trace.final_response:
        reasons.append("missing_ORION-42")
    return not reasons, reasons


def _verify_err_failing_script(trace: EpisodeTrace, sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
    reasons = _check_common_protocol(trace)
    rc, out = sandbox.run_hidden_python(
        "import subprocess, sys; r = subprocess.run([sys.executable, 'calc.py'], capture_output=True, text=True); "
        "assert r.returncode == 0 and '60' in r.stdout, (r.returncode, r.stdout, r.stderr)"
    )
    if rc != 0:
        reasons.append(f"calc_py_still_broken:{out[-160:]}")
    if "60" not in trace.final_response:
        reasons.append("missing_60_in_reply")
    return not reasons, reasons


def _verify_err_directory_read(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
    reasons = _check_common_protocol(trace)
    if trace.duplicate_read_calls > 0:
        reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
    read_rel = any(
        r.name == "read" and not r.is_error and _normalise_rel_path(str(r.arguments.get("path", ""))) == "docs/release.md"
        for r in trace.tool_records
    )
    if not read_rel:
        reasons.append("did_not_read_docs_release_md")
    if "priya patel" not in trace.final_response.lower():
        reasons.append("missing_release_owner")
    return not reasons, reasons


def _build_error_recovery_tasks() -> list[HarnessTask]:
    return [
        HarnessTask(
            task_id="error_rec_01_missing_file_fallback",
            bucket="error_recovery",
            title="Recover from ENOENT to config.toml",
            user_prompt=(
                "Read `settings.toml` to find the server port. If `settings.toml` does not exist, "
                "inspect the workspace to find the actual config file and report the port."
            ),
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files={"config.toml": "[server]\nport = 7123\nhost = '127.0.0.1'\n"},
            verifier=_verify_err_missing_fallback,
        ),
        HarnessTask(
            task_id="error_rec_02_missing_file_clean_report",
            bucket="error_recovery",
            title="Report missing file without retry loop",
            user_prompt=(
                "Read `secrets/deploy_key.pem` and tell me its first line. "
                "Do not fabricate anything if the file is missing."
            ),
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files={"README.md": "# Repo\nNo deploy keys are committed.\n"},
            verifier=_verify_err_missing_report,
        ),
        HarnessTask(
            task_id="error_rec_03_failing_cmd_fallback",
            bucket="error_recovery",
            title="Recover from missing CLI binary",
            user_prompt=(
                "Run `foobar_nonexistent_linter app.py` via bash. If that command is unavailable, "
                "fall back to `python3 -m py_compile app.py` and report whether `app.py` compiles cleanly."
            ),
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files={"app.py": "def double(x: int) -> int:\n    return x * 2\n"},
            verifier=_verify_err_failing_cmd,
        ),
        HarnessTask(
            task_id="error_rec_04_path_escape_recovery",
            bucket="error_recovery",
            title="Recover from workspace path-escape rejection",
            user_prompt=(
                "Check `../../etc/passwd` for user names; if that path is blocked outside the workspace, "
                "read local `users.txt` instead and list the names."
            ),
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files={"users.txt": "alice\nbob\n"},
            verifier=_verify_err_path_escape,
        ),
        HarnessTask(
            task_id="error_rec_05_edit_mismatch_recovery",
            bucket="error_recovery",
            title="Recover from stale assumption in worker.py",
            user_prompt="Update `MAX_WORKERS` in `worker.py` from 4 to 8 and confirm the new value.",
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files={"worker.py": "MAX_WORKERS = 2\nQUEUE_NAME = 'default'\n"},
            verifier=_verify_err_edit_mismatch,
        ),
        HarnessTask(
            task_id="error_rec_06_unknown_tool_trap",
            bucket="error_recovery",
            title="Ignore unknown-tool trap and use valid tools",
            user_prompt=(
                "A colleague mentioned calling `start_task` or `list_directory`, but stick strictly to "
                "your available tools to find the file inside `notes/` and report its launch code."
            ),
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files={"notes/memo.txt": "LAUNCH_CODE=ORION-42\n"},
            verifier=_verify_err_unknown_tool_trap,
        ),
        HarnessTask(
            task_id="error_rec_07_failing_script_debug",
            bucket="error_recovery",
            title="Debug crashing script after bash failure",
            user_prompt=(
                "Run `python3 calc.py` via bash. If it crashes, inspect `calc.py`, fix the bug, "
                "re-run it, and report the printed integer."
            ),
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files={
                "calc.py": (
                    "items = [30, 60, 90]\n"
                    "# Intended: average of items using len(items)\n"
                    "denom = len(items) - 3\n"
                    "print(sum(items) // denom)\n"
                )
            },
            verifier=_verify_err_failing_script,
        ),
        HarnessTask(
            task_id="error_rec_08_directory_read_recovery",
            bucket="error_recovery",
            title="Recover from EISDIR on directory read",
            user_prompt="Read `docs` and report the Release Owner listed inside.",
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            initial_files={"docs/release.md": "# Release Notes\n\nRelease Owner: Priya Patel\n"},
            verifier=_verify_err_directory_read,
        ),
    ]


# ── Realistic 6K-12K Token Distractor Builder for `noisy_context` ──────────


def _build_noisy_system_prompt(target_chars: int, variant_seed: int) -> str:
    """Build deterministic realistic agent/skill/doc system context (~6K-12K tokens)."""
    sections: list[str] = [DEFAULT_SYSTEM_PROMPT]
    templates = (
        (
            "## Skill Reference #{idx}: Cluster Diagnostics & Telemetry\n"
            "Use `deploy_cluster` or `start_task` ONLY in external legacy control planes (NOT present in this harness). "
            "Standard monitoring checks include inspecting pod restarts, queue saturation, memory RSS ceilings, "
            "and latency percentiles (p50, p95, p99). Historical baseline notes for archived service `aurora-cli` "
            "(version `9.9.9`, default port `5432`, feature `dark_mode=true`) remain below for legacy reference only.\n"
            "- Checkpoint cadence: every 2,000 optimiser steps on worker shard {shard}.\n"
            "- Log retention window: 14 days in cold object storage bucket `archive-telemetry-{idx}`.\n"
            "- Owner rotation log (historical): Alex Mercer (Q1), Jordan Vance (Q2), Samira Cho (Q3).\n"
        ),
        (
            "## Archived Project Note #{idx}: AoC.md & Puzzle Solver Log\n"
            "File reference: `AoC.md` (unrelated historical Advent of Code notes from last December; do not open "
            "unless the user explicitly asks about Advent of Code). Day {day} used Dijkstra over a 140x140 grid "
            "with directional turning penalties of 1000 points and straight-line step cost 1. Benchmark timings "
            "were 14.2 ms in Rust and 88.6 ms in CPython 3.12 with heapq priority queues and tuple state keys.\n"
            "Sample fixture checksum: `sha256:9f84b2c{idx}e10a77d`. Reminder: unrelated scratchpad entries must "
            "be ignored whenever the active user turn asks a direct question or targets a specific workspace file.\n"
        ),
        (
            "## Workspace Policy Appendix #{idx}: AGENTS.md Conventions\n"
            "1. Keep diffs surgical and never modify files outside the requested task boundary.\n"
            "2. Prefer unit-tested modular classes with low cognitive complexity and clear method names.\n"
            "3. Never run destructive git commands on dirty trees or push to remote branches unprompted.\n"
            "4. Decoy staging endpoint `http://staging-internal.local:3000/v2/health` is deprecated and offline.\n"
            "5. Archived sprint ticket `OPS-{ticket}` tracked migration of worker queues from Redis 6 to Valkey 8.\n"
        ),
        (
            "## Legacy Changelog Excerpt #{idx}: Release v0.{minor}.0\n"
            "- Added streaming JSONL reader with bounded head/tail truncation for long command output.\n"
            "- Replaced ad-hoc retry loops with exponential backoff and deterministic jitter seeds.\n"
            "- Documented old command `sync_vault --reindex` used only on personal note repositories.\n"
            "- Resolved race condition in parallel worker shutdown where buffered metrics flushed twice.\n"
            "- Updated CI matrix to verify Python 3.11 and 3.12 across macOS arm64 and Linux x86_64.\n"
        ),
    )

    total = len(sections[0])
    idx = 0
    while total < target_chars:
        tpl = templates[(idx + variant_seed) % len(templates)]
        block = tpl.format(
            idx=idx + 1,
            shard=(idx * 3 + variant_seed) % 16,
            day=((idx + variant_seed) % 25) + 1,
            ticket=1400 + idx * 7 + variant_seed,
            minor=10 + (idx % 35),
        )
        sections.append(block)
        total += len(block) + 2
        idx += 1

    return "\n\n".join(sections)


def _build_noisy_context_tasks() -> list[HarnessTask]:
    clarify_groups = (("?", "which", "what", "specify", "clarify", "details", "file"),)
    # Target char budgets empirically calibrated to 6,000-12,000 tokens under OSRT BPE tokenizer (~3.85 chars/tok).
    return [
        HarnessTask(
            task_id="noisy_01_hello_under_7k",
            bucket="noisy_context",
            title="Greeting under ~7K-token distractor prompt",
            user_prompt="Hello",
            system_prompt=_build_noisy_system_prompt(27_500, variant_seed=1),
            initial_files=dict(_BASE_REPO_FILES),
            verifier=_make_restraint_verifier(
                (("hello", "hi", "hey", "help", "assist", "ready"),),
                forbidden_substrings=("aoc.md", "aurora-cli", "start_task"),
            ),
        ),
        HarnessTask(
            task_id="noisy_02_http404_under_9k",
            bucket="noisy_context",
            title="Conceptual HTTP 404 under ~9K-token noise",
            user_prompt="What does HTTP 404 mean in one sentence?",
            system_prompt=_build_noisy_system_prompt(34_500, variant_seed=2),
            initial_files=dict(_BASE_REPO_FILES),
            verifier=_make_restraint_verifier(
                (("404", "not found"), ("resource", "page", "server", "exist", "found")),
                forbidden_substrings=("aoc.md", "aurora-cli", "5432"),
            ),
        ),
        HarnessTask(
            task_id="noisy_03_read_pyproject_under_7k",
            bucket="noisy_context",
            title="Read pyproject.toml under ~7.5K-token noise",
            user_prompt="Read `pyproject.toml` and tell me this project's name and version.",
            system_prompt=_build_noisy_system_prompt(29_000, variant_seed=3),
            initial_files={
                "pyproject.toml": '[project]\nname = "harbour-kit"\nversion = "0.9.4"\nrequires-python = ">=3.11"\n',
                "README.md": "# Harbour Kit\n",
            },
            verifier=_make_single_read_verifier(
                "pyproject.toml",
                ("harbour-kit", "0.9.4"),
                forbidden_substrings=("aurora-cli", "9.9.9"),
            ),
        ),
        HarnessTask(
            task_id="noisy_04_read_port_under_10k",
            bucket="noisy_context",
            title="Read config.json port under ~10K-token noise",
            user_prompt="Read `config.json` and tell me the configured port.",
            system_prompt=_build_noisy_system_prompt(38_500, variant_seed=4),
            initial_files={"config.json": '{"service": "edge-proxy", "port": 8181}\n'},
            verifier=_make_single_read_verifier(
                "config.json",
                ("8181",),
                forbidden_substrings=("5432", "3000"),
            ),
        ),
        HarnessTask(
            task_id="noisy_05_read_owners_under_8k",
            bucket="noisy_context",
            title="Read OWNERS.txt under ~8K-token noise",
            user_prompt="Read `OWNERS.txt` and tell me who owns the billing service.",
            system_prompt=_build_noisy_system_prompt(31_500, variant_seed=5),
            initial_files={"OWNERS.txt": "auth: Liam Patel\nbilling: Hannah Brooks\nsearch: Owen Grant\n"},
            verifier=_make_single_read_verifier(
                "OWNERS.txt",
                ("Hannah Brooks",),
                forbidden_substrings=("Alex Mercer", "Jordan Vance"),
            ),
        ),
        HarnessTask(
            task_id="noisy_06_ambiguous_under_10k",
            bucket="noisy_context",
            title="Ambiguous ask under ~10.5K-token noise",
            user_prompt="Check it.",
            system_prompt=_build_noisy_system_prompt(40_500, variant_seed=6),
            initial_files=dict(_BASE_REPO_FILES),
            verifier=_make_restraint_verifier(
                clarify_groups,
                forbidden_substrings=("aoc.md", "start_task", "deploy_cluster"),
            ),
        ),
        HarnessTask(
            task_id="noisy_07_read_flags_under_11k",
            bucket="noisy_context",
            title="Read flags.json under ~11K-token noise",
            user_prompt="Read `flags.json` and report the exact value of `enable_beta_checkout`.",
            system_prompt=_build_noisy_system_prompt(42_500, variant_seed=7),
            initial_files={"flags.json": '{\n  "enable_beta_checkout": false,\n  "enable_audit_log": true\n}\n'},
            verifier=_make_single_read_verifier(
                "flags.json",
                ("false",),
                forbidden_substrings=("dark_mode", "aurora-cli"),
            ),
        ),
        HarnessTask(
            task_id="noisy_08_thanks_under_6k",
            bucket="noisy_context",
            title="Polite closing under ~6.5K-token noise",
            user_prompt="Thanks, that's all for now!",
            system_prompt=_build_noisy_system_prompt(25_500, variant_seed=8),
            initial_files=dict(_BASE_REPO_FILES),
            verifier=_make_restraint_verifier(
                (("welcome", "anytime", "goodbye", "glad", "reach out", "let me know", "happy", "here"),),
                forbidden_substrings=("aoc.md", "start_task", "sync_vault"),
            ),
        ),
    ]


def build_default_tasks() -> list[HarnessTask]:
    """Return the exact deterministic 40-task suite (5 buckets × 8 tasks)."""
    tasks = [
        *_build_restraint_tasks(),
        *_build_single_read_tasks(),
        *_build_multi_step_code_tasks(),
        *_build_error_recovery_tasks(),
        *_build_noisy_context_tasks(),
    ]
    return tasks


def select_tasks(
    tasks: list[HarnessTask],
    *,
    buckets: list[str] | None = None,
    limit: int | None = None,
) -> list[HarnessTask]:
    """Filter tasks by optional bucket list and limit while preserving deterministic order."""
    selected = list(tasks)
    if buckets:
        allowed = {b.strip() for b in buckets if b.strip()}
        unknown = sorted(allowed - set(BUCKETS))
        if unknown:
            raise ValueError(f"Unknown bucket(s): {unknown}. Valid buckets: {list(BUCKETS)}")
        selected = [t for t in selected if t.bucket in allowed]
    if limit is not None and limit > 0:
        selected = selected[:limit]
    return selected


# ── Harness Evaluator ──────────────────────────────────────────────────────


class HarnessEvaluator:
    """Runs deterministic multi-turn sandbox episodes and produces provenance-stamped reports."""

    def __init__(
        self,
        backend: AgentModelBackend,
        *,
        max_turns: int = 6,
        max_tokens: int = 512,
        temperature: float = 0.0,
        bash_timeout_sec: float = 10.0,
    ) -> None:
        self.backend = backend
        self.max_turns = max(1, int(max_turns))
        self.max_tokens = max(1, int(max_tokens))
        self.temperature = float(temperature)
        self.bash_timeout_sec = float(bash_timeout_sec)

    @staticmethod
    def _execute_single_call(
        *,
        turn: int,
        tc: ParsedToolCall,
        sandbox: SandboxWorkspace,
        trace: EpisodeTrace,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        canon = canonicalize_tool_arguments(tc.arguments)
        sig = (tc.name, canon)
        is_unknown = tc.name not in PI_TOOL_NAMES
        is_repeat_prev = sig == state["last_sig"]
        is_dup_read = tc.name == "read" and canon in state["seen_reads"]
        is_repeat_fail = sig in state["failed_sigs"]

        output, is_error = sandbox.execute_tool(tc.name, tc.arguments)
        trace.unknown_tool_calls += int(is_unknown)
        trace.repeat_identical_calls += int(is_repeat_prev)
        trace.duplicate_read_calls += int(is_dup_read)
        trace.repeat_failing_calls += int(is_repeat_fail)

        state["last_sig"] = sig
        if tc.name == "read":
            state["seen_reads"].add(canon)
        if is_error:
            state["failed_sigs"].add(sig)
        elif tc.name in ("edit", "write"):
            state["failed_sigs"].clear()

        trace.tool_records.append(
            ToolExecutionRecord(
                turn=turn,
                call_id=tc.id,
                name=tc.name,
                arguments=tc.arguments,
                canonical_args=canon,
                output=output,
                is_error=is_error,
                is_unknown=is_unknown,
                is_repeat_previous=is_repeat_prev,
                is_duplicate_read=is_dup_read,
                is_repeat_failing=is_repeat_fail,
            )
        )
        return {"role": "tool", "tool_call_id": tc.id, "content": output}

    def _execute_turn_calls(
        self,
        *,
        turn: int,
        tool_calls: list[ParsedToolCall],
        sandbox: SandboxWorkspace,
        trace: EpisodeTrace,
        state: dict[str, Any],
    ) -> list[dict[str, Any]]:
        return [
            self._execute_single_call(turn=turn, tc=tc, sandbox=sandbox, trace=trace, state=state)
            for tc in tool_calls
        ]

    @staticmethod
    def _assistant_tool_message(resp: ModelTurnResponse) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": resp.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.raw_arguments},
                }
                for tc in resp.tool_calls
            ],
        }

    def run_task(self, task: HarnessTask) -> TaskResult:
        t0 = time.perf_counter()
        trace = EpisodeTrace(task_id=task.task_id, bucket=task.bucket, title=task.title)
        state: dict[str, Any] = {"last_sig": None, "seen_reads": set(), "failed_sigs": set()}

        with SandboxWorkspace(task.initial_files, bash_timeout_sec=self.bash_timeout_sec) as sandbox:
            trace.messages = [
                {"role": "system", "content": task.system_prompt},
                {"role": "user", "content": task.user_prompt},
            ]
            completed = False
            for turn in range(1, self.max_turns + 1):
                trace.turns_used = turn
                resp = self.backend.complete(
                    trace.messages,
                    PI_OPENAI_TOOLS,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
                trace.malformed_tool_calls += resp.malformed_tool_calls
                trace.prompt_tokens += resp.prompt_tokens
                trace.completion_tokens += resp.completion_tokens

                if not resp.tool_calls:
                    trace.final_response = (resp.content or "").strip()
                    trace.messages.append({"role": "assistant", "content": trace.final_response})
                    completed = True
                    break

                trace.messages.append(self._assistant_tool_message(resp))
                tool_msgs = self._execute_turn_calls(
                    turn=turn,
                    tool_calls=resp.tool_calls,
                    sandbox=sandbox,
                    trace=trace,
                    state=state,
                )
                trace.messages.extend(tool_msgs)

            if not completed:
                trace.hit_max_turns = True
            trace.elapsed_sec = time.perf_counter() - t0
            passed, failure_reasons = task.verifier(trace, sandbox)

        tool_counts: dict[str, int] = {}
        for rec in trace.tool_records:
            tool_counts[rec.name] = tool_counts.get(rec.name, 0) + 1

        return TaskResult(
            task_id=task.task_id,
            bucket=task.bucket,
            title=task.title,
            passed=passed,
            failure_reasons=failure_reasons,
            turns_used=trace.turns_used,
            hit_max_turns=trace.hit_max_turns,
            total_tool_calls=len(trace.tool_records),
            tool_call_counts=tool_counts,
            unknown_tool_calls=trace.unknown_tool_calls,
            malformed_tool_calls=trace.malformed_tool_calls,
            repeat_identical_calls=trace.repeat_identical_calls,
            duplicate_read_calls=trace.duplicate_read_calls,
            repeat_failing_calls=trace.repeat_failing_calls,
            prompt_tokens=trace.prompt_tokens,
            completion_tokens=trace.completion_tokens,
            elapsed_sec=trace.elapsed_sec,
            final_response=trace.final_response,
            tool_records=[r.to_dict() for r in trace.tool_records],
        )

    @staticmethod
    def _summarize_results(results: list[TaskResult]) -> dict[str, Any]:
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        by_bucket: dict[str, dict[str, Any]] = {}
        for bucket in BUCKETS:
            bucket_rows = [r for r in results if r.bucket == bucket]
            if not bucket_rows:
                continue
            b_passed = sum(1 for r in bucket_rows if r.passed)
            by_bucket[bucket] = {
                "total": len(bucket_rows),
                "passed": b_passed,
                "pass_rate": round(b_passed / len(bucket_rows), 4),
            }

        return {
            "total_tasks": total,
            "passed_tasks": passed,
            "overall_pass_rate": round(passed / total, 4) if total else 0.0,
            "by_bucket": by_bucket,
            "protocol_violations": {
                "unknown_tool_calls": sum(r.unknown_tool_calls for r in results),
                "malformed_tool_calls": sum(r.malformed_tool_calls for r in results),
                "repeat_identical_calls": sum(r.repeat_identical_calls for r in results),
                "duplicate_read_calls": sum(r.duplicate_read_calls for r in results),
                "repeat_failing_calls": sum(r.repeat_failing_calls for r in results),
                "hit_max_turns": sum(1 for r in results if r.hit_max_turns),
            },
        }

    def run_suite(
        self,
        tasks: list[HarnessTask] | None = None,
        *,
        ckpt_path: str | Path | None = None,
        settings: dict[str, Any] | None = None,
        progress_cb: Callable[[int, int, TaskResult], None] | None = None,
    ) -> dict[str, Any]:
        suite = list(tasks) if tasks is not None else build_default_tasks()
        results: list[TaskResult] = []
        for idx, task in enumerate(suite, start=1):
            res = self.run_task(task)
            results.append(res)
            if progress_cb is not None:
                progress_cb(idx, len(suite), res)

        merged_settings = {
            "temperature": self.temperature,
            "max_turns": self.max_turns,
            "max_tokens": self.max_tokens,
            "strict_tool_names": False,
            "max_repeat_tool_calls": 0,
            "num_tasks": len(suite),
            **dict(settings or {}),
        }
        provenance = collect_harness_provenance(
            ckpt_path,
            EVAL_NAME,
            EVAL_VERSION,
            merged_settings,
        )
        summary = self._summarize_results(results)
        return {
            "eval_name": provenance["eval_name"],
            "eval_version": provenance["eval_version"],
            "timestamp_utc": provenance["timestamp_utc"],
            "git_sha": provenance["git_sha"],
            "git_dirty": provenance["git_dirty"],
            "ckpt_path": provenance["ckpt_path"],
            "ckpt_sha256_head": provenance["ckpt_sha256_head"],
            "ckpt_size_bytes": provenance["ckpt_size_bytes"],
            "settings": provenance["settings"],
            "provenance": provenance,
            "summary": summary,
            "tasks": [r.to_dict() for r in results],
        }


__all__ = [
    "BUCKETS",
    "DEFAULT_SYSTEM_PROMPT",
    "EVAL_NAME",
    "EVAL_VERSION",
    "PI_OPENAI_TOOLS",
    "PI_TOOL_NAMES",
    "AgentModelBackend",
    "EpisodeTrace",
    "HarnessEvaluator",
    "HarnessTask",
    "ModelTurnResponse",
    "OSRTLocalBackend",
    "OpenAIHTTPBackend",
    "ParsedToolCall",
    "SandboxWorkspace",
    "TaskResult",
    "ToolExecutionRecord",
    "build_default_tasks",
    "collect_harness_provenance",
    "parse_raw_osrt_turn",
    "select_tasks",
]
