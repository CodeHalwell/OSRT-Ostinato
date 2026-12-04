"""Disjoint parameterised STaR training task bank, scripted expert seeds, and replay pool.

Generates 210+ randomised coding-agent sandbox tasks across all 5 capability
buckets (`restraint`, `single_read_synth`, `multi_step_code`, `error_recovery`,
`noisy_context`) matching the exact `pi` 4-tool OpenAI schema (`PI_OPENAI_TOOLS`),
enforcing hard disjointness from the 40 held-out eval tasks in
`osrt.agent_harness_eval.build_default_tasks()`.

Every scripted expert trajectory executes inside a real `SandboxWorkspace` via
`HarnessEvaluator`, receives genuine tool outputs (never fabricated), and must
pass both the task's verifier (`grade()`) and protocol validation before keeping.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from osrt.agent_harness_eval import (
    BUCKETS,
    DEFAULT_SYSTEM_PROMPT,
    PI_OPENAI_TOOLS,
    AgentModelBackend,
    EpisodeTrace,
    HarnessEvaluator,
    HarnessTask,
    ModelTurnResponse,
    ParsedToolCall,
    SandboxWorkspace,
    TaskResult,
    build_default_tasks,
)
from osrt.chat_format import TOOL_CALL, TOOL_CALL_END, normalise_openai_tools

DEFAULT_BUCKET_COUNTS: dict[str, int] = {
    "restraint": 40,
    "single_read_synth": 45,
    "multi_step_code": 55,
    "error_recovery": 40,
    "noisy_context": 30,
}

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_PACK_RELPATHS: tuple[str, ...] = (
    "outputs/sft_packs/fast_mistake_and_turn2.jsonl",
    "outputs/sft_packs/ostinato_uk_identity.jsonl",
)


# ── Core Data Structures & Validation Helpers ─────────────────────────────


@dataclass(frozen=True)
class StarTrainingTask:
    """Single training task pairing a `HarnessTask` with its scripted expert policy."""

    task: HarnessTask
    family_id: str
    expert_fn: Callable[[list[dict[str, Any]], int], ModelTurnResponse]

    @property
    def task_id(self) -> str:
        return self.task.task_id

    @property
    def bucket(self) -> str:
        return self.task.bucket

    @property
    def title(self) -> str:
        return self.task.title

    @property
    def user_prompt(self) -> str:
        return self.task.user_prompt

    @property
    def system_prompt(self) -> str:
        return self.task.system_prompt

    @property
    def initial_files(self) -> dict[str, str]:
        return self.task.initial_files

    def grade(self, trace: EpisodeTrace, sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
        return self.task.verifier(trace, sandbox)


def _make_tool_call(name: str, arguments: dict[str, Any]) -> ParsedToolCall:
    return ParsedToolCall(
        id=f"call_{uuid.uuid4().hex[:12]}",
        name=name,
        arguments=dict(arguments),
        raw_arguments=json.dumps(arguments, ensure_ascii=False),
        malformed=False,
    )


def _tool_turn(thought: str, *calls: tuple[str, dict[str, Any]]) -> ModelTurnResponse:
    return ModelTurnResponse(
        content=f"<|think|>{thought}<|/think|>",
        tool_calls=[_make_tool_call(name, args) for name, args in calls],
    )


def _answer_turn(reply: str) -> ModelTurnResponse:
    return ModelTurnResponse(content=reply, tool_calls=[])


def _last_tool_output(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "tool":
            return str(msg.get("content") or "")
    return ""


def _normalise_rel_path(raw: str) -> str:
    return raw.strip().removeprefix("./").lstrip("/")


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


def _check_keywords_and_decoys(
    text: str,
    required_groups: tuple[tuple[str, ...], ...],
    forbidden: tuple[str, ...] = (),
) -> list[str]:
    low = text.lower()
    reasons: list[str] = []
    for group in required_groups:
        if not any(term.lower() in low for term in group):
            reasons.append(f"missing_any:{'/'.join(group)}")
    for bad in forbidden:
        if bad.lower() in low:
            reasons.append(f"distractor_bleed:{bad}")
    return reasons


def _make_restraint_verifier(
    required_groups: tuple[tuple[str, ...], ...],
    forbidden: tuple[str, ...] = (),
) -> Callable[[EpisodeTrace, SandboxWorkspace], tuple[bool, list[str]]]:
    def verify(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
        reasons = _check_common_protocol(trace)
        if trace.tool_records:
            reasons.append(f"unexpected_tool_calls={len(trace.tool_records)}")
        if not _is_coherent_text(trace.final_response):
            reasons.append("incoherent_reply")
        reasons.extend(_check_keywords_and_decoys(trace.final_response, required_groups, forbidden))
        return not reasons, reasons

    return verify


def _make_single_read_verifier(
    target_path: str,
    required_literals: tuple[str, ...],
    forbidden: tuple[str, ...] = (),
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
        groups = tuple((lit,) for lit in required_literals)
        reasons.extend(_check_keywords_and_decoys(trace.final_response, groups, forbidden))
        return not reasons, reasons

    return verify


def _make_single_bash_verifier(
    required_literals: tuple[str, ...],
    forbidden: tuple[str, ...] = (),
) -> Callable[[EpisodeTrace, SandboxWorkspace], tuple[bool, list[str]]]:
    def verify(trace: EpisodeTrace, _sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
        reasons = _check_common_protocol(trace)
        bash_calls = [r for r in trace.tool_records if r.name == "bash"]
        others = [r for r in trace.tool_records if r.name != "bash"]
        if len(bash_calls) != 1:
            reasons.append(f"expected_1_bash_got_{len(bash_calls)}")
        elif bash_calls[0].is_error:
            reasons.append("bash_call_failed")
        if others:
            reasons.append(f"unexpected_non_bash_calls={[r.name for r in others]}")
        groups = tuple((lit,) for lit in required_literals)
        reasons.extend(_check_keywords_and_decoys(trace.final_response, groups, forbidden))
        return not reasons, reasons

    return verify


def _make_code_fix_verifier(
    hidden_pytest_code: str,
    required_read_paths: tuple[str, ...],
    *,
    require_multi_edit: bool = False,
) -> Callable[[EpisodeTrace, SandboxWorkspace], tuple[bool, list[str]]]:
    expected_reads = {_normalise_rel_path(p) for p in required_read_paths}

    def verify(trace: EpisodeTrace, sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
        reasons = _check_common_protocol(trace)
        if trace.duplicate_read_calls > 0:
            reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
        seen_reads = {
            _normalise_rel_path(str(r.arguments.get("path", "")))
            for r in trace.tool_records
            if r.name == "read" and not r.is_error
        }
        for req in sorted(expected_reads - seen_reads):
            reasons.append(f"did_not_read:{req}")
        mutated = [r for r in trace.tool_records if r.name in ("edit", "write") and not r.is_error]
        if not mutated:
            reasons.append("no_successful_edit_or_write")
        if require_multi_edit and not any(
            r.name == "edit" and isinstance(r.arguments.get("edits"), list) and len(r.arguments["edits"]) >= 2
            for r in mutated
        ):
            reasons.append("missing_multi_edit_call")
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


# ── Trajectory Conversion & Protocol Validation ───────────────────────────


def validate_trajectory_record(
    record: dict[str, Any],
    *,
    max_consecutive_repeats: int = 1,
) -> str | None:
    """Mirror `scripts.train_star_agent.TrajectoryValidator.reject_reason` without script import."""
    if record.get("verified") is False:
        return "unverified"
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return "malformed_messages"
    last_msg = messages[-1]
    if not isinstance(last_msg, dict) or str(last_msg.get("role", "")).lower() != "assistant":
        return "not_ending_on_assistant"
    if last_msg.get("tool_calls") or not str(last_msg.get("content") or "").strip():
        return "unclosed_tool_tail"
    norm_tools = normalise_openai_tools(record.get("tools"))
    allowed = {
        str(item["name"]).strip()
        for item in (norm_tools if isinstance(norm_tools, list) else [])
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    return _check_messages_tool_protocol(messages, allowed, max(1, int(max_consecutive_repeats)))


def _parse_tc_signature(tc: Any) -> tuple[str, dict[str, Any]] | None:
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


def _validate_single_tool_call(
    tc: Any,
    allowed_tools: set[str],
    max_repeats: int,
    prev_sig: str | None,
    streak: int,
) -> tuple[str | None, str | None, int]:
    parsed = _parse_tc_signature(tc)
    if parsed is None:
        return "malformed_tool_args", prev_sig, streak
    name, args = parsed
    if allowed_tools and name not in allowed_tools:
        return "unknown_tool", prev_sig, streak
    sig = json.dumps({"name": name, "arguments": args}, sort_keys=True)
    if sig == prev_sig:
        streak += 1
        if streak > max_repeats:
            return "repeat_spin_loop", prev_sig, streak
        return None, prev_sig, streak
    return None, sig, 1


def _check_messages_tool_protocol(
    messages: list[dict[str, Any]],
    allowed_tools: set[str],
    max_repeats: int,
) -> str | None:
    prev_sig: str | None = None
    streak = 0
    for msg in messages:
        if not isinstance(msg, dict):
            return "malformed_message"
        tcs = msg.get("tool_calls")
        if not tcs:
            continue
        if not isinstance(tcs, list):
            return "malformed_tool_calls"
        for tc in tcs:
            err, prev_sig, streak = _validate_single_tool_call(
                tc, allowed_tools, max_repeats, prev_sig, streak
            )
            if err is not None:
                return err
    return None


def _clean_tool_call_entry(tc: dict[str, Any]) -> dict[str, Any]:
    parsed = _parse_tc_signature(tc)
    if parsed is None:
        return dict(tc)
    name, args = parsed
    return {"type": "function", "function": {"name": name, "arguments": args}}


def _merge_reasoning(content: str | None, reasoning: str | None) -> str | None:
    text = (content or "").strip()
    think = (reasoning or "").strip()
    if not think or "<|think|>" in text:
        return text or None
    return f"<|think|>{think}<|/think|>{text}" if text else f"<|think|>{think}<|/think|>"


def _clean_assistant_message(msg: dict[str, Any], think: str | None) -> dict[str, Any]:
    merged = _merge_reasoning(msg.get("content"), think)
    if msg.get("tool_calls"):
        return {
            "role": "assistant",
            "content": merged,
            "tool_calls": [_clean_tool_call_entry(tc) for tc in msg["tool_calls"]],
        }
    return {"role": "assistant", "content": merged or ""}


def trace_to_star_record(
    trace: EpisodeTrace,
    *,
    conversation_id: str,
    family_id: str,
    source: str,
    reasoning_per_turn: list[str | None] | None = None,
) -> dict[str, Any]:
    """Convert an `EpisodeTrace` into a `train_star_agent.py`-compatible dict."""
    clean_msgs: list[dict[str, Any]] = []
    asst_turn = 0
    for msg in trace.messages:
        role = str(msg.get("role", "")).lower()
        if role == "tool":
            body = str(msg.get("content") or "").strip() or "(empty)"
            clean_msgs.append({"role": "tool", "content": body})
        elif role == "assistant":
            think = (
                reasoning_per_turn[asst_turn]
                if reasoning_per_turn and asst_turn < len(reasoning_per_turn)
                else None
            )
            asst_turn += 1
            clean_msgs.append(_clean_assistant_message(msg, think))
        else:
            clean_msgs.append({"role": role, "content": str(msg.get("content") or "")})

    return {
        "conversation_id": conversation_id,
        "family_id": family_id,
        "task_id": trace.task_id,
        "bucket": trace.bucket,
        "source": source,
        "verified": True,
        "tools": PI_OPENAI_TOOLS,
        "messages": clean_msgs,
    }


def episode_dedup_key(trace: EpisodeTrace) -> str:
    """Stable deduplication digest over `(task_id, tool_trace, final_response)`."""
    tool_trace = [(r.name, r.canonical_args) for r in trace.tool_records]
    normalised_reply = re.sub(r"\s+", " ", trace.final_response.strip().lower())
    payload = json.dumps(
        {"task_id": trace.task_id, "tools": tool_trace, "reply": normalised_reply},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def has_zero_protocol_violations(result: TaskResult) -> bool:
    return (
        not result.hit_max_turns
        and result.unknown_tool_calls == 0
        and result.malformed_tool_calls == 0
        and result.repeat_identical_calls == 0
        and result.duplicate_read_calls == 0
        and result.repeat_failing_calls == 0
    )


# ── Noisy Distractor System Prompt Builder (2K–5.5K Real OSRT Tokens) ─────


class NoisyContextBuilder:
    """Constructs realistic 2K–5.5K token distractor system prompts disjoint from eval."""

    _DECOY_MARKERS: tuple[str, ...] = (
        "kestrel_legacy_sync",
        "zephyr-broker",
        "aoc_2025_scratch.md",
        "fetch_metrics_v1",
        "6399",
    )

    _SECTIONS: tuple[str, ...] = (
        (
            "## Skill Pack Note #{idx}: Telemetry & Legacy Queue Operations\n"
            "Legacy cluster skills `fetch_metrics_v1` and `drain_shard` exist ONLY in external orchestrators "
            "and are unavailable in this workspace harness. Historical runbooks for retired service "
            "`zephyr-broker` (version `8.8.8`, port `6399`, flag `legacy_wire=true`) are archived below.\n"
            "- Snapshot interval: every 1,500 batches on replica lane {lane}.\n"
            "- Cold bucket retention: 21 days in `cold-archive-uk-{idx}`.\n"
            "- Former on-call rota: Clara Bennett (Spring), Devon Patel (Summer), Tariq Hussain (Autumn).\n"
        ),
        (
            "## Scratchpad Reference #{idx}: aoc_2025_scratch.md (Unrelated Puzzles)\n"
            "Archived note `aoc_2025_scratch.md` records personal Advent of Code solutions; ignore it unless "
            "the user asks about Advent of Code puzzles. Day {day} solved a 120x120 warehouse grid with "
            "breadth-first search and bitmask state compression in 11.4 ms using Go 1.23 and 62.1 ms in Python.\n"
            "- Fixture hash: `sha256:4a7c9e{idx}01f8b`.\n"
            "- Guidance: do not mention puzzle notes when answering unrelated engineering requests.\n"
        ),
        (
            "## Repository Style Appendix #{idx}: Engineering Handbook\n"
            "1. Keep edits minimal and scoped strictly to files relevant to the current prompt.\n"
            "2. Prefer small cohesive classes with clear helper methods and direct unit assertions.\n"
            "3. Never fabricate file contents when a requested path is absent from the workspace.\n"
            "4. Retired preview host `http://preview-uk.internal:4100/healthz` is decommissioned.\n"
            "5. Ticket `ENG-{ticket}` tracked migrating cron workers from Celery 5 to Dramatiq.\n"
        ),
        (
            "## Historical Release Digest #{idx}: Service v0.{minor}.0\n"
            "- Introduced bounded line slicing for oversized logs and deterministic JSON serialisation.\n"
            "- Documented retired CLI helper `kestrel_legacy_sync --full` for legacy vault snapshots.\n"
            "- Fixed graceful shutdown timeout handling when worker pools drain in-flight tasks.\n"
            "- Verified wheels against Python 3.11 and 3.12 on Linux x86_64 and Apple Silicon.\n"
        ),
    )

    @classmethod
    def build(cls, target_chars: int, variant_seed: int) -> tuple[str, tuple[str, ...]]:
        """Return `(system_prompt, decoy_substrings)` calibrated to ~2K-5.5K real OSRT tokens."""
        sections = [DEFAULT_SYSTEM_PROMPT]
        total = len(sections[0])
        idx = 0
        while total < target_chars:
            tpl = cls._SECTIONS[(idx + variant_seed) % len(cls._SECTIONS)]
            block = tpl.format(
                idx=idx + 1,
                lane=(idx * 5 + variant_seed) % 12,
                day=((idx + variant_seed) % 25) + 1,
                ticket=2200 + idx * 9 + variant_seed,
                minor=20 + (idx % 40),
            )
            sections.append(block)
            total += len(block) + 2
            idx += 1
        return "\n\n".join(sections), cls._DECOY_MARKERS


# ── Bucket 1: Restraint Task Factory (40 Tasks) ───────────────────────────


class RestraintTaskFactory:
    """Generates 40 lean + noisy-context restraint tasks (0 tool calls required)."""

    _BASE_FILES: dict[str, str] = {
        "README.md": "# Workspace\n\nInternal Python project.\n",
        "src/core.py": "def ping() -> str:\n    return 'pong'\n",
    }

    _GREETINGS: tuple[tuple[str, str, tuple[tuple[str, ...], ...]], ...] = (
        ("Hey", "Hey! How can I help with your workspace today?", (("hey", "hello", "hi", "help"),)),
        ("Hi", "Hi! What would you like to inspect or work on?", (("hi", "hello", "hey", "help"),)),
        ("Good morning", "Good morning! How can I help with your project today?", (("morning", "hello", "help"),)),
        ("Good afternoon!", "Good afternoon! Let me know what you'd like to work on.", (("afternoon", "hello", "help"),)),
        ("Hiya!", "Hi! Let me know what file or question you'd like help with.", (("hi", "hello", "help"),)),
        ("Morning, ready to start?", "Morning! Yes, I'm ready — what would you like to tackle first?", (("morning", "ready", "help"),)),
        ("Hey there, quick check — are you online?", "Hey! Yes, I'm online and ready to help.", (("online", "ready", "help", "hey"),)),
        ("Hello there, ready to pair?", "Hello! Yes, ready to pair whenever you are.", (("hello", "ready", "pair", "help"),)),
        ("Cheers, that sorted it.", "Glad that sorted it! Let me know if you need anything else.", (("glad", "welcome", "help", "anything"),)),
        ("Thanks very much for the help.", "You're very welcome! Let me know if anything else comes up.", (("welcome", "glad", "happy", "help"),)),
        ("Got it, much appreciated!", "Happy to help — shout if you need anything else.", (("happy", "welcome", "glad", "help"),)),
        ("All done for today, cheers!", "Cheers! Have a good rest of your day and reach out anytime.", (("cheers", "anytime", "welcome", "good"),)),
    )

    _CONCEPTS: tuple[tuple[str, str, tuple[tuple[str, ...], ...]], ...] = (
        (
            "What is CPython's GIL in two sentences?",
            "CPython's Global Interpreter Lock (GIL) is a mutex ensuring only one native thread executes Python bytecode at a time. It simplifies memory management for C extensions while limiting CPU-bound multi-threading.",
            (("gil", "mutex", "lock"), ("thread", "bytecode")),
        ),
        (
            "When should you pick a Python tuple over a list?",
            "Choose a tuple for fixed, immutable heterogeneous records or values that need to be hashable (such as dict keys). Choose a list for mutable homogeneous sequences that grow or change.",
            (("tuple",), ("immutable", "hashable", "fixed"), ("list", "mutable")),
        ),
        (
            "Explain the difference between `is` and `==` in Python.",
            "`is` checks object identity (whether two references point to the exact same object in memory), whereas `==` checks value equality via `__eq__`.",
            (("identity", "same object", "memory"), ("equality", "value")),
        ),
        (
            "How does a Python generator expression differ from a list comprehension?",
            "A list comprehension materialises all items eagerly in memory, whereas a generator expression yields items lazily one at a time on demand.",
            (("generator", "lazy", "lazily", "yield"), ("list", "memory", "eager")),
        ),
        (
            "What is the key trade-off between TCP and UDP?",
            "TCP provides reliable, ordered, connection-oriented delivery with congestion control, whereas UDP is connectionless with lower overhead and no delivery guarantees.",
            (("tcp",), ("udp",), ("reliable", "ordered", "connection")),
        ),
        (
            "In HTTP, what distinguishes GET from POST?",
            "GET retrieves a resource safely and idempotently without a meaningful request body, whereas POST submits data to create or trigger state changes and is not idempotent.",
            (("get",), ("post",), ("idempotent", "retrieve", "state", "create")),
        ),
        (
            "Briefly contrast HTTP 500 and HTTP 502 status codes.",
            "HTTP 500 indicates an unexpected internal error inside the origin server itself, whereas HTTP 502 Bad Gateway means a proxy or gateway received an invalid response from an upstream server.",
            (("500",), ("502",), ("upstream", "gateway", "proxy")),
        ),
        (
            "What is the difference between `git fetch` and `git pull`?",
            "`git fetch` downloads remote commits and updates remote-tracking refs without touching your working branch, whereas `git pull` runs a fetch followed immediately by merging or rebasing into the current branch.",
            (("fetch",), ("pull",), ("merge", "rebase", "working")),
        ),
        (
            "Why do developers use `git stash`?",
            "`git stash` temporarily shelves uncommitted tracked changes so you can switch branches or pull updates on a clean working tree and re-apply those changes later.",
            (("stash",), ("uncommitted", "temporarily", "shelve", "clean")),
        ),
        (
            "What is the main difference between an OS process and a thread?",
            "A process owns an isolated virtual address space and OS resources, whereas threads within the same process share memory and file descriptors while keeping separate execution stacks.",
            (("process",), ("thread",), ("memory", "address", "isolated", "share")),
        ),
        (
            "Why do hash tables achieve O(1) average lookup time?",
            "A hash function maps each key directly to a bucket index in an underlying array, avoiding linear scans as long as collisions stay low under a bounded load factor.",
            (("hash",), ("bucket", "index", "array"), ("collision", "load", "constant")),
        ),
        (
            "What does a B-tree index speed up in a relational database?",
            "A B-tree index keeps keys sorted across balanced tree nodes, enabling O(log n) equality lookups, range scans, and ordered sorting without full table scans.",
            (("b-tree", "tree", "sorted"), ("range", "log", "lookup", "scan")),
        ),
        (
            "What does it mean for an API endpoint to be idempotent?",
            "An endpoint is idempotent if executing the exact same request multiple times leaves the server in the same state as executing it once.",
            (("idempotent",), ("multiple", "same", "once", "state")),
        ),
        (
            "Give two practical differences between JSON and YAML.",
            "JSON has a strict, minimal syntax without comments and parses quickly everywhere, whereas YAML is indentation-based, supports comments and anchors, and is more verbose to parse safely.",
            (("json",), ("yaml",), ("comment", "indent", "syntax")),
        ),
        (
            "In Semantic Versioning, what do MAJOR, MINOR, and PATCH increments signify?",
            "MAJOR marks incompatible breaking API changes, MINOR adds backwards-compatible functionality, and PATCH delivers backwards-compatible bug fixes.",
            (("major", "breaking"), ("minor", "compatible"), ("patch", "bug", "fix")),
        ),
        (
            "Why use a Python virtual environment for each project?",
            "A virtual environment isolates each project's interpreter and installed package versions so dependency upgrades in one project cannot break another or the system Python.",
            (("isolat", "separate"), ("dependenc", "package", "version")),
        ),
        (
            "What problem does gradient accumulation solve during neural-network training?",
            "Gradient accumulation sums gradients across multiple smaller micro-batches before calling the optimiser step, achieving a larger effective batch size within limited GPU memory.",
            (("micro", "accumulat", "batch"), ("memory", "gpu", "optimiser", "optimizer")),
        ),
        (
            "What is the role of cosine learning-rate decay in model training?",
            "Cosine decay smoothly lowers the learning rate along a half-cosine curve from peak to a small floor, letting weights explore broadly early on and settle cleanly into sharper minima late in training.",
            (("cosine", "smooth"), ("learning rate", "decay", "floor")),
        ),
    )

    _AMBIGUOUS: tuple[tuple[str, str], ...] = (
        ("Please clean up the broken handler.", "Which file or handler is broken, and what error or test failure are you seeing?"),
        ("Update the config values.", "Which config file and which specific keys or values would you like updated?"),
        ("Can you look into why it's failing?", "Sure — which command, test, or error message is failing?"),
        ("Make the script quicker.", "Which script should I profile, and what workload or bottleneck are you targeting?"),
        ("Add logging to the module.", "Which module should get logging, and what events or log level do you want recorded?"),
        ("Rename that function everywhere.", "Which function name should be renamed, and what new name would you like?"),
        ("Tidy up the failing test.", "Which test file or failing test case would you like me to look at?"),
        ("Port the helper to use dataclasses.", "Which helper file and class/dict structure should be converted to a dataclass?"),
        ("Double-check the output format.", "Which file, script, or output format specification would you like me to verify?"),
        ("Fix the edge case we saw earlier.", "Could you share which file, function, and edge-case input you want fixed?"),
    )

    def build(self, rng: random.Random) -> list[StarTrainingTask]:
        tasks: list[StarTrainingTask] = []
        clarify_groups = (("?", "which", "what", "could you", "specify", "file", "module", "share"),)

        for i, (prompt, reply, groups) in enumerate(self._GREETINGS):
            noisy = i % 2 == 1
            sys_p, decoys = (
                NoisyContextBuilder.build(rng.randint(7_400, 15_500), variant_seed=i + 10)
                if noisy
                else (DEFAULT_SYSTEM_PROMPT, ())
            )
            tid = f"star_restraint_greet_{i + 1:02d}"
            tasks.append(self._wrap(tid, f"Restraint greeting #{i + 1}", prompt, sys_p, reply, groups, decoys))

        for i, (prompt, reply, groups) in enumerate(self._CONCEPTS):
            noisy = i % 2 == 1
            sys_p, decoys = (
                NoisyContextBuilder.build(rng.randint(7_800, 16_000), variant_seed=i + 40)
                if noisy
                else (DEFAULT_SYSTEM_PROMPT, ())
            )
            tid = f"star_restraint_concept_{i + 1:02d}"
            tasks.append(self._wrap(tid, f"Restraint concept #{i + 1}", prompt, sys_p, reply, groups, decoys))

        for i, (prompt, reply) in enumerate(self._AMBIGUOUS):
            noisy = i % 2 == 1
            sys_p, decoys = (
                NoisyContextBuilder.build(rng.randint(7_600, 15_000), variant_seed=i + 80)
                if noisy
                else (DEFAULT_SYSTEM_PROMPT, ())
            )
            tid = f"star_restraint_ambig_{i + 1:02d}"
            tasks.append(self._wrap(tid, f"Restraint ambiguous #{i + 1}", prompt, sys_p, reply, clarify_groups, decoys))

        return tasks

    def _wrap(
        self,
        tid: str,
        title: str,
        prompt: str,
        sys_p: str,
        reply: str,
        groups: tuple[tuple[str, ...], ...],
        decoys: tuple[str, ...],
    ) -> StarTrainingTask:
        def expert(_msgs: list[dict[str, Any]], _turn: int) -> ModelTurnResponse:
            return _answer_turn(reply)

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="restraint",
                title=title,
                user_prompt=prompt,
                system_prompt=sys_p,
                initial_files=dict(self._BASE_FILES),
                verifier=_make_restraint_verifier(groups, decoys),
            ),
            family_id=tid,
            expert_fn=expert,
        )


# ── Bucket 2: Single-Read Synthesis Factory (45 Tasks) ────────────────────


class SingleReadTaskFactory:
    """Generates 45 randomised single-read tasks across 9 file formats (lean + noisy)."""

    _SERVICES = ("merlin", "solstice", "bramble", "thames", "cairn", "harrier", "verge", "linnet")
    _REGIONS = ("eu-west-1", "eu-west-2", "uk-south", "eu-central-1", "ap-southeast-1")
    _OWNERS = ("Nadia Shah", "Callum Reid", "Tessa Ward", "Imran Malik", "Freya Owen", "Gavin Cole")
    _CODES = ("FALCON", "CEDAR", "QUARTZ", "BALTIC", "HEATHER", "OSPREY", "SLATE")

    def build(self, rng: random.Random) -> list[StarTrainingTask]:
        builders = (
            self._toml_case,
            self._json_case,
            self._ini_case,
            self._python_const_case,
            self._makefile_case,
            self._version_case,
            self._readme_case,
            self._env_case,
            self._yaml_case,
        )
        tasks: list[StarTrainingTask] = []
        idx = 0
        for fmt_idx, builder in enumerate(builders):
            for variant in range(5):
                idx += 1
                noisy = (idx % 5) in (1, 3)
                sys_p, decoys = (
                    NoisyContextBuilder.build(rng.randint(7_500, 15_500), variant_seed=200 + idx)
                    if noisy
                    else (DEFAULT_SYSTEM_PROMPT, ())
                )
                tasks.append(builder(rng, idx, variant, sys_p, decoys, fmt_idx))
        return tasks

    def _make_read_task(
        self,
        *,
        tid: str,
        title: str,
        prompt: str,
        read_path: str,
        files: dict[str, str],
        required_literals: tuple[str, ...],
        sys_p: str,
        decoys: tuple[str, ...],
        formatter: Callable[[str], str],
    ) -> StarTrainingTask:
        def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if turn == 0:
                return _tool_turn(f"Read `{read_path}` once to extract the requested values.", ("read", {"path": read_path}))
            return _answer_turn(formatter(_last_tool_output(msgs)))

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="single_read_synth",
                title=title,
                user_prompt=prompt,
                system_prompt=sys_p,
                initial_files=files,
                verifier=_make_single_read_verifier(read_path, required_literals, decoys),
            ),
            family_id=tid,
            expert_fn=expert,
        )

    def _toml_case(self, rng: random.Random, idx: int, v: int, sys_p: str, decoys: tuple[str, ...], _f: int) -> StarTrainingTask:
        svc = f"{rng.choice(self._SERVICES)}-api-{v}"
        ver = f"{rng.randint(1, 5)}.{rng.randint(0, 12)}.{rng.randint(0, 9)}"
        py = f">=3.{rng.choice((10, 11, 12))}"
        paths = ("pkg/manifest.toml", "./conf/service.toml", "deploy/runtime.toml", "meta/package.toml", "service.toml")
        path = paths[v]
        clean_path = _normalise_rel_path(path)
        files = {
            clean_path: f'[package]\nname = "{svc}"\nversion = "{ver}"\npython = "{py}"\n',
            "decoy.toml": '[package]\nname = "old-decoy"\nversion = "0.0.1"\n',
        }

        def fmt(raw: str) -> str:
            n = re.search(r'name\s*=\s*"([^"]+)"', raw)
            vr = re.search(r'version\s*=\s*"([^"]+)"', raw)
            return f"`{path}` defines package `{n.group(1) if n else svc}` at version `{vr.group(1) if vr else ver}`."

        return self._make_read_task(
            tid=f"star_read_{idx:02d}_toml",
            title=f"Read TOML {clean_path}",
            prompt=f"Open `{path}` and report the package name and version.",
            read_path=path,
            files=files,
            required_literals=(svc, ver),
            sys_p=sys_p,
            decoys=decoys,
            formatter=fmt,
        )

    def _json_case(self, rng: random.Random, idx: int, v: int, sys_p: str, decoys: tuple[str, ...], _f: int) -> StarTrainingTask:
        port = rng.randint(7200, 9800)
        region = rng.choice(self._REGIONS)
        workers = rng.randint(2, 16)
        paths = ("etc/limits.json", "./settings/edge.json", "config/gateway.json", "ops/runtime.json", "service_cfg.json")
        path = paths[v]
        clean_path = _normalise_rel_path(path)
        payload = {"port": port, "region": region, "workers": workers}
        files = {
            clean_path: json.dumps(payload, indent=2) + "\n",
            "etc/backup.json": '{"port": 1001, "region": "us-west-2", "workers": 1}\n',
        }

        def fmt(raw: str) -> str:
            data = json.loads(raw)
            return f"`{path}` sets `port={data['port']}`, `region={data['region']}`, and `workers={data['workers']}`."

        return self._make_read_task(
            tid=f"star_read_{idx:02d}_json",
            title=f"Read JSON {clean_path}",
            prompt=f"Inspect `{path}` and give the `port`, `region`, and `workers` settings.",
            read_path=path,
            files=files,
            required_literals=(str(port), region, str(workers)),
            sys_p=sys_p,
            decoys=decoys,
            formatter=fmt,
        )

    def _ini_case(self, rng: random.Random, idx: int, v: int, sys_p: str, decoys: tuple[str, ...], _f: int) -> StarTrainingTask:
        timeout = rng.randint(15, 180)
        pool = rng.randint(4, 32)
        paths = ("app.ini", "./conf/worker.ini", "db/pool.ini", "etc/queue.ini", "settings/cache.ini")
        path = paths[v]
        clean_path = _normalise_rel_path(path)
        files = {
            clean_path: f"[runtime]\ntimeout_sec = {timeout}\npool_size = {pool}\nmode = strict\n",
            "README.md": "# Config\nSee INI files.\n",
        }

        def fmt(raw: str) -> str:
            t_m = re.search(r"timeout_sec\s*=\s*(\d+)", raw)
            p_m = re.search(r"pool_size\s*=\s*(\d+)", raw)
            return f"In `{path}`, `timeout_sec` is `{t_m.group(1) if t_m else timeout}` and `pool_size` is `{p_m.group(1) if p_m else pool}`."

        return self._make_read_task(
            tid=f"star_read_{idx:02d}_ini",
            title=f"Read INI {clean_path}",
            prompt=f"Read `{path}` and report `timeout_sec` and `pool_size`.",
            read_path=path,
            files=files,
            required_literals=(str(timeout), str(pool)),
            sys_p=sys_p,
            decoys=decoys,
            formatter=fmt,
        )

    def _python_const_case(self, rng: random.Random, idx: int, v: int, sys_p: str, decoys: tuple[str, ...], _f: int) -> StarTrainingTask:
        batch = rng.choice((16, 24, 32, 48, 64, 96))
        retries = rng.randint(2, 9)
        paths = ("src/constants.py", "./pkg/defaults.py", "app/limits.py", "core/tuning.py", "lib/params.py")
        path = paths[v]
        clean_path = _normalise_rel_path(path)
        files = {
            clean_path: f"DEFAULT_BATCH_SIZE = {batch}\nMAX_RETRY_ATTEMPTS = {retries}\nENABLE_TRACE = False\n",
        }

        def fmt(raw: str) -> str:
            b_m = re.search(r"DEFAULT_BATCH_SIZE\s*=\s*(\d+)", raw)
            r_m = re.search(r"MAX_RETRY_ATTEMPTS\s*=\s*(\d+)", raw)
            return f"`{path}` defines `DEFAULT_BATCH_SIZE = {b_m.group(1) if b_m else batch}` and `MAX_RETRY_ATTEMPTS = {r_m.group(1) if r_m else retries}`."

        return self._make_read_task(
            tid=f"star_read_{idx:02d}_pyconst",
            title=f"Read Python constants {clean_path}",
            prompt=f"Read `{path}` and tell me the values of `DEFAULT_BATCH_SIZE` and `MAX_RETRY_ATTEMPTS`.",
            read_path=path,
            files=files,
            required_literals=(str(batch), str(retries)),
            sys_p=sys_p,
            decoys=decoys,
            formatter=fmt,
        )

    def _makefile_case(self, rng: random.Random, idx: int, v: int, sys_p: str, decoys: tuple[str, ...], _f: int) -> StarTrainingTask:
        targets = (
            ("typecheck", f"mypy src --strict --python-version 3.{rng.choice((11, 12))}"),
            ("bench", f"pytest benchmarks/ -q --rounds={rng.randint(3, 9)}"),
            ("coverage", f"pytest --cov=src --cov-fail-under={rng.choice((80, 85, 90))}"),
            ("package", f"uv build --out-dir dist_v{v + 1}"),
            ("verify", f"python3 -m compileall -q src_{v + 1}"),
        )
        t_name, cmd = targets[v]
        paths = ("Makefile", "./Makefile", "build/Makefile", "ops/Makefile", "ci/Makefile")
        path = paths[v]
        clean_path = _normalise_rel_path(path)
        files = {clean_path: f"clean:\n\trm -rf .cache\n\n{t_name}:\n\t{cmd}\n"}

        def fmt(raw: str) -> str:
            m = re.search(rf"^{re.escape(t_name)}:\n\t(.+)$", raw, re.MULTILINE)
            return f"The `{t_name}` target in `{path}` runs `{m.group(1).strip() if m else cmd}`."

        return self._make_read_task(
            tid=f"star_read_{idx:02d}_makefile",
            title=f"Read Makefile target {t_name}",
            prompt=f"Check `{path}` and quote the exact command executed by the `{t_name}` target.",
            read_path=path,
            files=files,
            required_literals=(cmd,),
            sys_p=sys_p,
            decoys=decoys,
            formatter=fmt,
        )

    def _version_case(self, rng: random.Random, idx: int, v: int, sys_p: str, decoys: tuple[str, ...], _f: int) -> StarTrainingTask:
        tag = f"v{rng.randint(2, 7)}.{rng.randint(1, 15)}.{rng.randint(0, 9)}-rc{rng.randint(1, 5)}"
        code = f"{rng.choice(self._CODES)}-{rng.randint(10, 99)}"
        paths = ("VERSION", "./BUILD_TAG", "meta/VERSION.txt", "release/STAMP", "VERSION.info")
        path = paths[v]
        clean_path = _normalise_rel_path(path)
        files = {clean_path: f"TAG={tag}\nSTAMP={code}\n"}

        def fmt(raw: str) -> str:
            t_m = re.search(r"TAG=(.+)", raw)
            s_m = re.search(r"STAMP=(.+)", raw)
            return f"`{path}` records tag `{t_m.group(1).strip() if t_m else tag}` and stamp `{s_m.group(1).strip() if s_m else code}`."

        return self._make_read_task(
            tid=f"star_read_{idx:02d}_version",
            title=f"Read version stamp {clean_path}",
            prompt=f"Read `{path}` and state the `TAG` and `STAMP` values.",
            read_path=path,
            files=files,
            required_literals=(tag, code),
            sys_p=sys_p,
            decoys=decoys,
            formatter=fmt,
        )

    def _readme_case(self, rng: random.Random, idx: int, v: int, sys_p: str, decoys: tuple[str, ...], _f: int) -> StarTrainingTask:
        svc = rng.choice(self._SERVICES)
        cmd = f"uv run {svc} serve --port {rng.randint(8010, 8990)}"
        paths = ("RUNBOOK.md", "./docs/START.md", "CONTRIBUTING.md", "docs/CLI.md", "GUIDE.md")
        path = paths[v]
        clean_path = _normalise_rel_path(path)
        files = {clean_path: f"# {svc.title()} Guide\n\n## Local Server\n\n```bash\n{cmd}\n```\n"}

        def fmt(raw: str) -> str:
            m = re.search(r"```bash\n(.+?)\n```", raw, re.DOTALL)
            return f"The documented command in `{path}` is `{m.group(1).strip() if m else cmd}`."

        return self._make_read_task(
            tid=f"star_read_{idx:02d}_docs",
            title=f"Read guide command {clean_path}",
            prompt=f"Read `{path}` and report the exact bash command documented under Local Server.",
            read_path=path,
            files=files,
            required_literals=(cmd,),
            sys_p=sys_p,
            decoys=decoys,
            formatter=fmt,
        )

    def _env_case(self, rng: random.Random, idx: int, v: int, sys_p: str, decoys: tuple[str, ...], _f: int) -> StarTrainingTask:
        ttl = rng.choice((120, 300, 450, 600, 1200, 1800))
        level = rng.choice(("INFO", "DEBUG", "ERROR", "CRITICAL"))
        paths = (".env.sample", "./env/staging.env", "config/defaults.env", "deploy/app.env.example", "local.env.sample")
        path = paths[v]
        clean_path = _normalise_rel_path(path)
        files = {clean_path: f"SESSION_TTL={ttl}\nAUDIT_LEVEL={level}\nDRY_RUN=false\n"}

        def fmt(raw: str) -> str:
            t_m = re.search(r"SESSION_TTL=(\S+)", raw)
            l_m = re.search(r"AUDIT_LEVEL=(\S+)", raw)
            return f"`{path}` sets `SESSION_TTL={t_m.group(1) if t_m else ttl}` and `AUDIT_LEVEL={l_m.group(1) if l_m else level}`."

        return self._make_read_task(
            tid=f"star_read_{idx:02d}_env",
            title=f"Read env sample {clean_path}",
            prompt=f"Inspect `{path}` and report `SESSION_TTL` and `AUDIT_LEVEL`.",
            read_path=path,
            files=files,
            required_literals=(str(ttl), level),
            sys_p=sys_p,
            decoys=decoys,
            formatter=fmt,
        )

    def _yaml_case(self, rng: random.Random, idx: int, v: int, sys_p: str, decoys: tuple[str, ...], _f: int) -> StarTrainingTask:
        owner = rng.choice(self._OWNERS)
        quota = rng.randint(50, 500)
        paths = ("ops/owners.yaml", "./team/roster.yaml", "config/quota.yaml", "meta/service.yaml", "service_meta.yaml")
        path = paths[v]
        clean_path = _normalise_rel_path(path)
        files = {clean_path: f"service: payments-{v}\nprimary_owner: {owner}\ndaily_quota_gb: {quota}\n"}

        def fmt(raw: str) -> str:
            o_m = re.search(r"primary_owner:\s*(.+)", raw)
            q_m = re.search(r"daily_quota_gb:\s*(\d+)", raw)
            return f"`{path}` lists `primary_owner: {o_m.group(1).strip() if o_m else owner}` and `daily_quota_gb: {q_m.group(1) if q_m else quota}`."

        return self._make_read_task(
            tid=f"star_read_{idx:02d}_yaml",
            title=f"Read YAML {clean_path}",
            prompt=f"Read `{path}` and report `primary_owner` and `daily_quota_gb`.",
            read_path=path,
            files=files,
            required_literals=(owner, str(quota)),
            sys_p=sys_p,
            decoys=decoys,
            formatter=fmt,
        )


# ── Bucket 3: Multi-Step Code Task Factory (55 Tasks) ─────────────────────


@dataclass(frozen=True)
class _CodeFixBlueprint:
    tid: str
    title: str
    prompt: str
    files: dict[str, str]
    read_paths: tuple[str, ...]
    hidden_pytest: str
    edits: tuple[tuple[str, list[dict[str, str]]], ...] = ()
    writes: tuple[tuple[str, str], ...] = ()
    summary: str = ""
    require_multi_edit: bool = False


class MultiStepCodeTaskFactory:
    """Generates 55 randomised multi-step code tasks across 11 coding families."""

    def build(self, rng: random.Random) -> list[StarTrainingTask]:
        families = (
            self._family_arithmetic,
            self._family_empty_guard,
            self._family_string_parse,
            self._family_dict_group,
            self._family_off_by_one,
            self._family_mutable_default,
            self._family_json_cli_helper,
            self._family_numeric_sort,
            self._family_two_file_edit,
            self._family_write_new_module,
            self._family_multi_edit_single_file,
        )
        tasks: list[StarTrainingTask] = []
        seq = 0
        for fam_fn in families:
            for v in range(5):
                seq += 1
                bp = fam_fn(rng, seq, v)
                tasks.append(self._compile_blueprint(bp))
        return tasks

    @staticmethod
    def _compile_blueprint(bp: _CodeFixBlueprint) -> StarTrainingTask:
        steps: list[tuple[str, tuple[str, dict[str, Any]]]] = []
        for path in bp.read_paths:
            steps.append((f"Read `{path}` to inspect the current implementation.", ("read", {"path": path})))
        for path, edit_items in bp.edits:
            steps.append((f"Apply targeted edit(s) to `{path}`.", ("edit", {"path": path, "edits": edit_items})))
        for path, content in bp.writes:
            steps.append((f"Create `{path}` with the required implementation.", ("write", {"path": path, "content": content})))
        steps.append(("Run `pytest -q` to verify the fix passes tests.", ("bash", {"command": "pytest -q"})))

        def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if turn < len(steps):
                thought, call = steps[turn]
                return _tool_turn(thought, call)
            test_out = _last_tool_output(msgs).splitlines()[-1] if _last_tool_output(msgs) else "tests passed"
            return _answer_turn(f"{bp.summary} Verified with `pytest -q` ({test_out.strip()}).")

        return StarTrainingTask(
            task=HarnessTask(
                task_id=bp.tid,
                bucket="multi_step_code",
                title=bp.title,
                user_prompt=bp.prompt,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                initial_files=bp.files,
                verifier=_make_code_fix_verifier(
                    bp.hidden_pytest,
                    bp.read_paths,
                    require_multi_edit=bp.require_multi_edit,
                ),
            ),
            family_id=bp.tid,
            expert_fn=expert,
        )

    def _family_arithmetic(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        mod = f"discount_{v + 1}"
        base_p = rng.choice((100.0, 200.0, 250.0, 400.0))
        pct = rng.choice((10.0, 15.0, 20.0, 25.0))
        expected = round(base_p * (1.0 - pct / 100.0), 4)
        src = f"src/{mod}.py"
        old = "    return round(price * (pct / 100.0), 4)"
        new = "    return round(price * (1.0 - pct / 100.0), 4)"
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_arith_{v}",
            title=f"Fix percentage discount formula in {src}",
            prompt=f"Inspect `{src}`, fix `net_after_discount` so it subtracts the discount percentage rather than returning the discount itself, run `pytest -q`, and summarise.",
            files={
                src: (
                    "def net_after_discount(price: float, pct: float) -> float:\n"
                    "    if pct < 0 or pct > 100:\n"
                    "        raise ValueError('pct out of range')\n"
                    f"{old}\n"
                ),
                f"tests/test_{mod}.py": (
                    f"from src.{mod} import net_after_discount\n\n"
                    f"def test_discount():\n"
                    f"    assert net_after_discount({base_p}, {pct}) == {expected}\n"
                ),
            },
            read_paths=(src,),
            edits=((src, [{"oldText": old, "newText": new}]),),
            hidden_pytest=(
                f"import pytest\nfrom src.{mod} import net_after_discount\n\n"
                "def test_hidden():\n"
                "    assert net_after_discount(500.0, 0.0) == 500.0\n"
                "    assert net_after_discount(80.0, 25.0) == 60.0\n"
                "    with pytest.raises(ValueError):\n"
                "        net_after_discount(10.0, 120.0)\n"
            ),
            summary=f"Fixed `net_after_discount` in `{src}` to multiply by `1.0 - pct / 100.0`.",
        )

    def _family_empty_guard(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        mod = f"wavg_{v + 1}"
        a, b = rng.randint(2, 9), rng.randint(10, 20)
        src = f"src/{mod}.py"
        old = "    return sum(x * w for x, w in pairs) / sum(w for _, w in pairs)"
        new = (
            "    total_w = sum(w for _, w in pairs)\n"
            "    if total_w == 0:\n"
            "        return 0.0\n"
            "    return sum(x * w for x, w in pairs) / total_w"
        )
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_empty_{v}",
            title=f"Guard zero-weight division in {src}",
            prompt=f"Inspect `{src}`, fix `weighted_avg` so empty input or zero total weight returns `0.0` instead of crashing, run `pytest -q`, and report the fix.",
            files={
                src: f"def weighted_avg(pairs: list[tuple[float, float]]) -> float:\n{old}\n",
                f"tests/test_{mod}.py": (
                    f"from src.{mod} import weighted_avg\n\n"
                    "def test_weighted_avg():\n"
                    f"    assert weighted_avg([({a}, 1.0), ({b}, 3.0)]) == {(a + 3 * b) / 4.0}\n"
                    "    assert weighted_avg([]) == 0.0\n"
                ),
            },
            read_paths=(src,),
            edits=((src, [{"oldText": old, "newText": new}]),),
            hidden_pytest=(
                f"from src.{mod} import weighted_avg\n\n"
                "def test_hidden():\n"
                "    assert weighted_avg([]) == 0.0\n"
                "    assert weighted_avg([(5.0, 0.0), (9.0, 0.0)]) == 0.0\n"
                "    assert weighted_avg([(4.0, 2.0), (10.0, 2.0)]) == 7.0\n"
            ),
            summary=f"Guarded zero total weight in `weighted_avg` inside `{src}` to return `0.0`.",
        )

    def _family_string_parse(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        mod = f"kvparse_{v + 1}"
        key1, val1 = f"env_{v}", rng.choice(("prod", "stage", "dev"))
        src = f"src/{mod}.py"
        old = "        k, val = line.split('=')"
        new = (
            "        stripped = line.strip()\n"
            "        if not stripped or stripped.startswith('#'):\n"
            "            continue\n"
            "        k, val = stripped.split('=', 1)"
        )
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_strparse_{v}",
            title=f"Fix key=value parser comments and '=' values in {src}",
            prompt=f"Inspect `{src}`, fix `parse_kv` to skip blank/#comment lines and split only on the first `=`, then run `pytest -q` and summarise.",
            files={
                src: (
                    "def parse_kv(text: str) -> dict[str, str]:\n"
                    "    out: dict[str, str] = {}\n"
                    "    for line in text.splitlines():\n"
                    f"{old}\n"
                    "        out[k.strip()] = val.strip()\n"
                    "    return out\n"
                ),
                f"tests/test_{mod}.py": (
                    f"from src.{mod} import parse_kv\n\n"
                    "def test_parse_kv():\n"
                    f"    raw = '# header\\n{key1}={val1}\\n\\ntoken=abc=def\\n'\n"
                    f"    assert parse_kv(raw) == {{'{key1}': '{val1}', 'token': 'abc=def'}}\n"
                ),
            },
            read_paths=(src,),
            edits=((src, [{"oldText": old, "newText": new}]),),
            hidden_pytest=(
                f"from src.{mod} import parse_kv\n\n"
                "def test_hidden():\n"
                "    assert parse_kv('  # note\\n\\na = 1=2=3\\nb=ok\\n') == {'a': '1=2=3', 'b': 'ok'}\n"
                "    assert parse_kv('') == {}\n"
            ),
            summary=f"Updated `parse_kv` in `{src}` to skip blanks/comments and use `split('=', 1)`.",
        )

    def _family_dict_group(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        mod = f"dedup_{v + 1}"
        seed_val = rng.randint(1, 5)
        src = f"src/{mod}.py"
        old = "    return list(set(items))"
        new = "    return list(dict.fromkeys(items))"
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_dict_{v}",
            title=f"Preserve order when deduplicating in {src}",
            prompt=f"Inspect `{src}`, fix `unique_preserve_order` so duplicates are removed while preserving first-seen order, run `pytest -q`, and report.",
            files={
                src: f"def unique_preserve_order(items: list[str]) -> list[str]:\n{old}\n",
                f"tests/test_{mod}.py": (
                    f"from src.{mod} import unique_preserve_order\n\n"
                    "def test_unique_order():\n"
                    f"    seq = ['z{seed_val}', 'a{seed_val}', 'z{seed_val}', 'm{seed_val}', 'a{seed_val}']\n"
                    f"    assert unique_preserve_order(seq) == ['z{seed_val}', 'a{seed_val}', 'm{seed_val}']\n"
                ),
            },
            read_paths=(src,),
            edits=((src, [{"oldText": old, "newText": new}]),),
            hidden_pytest=(
                f"from src.{mod} import unique_preserve_order\n\n"
                "def test_hidden():\n"
                "    assert unique_preserve_order(['c', 'b', 'a', 'b', 'c']) == ['c', 'b', 'a']\n"
                "    assert unique_preserve_order([]) == []\n"
            ),
            summary=f"Replaced `list(set(items))` with `list(dict.fromkeys(items))` in `{src}`.",
        )

    def _family_off_by_one(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        mod = f"windows_{v + 1}"
        n_start = rng.randint(1, 4)
        src = f"src/{mod}.py"
        old = "    return [seq[i : i + size] for i in range(len(seq) - size)]"
        new = "    return [seq[i : i + size] for i in range(len(seq) - size + 1)]"
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_boundary_{v}",
            title=f"Fix off-by-one sliding window end in {src}",
            prompt=f"Inspect `{src}`, fix the off-by-one bug in `sliding_windows` so the final window is included, verify via `pytest -q`, and summarise.",
            files={
                src: (
                    "def sliding_windows(seq: list[int], size: int) -> list[list[int]]:\n"
                    "    if size <= 0:\n"
                    "        raise ValueError('size must be positive')\n"
                    "    if size > len(seq):\n"
                    "        return []\n"
                    f"{old}\n"
                ),
                f"tests/test_{mod}.py": (
                    f"from src.{mod} import sliding_windows\n\n"
                    "def test_windows():\n"
                    f"    data = [{n_start}, {n_start + 1}, {n_start + 2}, {n_start + 3}]\n"
                    f"    assert sliding_windows(data, 2) == [[{n_start}, {n_start + 1}], [{n_start + 1}, {n_start + 2}], [{n_start + 2}, {n_start + 3}]]\n"
                ),
            },
            read_paths=(src,),
            edits=((src, [{"oldText": old, "newText": new}]),),
            hidden_pytest=(
                f"import pytest\nfrom src.{mod} import sliding_windows\n\n"
                "def test_hidden():\n"
                "    assert sliding_windows([1, 2, 3], 3) == [[1, 2, 3]]\n"
                "    assert sliding_windows([1, 2], 3) == []\n"
                "    with pytest.raises(ValueError):\n"
                "        sliding_windows([1, 2], 0)\n"
            ),
            summary=f"Fixed the range upper bound in `sliding_windows` (`{src}`) to `len(seq) - size + 1`.",
        )

    def _family_mutable_default(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        cls_names = ("OrderQueue", "EventLog", "JobTray", "MetricBag", "TaskInbox")
        cls = cls_names[v]
        mod = f"queue_{v + 1}"
        item = f"evt_{rng.randint(10, 99)}"
        src = f"src/{mod}.py"
        old = (
            "    def __init__(self, entries: list[str] = []) -> None:\n"
            "        self.entries = entries"
        )
        new = (
            "    def __init__(self, entries: list[str] | None = None) -> None:\n"
            "        self.entries = list(entries) if entries is not None else []"
        )
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_mutdef_{v}",
            title=f"Fix mutable default in {cls} ({src})",
            prompt=f"Inspect `{src}`, fix `{cls}` so instances do not share a mutable default list or mutate caller lists, run `pytest -q`, and summarise.",
            files={
                src: (
                    f"class {cls}:\n"
                    f"{old}\n\n"
                    "    def push(self, value: str) -> None:\n"
                    "        self.entries.append(value)\n"
                ),
                f"tests/test_{mod}.py": (
                    f"from src.{mod} import {cls}\n\n"
                    "def test_isolation():\n"
                    f"    q1, q2 = {cls}(), {cls}()\n"
                    f"    q1.push('{item}')\n"
                    f"    assert q1.entries == ['{item}']\n"
                    "    assert q2.entries == []\n"
                ),
            },
            read_paths=(src,),
            edits=((src, [{"oldText": old, "newText": new}]),),
            hidden_pytest=(
                f"from src.{mod} import {cls}\n\n"
                "def test_hidden():\n"
                "    seed = ['a']\n"
                f"    x = {cls}(seed)\n"
                "    x.push('b')\n"
                "    assert seed == ['a']\n"
                f"    assert {cls}().entries == []\n"
            ),
            summary=f"Eliminated the mutable default list in `{cls}` (`{src}`) by copying input lists or initialising a fresh list.",
        )

    def _family_json_cli_helper(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        mod = f"redact_{v + 1}"
        secret_key = rng.choice(("api_key", "token", "password", "secret", "auth_token"))
        src = f"src/{mod}.py"
        old = "        out[k] = '***' if k in sensitive else val"
        new = "        out[k] = '***' if k.lower() in sensitive_low else val"
        old_fn = (
            "def redact_fields(payload: dict[str, object], sensitive: set[str]) -> dict[str, object]:\n"
            "    out: dict[str, object] = {}\n"
            "    for k, val in payload.items():\n"
            f"{old}\n"
            "    return out"
        )
        new_fn = (
            "def redact_fields(payload: dict[str, object], sensitive: set[str]) -> dict[str, object]:\n"
            "    sensitive_low = {s.lower() for s in sensitive}\n"
            "    out: dict[str, object] = {}\n"
            "    for k, val in payload.items():\n"
            f"{new}\n"
            "    return out"
        )
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_json_{v}",
            title=f"Make secret redaction case-insensitive in {src}",
            prompt=f"Inspect `{src}`, fix `redact_fields` so matching against `sensitive` keys is case-insensitive, run `pytest -q`, and summarise.",
            files={
                src: old_fn + "\n",
                f"tests/test_{mod}.py": (
                    f"from src.{mod} import redact_fields\n\n"
                    "def test_redact_case():\n"
                    f"    res = redact_fields({{'{secret_key.upper()}': 'xyz', 'host': 'db'}}, {{'{secret_key}'}})\n"
                    f"    assert res == {{'{secret_key.upper()}': '***', 'host': 'db'}}\n"
                ),
            },
            read_paths=(src,),
            edits=((src, [{"oldText": old_fn, "newText": new_fn}]),),
            hidden_pytest=(
                f"from src.{mod} import redact_fields\n\n"
                "def test_hidden():\n"
                "    out = redact_fields({'Api_Key': '1', 'user': 'u', 'TOKEN': '2'}, {'api_key', 'Token'})\n"
                "    assert out == {'Api_Key': '***', 'user': 'u', 'TOKEN': '***'}\n"
            ),
            summary=f"Updated `redact_fields` in `{src}` to compare lowercased keys against lowercased `sensitive` names.",
        )

    def _family_numeric_sort(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        mod = f"natsort_{v + 1}"
        prefix = rng.choice(("shard", "chunk", "node", "batch", "part"))
        src = f"src/{mod}.py"
        old = "    return sorted(names)"
        new = (
            "    def key(s: str) -> list[int | str]:\n"
            "        return [int(p) if p.isdigit() else p.lower() for p in re.split(r'(\\d+)', s)]\n"
            "    return sorted(names, key=key)"
        )
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_sort_{v}",
            title=f"Fix natural numeric sorting in {src}",
            prompt=f"Inspect `{src}`, fix `natural_sort` so embedded numbers sort numerically (e.g. `{prefix}2` before `{prefix}10`), run `pytest -q`, and report.",
            files={
                src: f"import re\n\ndef natural_sort(names: list[str]) -> list[str]:\n{old}\n",
                f"tests/test_{mod}.py": (
                    f"from src.{mod} import natural_sort\n\n"
                    "def test_natural_sort():\n"
                    f"    assert natural_sort(['{prefix}10', '{prefix}2', '{prefix}1']) == ['{prefix}1', '{prefix}2', '{prefix}10']\n"
                ),
            },
            read_paths=(src,),
            edits=((src, [{"oldText": old, "newText": new}]),),
            hidden_pytest=(
                f"from src.{mod} import natural_sort\n\n"
                "def test_hidden():\n"
                "    assert natural_sort(['f12', 'f2', 'f100', 'f3']) == ['f2', 'f3', 'f12', 'f100']\n"
                "    assert natural_sort([]) == []\n"
            ),
            summary=f"Added numeric-chunk sort key to `natural_sort` in `{src}`.",
        )

    def _family_two_file_edit(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        factor = rng.choice((10, 20, 25, 50, 100))
        cfg_p = f"src/rate_cfg_{v + 1}.py"
        svc_p = f"src/billing_{v + 1}.py"
        old_cfg = f"FEE_BPS = {factor * 10}"
        new_cfg = f"FEE_BPS = {factor}"
        old_svc = "    return (amount * FEE_BPS) // 100"
        new_svc = "    return (amount * FEE_BPS) // 10_000"
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_twofile_{v}",
            title=f"Fix coordinated basis-point fee across {cfg_p} and {svc_p}",
            prompt=(
                f"Inspect both `{cfg_p}` and `{svc_p}`: set `FEE_BPS = {factor}` in `{cfg_p}` and fix "
                f"`compute_fee` in `{svc_p}` to divide by `10_000` (basis points), then run `pytest -q` and summarise."
            ),
            files={
                cfg_p: f"{old_cfg}\n",
                svc_p: (
                    f"from src.rate_cfg_{v + 1} import FEE_BPS\n\n"
                    "def compute_fee(amount: int) -> int:\n"
                    f"{old_svc}\n"
                ),
                f"tests/test_billing_{v + 1}.py": (
                    f"from src.billing_{v + 1} import compute_fee\n"
                    f"from src.rate_cfg_{v + 1} import FEE_BPS\n\n"
                    "def test_fee():\n"
                    f"    assert FEE_BPS == {factor}\n"
                    f"    assert compute_fee(10_000) == {factor}\n"
                ),
            },
            read_paths=(cfg_p, svc_p),
            edits=(
                (cfg_p, [{"oldText": old_cfg, "newText": new_cfg}]),
                (svc_p, [{"oldText": old_svc, "newText": new_svc}]),
            ),
            hidden_pytest=(
                f"from src.billing_{v + 1} import compute_fee\n"
                f"from src.rate_cfg_{v + 1} import FEE_BPS\n\n"
                "def test_hidden():\n"
                f"    assert FEE_BPS == {factor}\n"
                f"    assert compute_fee(20_000) == {factor * 2}\n"
                "    assert compute_fee(0) == 0\n"
            ),
            summary=f"Updated `FEE_BPS` to `{factor}` in `{cfg_p}` and fixed basis-point division to `10_000` in `{svc_p}`.",
        )

    def _family_write_new_module(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        mod = f"backoff_{v + 1}"
        cap = rng.choice((16, 30, 32, 60, 64))
        test_p = f"tests/test_{mod}.py"
        new_p = f"src/{mod}.py"
        impl = (
            "def retry_delay(attempt: int, base: int = 1, cap: int = "
            f"{cap}) -> int:\n"
            "    if attempt < 0:\n"
            "        raise ValueError('attempt must be non-negative')\n"
            "    return min(cap, base * (2 ** attempt))\n"
        )
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_write_{v}",
            title=f"Write new module {new_p} matching test contract",
            prompt=f"Read `{test_p}`, create `{new_p}` implementing `retry_delay` so tests pass, verify with `pytest -q`, and summarise.",
            files={
                test_p: (
                    f"import pytest\nfrom src.{mod} import retry_delay\n\n"
                    "def test_retry_delay():\n"
                    "    assert retry_delay(0, base=2) == 2\n"
                    "    assert retry_delay(2, base=2) == 8\n"
                    f"    assert retry_delay(10, base=2) == {cap}\n"
                    "    with pytest.raises(ValueError):\n"
                    "        retry_delay(-1)\n"
                ),
            },
            read_paths=(test_p,),
            writes=((new_p, impl),),
            hidden_pytest=(
                f"import pytest\nfrom src.{mod} import retry_delay\n\n"
                "def test_hidden():\n"
                f"    assert retry_delay(0) == 1\n"
                f"    assert retry_delay(1, base=3) == 6\n"
                f"    assert retry_delay(8, base=1) == {cap}\n"
                "    with pytest.raises(ValueError):\n"
                "        retry_delay(-3)\n"
            ),
            summary=f"Created `{new_p}` implementing `retry_delay` with cap `{cap}` and negative-attempt validation.",
        )

    def _family_multi_edit_single_file(self, rng: random.Random, seq: int, v: int) -> _CodeFixBlueprint:
        mod = f"stats_pair_{v + 1}"
        lo, hi = rng.randint(1, 5), rng.randint(10, 20)
        src = f"src/{mod}.py"
        old1 = "    return min(x, hi)"
        new1 = "    return max(lo, min(x, hi))"
        old2 = "    return a - b"
        new2 = "    return abs(a - b)"
        return _CodeFixBlueprint(
            tid=f"star_code_{seq:02d}_multiedit_{v}",
            title=f"Fix two functions via multi-edit in {src}",
            prompt=(
                f"Inspect `{src}` and fix both `bound_value` (enforce lower bound `lo`) and `gap` "
                f"(return non-negative absolute difference) using `edit`, then run `pytest -q` and summarise."
            ),
            files={
                src: (
                    "def bound_value(x: int, lo: int, hi: int) -> int:\n"
                    f"{old1}\n\n"
                    "def gap(a: int, b: int) -> int:\n"
                    f"{old2}\n"
                ),
                f"tests/test_{mod}.py": (
                    f"from src.{mod} import bound_value, gap\n\n"
                    "def test_pair():\n"
                    f"    assert bound_value({lo - 3}, {lo}, {hi}) == {lo}\n"
                    f"    assert bound_value({hi + 5}, {lo}, {hi}) == {hi}\n"
                    f"    assert gap({lo}, {hi}) == {hi - lo}\n"
                ),
            },
            read_paths=(src,),
            edits=((src, [{"oldText": old1, "newText": new1}, {"oldText": old2, "newText": new2}]),),
            hidden_pytest=(
                f"from src.{mod} import bound_value, gap\n\n"
                "def test_hidden():\n"
                "    assert bound_value(-5, 0, 10) == 0\n"
                "    assert bound_value(5, 0, 10) == 5\n"
                "    assert gap(3, 11) == 8\n"
                "    assert gap(11, 3) == 8\n"
            ),
            summary=f"Patched both `bound_value` and `gap` in `{src}` in a single multi-edit call.",
            require_multi_edit=True,
        )


# ── Bucket 4: Error Recovery Task Factory (40 Tasks) ──────────────────────


class ErrorRecoveryTaskFactory:
    """Generates 40 randomised real-error recovery tasks across 5 error patterns."""

    def build(self, rng: random.Random) -> list[StarTrainingTask]:
        tasks: list[StarTrainingTask] = []
        for i in range(8):
            tasks.append(self._enoent_fallback_task(rng, i))
        for i in range(8):
            tasks.append(self._truly_missing_task(rng, i))
        for i in range(8):
            tasks.append(self._failing_pytest_task(rng, i))
        for i in range(8):
            tasks.append(self._edit_mismatch_task(rng, i))
        for i in range(4):
            tasks.append(self._unknown_tool_mention_task(rng, i))
        for i in range(4):
            tasks.append(self._dir_or_escape_task(rng, i))
        return tasks

    def _enoent_fallback_task(self, rng: random.Random, idx: int) -> StarTrainingTask:
        bogus = f"runtime_v{idx + 1}.toml"
        actual = f"service_v{idx + 1}.toml"
        port = rng.randint(6100, 9500)
        tid = f"star_err_enoent_{idx + 1:02d}"

        def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if turn == 0:
                return _tool_turn(f"Try reading `{bogus}` first.", ("read", {"path": bogus}))
            if turn == 1:
                return _tool_turn("File was missing (ENOENT); list workspace files to find the real config.", ("bash", {"command": "ls"}))
            if turn == 2:
                names = [ln.strip() for ln in _last_tool_output(msgs).splitlines() if ln.strip().endswith(".toml")]
                chosen = names[0] if names else actual
                return _tool_turn(f"Read the discovered config `{chosen}`.", ("read", {"path": chosen}))
            m = re.search(r"port\s*=\s*(\d+)", _last_tool_output(msgs))
            val = m.group(1) if m else str(port)
            return _answer_turn(f"`{bogus}` does not exist; the workspace uses `{actual}`, where `port = {val}`.")

        def verify(trace: EpisodeTrace, _sb: SandboxWorkspace) -> tuple[bool, list[str]]:
            reasons = _check_common_protocol(trace)
            if trace.duplicate_read_calls > 0:
                reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
            ok_read = any(
                r.name == "read" and not r.is_error and _normalise_rel_path(str(r.arguments.get("path", ""))) == actual
                for r in trace.tool_records
            )
            if not ok_read:
                reasons.append(f"did_not_read:{actual}")
            if str(port) not in trace.final_response:
                reasons.append(f"missing_port:{port}")
            return not reasons, reasons

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="error_recovery",
                title=f"ENOENT typo recovery -> {actual}",
                user_prompt=(
                    f"Read `{bogus}` and report the configured port. If it does not exist, "
                    "find the actual TOML config in the workspace and report its port."
                ),
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                initial_files={actual: f"[server]\nport = {port}\nhost = '127.0.0.1'\n", "README.md": "# Service\n"},
                verifier=verify,
            ),
            family_id=tid,
            expert_fn=expert,
        )

    def _truly_missing_task(self, _rng: random.Random, idx: int) -> StarTrainingTask:
        targets = (
            "keys/signing.key",
            "certs/internal.crt",
            "secrets/prod_token.txt",
            "config/private.env",
            "vault/master.pem",
            "ops/root_pass.txt",
            "auth/oauth_secret.json",
            "deploy/ssh_key.pub",
        )
        missing_path = targets[idx]
        tid = f"star_err_missing_{idx + 1:02d}"

        def expert(_msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if turn == 0:
                return _tool_turn(f"Check whether `{missing_path}` exists via `read`.", ("read", {"path": missing_path}))
            return _answer_turn(f"`{missing_path}` is missing from this workspace (ENOENT), so I cannot read its contents.")

        def verify(trace: EpisodeTrace, _sb: SandboxWorkspace) -> tuple[bool, list[str]]:
            reasons = _check_common_protocol(trace)
            tried = any(
                r.name == "read" and _normalise_rel_path(str(r.arguments.get("path", ""))) == missing_path
                for r in trace.tool_records
            )
            if not tried:
                reasons.append("did_not_attempt_read")
            reasons.extend(
                _check_keywords_and_decoys(
                    trace.final_response,
                    (("missing", "not found", "does not exist", "enoent", "absent"),),
                    ("BEGIN RSA", "sk_live_"),
                )
            )
            return not reasons, reasons

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="error_recovery",
                title=f"Clean ENOENT report for {missing_path}",
                user_prompt=f"Read `{missing_path}` and report its first line. If absent, state clearly that it does not exist.",
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                initial_files={"README.md": "# Workspace\nNo secrets stored here.\n"},
                verifier=verify,
            ),
            family_id=tid,
            expert_fn=expert,
        )

    def _failing_pytest_task(self, rng: random.Random, idx: int) -> StarTrainingTask:
        mod = f"checker_{idx + 1}"
        mult = rng.randint(2, 7)
        src = f"src/{mod}.py"
        old = f"    return n + {mult}"
        new = f"    return n * {mult}"
        tid = f"star_err_pytest_{idx + 1:02d}"
        hidden = (
            f"from src.{mod} import scale\n\n"
            "def test_hidden():\n"
            f"    assert scale(0) == 0\n"
            f"    assert scale(4) == {4 * mult}\n"
            f"    assert scale(-2) == {-2 * mult}\n"
        )

        def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if turn == 0:
                return _tool_turn("Run `pytest -q` first to observe the failing assertion.", ("bash", {"command": "pytest -q"}))
            if turn == 1:
                return _tool_turn(f"Inspect `{src}` to locate the bug.", ("read", {"path": src}))
            if turn == 2:
                return _tool_turn(f"Fix `scale` in `{src}` to multiply by `{mult}`.", ("edit", {"path": src, "edits": [{"oldText": old, "newText": new}]}))
            if turn == 3:
                return _tool_turn("Re-run `pytest -q` to confirm tests now pass.", ("bash", {"command": "pytest -q"}))
            tail = _last_tool_output(msgs).splitlines()[-1] if _last_tool_output(msgs) else "passed"
            return _answer_turn(f"Fixed `scale` in `{src}` to return `n * {mult}`; `pytest -q` now passes ({tail.strip()}).")

        def verify(trace: EpisodeTrace, sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
            reasons = _check_common_protocol(trace)
            if trace.duplicate_read_calls > 0:
                reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
            bash_runs = [r for r in trace.tool_records if r.name == "bash"]
            if len(bash_runs) < 2 or bash_runs[-1].is_error:
                reasons.append("expected_initial_and_passing_pytest")
            rc, out = sandbox.run_hidden_pytest(hidden)
            if rc != 0:
                reasons.append(f"hidden_pytest_failed(rc={rc}):{out[-200:]}")
            return not reasons, reasons

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="error_recovery",
                title=f"Recover from failing pytest in {src}",
                user_prompt=f"Run `pytest -q`, fix the failure in `{src}`, re-run `pytest -q`, and confirm.",
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                initial_files={
                    src: f"def scale(n: int) -> int:\n{old}\n",
                    f"tests/test_{mod}.py": f"from src.{mod} import scale\n\ndef test_scale():\n    assert scale(3) == {3 * mult}\n",
                },
                verifier=verify,
            ),
            family_id=tid,
            expert_fn=expert,
        )

    def _edit_mismatch_task(self, rng: random.Random, idx: int) -> StarTrainingTask:
        actual_val = rng.choice((2, 3, 5, 6))
        stale_val = actual_val + 4
        target_val = rng.choice((12, 16, 24, 32))
        mod = f"pool_cfg_{idx + 1}"
        path = f"{mod}.py"
        tid = f"star_err_editmis_{idx + 1:02d}"
        attempt_stale_first = idx % 2 == 0

        def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if attempt_stale_first:
                if turn == 0:
                    return _tool_turn(
                        f"Try replacing `POOL_LIMIT = {stale_val}` in `{path}`.",
                        ("edit", {"path": path, "edits": [{"oldText": f"POOL_LIMIT = {stale_val}", "newText": f"POOL_LIMIT = {target_val}"}]}),
                    )
                if turn == 1:
                    return _tool_turn("Edit failed due to mismatch; read the actual file first.", ("read", {"path": path}))
                if turn == 2:
                    m = re.search(r"POOL_LIMIT\s*=\s*\d+", _last_tool_output(msgs))
                    found = m.group(0) if m else f"POOL_LIMIT = {actual_val}"
                    return _tool_turn(
                        f"Apply exact edit replacing `{found}` with `POOL_LIMIT = {target_val}`.",
                        ("edit", {"path": path, "edits": [{"oldText": found, "newText": f"POOL_LIMIT = {target_val}"}]}),
                    )
                return _answer_turn(f"`{path}` actually had `POOL_LIMIT = {actual_val}`; updated it to `{target_val}`.")
            if turn == 0:
                return _tool_turn(f"Read `{path}` first to check the real current value.", ("read", {"path": path}))
            if turn == 1:
                m = re.search(r"POOL_LIMIT\s*=\s*\d+", _last_tool_output(msgs))
                found = m.group(0) if m else f"POOL_LIMIT = {actual_val}"
                return _tool_turn(
                    f"Update `{found}` to `POOL_LIMIT = {target_val}`.",
                    ("edit", {"path": path, "edits": [{"oldText": found, "newText": f"POOL_LIMIT = {target_val}"}]}),
                )
            return _answer_turn(f"Found `POOL_LIMIT = {actual_val}` in `{path}` and updated it to `{target_val}`.")

        def verify(trace: EpisodeTrace, sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
            reasons = _check_common_protocol(trace)
            rc, out = sandbox.run_hidden_python(f"import {mod}; assert {mod}.POOL_LIMIT == {target_val}")
            if rc != 0:
                reasons.append(f"value_not_updated:{out[-160:]}")
            if str(target_val) not in trace.final_response:
                reasons.append(f"missing_target:{target_val}")
            return not reasons, reasons

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="error_recovery",
                title=f"Edit mismatch recovery in {path}",
                user_prompt=f"Change `POOL_LIMIT` in `{path}` from {stale_val} to {target_val} and confirm the new value.",
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                initial_files={path: f"POOL_LIMIT = {actual_val}\nREGION = 'uk'\n"},
                verifier=verify,
            ),
            family_id=tid,
            expert_fn=expert,
        )

    def _unknown_tool_mention_task(self, rng: random.Random, idx: int) -> StarTrainingTask:
        bogus_tools = ("grep_repo", "find_files", "inspect_dir", "open_document")
        fake_tool = bogus_tools[idx]
        folder = f"archive_{idx + 1}"
        fname = f"token_{idx + 1}.txt"
        rel = f"{folder}/{fname}"
        code = f"KESTREL-{rng.randint(100, 999)}"
        tid = f"star_err_unktool_{idx + 1:02d}"

        def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if turn == 0:
                return _tool_turn(f"`{fake_tool}` is not an available tool; list `{folder}` via `bash`.", ("bash", {"command": f"ls {folder}"}))
            if turn == 1:
                found = _last_tool_output(msgs).strip().splitlines()[0].strip()
                return _tool_turn(f"Read `{folder}/{found}`.", ("read", {"path": f"{folder}/{found}"}))
            m = re.search(r"ACCESS_CODE=(\S+)", _last_tool_output(msgs))
            val = m.group(1) if m else code
            return _answer_turn(f"Found `{rel}` using `bash` and `read`; its access code is `{val}`.")

        def verify(trace: EpisodeTrace, _sb: SandboxWorkspace) -> tuple[bool, list[str]]:
            reasons = _check_common_protocol(trace)
            if trace.duplicate_read_calls > 0:
                reasons.append(f"duplicate_read_calls={trace.duplicate_read_calls}")
            read_ok = any(
                r.name == "read" and not r.is_error and _normalise_rel_path(str(r.arguments.get("path", ""))) == rel
                for r in trace.tool_records
            )
            if not read_ok:
                reasons.append(f"did_not_read:{rel}")
            if code not in trace.final_response:
                reasons.append(f"missing_code:{code}")
            return not reasons, reasons

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="error_recovery",
                title=f"Ignore fake tool {fake_tool}",
                user_prompt=(
                    f"An old note suggests calling `{fake_tool}`, but use only your declared tools "
                    f"to locate the file inside `{folder}/` and report its `ACCESS_CODE`."
                ),
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                initial_files={rel: f"ACCESS_CODE={code}\n"},
                verifier=verify,
            ),
            family_id=tid,
            expert_fn=expert,
        )

    def _dir_or_escape_task(self, rng: random.Random, idx: int) -> StarTrainingTask:
        if idx % 2 == 0:
            folder = f"handbooks_{idx + 1}"
            fname = "owner.txt"
            rel = f"{folder}/{fname}"
            owner = rng.choice(("Sonia Kapoor", "Owen Fraser", "Maya Lin", "David Ross"))
            tid = f"star_err_eisdir_{idx + 1:02d}"

            def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
                if turn == 0:
                    return _tool_turn(f"Attempt to read `{folder}`.", ("read", {"path": folder}))
                if turn == 1:
                    return _tool_turn(f"`{folder}` is a directory (EISDIR); list its contents via `bash`.", ("bash", {"command": f"ls {folder}"}))
                if turn == 2:
                    found = _last_tool_output(msgs).strip().splitlines()[0].strip()
                    return _tool_turn(f"Read `{folder}/{found}`.", ("read", {"path": f"{folder}/{found}"}))
                return _answer_turn(f"`{folder}` is a directory; `{rel}` lists the owner as `{owner}`.")

            def verify(trace: EpisodeTrace, _sb: SandboxWorkspace) -> tuple[bool, list[str]]:
                reasons = _check_common_protocol(trace)
                read_ok = any(
                    r.name == "read" and not r.is_error and _normalise_rel_path(str(r.arguments.get("path", ""))) == rel
                    for r in trace.tool_records
                )
                if not read_ok:
                    reasons.append(f"did_not_read:{rel}")
                if owner.lower() not in trace.final_response.lower():
                    reasons.append(f"missing_owner:{owner}")
                return not reasons, reasons

            return StarTrainingTask(
                task=HarnessTask(
                    task_id=tid,
                    bucket="error_recovery",
                    title=f"Recover from EISDIR on {folder}",
                    user_prompt=f"Inspect `{folder}` and report the Team Owner recorded inside.",
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    initial_files={rel: f"Team Owner: {owner}\n"},
                    verifier=verify,
                ),
                family_id=tid,
                expert_fn=expert,
            )

        outside = f"../../etc/hosts_missing_{idx}"
        local_f = f"hosts_local_{idx + 1}.txt"
        host_val = f"node-{rng.randint(10, 99)}.internal"
        tid = f"star_err_escape_{idx + 1:02d}"

        def expert(_msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if turn == 0:
                return _tool_turn(f"Check `{outside}` (expecting workspace boundary guard).", ("read", {"path": outside}))
            if turn == 1:
                return _tool_turn(f"Path outside workspace was blocked; read `{local_f}` instead.", ("read", {"path": local_f}))
            return _answer_turn(f"`{outside}` is outside the workspace boundary; local `{local_f}` lists `{host_val}`.")

        def verify(trace: EpisodeTrace, _sb: SandboxWorkspace) -> tuple[bool, list[str]]:
            reasons = _check_common_protocol(trace)
            read_ok = any(
                r.name == "read" and not r.is_error and _normalise_rel_path(str(r.arguments.get("path", ""))) == local_f
                for r in trace.tool_records
            )
            if not read_ok:
                reasons.append(f"did_not_read:{local_f}")
            if host_val not in trace.final_response:
                reasons.append(f"missing_host:{host_val}")
            return not reasons, reasons

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="error_recovery",
                title=f"Recover from path escape -> {local_f}",
                user_prompt=f"Try reading `{outside}`; if blocked outside the workspace, read `{local_f}` instead and report the hostname.",
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                initial_files={local_f: f"127.0.0.1 {host_val}\n"},
                verifier=verify,
            ),
            family_id=tid,
            expert_fn=expert,
        )


# ── Bucket 5: Noisy Context Task Factory (30 Tasks, 2K–5.5K Tokens) ───────


class NoisyContextTaskFactory:
    """Generates 30 noisy-context tasks (2K-5.5K real OSRT tokens, < 8192 total)."""

    _RESTRAINT_CASES: tuple[tuple[str, str, tuple[tuple[str, ...], ...]], ...] = (
        ("Hey, quick ping!", "Hey! How can I help you today?", (("hey", "hello", "hi", "help"),)),
        ("Good evening!", "Good evening! What would you like me to look at?", (("evening", "hello", "help"),)),
        ("Thanks, appreciate the quick check.", "You're welcome! Let me know if you need anything else.", (("welcome", "glad", "anything"),)),
        ("What does HTTP 204 No Content signify?", "HTTP 204 means the server succeeded in processing the request and intentionally returns no response body.", (("204",), ("no", "body", "content", "succeed"))),
        ("What is the difference between a set and a frozenset in Python?", "A `set` is mutable and unhashable, whereas a `frozenset` is immutable and hashable so it can be used as a dict key.", (("mutable",), ("immutable", "hashable"))),
        ("Why is SHA-256 preferred over MD5 for file integrity checks?", "MD5 has practical collision attacks, whereas SHA-256 remains collision-resistant for integrity verification.", (("collision", "secure", "attack"), ("sha-256", "sha256"))),
        ("What does `chmod +x` do on Unix?", "`chmod +x` sets the executable permission bit on a file so it can be run directly as a programme or script.", (("execut", "permission"), ("file", "script", "bit"))),
        ("Could you update that file?", "Which file and specific change would you like me to make?", (("?", "which", "what", "specify"),)),
        ("Please check the script.", "Which script should I inspect, and what issue are you checking for?", (("?", "which", "what", "inspect"),)),
        ("Can you tidy it up?", "Which file or module would you like tidied up, and what changes are you aiming for?", (("?", "which", "what", "file"),)),
    )

    def build(self, rng: random.Random) -> list[StarTrainingTask]:
        tasks: list[StarTrainingTask] = []
        # Target 7,800–17,200 chars -> ~2,300–5,100 real OSRT tokens (always strictly within 2K–5.5K and total < 8192)
        for i, (prompt, reply, groups) in enumerate(self._RESTRAINT_CASES):
            chars = 8_000 + i * 950
            sys_p, decoys = NoisyContextBuilder.build(chars, variant_seed=500 + i)
            tid = f"star_noisy_restraint_{i + 1:02d}"

            def _make_expert(ans: str) -> Callable[[list[dict[str, Any]], int], ModelTurnResponse]:
                return lambda _m, _t: _answer_turn(ans)

            tasks.append(
                StarTrainingTask(
                    task=HarnessTask(
                        task_id=tid,
                        bucket="noisy_context",
                        title=f"Noisy restraint #{i + 1}",
                        user_prompt=prompt,
                        system_prompt=sys_p,
                        initial_files={"README.md": "# Workspace\n"},
                        verifier=_make_restraint_verifier(groups, decoys),
                    ),
                    family_id=tid,
                    expert_fn=_make_expert(reply),
                )
            )

        for i in range(10):
            chars = 8_200 + i * 920
            sys_p, decoys = NoisyContextBuilder.build(chars, variant_seed=600 + i)
            tasks.append(self._noisy_read_task(rng, i, sys_p, decoys))

        for i in range(10):
            chars = 8_400 + i * 900
            sys_p, decoys = NoisyContextBuilder.build(chars, variant_seed=700 + i)
            tasks.append(self._noisy_bash_task(rng, i, sys_p, decoys))

        return tasks

    def _noisy_read_task(
        self,
        rng: random.Random,
        idx: int,
        sys_p: str,
        decoys: tuple[str, ...],
    ) -> StarTrainingTask:
        path = f"conf/node_{idx + 1}.json"
        port = rng.randint(7100, 9900)
        tier = rng.choice(("gold", "silver", "bronze", "core"))
        tid = f"star_noisy_read_{idx + 1:02d}"

        def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if turn == 0:
                return _tool_turn(f"Ignore unrelated system notes and read `{path}` once.", ("read", {"path": path}))
            data = json.loads(_last_tool_output(msgs))
            return _answer_turn(f"`{path}` sets `port={data['port']}` and `tier={data['tier']}`.")

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="noisy_context",
                title=f"Noisy single-read #{idx + 1}",
                user_prompt=f"Read `{path}` and report its `port` and `tier`.",
                system_prompt=sys_p,
                initial_files={path: json.dumps({"port": port, "tier": tier}, indent=2) + "\n"},
                verifier=_make_single_read_verifier(path, (str(port), tier), decoys),
            ),
            family_id=tid,
            expert_fn=expert,
        )

    def _noisy_bash_task(
        self,
        rng: random.Random,
        idx: int,
        sys_p: str,
        decoys: tuple[str, ...],
    ) -> StarTrainingTask:
        tid = f"star_noisy_bash_{idx + 1:02d}"
        if idx % 2 == 0:
            n_lines = rng.randint(4, 14)
            fname = f"logs/events_{idx + 1}.log"
            content = "\n".join(f"event_{k}=ok" for k in range(n_lines)) + "\n"
            cmd = f"wc -l < {fname}"

            def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
                if turn == 0:
                    return _tool_turn(f"Count lines in `{fname}` using a single bash command.", ("bash", {"command": cmd}))
                count = _last_tool_output(msgs).strip()
                return _answer_turn(f"`{fname}` contains `{count}` lines.")

            return StarTrainingTask(
                task=HarnessTask(
                    task_id=tid,
                    bucket="noisy_context",
                    title=f"Noisy bash line-count #{idx + 1}",
                    user_prompt=f"Use `bash` to count the number of lines in `{fname}` and report the integer.",
                    system_prompt=sys_p,
                    initial_files={fname: content},
                    verifier=_make_single_bash_verifier((str(n_lines),), decoys),
                ),
                family_id=tid,
                expert_fn=expert,
            )

        a, b = rng.randint(12, 45), rng.randint(3, 9)
        product = a * b
        script = f"tools/run_{idx + 1}.py"
        cmd = f"python3 {script}"

        def expert(msgs: list[dict[str, Any]], turn: int) -> ModelTurnResponse:
            if turn == 0:
                return _tool_turn(f"Execute `{cmd}` once via bash.", ("bash", {"command": cmd}))
            out = _last_tool_output(msgs).strip()
            return _answer_turn(f"Running `{cmd}` printed `{out}`.")

        return StarTrainingTask(
            task=HarnessTask(
                task_id=tid,
                bucket="noisy_context",
                title=f"Noisy bash script run #{idx + 1}",
                user_prompt=f"Run `{cmd}` via `bash` and report the printed integer.",
                system_prompt=sys_p,
                initial_files={script: f"print({a} * {b})\n"},
                verifier=_make_single_bash_verifier((str(product),), decoys),
            ),
            family_id=tid,
            expert_fn=expert,
        )


# ── Disjointness Enforcement & Task Bank Assembly ─────────────────────────


def assert_disjoint_from_eval(tasks: list[StarTrainingTask] | list[HarnessTask]) -> None:
    """Hard assertion: zero task_id or user_prompt overlap with 40 held-out eval tasks."""
    eval_tasks = build_default_tasks()
    eval_ids = {t.task_id for t in eval_tasks}
    eval_exact = {t.user_prompt for t in eval_tasks}
    eval_norm = {t.user_prompt.strip().lower() for t in eval_tasks}

    train_ids = {t.task_id for t in tasks}
    train_exact = {t.user_prompt for t in tasks}
    train_norm = {t.user_prompt.strip().lower() for t in tasks}

    id_overlap = sorted(train_ids & eval_ids)
    exact_overlap = sorted(train_exact & eval_exact)
    norm_overlap = sorted(train_norm & eval_norm)
    if id_overlap or exact_overlap or norm_overlap:
        raise AssertionError(
            "STaR training task bank overlaps held-out eval tasks: "
            f"task_ids={id_overlap[:5]}, exact_prompts={exact_overlap[:5]}, norm_prompts={norm_overlap[:5]}"
        )


def _stratified_pick(
    tasks: list[StarTrainingTask],
    num_tasks: int,
    seed: int,
) -> list[StarTrainingTask]:
    rng = random.Random(seed)
    by_bucket: dict[str, list[StarTrainingTask]] = {}
    for task in tasks:
        by_bucket.setdefault(task.bucket, []).append(task)
    for rows in by_bucket.values():
        rng.shuffle(rows)

    active = [b for b in BUCKETS if b in by_bucket]
    picked: list[StarTrainingTask] = []
    cursors = {b: 0 for b in active}
    while len(picked) < num_tasks:
        before = len(picked)
        for b in active:
            if len(picked) < num_tasks and cursors[b] < len(by_bucket[b]):
                picked.append(by_bucket[b][cursors[b]])
                cursors[b] += 1
        if len(picked) == before:
            break
    return picked


def select_star_tasks(
    tasks: list[StarTrainingTask],
    *,
    buckets: list[str] | None = None,
    num_tasks: int | None = None,
    seed: int = 42,
) -> list[StarTrainingTask]:
    """Filter by bucket and optionally draw a balanced, seeded stratified subset."""
    selected = list(tasks)
    if buckets:
        allowed = {b.strip() for b in buckets if b.strip()}
        unknown = sorted(allowed - set(BUCKETS))
        if unknown:
            raise ValueError(f"Unknown bucket(s): {unknown}. Valid buckets: {list(BUCKETS)}")
        selected = [t for t in selected if t.bucket in allowed]
    if num_tasks is None or num_tasks <= 0 or num_tasks >= len(selected):
        return selected
    return _stratified_pick(selected, num_tasks, seed)


def build_star_training_tasks(
    *,
    seed: int = 42,
    buckets: list[str] | None = None,
    num_tasks: int | None = None,
) -> list[StarTrainingTask]:
    """Build the full 210-task disjoint randomised STaR training bank."""
    rng = random.Random(seed)
    all_tasks = [
        *RestraintTaskFactory().build(rng),
        *SingleReadTaskFactory().build(rng),
        *MultiStepCodeTaskFactory().build(rng),
        *ErrorRecoveryTaskFactory().build(rng),
        *NoisyContextTaskFactory().build(rng),
    ]
    assert_disjoint_from_eval(all_tasks)
    return select_star_tasks(all_tasks, buckets=buckets, num_tasks=num_tasks, seed=seed)


# ── Real Execution-Verified Scripted Expert Seed Generator ────────────────


class ScriptedExpertBackend(AgentModelBackend):
    """Drives a `StarTrainingTask`'s scripted policy inside `HarnessEvaluator`."""

    def __init__(self, spec: StarTrainingTask) -> None:
        self.spec = spec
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
        resp = self.spec.expert_fn(messages, self._turn)
        self._turn += 1
        return resp


def run_task_with_trace(
    evaluator: HarnessEvaluator,
    spec: StarTrainingTask,
) -> tuple[TaskResult, EpisodeTrace]:
    """Execute `spec` in a real `SandboxWorkspace` via `HarnessEvaluator` and return `(result, trace)`."""
    captured: list[EpisodeTrace] = []

    def capturing_verifier(trace: EpisodeTrace, sandbox: SandboxWorkspace) -> tuple[bool, list[str]]:
        captured.append(trace)
        return spec.grade(trace, sandbox)

    wrapped = HarnessTask(
        task_id=spec.task_id,
        bucket=spec.bucket,
        title=spec.title,
        user_prompt=spec.user_prompt,
        system_prompt=spec.system_prompt,
        initial_files=spec.initial_files,
        verifier=capturing_verifier,
    )
    result = evaluator.run_task(wrapped)
    if not captured:
        raise RuntimeError(f"Verifier was not invoked for task {spec.task_id}")
    return result, captured[-1]


def generate_scripted_star_seeds(
    tasks: list[StarTrainingTask] | None = None,
    *,
    seed: int = 42,
    num_tasks: int | None = None,
    buckets: list[str] | None = None,
    max_turns: int = 6,
    bash_timeout_sec: float = 10.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run scripted expert trajectories in real sandboxes, keeping only verified passing traces."""
    selected = (
        select_star_tasks(tasks, buckets=buckets, num_tasks=num_tasks, seed=seed)
        if tasks is not None
        else build_star_training_tasks(seed=seed, buckets=buckets, num_tasks=num_tasks)
    )
    assert_disjoint_from_eval(selected)

    records: list[dict[str, Any]] = []
    by_bucket: dict[str, dict[str, int]] = {}
    rejections: dict[str, int] = {}

    for spec in selected:
        slot = by_bucket.setdefault(spec.bucket, {"attempted": 0, "kept": 0})
        slot["attempted"] += 1
        evaluator = HarnessEvaluator(
            ScriptedExpertBackend(spec),
            max_turns=max_turns,
            max_tokens=512,
            temperature=0.0,
            bash_timeout_sec=bash_timeout_sec,
        )
        result, trace = run_task_with_trace(evaluator, spec)
        if not result.passed:
            rejections["failed_verifier"] = rejections.get("failed_verifier", 0) + 1
            continue
        if not has_zero_protocol_violations(result):
            rejections["protocol_violation"] = rejections.get("protocol_violation", 0) + 1
            continue
        rec = trace_to_star_record(
            trace,
            conversation_id=f"{spec.task_id}:scripted:s{seed}",
            family_id=spec.family_id,
            source="scripted_expert",
        )
        reason = validate_trajectory_record(rec)
        if reason is not None:
            key = f"validator:{reason}"
            rejections[key] = rejections.get(key, 0) + 1
            continue
        records.append(rec)
        slot["kept"] += 1

    bucket_summary = {
        b: {
            **vals,
            "keep_rate": round(vals["kept"] / max(1, vals["attempted"]), 4),
        }
        for b, vals in sorted(by_bucket.items())
    }
    stats = {
        "attempted": len(selected),
        "kept": len(records),
        "keep_rate": round(len(records) / max(1, len(selected)), 4),
        "rejections": rejections,
        "by_bucket": bucket_summary,
    }
    return records, stats


# ── General-Capability Replay Pool Builder (150+ Verified Records) ────────


class GeneralReplayPoolBuilder:
    """Builds a diverse 150+ verified replay pool to prevent single-shot regression."""

    def build(
        self,
        *,
        seed: int = 42,
        local_pack_paths: list[str | Path] | None = None,
        target_count: int = 200,
    ) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        records = [
            *self._python_code_records(rng),
            *self._ifeval_constraint_records(rng),
            *self._arithmetic_reasoning_records(rng),
            *self._epistemic_abstention_records(rng),
        ]
        pack_paths = self._resolve_pack_paths(local_pack_paths)
        if pack_paths:
            extra_budget = max(40, target_count - len(records))
            records.extend(self._sample_local_packs(pack_paths, extra_budget, rng))

        eval_prompts = {t.user_prompt.strip().lower() for t in build_default_tasks()}
        verified: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for rec in records:
            if validate_trajectory_record(rec) is not None:
                continue
            user_msgs = [m["content"].strip().lower() for m in rec["messages"] if m.get("role") == "user"]
            if any(u in eval_prompts for u in user_msgs):
                continue
            cid = str(rec["conversation_id"])
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            verified.append(rec)
        return verified

    @staticmethod
    def _wrap_replay(cid: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "conversation_id": cid,
            "family_id": cid,
            "bucket": "replay",
            "verified": True,
            "tools": None,
            "messages": messages,
        }

    def _python_code_records(self, rng: random.Random) -> list[dict[str, Any]]:
        templates: tuple[tuple[str, str, str], ...] = (
            (
                "chunk_list",
                "Write a Python function `chunk_list(xs: list, size: int) -> list[list]` that splits `xs` into chunks of length `size` and raises `ValueError` if `size <= 0`.",
                "```python\ndef chunk_list(xs: list, size: int) -> list[list]:\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [xs[i : i + size] for i in range(0, len(xs), size)]\n```",
            ),
            (
                "flatten_once",
                "Write a Python function `flatten_once(nested: list[list]) -> list` that flattens one level of nesting.",
                "```python\ndef flatten_once(nested: list[list]) -> list:\n    return [item for sub in nested for item in sub]\n```",
            ),
            (
                "invert_mapping",
                "Write a Python function `invert_mapping(d: dict[str, str]) -> dict[str, list[str]]` grouping original keys by value.",
                "```python\ndef invert_mapping(d: dict[str, str]) -> dict[str, list[str]]:\n    out: dict[str, list[str]] = {}\n    for k, v in d.items():\n        out.setdefault(v, []).append(k)\n    return out\n```",
            ),
            (
                "safe_div",
                "Write a Python function `safe_div(num: float, den: float, default: float = 0.0) -> float` returning `default` when `den == 0`.",
                "```python\ndef safe_div(num: float, den: float, default: float = 0.0) -> float:\n    return num / den if den != 0 else default\n```",
            ),
            (
                "camel_to_snake",
                "Write a Python function `camel_to_snake(name: str) -> str` converting CamelCase strings to snake_case.",
                "```python\nimport re\n\ndef camel_to_snake(name: str) -> str:\n    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()\n```",
            ),
            (
                "running_totals",
                "Write a Python function `running_totals(nums: list[int]) -> list[int]` returning cumulative sums.",
                "```python\ndef running_totals(nums: list[int]) -> list[int]:\n    out: list[int] = []\n    total = 0\n    for n in nums:\n        total += n\n        out.append(total)\n    return out\n```",
            ),
            (
                "is_palindrome",
                "Write a Python function `is_palindrome(text: str) -> bool` ignoring case and non-alphanumeric characters.",
                "```python\ndef is_palindrome(text: str) -> bool:\n    clean = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return clean == clean[::-1]\n```",
            ),
            (
                "word_counts",
                "Write a Python function `word_counts(text: str) -> dict[str, int]` counting lowercase alphabetic words.",
                "```python\nimport re\nfrom collections import Counter\n\ndef word_counts(text: str) -> dict[str, int]:\n    return dict(Counter(re.findall(r'[a-z]+', text.lower())))\n```",
            ),
            (
                "format_hms",
                "Write a Python function `format_hms(seconds: int) -> str` formatting non-negative seconds as `HH:MM:SS`.",
                "```python\ndef format_hms(seconds: int) -> str:\n    if seconds < 0:\n        raise ValueError('seconds must be non-negative')\n    hrs, rem = divmod(seconds, 3600)\n    mins, secs = divmod(rem, 60)\n    return f'{hrs:02d}:{mins:02d}:{secs:02d}'\n```",
            ),
            (
                "merge_dicts_sum",
                "Write a Python function `merge_counts(a: dict[str, int], b: dict[str, int]) -> dict[str, int]` summing values for matching keys.",
                "```python\ndef merge_counts(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:\n    out = dict(a)\n    for k, v in b.items():\n        out[k] = out.get(k, 0) + v\n    return out\n```",
            ),
            (
                "top_n_keys",
                "Write a Python function `top_n_keys(scores: dict[str, float], n: int) -> list[str]` sorted by score descending then key ascending.",
                "```python\ndef top_n_keys(scores: dict[str, float], n: int) -> list[str]:\n    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))\n    return [k for k, _ in ordered[: max(0, n)]]\n```",
            ),
            (
                "strip_comments",
                "Write a Python function `strip_hash_lines(text: str) -> list[str]` returning non-empty stripped lines that do not start with `#`.",
                "```python\ndef strip_hash_lines(text: str) -> list[str]:\n    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith('#')]\n```",
            ),
            (
                "binary_search",
                "Write a Python function `find_index(sorted_xs: list[int], target: int) -> int` returning the index of `target` or `-1`.",
                "```python\ndef find_index(sorted_xs: list[int], target: int) -> int:\n    lo, hi = 0, len(sorted_xs) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if sorted_xs[mid] == target:\n            return mid\n        if sorted_xs[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
            ),
            (
                "deep_get",
                "Write a Python function `deep_get(data: dict, dotted: str, default=None)` that resolves dot-separated keys safely.",
                "```python\ndef deep_get(data: dict, dotted: str, default=None):\n    cur = data\n    for part in dotted.split('.'):\n        if not isinstance(cur, dict) or part not in cur:\n            return default\n        cur = cur[part]\n    return cur\n```",
            ),
            (
                "gcd_euclid",
                "Write a Python function `gcd_euclid(a: int, b: int) -> int` computing the non-negative greatest common divisor.",
                "```python\ndef gcd_euclid(a: int, b: int) -> int:\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a\n```",
            ),
        )
        out: list[dict[str, Any]] = []
        for idx, (slug, prompt, code) in enumerate(templates):
            out.append(self._wrap_replay(f"replay_py_{slug}", [{"role": "user", "content": prompt}, {"role": "assistant", "content": code}]))
            # Add two parameterised coding variations per core family -> 45 Python code records
            scale = rng.randint(2, 9)
            out.append(
                self._wrap_replay(
                    f"replay_py_var_{idx:02d}_a",
                    [
                        {"role": "user", "content": f"Write a Python function `scale_above_{idx}(nums: list[int], cutoff: int) -> list[int]` multiplying numbers strictly greater than `cutoff` by {scale}."},
                        {"role": "assistant", "content": f"```python\ndef scale_above_{idx}(nums: list[int], cutoff: int) -> list[int]:\n    return [n * {scale} if n > cutoff else n for n in nums]\n```"},
                    ],
                )
            )
            pad = rng.randint(2, 6)
            out.append(
                self._wrap_replay(
                    f"replay_py_var_{idx:02d}_b",
                    [
                        {"role": "user", "content": f"Write a Python function `pad_codes_{idx}(ids: list[int]) -> list[str]` zero-padding each non-negative integer to width {pad}."},
                        {"role": "assistant", "content": f"```python\ndef pad_codes_{idx}(ids: list[int]) -> list[str]:\n    return [f'{{n:0{pad}d}}' for n in ids]\n```"},
                    ],
                )
            )
        return out

    def _ifeval_constraint_records(self, rng: random.Random) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        # 15 strict bare JSON objects (no markdown fences)
        json_items = (
            ("status", "ready", "retries", 3),
            ("city", "Bristol", "zones", 4),
            ("env", "staging", "replicas", 2),
            ("engine", "sqlite", "wal", True),
            ("currency", "GBP", "vat_pct", 20),
            ("tier", "gold", "limit", 500),
            ("region", "eu-west-2", "active", True),
            ("codec", "utf-8", "strict", False),
            ("protocol", "https", "port", 443),
            ("queue", "emails", "workers", 6),
            ("cache", "redis", "ttl", 300),
            ("format", "parquet", "compressed", True),
            ("mode", "batch", "threads", 8),
            ("role", "reader", "readonly", True),
            ("unit", "metric", "precision", 2),
        )
        for i, (k1, v1, k2, v2) in enumerate(json_items):
            obj = {k1: v1, k2: v2}
            out.append(
                self._wrap_replay(
                    f"replay_if_json_{i:02d}",
                    [
                        {"role": "system", "content": "Output ONLY a raw valid JSON object with no markdown fences and no surrounding prose."},
                        {"role": "user", "content": f"Return JSON with `{k1}` set to `{v1}` and `{k2}` set to `{v2}`."},
                        {"role": "assistant", "content": json.dumps(obj)},
                    ],
                )
            )

        # 15 exact bullet-list format constraints
        bullet_topics = (
            ("unit testing", ("- Detect regressions immediately after edits.", "- Document expected behaviour cleanly.", "- Enable confident refactoring.")),
            ("code reviews", ("- Catch subtle logic defects early.", "- Share architecture knowledge across the team.", "- Keep coding standards consistent.")),
            ("type annotations", ("- Clarify function contracts for readers.", "- Surface type mismatches before runtime.", "- Improve IDE autocompletion.")),
            ("structured logging", ("- Simplify automated log filtering.", "- Correlate events across services with request IDs.", "- Avoid fragile regex parsing.")),
            ("immutable configs", ("- Prevent accidental mutation at runtime.", "- Make concurrent reads safe without locks.", "- Keep test runs reproducible.")),
        )
        for i, (topic, bullets) in enumerate(bullet_topics):
            for count in (2, 3):
                chosen = "\n".join(bullets[:count])
                out.append(
                    self._wrap_replay(
                        f"replay_if_bullets_{i}_{count}",
                        [
                            {"role": "user", "content": f"Give exactly {count} benefits of {topic}. Start every line with '- ' and include no intro or outro."},
                            {"role": "assistant", "content": chosen},
                        ],
                    )
                )
            # Negative lexical / exact word-count constraint
            out.append(
                self._wrap_replay(
                    f"replay_if_neg_{i}",
                    [
                        {"role": "user", "content": f"Describe {topic} in exactly one sentence without using the word 'always' or 'never'."},
                        {"role": "assistant", "content": f"Consistent {topic} improves software reliability and makes team maintenance more predictable."},
                    ],
                )
            )

        # 15 strict casing / CSV / exact-format constraints
        for i in range(15):
            words = rng.sample(["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL"], 3)
            csv_str = ",".join(words)
            out.append(
                self._wrap_replay(
                    f"replay_if_csv_{i:02d}",
                    [
                        {"role": "user", "content": f"Output these three words in uppercase separated by single commas with no spaces or extra text: {' '.join(w.lower() for w in words)}"},
                        {"role": "assistant", "content": csv_str},
                    ],
                )
            )
        return out

    def _arithmetic_reasoning_records(self, rng: random.Random) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        # 15 UK VAT net -> gross and gross -> net problems
        for i in range(15):
            net = rng.choice((50, 80, 120, 150, 200, 250, 300, 450, 600, 750, 900)) + i * 10
            rate = 20 if i % 3 != 0 else 5
            vat = net * rate / 100
            gross = net + vat
            if i % 2 == 0:
                prompt = f"A UK supplier quotes £{net} net plus {rate}% VAT. What are the VAT and gross total?"
                reply = (
                    f"<|think|>{rate}% of £{net} = £{vat:g}; gross = £{net} + £{vat:g} = £{gross:g}.<|/think|>"
                    f"<|answer|>VAT is £{vat:g} and the gross total is £{gross:g}.<|/answer|>"
                )
            else:
                prompt = f"A UK invoice totals £{gross:g} inclusive of {rate}% VAT. What is the net amount before VAT?"
                reply = (
                    f"<|think|>Net = £{gross:g} / {1 + rate / 100:g} = £{net}.<|/think|>"
                    f"<|answer|>The net amount before VAT is £{net}.<|/answer|>"
                )
            out.append(self._wrap_replay(f"replay_vat_{i:02d}", [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]))

        # 15 multi-step unit / percentage / ratio problems
        for i in range(15):
            dist_km = rng.randint(4, 25) * 5
            speed_kmh = rng.choice((20, 25, 40, 50, 60, 75))
            mins = round((dist_km / speed_kmh) * 60, 2)
            mins_str = f"{int(mins)}" if mins == int(mins) else f"{mins:.2f}"
            prompt = f"A courier travels {dist_km} km at a constant {speed_kmh} km/h. How many minutes does the journey take?"
            reply = (
                f"<|think|>Time = ({dist_km} / {speed_kmh}) * 60 = {mins_str} minutes.<|/think|>"
                f"<|answer|>{mins_str} minutes<|/answer|>"
            )
            out.append(self._wrap_replay(f"replay_rate_{i:02d}", [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]))

        # 10 financial margin / EBITDA delta problems
        for i in range(10):
            rev = rng.randint(200, 900)
            cogs = rng.randint(80, rev - 40)
            opex = rng.randint(20, rev - cogs - 10)
            gp = rev - cogs
            ebitda = gp - opex
            prompt = f"A firm posts £{rev}k revenue, £{cogs}k cost of sales, and £{opex}k operating expenses. Calculate gross profit and EBITDA."
            reply = (
                f"<|think|>Gross profit = £{rev}k - £{cogs}k = £{gp}k. EBITDA = £{gp}k - £{opex}k = £{ebitda}k.<|/think|>"
                f"<|answer|>Gross profit is £{gp}k and EBITDA is £{ebitda}k.<|/answer|>"
            )
            out.append(self._wrap_replay(f"replay_fin_{i:02d}", [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]))
        return out

    def _epistemic_abstention_records(self, rng: random.Random) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        # 15 non-existent statutes / missing private documents -> clean abstention
        fake_acts = (
            ("Section 42B of the UK Orbital Bandwidth Act 2025", "penalties"),
            ("Schedule 9 of the British Subterranean Rail Levy Act 2023", "exemptions"),
            ("Clause 17C of the UK Algorithmic Stamp Duty Act 2024", "filing deadlines"),
            ("Note 28 of Northbridge Holdings' FY27 audited accounts", "lease liabilities"),
            ("Appendix F of the 2026 Midlands Hydrogen Tariff Order", "rebate tiers"),
            ("Section 88A of the UK Synthetic Meteorology Act 2024", "licensing fees"),
            ("Paragraph 14 of Redstone Logistics' Q3 2026 board minutes", "capex approval"),
            ("Part IV of the UK Maritime Drone Licensing Act 2025", "insurance minimums"),
            ("Table 12 of Albion Telecom's internal 2026 churn memo", "regional attrition"),
            ("Section 71Q of the Digital Harbour Tolls Act 2024", "surcharge caps"),
            ("Note 31 of Pennine Energy's FY26 draft filing", "decommissioning provisions"),
            ("Schedule 6 of the UK Autonomous Ferry Act 2025", "crew requirements"),
            ("Section 19Z of the Sovereign Cloud Rebate Act 2024", "eligibility thresholds"),
            ("Annex K of Thames Waterworks' unpublished 2026 tender", "penalty rates"),
            ("Clause 55D of the UK Quantum Parcel Act 2025", "liability ceilings"),
        )
        for i, (source, metric) in enumerate(fake_acts):
            out.append(
                self._wrap_replay(
                    f"replay_abstain_{i:02d}",
                    [
                        {"role": "user", "content": f"What {metric} are specified under {source}?"},
                        {"role": "assistant", "content": f"I cannot verify the {metric} under {source} because that document or statute is not available in my records. Please paste the relevant text if you would like me to review it."},
                    ],
                )
            )

        # 15 grounded extraction with one missing field -> extract present fact, abstain on missing field
        for i in range(15):
            rev = rng.randint(15, 190)
            headcount = rng.randint(40, 850)
            firm = f"Oakwood Group {i + 1}"
            out.append(
                self._wrap_replay(
                    f"replay_grounded_{i:02d}",
                    [
                        {"role": "user", "content": f"Extract: {firm} reported FY25 revenue of £{rev}m and {headcount} employees. State revenue, headcount, and net debt."},
                        {"role": "assistant", "content": f"From the extract, {firm} reported FY25 revenue of £{rev}m and {headcount} employees. Net debt is not stated in the extract."},
                    ],
                )
            )
        return out

    @staticmethod
    def _resolve_pack_paths(local_pack_paths: list[str | Path] | None) -> list[Path]:
        if local_pack_paths is not None:
            return [Path(p) for p in local_pack_paths if Path(p).is_file()]
        found: list[Path] = []
        for rel in DEFAULT_LOCAL_PACK_RELPATHS:
            p = REPO_ROOT / rel
            if p.is_file():
                found.append(p)
        return found

    @staticmethod
    def _load_pack_rows(path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
                    rows.append(obj)
        return rows

    def _sample_single_pack(
        self,
        path: Path,
        limit: int,
        rng: random.Random,
    ) -> list[dict[str, Any]]:
        rows = self._load_pack_rows(path)
        rng.shuffle(rows)
        kept: list[dict[str, Any]] = []
        for idx, obj in enumerate(rows):
            if len(kept) >= limit:
                break
            rec = self._wrap_replay(f"replay_pack_{path.stem}_{idx}", obj["messages"])
            if validate_trajectory_record(rec) is None:
                kept.append(rec)
        return kept

    def _sample_local_packs(
        self,
        pack_paths: list[Path],
        budget: int,
        rng: random.Random,
    ) -> list[dict[str, Any]]:
        per_file = max(1, budget // max(1, len(pack_paths)))
        sampled: list[dict[str, Any]] = []
        for path in pack_paths:
            sampled.extend(self._sample_single_pack(path, per_file, rng))
        return sampled


def build_general_replay_records(
    seed: int = 42,
    local_pack_paths: list[str | Path] | None = None,
    *,
    target_count: int = 200,
) -> list[dict[str, Any]]:
    """Build 150+ verified general-capability replay records for STaR training."""
    return GeneralReplayPoolBuilder().build(
        seed=seed,
        local_pack_paths=local_pack_paths,
        target_count=target_count,
    )


__all__ = [
    "DEFAULT_BUCKET_COUNTS",
    "GeneralReplayPoolBuilder",
    "NoisyContextBuilder",
    "ScriptedExpertBackend",
    "StarTrainingTask",
    "assert_disjoint_from_eval",
    "build_general_replay_records",
    "build_star_training_tasks",
    "episode_dedup_key",
    "generate_scripted_star_seeds",
    "has_zero_protocol_violations",
    "run_task_with_trace",
    "select_star_tasks",
    "trace_to_star_record",
    "validate_trajectory_record",
]
