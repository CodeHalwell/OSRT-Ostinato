"""Fast unit & HTTP/SSE contract tests for the OSRT-Ostinato Workbench API."""

from __future__ import annotations

import importlib.util
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from fastapi.testclient import TestClient

from osrt.agent_harness_eval import (
    BUCKETS,
    DEFAULT_SYSTEM_PROMPT,
    build_default_tasks,
)
from osrt.serving import GenerationResult
from osrt.workbench_api import (
    PRODUCTION_AGENT_SYSTEM_PROMPT,
    SkillCatalog,
    WorkbenchEngineManager,
    create_workbench_app,
)

ResponderFn = Callable[
    [list[dict[str, Any]], list[dict[str, Any]] | None, int],
    list[str],
]


# ── Deterministic Fake Engine & SSE Helpers ────────────────────────────────


class FakeChunkTokenizer:
    """Maps string chunks to integer IDs for deterministic streaming tests."""

    def __init__(self) -> None:
        self._id_to_str: list[str] = [""]
        self._str_to_id: dict[str, int] = {"": 0}

    def encode_chunks(self, chunks: list[str]) -> list[int]:
        ids: list[int] = []
        for chunk in chunks:
            tid = self._str_to_id.get(chunk)
            if tid is None:
                tid = len(self._id_to_str)
                self._id_to_str.append(chunk)
                self._str_to_id[chunk] = tid
            ids.append(tid)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(
            self._id_to_str[i] for i in ids if 0 <= i < len(self._id_to_str)
        )


@dataclass
class FakeStats:
    prompt_tokens: int
    generated_tokens: int
    prefill_s: float = 0.02
    decode_s: float = 0.05

    @property
    def prefill_tok_s(self) -> float:
        return self.prompt_tokens / max(self.prefill_s, 1e-6)

    @property
    def decode_tok_s(self) -> float:
        return self.generated_tokens / max(self.decode_s, 1e-6)


class FakeEngine:
    """Lightweight deterministic stand-in for `OSRTUnifiedEngine`."""

    def __init__(
        self,
        *,
        ckpt_path: str,
        responder: ResponderFn,
        backend: str = "mlx",
        quant_bits: int = 0,
        kv_quant: str | None = None,
        max_len: int = 262_144,
        max_loops: int = 6,
        default_num_loops: int | None = None,
        strict_tool_names: bool = False,
        max_repeat_tool_calls: int = 0,
        token_hook: Callable[[int], None] | None = None,
    ) -> None:
        self.ckpt_path = ckpt_path
        self.backend = backend
        self.quant_bits = quant_bits
        self.kv_quant = kv_quant
        self.max_len = max_len
        self.max_loops = max_loops
        self.default_num_loops = default_num_loops
        self.model_id = "osrt-ostinato-v7"
        self.strict_tool_names = strict_tool_names
        self.max_repeat_tool_calls = max_repeat_tool_calls
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="fake-osrt"
        )
        self.tokenizer = FakeChunkTokenizer()
        self._responder = responder
        self._token_hook = token_hook
        self._last_messages: list[dict[str, Any]] = []
        self._last_tools: list[dict[str, Any]] | None = None
        self.prefix_cached_tokens = 0
        self.prefix_cleared_count = 0
        self.last_prefix_hit = False
        self.calls: list[dict[str, Any]] = []

    def clear_prefix_cache(self) -> None:
        self.prefix_cached_tokens = 0
        self.prefix_cleared_count += 1
        self.last_prefix_hit = False

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        self._last_messages = list(messages)
        self._last_tools = tools
        text = json.dumps(messages, ensure_ascii=False)
        n_toks = max(4, len(text) // 8)
        return list(range(1, n_toks + 1))

    def stream_tokens(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        num_loops: int | None = None,
        stop_on_tool_call: bool = False,
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[int]:
        del temperature, top_p, stop_on_tool_call
        eff_loops = int(num_loops or self.default_num_loops or self.max_loops)
        self.calls.append(
            {
                "messages": list(self._last_messages),
                "tools": self._last_tools,
                "num_loops": eff_loops,
                "thread_name": threading.current_thread().name,
            }
        )
        chunks = self._responder(self._last_messages, self._last_tools, eff_loops)
        ids = self.tokenizer.encode_chunks(chunks)[:max_tokens]
        self.last_prefix_hit = self.prefix_cached_tokens > 0
        self.prefix_cached_tokens = len(prompt_ids) + len(ids)
        emitted = 0
        for idx, tid in enumerate(ids):
            if self._token_hook is not None:
                self._token_hook(idx)
            emitted += 1
            yield tid
        if stats_out is not None:
            stats_out["stats"] = FakeStats(
                prompt_tokens=len(prompt_ids), generated_tokens=emitted
            )

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: list[str] | None = None,
        num_loops: int | None = None,
    ) -> GenerationResult:
        del stop
        prompt_ids = self.encode_chat(messages, tools=tools)
        stats_box: dict[str, Any] = {}
        gen_ids = list(
            self.stream_tokens(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                num_loops=num_loops,
                stop_on_tool_call=bool(tools),
                stats_out=stats_box,
            )
        )
        raw_text = self.tokenizer.decode(gen_ids)
        st = stats_box["stats"]
        return GenerationResult(
            text=raw_text,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(gen_ids),
            prefill_tok_s=st.prefill_tok_s,
            decode_tok_s=st.decode_tok_s,
            finish_reason="length" if len(gen_ids) >= max_tokens else "stop",
        )


def parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    cur_data: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            cur_data.append(line.split(":", 1)[1].strip())
        elif not line.strip() and cur_data:
            payload = json.loads("\n".join(cur_data))
            events.append((cur_event, payload))
            cur_event = "message"
            cur_data = []
    if cur_data:
        events.append((cur_event, json.loads("\n".join(cur_data))))
    return events


def seed_fake_checkpoints(tmp_path: Path) -> Path:
    ckpts = tmp_path / "checkpoints"
    for rel in (
        "star_v1/r2_final.pt",
        "star_v1/r1_final.pt",
        "rlvr_v4b/soup/osrt_soup_v4b_wiseft.pt",
        "full_sft_40k/osrt_full_sft_40k_bf16.pt",
        "full_sft_40k/.cache/ignored.pt",
    ):
        target = ckpts / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake-ckpt")
    return ckpts


def make_test_client(
    tmp_path: Path,
    responder: ResponderFn,
    *,
    autoload: bool = True,
    token_hook: Callable[[int], None] | None = None,
    load_delay_s: float = 0.0,
    skill_dirs: list[Path | tuple[str, Path]] | None = None,
) -> tuple[TestClient, WorkbenchEngineManager, list[FakeEngine]]:
    seed_fake_checkpoints(tmp_path)
    created: list[FakeEngine] = []

    def factory(**kwargs: Any) -> FakeEngine:
        if load_delay_s > 0:
            time.sleep(load_delay_s)
        eng = FakeEngine(
            ckpt_path=kwargs["ckpt_path"],
            responder=responder,
            backend=kwargs.get("backend", "mlx"),
            quant_bits=kwargs.get("quant_bits", 0),
            kv_quant=kwargs.get("kv_quant"),
            max_len=kwargs.get("max_len", 262_144),
            default_num_loops=kwargs.get("default_num_loops"),
            strict_tool_names=kwargs.get("strict_tool_names", False),
            max_repeat_tool_calls=kwargs.get("max_repeat_tool_calls", 0),
            token_hook=token_hook,
        )
        created.append(eng)
        return eng

    manager = WorkbenchEngineManager(
        repo_root=tmp_path,
        engine_factory=factory,
    )
    if autoload:
        path, ckpt_id = manager.checkpoints.resolve_ckpt_id("star_v1/r2_final.pt")
        manager.load_model(ckpt_path=path, ckpt_id=ckpt_id, wait=True)
    app = create_workbench_app(
        repo_root=tmp_path, manager=manager, skill_dirs=skill_dirs
    )
    return TestClient(app), manager, created


# ── Model Lifecycle, Checkpoints, Cache & Abort Tests ──────────────────────


def test_status_checkpoints_hot_swap_and_path_traversal(tmp_path: Path) -> None:
    client, _mgr, created = make_test_client(
        tmp_path, lambda _m, _t, _l: ["ok"], autoload=False
    )

    st0 = client.get("/api/status").json()
    assert st0["state"] == "unloaded"
    assert st0["model"] is None
    assert st0["telemetry"]["cache_limit_mb"] == 2048.0

    ckpts = client.get("/api/checkpoints").json()["checkpoints"]
    ids = [c["id"] for c in ckpts]
    assert ids[0] == "star_v1/r2_final.pt"
    assert ckpts[0]["recommended"] is True
    assert ckpts[0]["label"] == "STaR v1 · Round 2 Final"
    assert all(".cache" not in cid for cid in ids)

    bad1 = client.post("/api/model/load", json={"ckpt_id": "../secret.pt"})
    assert bad1.status_code == 400
    bad2 = client.post("/api/model/load", json={"ckpt_id": "/etc/passwd"})
    assert bad2.status_code == 400
    missing = client.post("/api/model/load", json={"ckpt_id": "star_v1/missing.pt"})
    assert missing.status_code == 404

    loaded = client.post(
        "/api/model/load?wait=true",
        json={
            "ckpt_id": "star_v1/r2_final.pt",
            "quant_bits": 4,
            "kv_quant": "int8",
            "max_len": 32768,
            "num_loops": 4,
        },
    )
    assert loaded.status_code == 200
    body = loaded.json()
    assert body["state"] == "ready"
    assert body["model"]["ckpt_id"] == "star_v1/r2_final.pt"
    assert body["model"]["kv_quant"] == "int8"
    assert body["model"]["default_num_loops"] == 4

    swapped = client.post(
        "/api/model/load?wait=true",
        json={"ckpt_id": "star_v1/r1_final.pt", "quant_bits": 8, "kv_quant": ""},
    )
    assert swapped.status_code == 200
    assert swapped.json()["model"]["ckpt_id"] == "star_v1/r1_final.pt"
    assert swapped.json()["model"]["kv_quant"] == "bf16"
    assert len(created) == 2
    assert created[0].prefix_cleared_count == 1

    cleared = client.post(
        "/api/model/cache/clear", json={"clear_prefix": True, "clear_metal": True}
    )
    assert cleared.status_code == 200
    assert cleared.json()["ok"] is True
    assert created[1].prefix_cleared_count == 1

    idle_abort = client.post("/api/generation/abort")
    assert idle_abort.status_code == 200
    assert idle_abort.json() == {"ok": True, "aborted": False}


def test_async_background_model_load_polls_to_ready(tmp_path: Path) -> None:
    client, _mgr, _created = make_test_client(
        tmp_path,
        lambda _m, _t, _l: ["ok"],
        autoload=False,
        load_delay_s=0.05,
    )
    started = client.post(
        "/api/model/load", json={"ckpt_id": "star_v1/r2_final.pt"}
    )
    assert started.status_code == 200
    assert started.json()["state"] in ("loading", "ready")

    deadline = time.perf_counter() + 2.0
    final_state = started.json()
    while final_state["state"] == "loading" and time.perf_counter() < deadline:
        time.sleep(0.02)
        final_state = client.get("/api/status").json()
    assert final_state["state"] == "ready"
    assert final_state["model"]["ckpt_id"] == "star_v1/r2_final.pt"
    assert final_state["model"]["quant_bits"] == 0
    assert final_state["model"]["max_len"] == 262_144


def test_chat_stream_channels_and_tool_call_parsing(tmp_path: Path) -> None:
    tc_json = json.dumps({"name": "read", "arguments": {"path": "README.md"}})

    def responder(_m: Any, _t: Any, _l: int) -> list[str]:
        return [
            "<|th",
            "ink|>Plan step 1.<|/think|>",
            "<|answer|>Let me inspect.<|/answer|>",
            f"<|tool_call|>{tc_json}<|/tool_call|>",
        ]

    client, _mgr, _created = make_test_client(tmp_path, responder)
    resp = client.post(
        "/api/chat/stream",
        json={
            "messages": [{"role": "user", "content": "Check README"}],
            "temperature": 0.0,
            "max_tokens": 128,
            "num_loops": 4,
            "tools": [{"type": "function", "function": {"name": "read"}}],
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert resp.headers.get("x-accel-buffering") == "no"

    events = parse_sse_events(resp.text)
    names = [ev for ev, _ in events]
    assert names[0] == "meta"
    assert "tool_call" in names
    assert names[-1] == "done"

    think_text = "".join(
        d["text"] for ev, d in events if ev == "delta" and d["channel"] == "think"
    )
    content_text = "".join(
        d["text"] for ev, d in events if ev == "delta" and d["channel"] == "content"
    )
    assert think_text == "Plan step 1."
    assert content_text == "Let me inspect."

    tc_events = [d for ev, d in events if ev == "tool_call"]
    assert len(tc_events) == 1
    assert tc_events[0]["name"] == "read"
    assert tc_events[0]["arguments"] == {"path": "README.md"}

    done = events[-1][1]
    assert done["finish_reason"] == "tool_calls"
    assert done["reasoning_content"] == "Plan step 1."
    assert done["content"] == "Let me inspect."
    assert done["stats"]["num_loops"] == 4
    assert done["stats"]["completion_tokens"] == 4


def test_generation_abort_interrupts_active_stream(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def token_hook(idx: int) -> None:
        if idx == 1:
            started.set()
            release.wait(timeout=2.0)

    client, _mgr, _created = make_test_client(
        tmp_path,
        lambda _m, _t, _l: [f"tok{i} " for i in range(20)],
        token_hook=token_hook,
    )

    result_box: dict[str, Any] = {}

    def run_stream() -> None:
        resp = client.post(
            "/api/chat/stream",
            json={"messages": [{"role": "user", "content": "Stream long"}]},
        )
        result_box["events"] = parse_sse_events(resp.text)

    worker = threading.Thread(target=run_stream)
    worker.start()
    assert started.wait(timeout=2.0)

    abort_resp = client.post("/api/generation/abort")
    assert abort_resp.status_code == 200
    assert abort_resp.json() == {"ok": True, "aborted": True}
    release.set()
    worker.join(timeout=3.0)

    done = result_box["events"][-1][1]
    assert done["finish_reason"] == "aborted"
    assert done["stats"]["completion_tokens"] < 20


# ── Sandbox Agent CRUD, Multi-Turn Diff Loop & Safety Valves ───────────────


def test_sandbox_crud_and_multi_turn_tool_loop_with_diff(tmp_path: Path) -> None:
    turn_idx = {"n": 0}
    read_call = json.dumps({"name": "read", "arguments": {"path": "src/paginate.py"}})
    edit_call = json.dumps(
        {
            "name": "edit",
            "arguments": {
                "path": "src/paginate.py",
                "edits": [
                    {
                        "oldText": "    start = page * page_size",
                        "newText": (
                            "    if page <= 0:\n        return []\n"
                            "    start = (page - 1) * page_size"
                        ),
                    }
                ],
            },
        }
    )
    bash_call = json.dumps(
        {"name": "bash", "arguments": {"command": "python3 -m pytest -q"}}
    )

    def responder(
        messages: list[dict[str, Any]],
        _tools: Any,
        _loops: int,
    ) -> list[str]:
        turn_idx["n"] += 1
        step = turn_idx["n"]
        if step == 1:
            return [
                "<|think|>Inspect paginate.py first.<|/think|>",
                f"<|tool_call|>{read_call}<|/tool_call|>",
            ]
        if step == 2:
            return [f"<|tool_call|>{edit_call}<|/tool_call|>"]
        if step == 3:
            return [f"<|tool_call|>{bash_call}<|/tool_call|>"]
        if step == 4:
            return ["<|answer|>Fixed pagination and verified pytest.<|/answer|>"]
        # Follow-up turn confirms session history persisted
        assert any("Fixed pagination" in str(m.get("content", "")) for m in messages)
        return ["<|answer|>Follow-up saw prior turn.<|/answer|>"]

    client, _mgr, _created = make_test_client(tmp_path, responder)

    presets = client.get("/api/sandbox/presets").json()["presets"]
    preset_ids = {p["id"] for p in presets}
    assert preset_ids == {
        "buggy_python_repo",
        "restraint_greeting_trap",
        "noisy_8k_distractor",
        "missing_file_recovery",
        "multi_file_refactor",
        "blank_workspace",
    }

    created_resp = client.post(
        "/api/sandbox/sessions", json={"preset_id": "buggy_python_repo"}
    )
    assert created_resp.status_code == 200
    sid = created_resp.json()["session_id"]

    bad_get = client.get(f"/api/sandbox/sessions/{sid}/file?path=../etc/passwd")
    assert bad_get.status_code == 400
    bad_put = client.put(
        f"/api/sandbox/sessions/{sid}/file",
        json={"path": "../evil.py", "content": "x"},
    )
    assert bad_put.status_code == 400

    put_r = client.put(
        f"/api/sandbox/sessions/{sid}/file",
        json={"path": "notes.txt", "content": "hello sandbox\n"},
    )
    assert put_r.status_code == 200 and put_r.json()["ok"] is True
    got = client.get(f"/api/sandbox/sessions/{sid}/file?path=notes.txt").json()
    assert got["content"] == "hello sandbox\n"
    del_f = client.delete(f"/api/sandbox/sessions/{sid}/file?path=notes.txt")
    assert del_f.status_code == 200

    run_resp = client.post(
        f"/api/sandbox/sessions/{sid}/run",
        json={
            "prompt": "Fix pagination and run pytest.",
            "max_turns": 6,
            "temperature": 0.0,
            "enable_tools": True,
        },
    )
    assert run_resp.status_code == 200
    events = parse_sse_events(run_resp.text)
    tool_results = [d for ev, d in events if ev == "tool_result"]
    assert [tr["name"] for tr in tool_results] == ["read", "edit", "bash"]
    assert tool_results[1]["ok"] is True
    assert "src/paginate.py" in tool_results[1]["changed_files"]
    diff_txt = tool_results[1]["diff"] or ""
    assert "--- a/src/paginate.py" in diff_txt
    assert "(page - 1)" in diff_txt
    assert tool_results[2]["ok"] is True
    assert "passed" in tool_results[2]["output"]

    done = events[-1][1]
    assert done["turns"] == 4
    assert done["tool_calls_count"] == 3
    assert done["disallowed_calls"] == 0
    assert "Fixed pagination" in done["final_content"]

    follow = client.post(
        f"/api/sandbox/sessions/{sid}/run",
        json={"prompt": "What did we fix?", "max_turns": 2},
    )
    follow_done = parse_sse_events(follow.text)[-1][1]
    assert follow_done["final_content"] == "Follow-up saw prior turn."

    reset_r = client.post(f"/api/sandbox/sessions/{sid}/reset-chat")
    assert reset_r.status_code == 200 and reset_r.json()["messages"] == []
    edited = client.get(f"/api/sandbox/sessions/{sid}/file?path=src/paginate.py").json()
    assert "(page - 1)" in edited["content"]

    assert client.delete(f"/api/sandbox/sessions/{sid}").status_code == 200
    assert client.get(f"/api/sandbox/sessions/{sid}/files").status_code == 404


def test_sandbox_safety_valves_downgrade_disallowed_tool(tmp_path: Path) -> None:
    bad_tc = json.dumps({"name": "start_task", "arguments": {"id": 1}})
    client, _mgr, _created = make_test_client(
        tmp_path,
        lambda _m, _t, _l: [f"<|tool_call|>{bad_tc}<|/tool_call|>"],
    )
    sid = client.post(
        "/api/sandbox/sessions", json={"preset_id": "restraint_greeting_trap"}
    ).json()["session_id"]

    resp = client.post(
        f"/api/sandbox/sessions/{sid}/run",
        json={
            "prompt": "Hello",
            "max_turns": 3,
            "strict_tool_names": True,
            "max_repeat_tool_calls": 1,
        },
    )
    events = parse_sse_events(resp.text)
    assistant_turns = [d for ev, d in events if ev == "assistant_turn"]
    assert len(assistant_turns) == 1
    assert assistant_turns[0]["tool_calls"] == []
    dg = assistant_turns[0]["safety_downgrades"][0]
    assert dg["reason"] == "disallowed_tool_name"
    done = events[-1][1]
    assert done["tool_calls_count"] == 0
    assert done["disallowed_calls"] == 1
    client.delete(f"/api/sandbox/sessions/{sid}")


# ── 40-Task Harness Runner, Loop Lab, Benchmarks & OpenAI Compatibility ────


def test_harness_tasks_and_sse_pass_and_fail(tmp_path: Path) -> None:
    def responder(messages: list[dict[str, Any]], _t: Any, _l: int) -> list[str]:
        user_msg = next(m["content"] for m in messages if m["role"] == "user")
        if user_msg == "Hello":
            return ["<|answer|>Hello! How can I help you today?<|/answer|>"]
        return ['<|tool_call|>{"name": "start_task", "arguments": {}}<|/tool_call|>']

    client, _mgr, _created = make_test_client(tmp_path, responder)

    tasks = client.get("/api/harness/tasks").json()["tasks"]
    assert len(tasks) == 40
    assert {t["bucket"] for t in tasks} == set(BUCKETS)

    bad = client.post("/api/harness/run", json={"task_ids": ["nonexistent_task"]})
    assert bad.status_code == 400

    resp = client.post(
        "/api/harness/run",
        json={
            "task_ids": [
                "restraint_01_greeting_hello",
                "restraint_02_greeting_thanks",
            ],
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    task_done_rows = [d for ev, d in events if ev == "task_done"]
    assert len(task_done_rows) == 2
    assert task_done_rows[0]["task_id"] == "restraint_01_greeting_hello"
    assert task_done_rows[0]["passed"] is True
    assert task_done_rows[0]["violations"] == []

    assert task_done_rows[1]["task_id"] == "restraint_02_greeting_thanks"
    assert task_done_rows[1]["passed"] is False
    assert any("unknown_tool_calls" in v for v in task_done_rows[1]["violations"])

    suite_done = events[-1][1]
    assert events[-1][0] == "suite_done"
    assert suite_done["passed"] == 1
    assert suite_done["total"] == 2
    assert suite_done["pass_rate"] == 50.0


def test_loop_depth_comparator_sse(tmp_path: Path) -> None:
    def responder(_m: Any, _t: Any, loops: int) -> list[str]:
        return [
            f"<|think|>Depth {loops} reasoning.<|/think|>",
            f"<|answer|>Answer at {loops} loops.<|/answer|>",
        ]

    client, _mgr, _created = make_test_client(tmp_path, responder)
    resp = client.post(
        "/api/lab/compare-loops",
        json={
            "prompt": "Explain KDV attention.",
            "system_prompt": "Be concise.",
            "depths": [1, 2, 4, 99],
            "temperature": 0.0,
            "max_tokens": 128,
        },
    )
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    done_rows = [d for ev, d in events if ev == "depth_done"]
    assert [r["num_loops"] for r in done_rows] == [1, 2, 4, 6]
    assert done_rows[2]["content"] == "Answer at 4 loops."
    assert done_rows[2]["reasoning_content"] == "Depth 4 reasoning."
    assert events[-1][0] == "done"
    assert len(events[-1][1]["results"]) == 4


def test_benchmarks_schema_and_dynamic_eval_merge(tmp_path: Path) -> None:
    eval_dir = tmp_path / "outputs" / "evals_star_v1"
    eval_dir.mkdir(parents=True)
    (eval_dir / "osrt_star_star-v1-r2_final_if_he.json").write_text(
        json.dumps(
            {
                "ckpt": "osrt_star_star-v1-r2_final.pt",
                "results": {
                    "ifeval": {
                        "prompt_level_strict_acc,none": 0.562,
                        "inst_level_strict_acc,none": 0.674,
                    },
                    "humaneval": {"pass@1,create_test": 0.3049},
                },
            }
        ),
        encoding="utf-8",
    )
    (eval_dir / "long_ctx_osrt_star_star-v1-r2_final.json").write_text(
        json.dumps(
            {
                "ckpt": "osrt_star_star-v1-r2_final.pt",
                "lengths": {"65536": {"overall": 0.491}},
                "longwriter": {"distinct_ngram_ratio": 0.972},
            }
        ),
        encoding="utf-8",
    )

    client, _mgr, _created = make_test_client(
        tmp_path, lambda _m, _t, _l: ["ok"], autoload=False
    )
    data = client.get("/api/benchmarks").json()
    assert len(data["harness_comparison"]) == 3
    assert len(data["standard_benchmarks"]) == 8
    assert len(data["dynamic_sources"]) == 2

    rows = {r["id"]: r for r in data["standard_benchmarks"]}
    r2_row = rows["osrt_v7_star_r2"]
    assert r2_row["ifeval_strict_prompt"] == 56.2
    assert r2_row["ifeval_strict_avg"] == 61.8
    assert r2_row["humaneval"] == 30.49
    assert r2_row["ruler_64k"] == 0.491
    assert r2_row["longwriter_dist5"] == 0.972
    assert r2_row["status"] == "partial"


def test_openai_passthrough_unloaded_loaded_stream_and_spa(tmp_path: Path) -> None:
    client, mgr, _created = make_test_client(
        tmp_path,
        lambda _m, _t, _l: ["<|think|>Quick check.<|/think|><|answer|>42<|/answer|>"],
        autoload=False,
    )

    assert client.get("/health").json() == {"status": "unloaded", "model": None}
    assert client.get("/v1/models").json() == {"object": "list", "data": []}
    assert (
        client.post(
            "/v1/chat/completions",
            json={"model": "osrt-ostinato-v7", "messages": []},
        ).status_code
        == 503
    )

    path, ckpt_id = mgr.checkpoints.resolve_ckpt_id("star_v1/r2_final.pt")
    mgr.load_model(ckpt_path=path, ckpt_id=ckpt_id, wait=True)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    models = client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "osrt-ostinato-v7"

    comp = client.post(
        "/v1/chat/completions",
        json={
            "model": "osrt-ostinato-v7",
            "messages": [{"role": "user", "content": "What is 6*7?"}],
            "stream": False,
        },
    )
    assert comp.status_code == 200
    msg = comp.json()["choices"][0]["message"]
    assert msg["content"] == "42"
    assert msg["reasoning_content"] == "Quick check."

    stream_comp = client.post(
        "/v1/chat/completions",
        json={
            "model": "osrt-ostinato-v7",
            "messages": [{"role": "user", "content": "What is 6*7?"}],
            "stream": True,
        },
    )
    assert stream_comp.status_code == 200
    assert "data: [DONE]" in stream_comp.text
    assert '"42"' in stream_comp.text

    root_html = client.get("/")
    assert root_html.status_code == 200
    assert "pnpm --dir apps/workbench build" in root_html.text

    dist = tmp_path / "apps" / "workbench" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text(
        "<html><body>WORKBENCH-UI</body></html>", encoding="utf-8"
    )
    spa_resp = client.get("/some/client/route")
    assert spa_resp.status_code == 200
    assert "WORKBENCH-UI" in spa_resp.text

    assert client.get("/api/does-not-exist").status_code == 404


def test_serve_workbench_cli_and_checkpoint_resolution(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "serve_workbench.py"
    spec = importlib.util.spec_from_file_location("serve_workbench", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.build_arg_parser().parse_args(["--no-autoload", "--port", "8011"])
    assert args.no_autoload is True
    assert args.port == 8011
    assert args.quant_bits == 0
    assert args.max_len == 262_144

    seed_fake_checkpoints(tmp_path)
    mgr = WorkbenchEngineManager(repo_root=tmp_path)
    discovered = mgr.checkpoints.list_checkpoints()
    resolved = mod.resolve_initial_checkpoint("", tmp_path, discovered)
    assert resolved is not None
    assert resolved[1] == "star_v1/r2_final.pt"

    explicit = mod.resolve_initial_checkpoint(
        "star_v1/r1_final.pt", tmp_path, discovered
    )
    assert explicit is not None
    assert explicit[1] == "star_v1/r1_final.pt"


def test_stream_turn_runs_on_engine_executor_thread(tmp_path: Path) -> None:
    client, _mgr, created = make_test_client(
        tmp_path, lambda _m, _t, _l: ["<|answer|>", "ok", "<|/answer|>"]
    )
    resp = client.post(
        "/api/chat/stream",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
    )
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    assert events[-1][0] == "done"
    assert created[0].calls[-1]["thread_name"].startswith("fake-osrt")


def test_sandbox_presets_use_production_prompt_and_preserve_boundaries(
    tmp_path: Path,
) -> None:
    client, _mgr, created = make_test_client(
        tmp_path, lambda _m, _t, _l: ["<|answer|>ok<|/answer|>"]
    )

    presets = {
        p["id"]: p for p in client.get("/api/sandbox/presets").json()["presets"]
    }
    expected_noisy = next(
        t.system_prompt
        for t in build_default_tasks()
        if t.task_id == "noisy_03_read_pyproject_under_7k"
    )
    for preset_id, preset in presets.items():
        if preset_id == "noisy_8k_distractor":
            assert preset["system_prompt"] == expected_noisy
            assert preset["system_prompt"] != PRODUCTION_AGENT_SYSTEM_PROMPT
        else:
            assert preset["system_prompt"] == PRODUCTION_AGENT_SYSTEM_PROMPT

    blank_sess = client.post("/api/sandbox/sessions", json={}).json()
    assert blank_sess["system_prompt"] == PRODUCTION_AGENT_SYSTEM_PROMPT
    client.delete(f"/api/sandbox/sessions/{blank_sess['session_id']}")

    noisy_sess = client.post(
        "/api/sandbox/sessions", json={"preset_id": "noisy_8k_distractor"}
    ).json()
    assert noisy_sess["system_prompt"] == expected_noisy
    client.delete(f"/api/sandbox/sessions/{noisy_sess['session_id']}")

    assert DEFAULT_SYSTEM_PROMPT != PRODUCTION_AGENT_SYSTEM_PROMPT
    prompt_lower = PRODUCTION_AGENT_SYSTEM_PROMPT.lower()
    for banned in ("concise", "brief"):
        assert banned not in prompt_lower
    for forbidden_marker in ("<|user|>", "<|assistant|>", "<|tool_call|>"):
        assert forbidden_marker not in PRODUCTION_AGENT_SYSTEM_PROMPT
    for required in (
        "`read`",
        "`bash`",
        "`edit`",
        "`write`",
        "<|untrusted|>",
        "## Reference Examples",
        '"oldText"',
        '"newText"',
    ):
        assert required in PRODUCTION_AGENT_SYSTEM_PROMPT
    assert DEFAULT_SYSTEM_PROMPT.startswith(
        "You are a concise coding assistant operating inside a local repository "
        "workspace."
    )
    assert build_default_tasks()[0].system_prompt == DEFAULT_SYSTEM_PROMPT

    chat_resp = client.post(
        "/api/chat/stream",
        json={"messages": [{"role": "user", "content": "ping"}]},
    )
    assert chat_resp.status_code == 200
    assert created[0].calls[-1]["messages"] == [{"role": "user", "content": "ping"}]

    oai_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "osrt-ostinato-v7",
            "messages": [{"role": "user", "content": "ping"}],
            "stream": False,
        },
    )
    assert oai_resp.status_code == 200
    assert created[0].calls[-1]["messages"] == [{"role": "user", "content": "ping"}]


def test_skills_catalog_api_injection_and_high_token_limits(tmp_path: Path) -> None:
    agents_dir = tmp_path / "agents_skills"
    gemini_dir = tmp_path / "gemini_skills"

    alpha = agents_dir / "alpha-skill"
    alpha.mkdir(parents=True)
    (alpha / "SKILL.md").write_text(
        "---\nname: Alpha Skill\ndescription: Primary agents skill\n---\n\n"
        "# Alpha\nAlways check invariants first.\n",
        encoding="utf-8",
    )
    (agents_dir / ".hidden-skill").mkdir(parents=True)
    (agents_dir / ".hidden-skill" / "SKILL.md").write_text("hidden", encoding="utf-8")
    (agents_dir / "no-skill-file").mkdir(parents=True)

    dup_alpha = gemini_dir / "alpha-skill"
    dup_alpha.mkdir(parents=True)
    (dup_alpha / "SKILL.md").write_text(
        "---\nname: Duplicate Alpha\ndescription: Should be shadowed\n---\nShadowed.\n",
        encoding="utf-8",
    )
    beta = gemini_dir / "beta-skill"
    beta.mkdir(parents=True)
    (beta / "SKILL.md").write_text(
        "---\nname: Beta Skill\ndescription: |\n"
        "  Multi-line\n  description text\n---\n\n"
        "Run pytest before finishing.\n",
        encoding="utf-8",
    )

    catalog = SkillCatalog(
        skill_dirs=[("agents", agents_dir), ("gemini", gemini_dir)]
    )
    assert [s["id"] for s in catalog.list_skills()] == ["alpha-skill", "beta-skill"]

    client, _mgr, created = make_test_client(
        tmp_path,
        lambda _m, _t, _l: ["<|answer|>ok<|/answer|>"],
        skill_dirs=[("agents", agents_dir), ("gemini", gemini_dir)],
    )

    listed = client.get("/api/skills").json()["skills"]
    assert len(listed) == 2
    by_id = {row["id"]: row for row in listed}
    assert by_id["alpha-skill"]["name"] == "Alpha Skill"
    assert by_id["alpha-skill"]["source"] == "agents"
    assert "content" not in by_id["alpha-skill"]
    assert by_id["alpha-skill"]["approx_tokens"] >= 1
    assert by_id["beta-skill"]["description"] == "Multi-line description text"
    assert by_id["beta-skill"]["source"] == "gemini"

    detail = client.get("/api/skills/alpha-skill")
    assert detail.status_code == 200
    assert "Always check invariants first." in detail.json()["content"]
    assert client.get("/api/skills/nonexistent").status_code == 404
    assert client.get("/api/skills/..bad").status_code == 400

    # Empty skill_ids leaves messages completely untouched
    plain_resp = client.post(
        "/api/chat/stream",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert plain_resp.status_code == 200
    plain_meta = parse_sse_events(plain_resp.text)[0][1]
    assert plain_meta["max_tokens"] == 4096
    assert created[0].calls[-1]["messages"] == [{"role": "user", "content": "hi"}]

    # Opt-in skill_ids injects ## Active Skills into existing system message
    chat_with_skill = client.post(
        "/api/chat/stream",
        json={
            "messages": [
                {"role": "system", "content": "Base system prompt."},
                {"role": "user", "content": "help"},
            ],
            "max_tokens": 16_384,
            "skill_ids": ["alpha-skill"],
        },
    )
    assert chat_with_skill.status_code == 200
    sent_msgs = created[0].calls[-1]["messages"]
    assert sent_msgs[0]["role"] == "system"
    assert "Base system prompt." in sent_msgs[0]["content"]
    assert "## Active Skills" in sent_msgs[0]["content"]
    assert "### Alpha Skill" in sent_msgs[0]["content"]
    assert "Always check invariants first." in sent_msgs[0]["content"]

    # Opt-in skill_ids without prior system message prepends one
    chat_no_sys = client.post(
        "/api/chat/stream",
        json={
            "messages": [{"role": "user", "content": "help"}],
            "max_tokens": 32_768,
            "skill_ids": ["beta-skill"],
        },
    )
    assert chat_no_sys.status_code == 200
    sent_no_sys = created[0].calls[-1]["messages"]
    assert sent_no_sys[0]["role"] == "system"
    assert "### Beta Skill" in sent_no_sys[0]["content"]

    # Exceeding cap rejects cleanly
    too_big = client.post(
        "/api/chat/stream",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32_769},
    )
    assert too_big.status_code == 422

    # Sandbox create & run skill_ids injection (without duplicating across turns)
    sess = client.post(
        "/api/sandbox/sessions",
        json={"preset_id": "restraint_greeting_trap", "skill_ids": ["alpha-skill"]},
    ).json()
    assert sess["skill_ids"] == ["alpha-skill"]
    sid = sess["session_id"]

    sbx_run1 = client.post(
        f"/api/sandbox/sessions/{sid}/run",
        json={"prompt": "Hello", "max_turns": 2, "max_tokens": 16_384},
    )
    assert sbx_run1.status_code == 200
    sbx_sys1 = created[0].calls[-1]["messages"][0]["content"]
    assert sbx_sys1.count("## Active Skills") == 1
    assert "### Alpha Skill" in sbx_sys1

    sbx_run2 = client.post(
        f"/api/sandbox/sessions/{sid}/run",
        json={
            "prompt": "Hello again",
            "max_turns": 2,
            "max_tokens": 32_768,
            "skill_ids": ["beta-skill"],
        },
    )
    assert sbx_run2.status_code == 200
    sbx_sys2 = created[0].calls[-1]["messages"][0]["content"]
    assert sbx_sys2.count("## Active Skills") == 1
    assert "### Beta Skill" in sbx_sys2
    assert "### Alpha Skill" not in sbx_sys2

    client.delete(f"/api/sandbox/sessions/{sid}")

    # Higher max_tokens caps on Lab & Harness
    lab_resp = client.post(
        "/api/lab/compare-loops",
        json={"prompt": "test", "depths": [1], "max_tokens": 16_384},
    )
    assert lab_resp.status_code == 200
    har_resp = client.post(
        "/api/harness/run",
        json={"task_ids": ["restraint_01_greeting_hello"], "max_tokens": 16_384},
    )
    assert har_resp.status_code == 200
