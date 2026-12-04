"""Unified Single-Latent KDV Serving Engine for NVIDIA GPUs (CUDA/Triton) & Apple Silicon (MLX).

Exposes one OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/models`,
`/health`) backed by:
  - Apple Silicon (`backend="mlx"`): `OSRTMLXEngine` — fused Metal single-latent
    KDV Flash-Decoding (`mx.fast.metal_kernel` + Split-K + hardware `simd_sum`),
    fused `mx.gather_qmm` Q4/Q8 MoE, and optional INT8 latent cache.
  - NVIDIA CUDA (`backend="cuda"`): `OSRTForCausalLM` — `StaticLatentCache` +
    fused Triton single-latent Flash-Decoding (`osrt::static_latent_decode`),
    prepacked grouped-GEMM MoE, CUDA-graph capture (`reduce_overhead=True`),
    and optional FP8/INT8 latent cache.
  - CPU fallback (`backend="cpu"`): exact PyTorch `StaticLatentCache` path.
"""

from __future__ import annotations

import asyncio
import json
import platform
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from transformers import AutoTokenizer

from osrt.chat_format import (
    END_TURN,
    TOOL_CALL_END,
    TOOL_RESULT,
    TOOL_RESULT_END,
    UNTRUSTED,
    UNTRUSTED_END,
    encode_with_markers,
    render_chat,
)

_THINK_RE = re.compile(r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL)
_ANSWER_RE = re.compile(r"<\|answer\|>(.*?)<\|/answer\|>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", re.DOTALL)


def canonicalize_tool_arguments(args: Any) -> str:
    """Return a stable canonical JSON representation for tool-call arguments."""
    if isinstance(args, str):
        stripped = args.strip()
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
        return json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if args is None:
        return "{}"
    return json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class ToolCallSafetyGuard:
    """Optional interactive guard downgrading disallowed or looping tool calls to plain text."""

    def __init__(
        self,
        *,
        strict_tool_names: bool = False,
        max_repeat_tool_calls: int = 0,
        allowed_tool_names: set[str] | None = None,
        prior_messages: list[dict[str, Any]] | None = None,
    ) -> None:
        if max_repeat_tool_calls < 0:
            raise ValueError(f"max_repeat_tool_calls must be >= 0, got {max_repeat_tool_calls}")
        self.strict_tool_names = bool(strict_tool_names)
        self.max_repeat_tool_calls = int(max_repeat_tool_calls)
        self.allowed_tool_names: set[str] = {str(n).strip() for n in (allowed_tool_names or ()) if str(n).strip()}
        self.last_signature: tuple[str, str] | None = None
        self.repeat_streak: int = 0
        if prior_messages and self.max_repeat_tool_calls > 0:
            self._seed_from_messages(prior_messages)

    @property
    def is_active(self) -> bool:
        return self.strict_tool_names or self.max_repeat_tool_calls > 0

    def _seed_from_messages(self, messages: list[dict[str, Any]]) -> None:
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "")).strip().lower()
            if role == "user":
                self.last_signature = None
                self.repeat_streak = 0
                continue
            if role != "assistant":
                continue
            raw_calls = message.get("tool_calls")
            if not raw_calls:
                self.last_signature = None
                self.repeat_streak = 0
                continue
            for tc in raw_calls:
                sig = self._signature_from_message_call(tc)
                if sig is not None:
                    self._record_signature(sig)

    @staticmethod
    def _signature_from_message_call(tc: Any) -> tuple[str, str] | None:
        if not isinstance(tc, dict):
            return None
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name", "")).strip()
        if not name:
            return None
        return (name, canonicalize_tool_arguments(fn.get("arguments", {})))

    def _record_signature(self, sig: tuple[str, str]) -> None:
        if sig == self.last_signature:
            self.repeat_streak += 1
        else:
            self.last_signature = sig
            self.repeat_streak = 1

    def allow_call(self, name: str, arguments: Any) -> tuple[bool, str | None]:
        clean_name = name.strip()
        if self.strict_tool_names and clean_name not in self.allowed_tool_names:
            return False, "disallowed_tool_name"
        if self.max_repeat_tool_calls > 0:
            sig = (clean_name, canonicalize_tool_arguments(arguments))
            if sig == self.last_signature and self.repeat_streak >= self.max_repeat_tool_calls:
                return False, "repeat_tool_call_limit"
            self._record_signature(sig)
        return True, None


def _allowed_tool_names_from_request(tools: list[dict[str, Any]] | None) -> set[str]:
    norm_tools = _normalize_openai_tools(tools)
    if not norm_tools:
        return set()
    return {str(t["name"]).strip() for t in norm_tools if isinstance(t, dict) and str(t.get("name", "")).strip()}


def _parse_tool_call_block(
    raw_tc: str,
    safety_guard: ToolCallSafetyGuard | None,
) -> tuple[dict[str, Any] | None, str | None]:
    block = raw_tc.strip()
    try:
        obj = json.loads(block)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(obj, dict) or "name" not in obj:
        return None, None
    name = str(obj["name"])
    args = {} if obj.get("arguments") is None else obj["arguments"]
    if safety_guard is not None and not safety_guard.allow_call(name, args)[0]:
        return None, block
    args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }, None


def _extract_final_content(no_think: str, downgraded_texts: list[str], has_tool_calls: bool) -> str | None:
    no_tc = _TOOL_CALL_RE.sub("", no_think).strip()
    m_ans = _ANSWER_RE.search(no_tc)
    content = m_ans.group(1).strip() if m_ans else no_tc
    content = content.replace("<|answer|>", "").replace("<|/answer|>", "").strip()
    if downgraded_texts:
        extra_text = "\n".join(downgraded_texts)
        content = f"{content}\n{extra_text}" if content else extra_text
    if has_tool_calls and not content:
        return None
    return content


def parse_osrt_assistant_output(
    raw_text: str,
    *,
    safety_guard: ToolCallSafetyGuard | None = None,
) -> dict[str, Any]:
    """Parse OSRT `<|think|>`, `<|answer|>`, and `<|tool_call|>` blocks into OpenAI fields."""
    text = (raw_text or "").replace(END_TURN, "").strip()
    reasoning_parts = [m.strip() for m in _THINK_RE.findall(text) if m.strip()]
    reasoning = "\n".join(reasoning_parts) if reasoning_parts else None
    no_think = _THINK_RE.sub("", text).strip()

    tool_calls: list[dict[str, Any]] = []
    downgraded_texts: list[str] = []
    for raw_tc in _TOOL_CALL_RE.findall(no_think):
        tc_obj, downgraded = _parse_tool_call_block(raw_tc, safety_guard)
        if tc_obj is not None:
            tool_calls.append(tc_obj)
        elif downgraded is not None:
            downgraded_texts.append(downgraded)

    return {
        "content": _extract_final_content(no_think, downgraded_texts, bool(tool_calls)),
        "reasoning_content": reasoning,
        "tool_calls": tool_calls or None,
    }


def detect_best_backend() -> str:
    """Pick the fastest single-latent backend available on this host."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            import mlx.core as _mx  # noqa: F401

            return "mlx"
        except ImportError:
            pass
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _normalize_openai_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    out: list[dict[str, Any]] = []
    for t in tools:
        if isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t["function"])
        elif isinstance(t, dict) and "name" in t:
            out.append(t)
    return out or None


def _flatten_content(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def _normalize_openai_messages(
    messages: list[dict[str, Any]],
    *,
    has_tools: bool = False,
) -> list[dict[str, Any]]:
    """Normalise OpenAI / pi harness messages into clean OSRT `render_chat` turns."""
    out: list[dict[str, Any]] = []
    sys_parts: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).strip().lower()
        if role in ("system", "developer"):
            txt = (_flatten_content(m.get("content")) or "").strip()
            if txt:
                sys_parts.append(txt)
            continue
        content = _flatten_content(m.get("content"))
        rec: dict[str, Any] = {"role": role}
        if role == "assistant" and m.get("tool_calls"):
            norm_tcs = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = str(fn.get("name", "")).strip()
                if not name:
                    continue
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                norm_tcs.append({"name": name, "arguments": args})
            if norm_tcs:
                rec["tool_calls"] = norm_tcs
            elif content is not None and content.strip():
                rec["content"] = content.strip()
        elif role == "tool":
            rec["content"] = (content or "").strip() or "(empty tool output)"
        else:
            rec["content"] = (content or "").strip() or " "
        out.append(rec)

    if has_tools:
        joined = "\n".join(sys_parts)
        if "<|tool_call|>" not in joined:
            sys_parts.append(
                'When calling a tool, emit <|tool_call|>{"name": "<tool_name>", "arguments": {...}}<|/tool_call|>.'
            )
    if sys_parts:
        out.insert(0, {"role": "system", "content": "\n\n".join(sys_parts)})
    return out


class _OSRTStreamParser:
    """Incremental parser splitting streamed OSRT tokens into reasoning, content, and tool_calls."""

    _TAGS = (
        "<|think|>",
        "<|/think|>",
        "<|answer|>",
        "<|/answer|>",
        "<|tool_call|>",
        "<|/tool_call|>",
        TOOL_RESULT,
        TOOL_RESULT_END,
        UNTRUSTED,
        UNTRUSTED_END,
        "<|reserved_21|>",
        "<|reserved_22|>",
        END_TURN,
    )

    def __init__(self, *, safety_guard: ToolCallSafetyGuard | None = None) -> None:
        self.buf = ""
        self.mode = "content"  # "content" | "think" | "tool_call"
        self.tc_buf = ""
        self.tc_index = 0
        self.saw_tool_call = False
        self.safety_guard = safety_guard

    def feed(self, chunk: str, *, flush: bool = False) -> list[dict[str, Any]]:
        self.buf += chunk
        deltas: list[dict[str, Any]] = []
        while self.buf:
            # Find earliest tag in buffer
            best_pos = -1
            best_tag = ""
            for tag in self._TAGS:
                pos = self.buf.find(tag)
                if pos != -1 and (best_pos == -1 or pos < best_pos):
                    best_pos = pos
                    best_tag = tag

            if best_pos != -1:
                prefix = self.buf[:best_pos]
                if prefix:
                    self._emit_text(prefix, deltas)
                self.buf = self.buf[best_pos + len(best_tag) :]
                if best_tag == "<|think|>":
                    self.mode = "think"
                elif best_tag == "<|/think|>":
                    self.mode = "content"
                elif best_tag == "<|tool_call|>":
                    self.mode = "tool_call"
                    self.tc_buf = ""
                elif best_tag == "<|/tool_call|>":
                    self._flush_tool_call(deltas)
                    self.mode = "content"
                # <|answer|>, <|/answer|>, <|end_turn|> are stripped silently
                continue

            if flush:
                self._emit_text(self.buf, deltas)
                self.buf = ""
                break

            # Hold back any trailing partial `<|...` prefix so split markers parse cleanly
            hold = self.buf.rfind("<")
            if hold != -1 and len(self.buf) - hold < 16:
                safe = self.buf[:hold]
                if safe:
                    self._emit_text(safe, deltas)
                self.buf = self.buf[hold:]
            else:
                self._emit_text(self.buf, deltas)
                self.buf = ""
            break
        if flush and self.mode == "tool_call" and self.tc_buf.strip():
            self._flush_tool_call(deltas)
            self.mode = "content"
        return deltas

    def _emit_text(self, text: str, deltas: list[dict[str, Any]]) -> None:
        if self.mode == "think":
            deltas.append({"reasoning_content": text})
        elif self.mode == "tool_call":
            self.tc_buf += text
        else:
            deltas.append({"content": text})

    def _flush_tool_call(self, deltas: list[dict[str, Any]]) -> None:
        raw = self.tc_buf.strip()
        self.tc_buf = ""
        if not raw:
            return
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            deltas.append({"content": raw})
            return
        if isinstance(obj, dict) and "name" in obj:
            name = str(obj["name"])
            args = obj.get("arguments")
            if args is None:
                args = {}
            if self.safety_guard is not None:
                allowed, _ = self.safety_guard.allow_call(name, args)
                if not allowed:
                    deltas.append({"content": raw})
                    return
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            self.saw_tool_call = True
            deltas.append(
                {
                    "tool_calls": [
                        {
                            "index": self.tc_index,
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": name, "arguments": args_str},
                        }
                    ]
                }
            )
            self.tc_index += 1
        else:
            deltas.append({"content": raw})


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    prefill_tok_s: float
    decode_tok_s: float
    finish_reason: str


class OSRTUnifiedEngine:
    """Backend-agnostic single-latent KDV engine for MLX (Apple Silicon) & CUDA (NVIDIA)."""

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
        default_num_loops: int | None = None,
        compile_cuda: bool = True,
        model_id: str = "osrt-ostinato-v7",
        strict_tool_names: bool = False,
        max_repeat_tool_calls: int = 0,
    ) -> None:
        if max_repeat_tool_calls < 0:
            raise ValueError(f"max_repeat_tool_calls must be >= 0, got {max_repeat_tool_calls}")
        self.ckpt_path = str(ckpt_path)
        self.tokenizer_path = str(tokenizer_path)
        self.backend = detect_best_backend() if backend == "auto" else backend
        self.quant_bits = int(quant_bits) if self.backend == "mlx" else 0
        self.group_size = int(group_size)
        self.kv_quant = kv_quant if kv_quant not in ("", "none", None) else None
        self.max_len = int(max_len)
        self.default_num_loops = default_num_loops
        self.model_id = model_id
        self.strict_tool_names = bool(strict_tool_names)
        self.max_repeat_tool_calls = int(max_repeat_tool_calls)
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="osrt-gpu")

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        self.stop_ids: set[int] = {
            int(self.tokenizer.eos_token_id),
            int(self.tokenizer.convert_tokens_to_ids(END_TURN)),
        }
        eot_base = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if isinstance(eot_base, int) and eot_base >= 0:
            self.stop_ids.add(eot_base)
        tc_end = self.tokenizer.convert_tokens_to_ids(TOOL_CALL_END)
        self.tool_call_end_id: int | None = int(tc_end) if isinstance(tc_end, int) and tc_end >= 0 else None

        self._mlx_engine = None
        self._pt_model = None
        self._pt_device = None
        self._pt_cache = None

        if self.backend == "mlx":
            def _init_mlx():
                import mlx.core as mx

                from osrt.mlx_engine import OSRTMLXEngine

                eng = OSRTMLXEngine.from_torch_checkpoint(
                    self.ckpt_path,
                    dtype=mx.bfloat16,
                    quant_bits=self.quant_bits,
                    group_size=self.group_size,
                    max_rope_len=self.max_len,
                )
                return eng, int(eng.cfg.recursive_loops)

            self._mlx_engine, self.max_loops = self._executor.submit(_init_mlx).result()
        else:
            import torch

            from osrt.config import OSRTConfig
            from osrt.model import OSRTForCausalLM
            from osrt.presets import build_v7_config
            from osrt.train import load_model_state_or_raise

            device = torch.device("cuda" if self.backend == "cuda" and torch.cuda.is_available() else "cpu")
            self._pt_device = device
            ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
            sd = ck.get("model_state_dict", ck)
            saved_cfg = ck.get("config")
            cfg = (
                OSRTConfig.from_dict(saved_cfg)
                if isinstance(saved_cfg, dict) and saved_cfg
                else build_v7_config(router_bias_in_gates=True)
            )
            model = OSRTForCausalLM(cfg)
            load_model_state_or_raise(model, sd, context=f"serve {self.backend}", allow_rope_recompute=True)
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            model.to(device=device, dtype=dtype).eval()
            model.set_moe_telemetry(False)
            if device.type == "cuda":
                self._pt_cache = model.prepare_for_rlvr_rollouts(
                    batch_size=1,
                    max_len=self.max_len,
                    cache_impl="static_latent",
                    kv_quant=self.kv_quant,
                    compile_model=compile_cuda,
                    reduce_overhead=compile_cuda,
                    num_loops=self.default_num_loops,
                )
            self._pt_model = model
            self.max_loops = int(cfg.recursive_loops)

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        norm_tools = _normalize_openai_tools(tools)
        norm_msgs = _normalize_openai_messages(messages, has_tools=bool(norm_tools))
        rendered = render_chat(
            norm_msgs,
            tools=norm_tools,
            add_generation_prompt=True,
        )
        # Match RLVR multi-turn tool format (`rl_harness.py`): no `<|end_turn|>` between
        # `<|/tool_call|>` and the immediately following `<|tool_result|>`.
        if rendered and TOOL_RESULT in rendered:
            rendered = rendered.replace(f"{TOOL_CALL_END}{END_TURN}{TOOL_RESULT}", f"{TOOL_CALL_END}{TOOL_RESULT}")
        if not rendered:
            # Fallback if render_chat rejected empty history
            last_u = next(
                (str(m.get("content", "")) for m in reversed(norm_msgs) if m.get("role") == "user"),
                "Hello",
            )
            rendered = render_chat([{"role": "user", "content": last_u or "Hello"}], add_generation_prompt=True)
        return encode_with_markers(self.tokenizer, rendered)

    @staticmethod
    def _populate_static_cache(cache: Any, model: Any, past_kv: Any, prompt_len: int) -> bool:
        if (
            cache is None
            or past_kv is None
            or getattr(model.config, "attention_sink", False)
            or prompt_len >= int(cache.max_len)
        ):
            return False
        latents = list(past_kv)
        src_latents = (
            latents[-model.config.num_blocks :]
            if bool(getattr(cache, "last_loop_kv", False))
            else latents
        )
        if len(src_latents) != len(cache.c):
            return False
        for idx, c_kv in enumerate(src_latents):
            cache.write_range(idx, 0, prompt_len, c_kv)
        cache.reset_for_prefill(prompt_len)
        return True

    @staticmethod
    def _sample_pt_token(lg: Any, *, temperature: float, top_p: float) -> int:
        import torch

        if temperature <= 0.0:
            return int(lg.argmax(dim=-1).item())
        probs = torch.softmax(lg.float() / max(temperature, 1e-5), dim=-1)
        if 0.0 < top_p < 1.0:
            sp, si = torch.sort(probs, descending=True, dim=-1)
            cs = torch.cumsum(sp, dim=-1)
            keep = (cs - sp) <= top_p
            sp = sp * keep
            sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            pick = torch.multinomial(sp, 1)
            return int(si.gather(-1, pick).item())
        return int(torch.multinomial(probs, 1).item())

    @staticmethod
    def _step_pt_decode(
        fwd: Any,
        nxt: Any,
        *,
        dev: Any,
        cache: Any,
        past: Any,
        eff_loops: int | None,
    ) -> tuple[Any, Any]:
        import torch

        if cache is not None:
            if cache.py_cursor >= cache.max_len and not cache.grow_slabs:
                return None, past
            cache.ensure_capacity(cache.py_cursor + 1)
            if dev.type == "cuda" and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            out = fwd(nxt, past_key_values=cache, use_cache=False, num_loops=eff_loops)
            cache.advance()
            return out, past
        out = fwd(nxt, past_key_values=past, use_cache=True, num_loops=eff_loops)
        return out, out.past_key_values

    def _stream_pt_tokens(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        eff_loops: int | None,
        tc_end_id: int | None,
        stats_out: dict[str, Any] | None,
    ) -> Iterator[int]:
        import torch

        assert self._pt_model is not None and self._pt_device is not None
        model = self._pt_model
        dev = self._pt_device
        fwd = getattr(model, "_fwd", model)
        real_v = int(model.config.real_vocab_size)

        t0 = time.perf_counter()
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            out = fwd(inp, use_cache=True, num_loops=eff_loops)
            logits = out.logits[:, -1, :real_v]
            use_static = self._populate_static_cache(
                self._pt_cache, model, out.past_key_values, len(prompt_ids),
            )
            active_cache = self._pt_cache if use_static else None
            past = None if use_static else out.past_key_values
            if use_static:
                out.past_key_values = None

            t_prefill = time.perf_counter() - t0
            t_dec0 = time.perf_counter()
            gen_n = 0
            tok_id = self._sample_pt_token(logits, temperature=temperature, top_p=top_p)
            for step_i in range(max_tokens):
                if tok_id in self.stop_ids:
                    break
                gen_n += 1
                yield tok_id
                if (tc_end_id is not None and tok_id == tc_end_id) or step_i + 1 >= max_tokens:
                    break
                nxt = torch.tensor([[tok_id]], dtype=torch.long, device=dev)
                out, past = self._step_pt_decode(
                    fwd, nxt, dev=dev, cache=active_cache, past=past, eff_loops=eff_loops,
                )
                if out is None:
                    break
                tok_id = self._sample_pt_token(
                    out.logits[:, -1, :real_v], temperature=temperature, top_p=top_p,
                )

        t_dec = time.perf_counter() - t_dec0
        if stats_out is not None:
            stats_out["stats"] = type(
                "PTStats",
                (),
                {
                    "prompt_tokens": len(prompt_ids),
                    "generated_tokens": gen_n,
                    "prefill_s": t_prefill,
                    "decode_s": t_dec,
                    "prefill_tok_s": len(prompt_ids) / max(t_prefill, 1e-6),
                    "decode_tok_s": gen_n / max(t_dec, 1e-6),
                },
            )()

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
        """Thread-safe token stream using single-latent KDV on MLX or CUDA."""
        eff_loops = num_loops or self.default_num_loops
        tc_end_id = self.tool_call_end_id if stop_on_tool_call else None
        with self._lock:
            if self.backend == "mlx":
                assert self._mlx_engine is not None
                for tid in self._mlx_engine.generate_stream(
                    prompt_ids,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop_ids=self.stop_ids,
                    num_loops=eff_loops,
                    kv_quant=self.kv_quant,
                    stats_out=stats_out,
                ):
                    yield tid
                    if tc_end_id is not None and tid == tc_end_id:
                        break
                return

            yield from self._stream_pt_tokens(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                eff_loops=eff_loops,
                tc_end_id=tc_end_id,
                stats_out=stats_out,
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
        prompt_ids = self.encode_chat(messages, tools=tools)
        stats_box: dict[str, Any] = {}
        gen_ids: list[int] = []
        finish_reason = "stop"
        for tid in self.stream_tokens(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            num_loops=num_loops,
            stop_on_tool_call=bool(tools),
            stats_out=stats_box,
        ):
            gen_ids.append(tid)
            if stop:
                cur_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                if any(s in cur_txt for s in stop):
                    break
        if len(gen_ids) >= max_tokens:
            finish_reason = "length"
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        if stop:
            for s in stop:
                if s in raw_text:
                    raw_text = raw_text.split(s, 1)[0]
        st = stats_box.get("stats")
        return GenerationResult(
            text=raw_text,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(gen_ids),
            prefill_tok_s=float(getattr(st, "prefill_tok_s", 0.0)),
            decode_tok_s=float(getattr(st, "decode_tok_s", 0.0)),
            finish_reason=finish_reason,
        )


def create_openai_app(
    engine: OSRTUnifiedEngine,
    *,
    strict_tool_names: bool | None = None,
    max_repeat_tool_calls: int | None = None,
):
    """Build an OpenAI-compatible FastAPI application over `OSRTUnifiedEngine`."""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    eff_strict = bool(getattr(engine, "strict_tool_names", False) if strict_tool_names is None else strict_tool_names)
    eff_max_repeat = int(
        getattr(engine, "max_repeat_tool_calls", 0) if max_repeat_tool_calls is None else max_repeat_tool_calls
    )
    if eff_max_repeat < 0:
        raise ValueError(f"max_repeat_tool_calls must be >= 0, got {eff_max_repeat}")

    def build_safety_guard(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> ToolCallSafetyGuard | None:
        if not eff_strict and eff_max_repeat == 0:
            return None
        return ToolCallSafetyGuard(
            strict_tool_names=eff_strict,
            max_repeat_tool_calls=eff_max_repeat,
            allowed_tool_names=_allowed_tool_names_from_request(tools),
            prior_messages=messages,
        )

    app = FastAPI(title="OSRT-Ostinato Single-Latent OpenAI Server", version="0.7.0")

    @app.get("/", response_class=HTMLResponse)
    async def chat_ui() -> str:
        return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OSRT-Ostinato v7 (Single-Latent)</title>
<style>
:root{color-scheme:dark;--bg:#0b0e14;--panel:#121722;--border:#232b3b;--text:#e6edf3;--muted:#8b949e;--accent:#58a6ff;}
*{box-sizing:border-box;font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;}
body{margin:0;background:var(--bg);color:var(--text);display:flex;flex-direction:column;height:100vh;}
header{padding:10px 16px;border-bottom:1px solid var(--border);display:flex;gap:14px;align-items:center;flex-wrap:wrap;background:var(--panel);}
header h1{margin:0;font-size:15px;font-weight:600;}
.badge{font-size:12px;padding:3px 8px;border-radius:999px;background:#1c2433;border:1px solid var(--border);color:var(--muted);}
.controls{margin-left:auto;display:flex;gap:10px;align-items:center;font-size:12px;color:var(--muted);}
.controls input,.controls select{background:#0b0e14;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 6px;font-size:12px;}
#log{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:14px;max-width:900px;width:100%;margin:0 auto;}
.msg{padding:12px 14px;border-radius:10px;border:1px solid var(--border);white-space:pre-wrap;line-height:1.5;font-size:14px;}
.user{background:#162033;align-self:flex-end;max-width:85%;}
.assistant{background:var(--panel);align-self:flex-start;max-width:92%;}
.think{font-size:12px;color:var(--muted);border-left:2px solid #384661;padding-left:10px;margin-bottom:8px;}
.meta{font-size:11px;color:var(--muted);margin-top:6px;}
form{padding:12px 16px;border-top:1px solid var(--border);background:var(--panel);display:flex;gap:10px;max-width:900px;width:100%;margin:0 auto;}
textarea{flex:1;resize:none;height:52px;background:#0b0e14;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:10px;font-size:14px;}
button{background:var(--accent);color:#04101f;border:none;border-radius:8px;padding:0 18px;font-weight:600;cursor:pointer;}
button.sec{background:#1c2433;color:var(--text);border:1px solid var(--border);}
</style></head><body>
<header>
  <h1>OSRT-Ostinato v7</h1>
  <span id="info" class="badge">loading...</span>
  <div class="controls">
    <label>Temp <input id="temp" type="number" step="0.1" min="0" max="1.5" value="0.0" style="width:52px"></label>
    <label>Max tok <input id="maxtok" type="number" step="64" min="32" max="4096" value="512" style="width:66px"></label>
    <label>Loops <select id="loops"><option value="6" selected>6 (full)</option><option value="4">4 (fast)</option><option value="3">3</option><option value="2">2</option></select></label>
    <button type="button" class="sec" onclick="clearChat()">Clear</button>
  </div>
</header>
<div id="log"></div>
<form id="f"><textarea id="inp" placeholder="Ask OSRT-Ostinato v7 anything... (Enter to send, Shift+Enter for newline)"></textarea><button type="submit">Send</button></form>
<script>
const log=document.getElementById('log'),inp=document.getElementById('inp'),info=document.getElementById('info');
let history=[];
fetch('/health').then(r=>r.json()).then(d=>{info.textContent=`${d.backend.toUpperCase()} · ${d.kv_cache} · ${d.quant_bits?('Q'+d.quant_bits):'BF16'} · kv=${d.kv_quant}`;});
function clearChat(){history=[];log.innerHTML='';}
function renderRaw(el,raw,metaText){
  el.innerHTML='';
  const tm=raw.match(/<\\|think\\|>([\\s\\S]*?)(<\\|\\/think\\|>|$)/);
  let body=raw.replace(/<\\|think\\|>[\\s\\S]*?(<\\|\\/think\\|>|$)/,'').replace(/<\\|answer\\|>/g,'').replace(/<\\|\\/answer\\|>/g,'').replace(/<\\|end_turn\\|>/g,'').trim();
  if(tm && tm[1].trim()){
    const d=document.createElement('details');d.className='think';d.open=!tm[2];
    const s=document.createElement('summary');s.textContent=tm[2]?'Reasoning':'Thinking...';
    const p=document.createElement('div');p.textContent=tm[1].trim();
    d.append(s,p);el.append(d);
  }
  const c=document.createElement('div');c.textContent=body;el.append(c);
  if(metaText){const m=document.createElement('div');m.className='meta';m.textContent=metaText;el.append(m);}
}
inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();document.getElementById('f').requestSubmit();}});
document.getElementById('f').addEventListener('submit',async e=>{
  e.preventDefault();const text=inp.value.trim();if(!text)return;inp.value='';
  history.push({role:'user',content:text});
  const udiv=document.createElement('div');udiv.className='msg user';udiv.textContent=text;log.append(udiv);
  const adiv=document.createElement('div');adiv.className='msg assistant';adiv.textContent='...';log.append(adiv);
  log.scrollTop=log.scrollHeight;
  const t0=performance.now();let thinkTxt='',ansTxt='',chunks=0;
  const resp=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
    model:'osrt-ostinato-v7',messages:history,stream:true,
    temperature:parseFloat(document.getElementById('temp').value||'0'),
    max_tokens:parseInt(document.getElementById('maxtok').value||'512',10),
    num_loops:parseInt(document.getElementById('loops').value||'6',10)
  })});
  const reader=resp.body.getReader(),dec=new TextDecoder();let buf='';
  while(true){
    const {value,done}=await reader.read();if(done)break;
    buf+=dec.decode(value,{stream:true});
    for(const line of buf.split('\\n')){
      if(!line.startsWith('data: '))continue;
      const p=line.slice(6).trim();if(p==='[DONE]')continue;
      try{
        const j=JSON.parse(p);const dl=j.choices?.[0]?.delta||{};
        if(dl.reasoning_content){thinkTxt+=dl.reasoning_content;chunks++;}
        if(dl.content){ansTxt+=dl.content;chunks++;}
        if(dl.tool_calls){ansTxt+='\\n[tool_call] '+JSON.stringify(dl.tool_calls);chunks++;}
        if(dl.reasoning_content||dl.content||dl.tool_calls){
          const combined=(thinkTxt?('<|think|>'+thinkTxt+(ansTxt?'<|/think|>':'')):'')+ansTxt;
          renderRaw(adiv,combined,'');log.scrollTop=log.scrollHeight;
        }
      }catch{}
    }
    buf=buf.slice(buf.lastIndexOf('\\n')+1);
  }
  const dt=(performance.now()-t0)/1000;
  const combined=(thinkTxt?('<|think|>'+thinkTxt+'<|/think|>'):'')+ansTxt;
  renderRaw(adiv,combined,`${chunks} tok · ${(chunks/Math.max(dt,0.01)).toFixed(1)} tok/s · ${dt.toFixed(2)}s`);
  history.push({role:'assistant',content:ansTxt.trim()||thinkTxt.trim()});
});
</script></body></html>"""

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": engine.model_id,
            "backend": engine.backend,
            "kv_cache": "single_latent_kdv",
            "quant_bits": engine.quant_bits,
            "kv_quant": engine.kv_quant or "bf16",
            "max_loops": engine.max_loops,
            "strict_tool_names": eff_strict,
            "max_repeat_tool_calls": eff_max_repeat,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "osrt",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(body: dict[str, Any]):
        messages = body.get("messages") or []
        tools = body.get("tools")
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95))
        stop_raw = body.get("stop")
        stops = [stop_raw] if isinstance(stop_raw, str) else list(stop_raw or [])
        stream = bool(body.get("stream", False))
        extra = body.get("extra_body") or {}
        num_loops = body.get("num_loops") or extra.get("num_loops")
        if num_loops is not None:
            num_loops = int(num_loops)

        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            loop = asyncio.get_running_loop()
            res = await loop.run_in_executor(
                engine._executor,
                lambda: engine.generate(
                    messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stops,
                    num_loops=num_loops,
                ),
            )
            safety_guard = build_safety_guard(messages, tools)
            parsed = parse_osrt_assistant_output(res.text, safety_guard=safety_guard)
            finish_reason = "tool_calls" if parsed["tool_calls"] else res.finish_reason
            msg: dict[str, Any] = {"role": "assistant", "content": parsed["content"]}
            if parsed["reasoning_content"]:
                msg["reasoning_content"] = parsed["reasoning_content"]
            if parsed["tool_calls"]:
                msg["tool_calls"] = parsed["tool_calls"]
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": engine.model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                    },
                    "osrt_stats": {
                        "backend": engine.backend,
                        "kv_cache": "single_latent_kdv",
                        "prefill_tok_s": round(res.prefill_tok_s, 1),
                        "decode_tok_s": round(res.decode_tok_s, 1),
                    },
                }
            )

        prompt_ids = engine.encode_chat(messages, tools=tools)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))

        async def _sse():
            q: asyncio.Queue[str | None] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _worker() -> None:
                stats_box: dict[str, Any] = {}
                gen_ids: list[int] = []
                prev_text = ""
                parser = _OSRTStreamParser(safety_guard=build_safety_guard(messages, tools))
                try:
                    # Emit initial assistant role chunk per OpenAI SSE spec
                    role_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                    loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(role_chunk)}\n\n")
                    for tid in engine.stream_tokens(
                        prompt_ids,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        num_loops=num_loops,
                        stop_on_tool_call=bool(tools),
                        stats_out=stats_box,
                    ):
                        gen_ids.append(tid)
                        cur_text = engine.tokenizer.decode(gen_ids, skip_special_tokens=False)
                        raw_delta = cur_text[len(prev_text) :]
                        prev_text = cur_text
                        if raw_delta:
                            for d_obj in parser.feed(raw_delta, flush=False):
                                chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": engine.model_id,
                                    "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                                }
                                loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(chunk)}\n\n")
                        if stops and any(s in cur_text for s in stops):
                            break
                    for d_obj in parser.feed("", flush=True):
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_id,
                            "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                        }
                        loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(chunk)}\n\n")
                    fin = (
                        "tool_calls"
                        if parser.saw_tool_call
                        else ("length" if len(gen_ids) >= max_tokens else "stop")
                    )
                    final_chunk: dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
                    }
                    if include_usage:
                        final_chunk["usage"] = {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(gen_ids),
                            "total_tokens": len(prompt_ids) + len(gen_ids),
                        }
                    loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(final_chunk)}\n\n")
                    loop.call_soon_threadsafe(q.put_nowait, "data: [DONE]\n\n")
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, None)

            engine._executor.submit(_worker)
            while True:
                item = await q.get()
                if item is None:
                    break
                yield item

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app
