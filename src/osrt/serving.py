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
    encode_with_markers,
    render_chat,
)

_THINK_RE = re.compile(r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL)
_ANSWER_RE = re.compile(r"<\|answer\|>(.*?)<\|/answer\|>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", re.DOTALL)


def parse_osrt_assistant_output(raw_text: str) -> dict[str, Any]:
    """Parse OSRT `<|think|>`, `<|answer|>`, and `<|tool_call|>` blocks into OpenAI fields."""
    text = (raw_text or "").replace(END_TURN, "").strip()
    reasoning_parts = [m.strip() for m in _THINK_RE.findall(text) if m.strip()]
    reasoning = "\n".join(reasoning_parts) if reasoning_parts else None
    no_think = _THINK_RE.sub("", text).strip()

    tool_calls: list[dict[str, Any]] = []
    for raw_tc in _TOOL_CALL_RE.findall(no_think):
        raw_tc = raw_tc.strip()
        try:
            obj = json.loads(raw_tc)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": str(obj["name"]), "arguments": args_str},
                }
            )
    no_tc = _TOOL_CALL_RE.sub("", no_think).strip()

    m_ans = _ANSWER_RE.search(no_tc)
    content = m_ans.group(1).strip() if m_ans else no_tc
    content = content.replace("<|answer|>", "").replace("<|/answer|>", "").strip()
    if tool_calls and not content:
        content = None  # type: ignore[assignment]
    return {
        "content": content,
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
    ) -> None:
        self.ckpt_path = str(ckpt_path)
        self.tokenizer_path = str(tokenizer_path)
        self.backend = detect_best_backend() if backend == "auto" else backend
        self.quant_bits = int(quant_bits) if self.backend == "mlx" else 0
        self.group_size = int(group_size)
        self.kv_quant = kv_quant if kv_quant not in ("", "none", None) else None
        self.max_len = int(max_len)
        self.default_num_loops = default_num_loops
        self.model_id = model_id
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="osrt-gpu")

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        self.stop_ids: set[int] = {
            int(self.tokenizer.eos_token_id),
            int(self.tokenizer.convert_tokens_to_ids(END_TURN)),
        }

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
                )
            self._pt_model = model
            self.max_loops = int(cfg.recursive_loops)

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        rendered = render_chat(
            messages,
            tools=_normalize_openai_tools(tools),
            add_generation_prompt=True,
        )
        return encode_with_markers(self.tokenizer, rendered)

    def stream_tokens(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        num_loops: int | None = None,
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[int]:
        """Thread-safe token stream using single-latent KDV on MLX or CUDA."""
        eff_loops = num_loops or self.default_num_loops
        with self._lock:
            if self.backend == "mlx":
                assert self._mlx_engine is not None
                yield from self._mlx_engine.generate_stream(
                    prompt_ids,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop_ids=self.stop_ids,
                    num_loops=eff_loops,
                    kv_quant=self.kv_quant,
                    stats_out=stats_out,
                )
                return

            # NVIDIA CUDA (StaticLatentCache + Triton Split-K + CUDA graphs) or CPU
            import torch

            assert self._pt_model is not None and self._pt_device is not None
            model = self._pt_model
            dev = self._pt_device
            real_v = int(model.config.real_vocab_size)

            t0 = time.perf_counter()
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            with torch.inference_mode():
                if self._pt_cache is not None and dev.type == "cuda":
                    cache = self._pt_cache
                    cache.reset()
                    out = model(inp, use_cache=True, num_loops=eff_loops)
                    cache.populate_from_latent(out.past_key_values, num_real=len(prompt_ids))
                    logits = out.logits[:, -1, :real_v]
                    use_static = True
                else:
                    out = model(inp, use_cache=True, num_loops=eff_loops)
                    past = out.past_key_values
                    logits = out.logits[:, -1, :real_v]
                    use_static = False

                def _sample_pt(lg: torch.Tensor) -> int:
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

                t_prefill = time.perf_counter() - t0
                t_dec0 = time.perf_counter()
                gen_n = 0
                tok_id = _sample_pt(logits)
                for step_i in range(max_tokens):
                    if tok_id in self.stop_ids:
                        break
                    gen_n += 1
                    yield tok_id
                    if step_i + 1 >= max_tokens:
                        break
                    nxt = torch.tensor([[tok_id]], dtype=torch.long, device=dev)
                    if use_static:
                        out = model(nxt, past_key_values=self._pt_cache, use_cache=False, num_loops=eff_loops)
                        self._pt_cache.advance(1)
                    else:
                        out = model(nxt, past_key_values=past, use_cache=True, num_loops=eff_loops)
                        past = out.past_key_values
                    tok_id = _sample_pt(out.logits[:, -1, :real_v])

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


def create_openai_app(engine: OSRTUnifiedEngine):
    """Build an OpenAI-compatible FastAPI application over `OSRTUnifiedEngine`."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI(title="OSRT-Ostinato Single-Latent OpenAI Server", version="0.7.0")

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
        max_tokens = int(body.get("max_tokens") or 512)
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
            parsed = parse_osrt_assistant_output(res.text)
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

        async def _sse():
            q: asyncio.Queue[str | None] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _worker() -> None:
                stats_box: dict[str, Any] = {}
                gen_ids: list[int] = []
                prev_text = ""
                try:
                    for tid in engine.stream_tokens(
                        prompt_ids,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        num_loops=num_loops,
                        stats_out=stats_box,
                    ):
                        gen_ids.append(tid)
                        cur_text = engine.tokenizer.decode(gen_ids, skip_special_tokens=False)
                        delta = cur_text[len(prev_text) :]
                        prev_text = cur_text
                        if delta:
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": engine.model_id,
                                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                            }
                            loop.call_soon_threadsafe(q.put_nowait, f"data: {json.dumps(chunk)}\n\n")
                        if stops and any(s in cur_text for s in stops):
                            break
                    final_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "length" if len(gen_ids) >= max_tokens else "stop",
                            }
                        ],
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
