"""Local inference server & interactive Chat UI for OSRT-Ostinato v7.

Optimised for Apple Silicon MPS (`bf16` fused StaticKVCache + prepacked MoE
expert stacks + multi-turn prefix KV reuse + pipelined Metal command-buffer
decode) as well as CUDA (`bf16` + `optimize_for_inference`).

Usage:
    PYTHONPATH=src .venv/bin/python scripts/serve_chat.py --port 8000
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import datetime as dt
import json
import math
import operator
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from torch import Tensor
from transformers import AutoTokenizer

from osrt.chat_format import (
    ASSISTANT,
    END_TURN,
    TOOL_CALL,
    TOOL_CALL_END,
    USER,
    encode_with_markers,
    render_chat,
)
from osrt.model import OSRTForCausalLM, _glu_combine, apply_rope
from osrt.presets import OSRT_V7, build_config
from osrt.tokenizer_contract import validate_tokenizer_contract

DEFAULT_HF_REPO = "HallD/OSRT-Ostinato-full-sft-40k"
DEFAULT_CKPT_DIR = Path("./checkpoints/full_sft_40k")
SLIM_FILENAME = "osrt_full_sft_40k_bf16.pt"
FULL_FILENAME = "osrt_final.pt"
UI_HTML_PATH = Path(__file__).with_name("chat_ui.html")

SYSTEM_PRESETS: dict[str, str] = {
    "none": "",
    "concise": (
        "Answer directly and concisely. Avoid filler, redundant bullet points, "
        "or repeating your conclusion."
    ),
    "reasoning": (
        "You are a careful reasoning assistant. Think step by step inside "
        "<|think|>...<|/think|>, then provide a clear, concise final response "
        "inside <|answer|>...<|/answer|>."
    ),
    "coding": (
        "You are an expert software engineer. Write clean, idiomatic, "
        "well-structured code using 4-space indentation for Python, and keep "
        "explanations brief and exact."
    ),
}

DEFAULT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "calculate",
        "description": (
            "Evaluate an exact mathematical expression (supports +, -, *, /, "
            "**, %, sqrt, sin, cos, tan, log, exp, pi, e)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "Mathematical expression, e.g. '(12 * 7) + sqrt(144)'"
                    ),
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_weather",
        "description": "Get current weather conditions for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City and country, e.g. 'London, UK'",
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "default": "celsius",
                },
            },
            "required": ["city"],
        },
    },
    {
        "name": "get_current_time",
        "description": "Return the current UTC date and time in ISO-8601 format.",
        "parameters": {"type": "object", "properties": {}},
    },
]


# ── Safe local demo tool executor ────────────────────────────────────────

_SAFE_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "pi": math.pi,
    "e": math.e,
}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        val = _SAFE_FUNCS[node.id]
        if isinstance(val, (int, float)):
            return float(val)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_math_node(node.operand)))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAFE_FUNCS
        and callable(_SAFE_FUNCS[node.func.id])
    ):
        args = [_eval_math_node(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression node: {ast.dump(node)}")


def execute_demo_tool(name: str, arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"raw": arguments}
    if not isinstance(arguments, dict):
        arguments = {}

    if name == "calculate":
        expr = str(arguments.get("expression", "")).replace("^", "**")
        tree = ast.parse(expr, mode="eval")
        val = _eval_math_node(tree.body)
        res = int(val) if val.is_integer() and abs(val) < 10**15 else round(val, 10)
        return {"expression": expr, "result": res}
    if name == "get_current_time":
        now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {"utc_time": now}
    if name == "get_weather":
        city = str(arguments.get("city", "Unknown"))
        unit = str(arguments.get("unit", "celsius")).lower()
        temp_c = 14
        temp = round(temp_c * 9 / 5 + 32, 1) if unit == "fahrenheit" else temp_c
        return {
            "city": city,
            "temperature": temp,
            "unit": unit,
            "condition": "Partly cloudy",
            "humidity_pct": 68,
            "wind_kph": 16,
        }
    return {
        "status": "simulated_ok",
        "tool": name,
        "received_arguments": arguments,
    }


# ── Optimised Local Inference Engine ─────────────────────────────────────


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _ensure_checkpoint(ckpt_path: str | None, hf_repo: str) -> Path:
    if ckpt_path:
        p = Path(ckpt_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    DEFAULT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    slim = DEFAULT_CKPT_DIR / SLIM_FILENAME
    if slim.exists():
        return slim

    full = DEFAULT_CKPT_DIR / FULL_FILENAME
    if not full.exists():
        from huggingface_hub import hf_hub_download

        print(f"[serve] Downloading {FULL_FILENAME} from {hf_repo}...", flush=True)
        hf_hub_download(
            repo_id=hf_repo,
            filename=FULL_FILENAME,
            local_dir=str(DEFAULT_CKPT_DIR),
        )

    print(f"[serve] Extracting bf16 weights -> {slim}...", flush=True)
    ck = torch.load(full, map_location="cpu", weights_only=False)
    sd = {
        k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
        for k, v in ck["model_state_dict"].items()
    }
    torch.save(
        {
            "step": ck.get("step", 2000),
            "model_shape": ck.get("model_shape"),
            "training_stage": ck.get("training_stage"),
            "model_state_dict": sd,
        },
        slim,
    )
    del ck, sd
    return slim


class LocalOSRTEngine:
    """Single-stream low-latency OSRT inference engine with prefix KV caching."""

    def __init__(
        self,
        ckpt_path: Path,
        tokenizer_path: str = "./tokenizer",
        device_str: str = "auto",
        max_ctx: int = 4096,
    ) -> None:
        self.lock = threading.Lock()
        self.device = _select_device(device_str)
        self.dtype = (
            torch.bfloat16
            if self.device.type in ("cuda", "mps")
            else torch.float32
        )
        self.max_ctx = max_ctx
        self.ckpt_path = ckpt_path

        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path)
        validate_tokenizer_contract(self.tok)
        real = len(self.tok)
        padded = ((real + 127) // 128) * 128

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.step = ck.get("step", 2000)
        shape = ck.get("model_shape") or {}
        legacy_gates = bool(shape.get("router_bias_in_gates", True))

        self.cfg = build_config(
            vocab_size=padded,
            real_vocab_size=real,
            bos_token_id=self.tok.bos_token_id,
            eos_token_id=self.tok.eos_token_id,
            pad_token_id=self.tok.pad_token_id,
            router_bias_in_gates=legacy_gates,
        )
        self.model = OSRTForCausalLM(self.cfg)
        sd = ck.get("model_state_dict", ck)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(
                f"[serve] state_dict warning: missing={missing} "
                f"unexpected={unexpected}",
                flush=True,
            )
        del ck, sd

        self.model = self.model.to(self.device, dtype=self.dtype).eval()
        self.model.optimize_for_inference(
            compile_model=(self.device.type == "cuda"),
            reduce_overhead=False,
        )
        self._fuse_inference_projections()

        self.end_turn_id = int(self.tok.convert_tokens_to_ids(END_TURN))
        self.user_id = int(self.tok.convert_tokens_to_ids(USER))
        self.assistant_id = int(self.tok.convert_tokens_to_ids(ASSISTANT))
        self.eos_id = int(self.tok.eos_token_id)
        self.stop_ids = {self.end_turn_id, self.eos_id, self.user_id}

        # Precompute mask of prose content words (>=4 alpha chars, excluding
        # function/stop words and <|...|> markers). Applied over a 64-token
        # sliding window ONLY outside ```code``` fences & <|tool_call|> spans so
        # prose avoids "survival and survival" / circular echoes while code
        # identifiers (`self`, `cache`, `put`) stay 100% unpenalised.
        stopwords = {
            "the", "and", "for", "are", "but", "not", "you", "all", "can",
            "her", "was", "one", "our", "out", "has", "his", "how", "its",
            "may", "who", "that", "this", "with", "from", "have", "were",
            "been", "they", "their", "them", "what", "when", "where", "which",
            "while", "into", "more", "most", "some", "such", "than", "then",
            "there", "these", "those", "only", "also", "very", "just", "over",
            "both", "each", "other", "about", "after", "before", "between",
            "through", "because", "would", "could", "should",
        }
        content_flags = [0.0] * self.cfg.real_vocab_size
        raw_tokens = self.tok.convert_ids_to_tokens(
            list(range(self.cfg.real_vocab_size))
        )
        for tid, raw_tok in enumerate(raw_tokens):
            if not raw_tok or (raw_tok.startswith("<|") and raw_tok.endswith("|>")):
                continue
            # GPT-2 / SmolLM2 byte-level BPE marks leading space with 'Ġ' (\u0120)
            has_lead_space = raw_tok.startswith("\u0120") or raw_tok.startswith(" ")
            stripped = raw_tok.lstrip("\u0120 ")
            low = stripped.lower()
            if (
                has_lead_space
                and len(stripped) >= 4
                and stripped.isalpha()
                and low not in stopwords
            ):
                content_flags[tid] = 1.0
        self._content_mask = torch.tensor(
            content_flags, device=self.device, dtype=torch.float32
        )
        self._one_f32 = torch.ones(1, device=self.device, dtype=torch.float32)

        self.total_params = sum(p.numel() for p in self.model.parameters())
        max_layers = self.cfg.num_blocks * self.cfg.recursive_loops
        # Single-buffer StaticLatentCache: stores ONLY un-rotated `c_kv`
        # (`kv_dim = 512` per token = 50% less KV VRAM than separate K+V),
        # applying the learned cross-head `v_from_k` transform post-attention
        # in O(1) on every decode token (`S == 1`).
        self.kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim
        self._c_cache = [
            torch.empty(
                1,
                self.max_ctx,
                self.kv_dim,
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(max_layers)
        ]
        self.use_router_bias_at_eval: bool = False  # -0.0066 nat eval improvement
        for blk in self.model.model.blocks:
            blk.moe.bias_enabled = self.use_router_bias_at_eval
        self._cos_all = self.model.model.rope_cos[:, : self.max_ctx].to(self.dtype)
        self._sin_all = self.model.model.rope_sin[:, : self.max_ctx].to(self.dtype)
        self._cached_ids: list[int] = []
        self._cached_loops: int = -1

        self._warmup()
        load_s = time.perf_counter() - t0
        print(
            f"[serve] Ready in {load_s:.1f}s on {self.device} ({self.dtype}) | "
            f"step={self.step} | params={self.total_params:,} | "
            f"cache=static_latent (50% VRAM)",
            flush=True,
        )

    @torch.no_grad()
    def _fuse_inference_projections(self) -> None:
        """Fuse Q+KV_down, shared-expert Gate+Up, post-attn v_from_k, and router."""
        for blk in self.model.model.blocks:
            blk._fused_w_qkv = (
                torch.cat([blk.q_proj.weight, blk.kv_down.weight], dim=0)
                .to(self.device, self.dtype)
                .contiguous()
            )
            blk._w_vk_t = (
                blk.v_from_k.weight.to(self.device, self.dtype)
                .view(blk.kv_heads, blk.head_dim, blk.kv_dim)
                .transpose(1, 2)
                .contiguous()
            )
            blk._b_vk_view = (
                blk.v_from_k.bias.to(self.device, self.dtype).view(
                    1, blk.kv_heads, 1, blk.head_dim
                )
                if blk.v_from_k.bias is not None
                else None
            )
            blk._moe_gate_scalar = F.softplus(blk.moe_gate).to(self.dtype)
            se = blk.moe.shared_expert
            se._fused_w_gu = (
                torch.cat([se.w_gate.weight, se.w_up.weight], dim=0)
                .to(self.device, self.dtype)
                .contiguous()
            )
            moe = blk.moe
            moe._router_w_f32_t = moe.router.weight.float().t().contiguous()

    def _sync_device(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def _warmup(self) -> None:
        dummy = render_chat(
            [{"role": "user", "content": "Hi"}], add_generation_prompt=True
        )
        ids = encode_with_markers(self.tok, dummy)
        for _ in self.stream_generate(ids, max_new_tokens=4, temperature=0.0):
            pass
        self._cached_ids = []
        self._cached_loops = -1
        self._sync_device()

    def reset_cache(self) -> None:
        with self.lock:
            self._cached_ids = []
            self._cached_loops = -1

    def _forward_span(
        self, token_ids: Tensor, start_pos: int, num_loops: int
    ) -> Tensor:
        """Prefill/extend `token_ids` (1, S) into `_k_cache`/`_v_cache` at `start_pos`.

        Returns last-position logits `(real_vocab_size,)` in bf16/fp32.
        """
        mdl = self.model.model
        B, S = token_ids.shape
        end_pos = start_pos + S
        x = mdl.embedding(token_ids)
        cos_span = self._cos_all[:, start_pos:end_pos]
        sin_span = self._sin_all[:, start_pos:end_pos]

        # Explicit additive causal mask whenever S > 1: PyTorch 2.10 MPS SDPA
        # has a broken is_causal=True bf16 kernel (max|err| > 3.0 vs CPU fp32),
        # whereas explicit additive attn_mask matches CPU fp32 to ~1.9e-3.
        attn_mask = None
        if S > 1:
            attn_mask = torch.zeros(
                (S, end_pos), device=self.device, dtype=self.dtype
            )
            future = torch.triu(
                torch.ones((S, S), device=self.device, dtype=torch.bool),
                diagonal=1,
            )
            attn_mask[:, start_pos:].masked_fill_(future, float("-inf"))

        for loop_idx in range(num_loops):
            for b_idx, blk in enumerate(mdl.blocks):
                l_idx = loop_idx * self.cfg.num_blocks + b_idx
                h = blk.norm_attn(x)
                q, c_new = F.linear(h, blk._fused_w_qkv).split(
                    [blk.heads * blk.head_dim, blk.kv_dim], dim=-1
                )
                q = apply_rope(
                    blk.norm_q(q.view(B, S, blk.heads, blk.head_dim)),
                    cos_span,
                    sin_span,
                ).transpose(1, 2)
                self._c_cache[l_idx][:, start_pos:end_pos] = c_new
                c_full = self._c_cache[l_idx][:, :end_pos]
                k_full = apply_rope(
                    blk.norm_k(c_full.view(B, end_pos, blk.kv_heads, blk.head_dim)),
                    self._cos_all[:, :end_pos],
                    self._sin_all[:, :end_pos],
                ).transpose(1, 2)

                if S == 1 and end_pos > 384:
                    q_g = q.view(blk.kv_heads, blk.group_size, blk.head_dim) * (
                        1.0 / math.sqrt(blk.head_dim)
                    )
                    k_bmm = k_full.squeeze(0).transpose(-1, -2)
                    sc = torch.bmm(q_g, k_bmm)
                    pr = (
                        F.softmax(sc.float(), dim=-1)
                        .to(self.dtype)
                        .view(blk.heads, end_pos)
                    )
                    bar_c = (pr @ c_full.squeeze(0)).view(
                        blk.kv_heads, blk.group_size, blk.kv_dim
                    )
                    av = torch.bmm(bar_c, blk._w_vk_t).view(
                        B, blk.kv_heads, blk.group_size, blk.head_dim
                    )
                    if blk._b_vk_view is not None:
                        av = av + blk._b_vk_view
                    x = x + blk.out_proj(av.reshape(B, 1, self.cfg.dim))
                else:
                    v_full = (
                        blk.v_from_k(c_full)
                        .view(B, end_pos, blk.kv_heads, blk.head_dim)
                        .transpose(1, 2)
                    )
                    ao = F.scaled_dot_product_attention(
                        q, k_full, v_full, attn_mask=attn_mask, enable_gqa=True
                    )
                    x = x + blk.out_proj(
                        ao.transpose(1, 2).reshape(B, S, self.cfg.dim)
                    )

                hm = blk.norm_moe(x)
                moe = blk.moe
                se = moe.shared_expert
                sg, su = F.linear(hm, se._fused_w_gu).chunk(2, dim=-1)
                so = se.w_down(
                    _glu_combine(
                        sg,
                        su,
                        clamp=se.clamp,
                        situ=se.situ,
                        b_gate=se.situ_beta_gate,
                        b_up=se.situ_beta_up,
                    )
                )

                if S * moe.top_k <= 32:
                    rin = (
                        hm + moe.loop_embeddings.weight[loop_idx].view(1, 1, -1)
                    ).reshape(S, -1).float()
                    rlogits = rin @ moe._router_w_f32_t
                    aff = torch.sqrt(F.softplus(rlogits))
                    c_aff = (
                        (aff + moe.router_balance_bias[loop_idx].view(1, -1)).clamp_min(
                            0.0
                        )
                        if self.use_router_bias_at_eval
                        else aff
                    )
                    probs = c_aff / c_aff.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                    raw_top, top_idx = probs.topk(moe.top_k, dim=-1)
                    gate_vals = (
                        raw_top if moe.bias_in_gates else aff.gather(-1, top_idx)
                    )
                    top_probs = (
                        gate_vals
                        / gate_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                    ).to(self.dtype)
                    pe = top_idx.reshape(-1)
                    xp = (
                        hm.reshape(S, 1, self.cfg.dim)
                        .expand(S, moe.top_k, self.cfg.dim)
                        .reshape(S * moe.top_k, 1, self.cfg.dim)
                    )
                    e0 = moe.experts[0]
                    p_dt = moe._packed_w_gate_up.dtype
                    gu = torch.bmm(
                        xp.to(p_dt), moe._packed_w_gate_up.index_select(0, pe)
                    )
                    eg, eu = gu.chunk(2, dim=-1)
                    eh = _glu_combine(
                        eg,
                        eu,
                        clamp=e0.clamp,
                        situ=e0.situ,
                        b_gate=e0.situ_beta_gate,
                        b_up=e0.situ_beta_up,
                    )
                    eo = (
                        torch.bmm(
                            eh.to(p_dt), moe._packed_w_down.index_select(0, pe)
                        )
                        .to(self.dtype)
                        .view(S, moe.top_k, self.cfg.dim)
                    )
                    mo = (eo * top_probs.unsqueeze(-1)).sum(dim=1).view(
                        1, S, self.cfg.dim
                    )
                else:
                    _, mo = moe(hm, loop_idx=loop_idx)

                x = x + so + blk._moe_gate_scalar * mo
            if loop_idx < num_loops - 1:
                x = mdl.norm_loop(x)

        last_h = mdl.norm_out(x[:, -1:, :])
        return F.linear(last_h, mdl.embedding.weight)[
            0, 0, : self.cfg.real_vocab_size
        ]

    def _sample_token(
        self,
        logits: Tensor,
        gen_counts: Tensor | None,
        temperature: float,
        min_p: float,
        top_p: float,
        top_k: int,
        frequency_penalty: float,
        banned_ids: list[int] | None = None,
    ) -> Tensor:
        scores = logits.float()
        if frequency_penalty > 1.0 and gen_counts is not None:
            active = (gen_counts > 0.0) & (self._content_mask > 0.5)
            rep_s = torch.where(
                scores > 0.0,
                scores / frequency_penalty,
                scores * frequency_penalty,
            )
            # Mild extra per-occurrence nudge past count >= 2 inside the 64-tok window
            extra = (gen_counts - 1.0).clamp(min=0.0, max=3.0) * 0.6
            scores = torch.where(active, rep_s - extra, scores)
        if banned_ids:
            scores = scores.clone()
            for bid in banned_ids:
                if 0 <= bid < scores.numel():
                    scores[bid] = float("-inf")

        if temperature <= 1e-5:
            return scores.argmax(dim=-1).view(1, 1)

        scores = scores / temperature
        if min_p > 0.0:
            probs = F.softmax(scores, dim=-1)
            p_max = probs.max()
            probs = probs.masked_fill(probs < (min_p * p_max), 0.0)
            probs = probs / probs.sum().clamp_min(1e-12)
            return torch.multinomial(probs, num_samples=1).view(1, 1)

        if top_k > 0:
            k = min(top_k, scores.size(-1))
            topk_vals, _ = torch.topk(scores, k)
            scores = scores.masked_fill(scores < topk_vals[-1], float("-inf"))
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scores, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            mask = (cumprobs - probs) >= top_p
            sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
            scores = torch.empty_like(scores).scatter_(0, sorted_idx, sorted_logits)
        probs = F.softmax(scores, dim=-1)
        return torch.multinomial(probs, num_samples=1).view(1, 1)

    @torch.inference_mode()
    def stream_generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.20,
        min_p: float = 0.10,
        top_p: float = 0.95,
        top_k: int = 50,
        frequency_penalty: float = 1.06,
        num_loops: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        loops = (
            self.cfg.recursive_loops
            if num_loops is None
            else max(1, min(int(num_loops), self.cfg.recursive_loops))
        )
        budget_prompt = max(64, self.max_ctx - max_new_tokens)
        if len(prompt_ids) > budget_prompt:
            prompt_ids = prompt_ids[-budget_prompt:]

        with self.lock:
            t_start = time.perf_counter()

            lcp = 0
            if self._cached_loops == loops and self._cached_ids:
                limit = min(len(self._cached_ids), len(prompt_ids) - 1)
                while lcp < limit and self._cached_ids[lcp] == prompt_ids[lcp]:
                    lcp += 1

            suffix = prompt_ids[lcp:]
            suffix_tensor = torch.tensor(
                [suffix], device=self.device, dtype=torch.long
            )
            logits = self._forward_span(
                suffix_tensor, start_pos=lcp, num_loops=loops
            )

            cur = len(prompt_ids)
            gen_counts = (
                torch.zeros(
                    self.cfg.real_vocab_size,
                    device=self.device,
                    dtype=torch.float32,
                )
                if frequency_penalty > 1.0
                else None
            )

            next_tok = self._sample_token(
                logits,
                gen_counts,
                temperature,
                min_p,
                top_p,
                top_k,
                frequency_penalty,
            )

            first_id = int(next_tok.item())
            t_first = time.perf_counter()
            ttft_ms = (t_first - t_start) * 1000.0

            emitted_ids: list[int] = []
            prev_text = ""

            if first_id in self.stop_ids:
                self._cached_ids = list(prompt_ids)
                self._cached_loops = loops
                yield {
                    "type": "done",
                    "stop_reason": "stop_token",
                    "tokens": 0,
                    "prompt_tokens": len(prompt_ids),
                    "cache_hit_tokens": lcp,
                    "ttft_ms": round(ttft_ms, 1),
                    "tps": 0.0,
                    "num_loops": loops,
                    "text": "",
                }
                return

            emitted_ids.append(first_id)
            cur_text = self.tok.decode(emitted_ids, skip_special_tokens=False)
            delta = cur_text[len(prev_text) :]
            prev_text = cur_text
            yield {
                "type": "delta",
                "delta": delta,
                "tokens": 1,
                "ttft_ms": round(ttft_ms, 1),
                "tps": 0.0,
                "num_loops": loops,
                "cache_hit_tokens": lcp,
            }

            pipe_depth = 3
            pending: list[Tensor] = []
            kv_written_ids: list[int] = list(prompt_ids)
            stop_reason = "max_tokens"
            t_decode_start = time.perf_counter()
            window_len = 64

            remaining = min(max_new_tokens - 1, self.max_ctx - cur - 1)
            step = 0
            while step < remaining:
                if stop_event is not None and stop_event.is_set():
                    stop_reason = "cancelled"
                    break

                # Bypass prose anti-echo penalties inside ```code``` & <|tool_call|>
                in_code_or_tool = (cur_text.count("```") % 2 == 1) or (
                    cur_text.count(TOOL_CALL) > cur_text.count(TOOL_CALL_END)
                )
                eff_freq_pen = 1.0 if in_code_or_tool else frequency_penalty

                if gen_counts is not None and eff_freq_pen > 1.0:
                    gen_counts.zero_()
                    win_ids = emitted_ids[-window_len:]
                    if win_ids:
                        wt = torch.tensor(
                            win_ids, device=self.device, dtype=torch.long
                        )
                        gen_counts.scatter_add_(
                            0,
                            wt,
                            torch.ones(
                                len(win_ids),
                                device=self.device,
                                dtype=torch.float32,
                            ),
                        )

                # Prose: block 2nd verbatim repeat of any 4-gram in last 160 toks.
                # Code/tool: only block 3rd verbatim repeat of an 8-gram.
                gram_n = 8 if in_code_or_tool else 4
                max_hits = 2 if in_code_or_tool else 1
                scan_span = (
                    emitted_ids if in_code_or_tool else emitted_ids[-160:]
                )
                banned_now: list[int] | None = None
                if len(scan_span) >= gram_n:
                    tail_pref = tuple(scan_span[-(gram_n - 1) :])
                    hits: dict[int, int] = {}
                    for gi in range(len(scan_span) - gram_n + 1):
                        if tuple(scan_span[gi : gi + gram_n - 1]) == tail_pref:
                            nxt_t = scan_span[gi + gram_n - 1]
                            hits[nxt_t] = hits.get(nxt_t, 0) + 1
                    banned_now = [t for t, c in hits.items() if c >= max_hits]

                eff_pipe = 1 if banned_now else pipe_depth
                n_batch = min(eff_pipe, remaining - step)
                for b_i in range(n_batch):
                    if gen_counts is not None and eff_freq_pen > 1.0 and b_i > 0:
                        gen_counts.scatter_add_(
                            0, next_tok.view(-1), self._one_f32
                        )
                    logits = self._forward_span(
                        next_tok, start_pos=cur, num_loops=loops
                    )
                    kv_written_ids.append(int(next_tok.item()))
                    cur += 1
                    next_tok = self._sample_token(
                        logits,
                        gen_counts if eff_freq_pen > 1.0 else None,
                        temperature,
                        min_p,
                        top_p,
                        top_k,
                        eff_freq_pen,
                        banned_ids=banned_now if b_i == 0 else None,
                    )
                    pending.append(next_tok)
                    step += 1

                chunk_ids = torch.cat(pending, dim=1)[0].tolist()
                pending.clear()

                hit_stop = False
                for tid in chunk_ids:
                    if tid in self.stop_ids:
                        stop_reason = "stop_token"
                        hit_stop = True
                        break
                    emitted_ids.append(tid)

                cur_text = self.tok.decode(emitted_ids, skip_special_tokens=False)
                if cur_text.endswith("\ufffd") and not hit_stop:
                    safe_text = cur_text[:-1]
                else:
                    safe_text = cur_text

                if len(safe_text) > len(prev_text):
                    delta = safe_text[len(prev_text) :]
                    prev_text = safe_text
                    elapsed = max(time.perf_counter() - t_decode_start, 1e-6)
                    tps = max(len(emitted_ids) - 1, 1) / elapsed
                    yield {
                        "type": "delta",
                        "delta": delta,
                        "tokens": len(emitted_ids),
                        "ttft_ms": round(ttft_ms, 1),
                        "tps": round(tps, 1),
                        "num_loops": loops,
                        "cache_hit_tokens": lcp,
                    }

                if hit_stop:
                    break

            final_text = self.tok.decode(emitted_ids, skip_special_tokens=False)
            if len(final_text) > len(prev_text):
                yield {
                    "type": "delta",
                    "delta": final_text[len(prev_text) :],
                    "tokens": len(emitted_ids),
                    "ttft_ms": round(ttft_ms, 1),
                    "tps": 0.0,
                    "num_loops": loops,
                    "cache_hit_tokens": lcp,
                }

            valid_prefix = list(prompt_ids) + list(emitted_ids)
            n_safe = min(len(kv_written_ids), len(valid_prefix))
            while (
                n_safe > 0
                and kv_written_ids[n_safe - 1] != valid_prefix[n_safe - 1]
            ):
                n_safe -= 1
            self._cached_ids = valid_prefix[:n_safe]
            self._cached_loops = loops

            total_decode_s = max(time.perf_counter() - t_decode_start, 1e-6)
            tps_final = (
                (len(emitted_ids) - 1) / total_decode_s
                if len(emitted_ids) > 1
                else 1000.0 / max(ttft_ms, 1.0)
            )
            yield {
                "type": "done",
                "stop_reason": stop_reason,
                "tokens": len(emitted_ids),
                "prompt_tokens": len(prompt_ids),
                "cache_hit_tokens": lcp,
                "ttft_ms": round(ttft_ms, 1),
                "tps": round(tps_final, 1),
                "num_loops": loops,
                "text": final_text,
            }


# ── Tool-call parser helper (OpenAI API compatibility) ───────────────────

_TC_RE = re.compile(
    re.escape(TOOL_CALL) + r"(.*?)" + re.escape(TOOL_CALL_END), re.S
)


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    for idx, m in enumerate(_TC_RE.finditer(text)):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
            name = str(obj.get("name", "tool"))
            args = obj.get("arguments", {})
        except json.JSONDecodeError:
            name = "tool"
            args = {"raw": raw}
        calls.append(
            {
                "id": f"call_{idx}_{uuid.uuid4().hex[:6]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": (
                        args if isinstance(args, str) else json.dumps(args)
                    ),
                },
            }
        )
    clean_content = _TC_RE.sub("", text).strip()
    return clean_content, calls


def _bridge_tool_results(
    msgs: list[dict[str, Any]], tools: Any
) -> tuple[list[dict[str, Any]], Any]:
    """Fold trailing `tool` results into an in-distribution user synthesis turn.

    In `osrt_full_sft_40k`, `NousResearch/hermes-function-calling-v1` defaulted to
    `func_calling_singleturn` (0 `<|tool_result|>` rows; fixed in `train_config.py`
    to `hf_config='func_calling'`), so `Available tools:` always triggered another
    `<|tool_call|>`. When a tool result has just been returned, folding the call +
    JSON output into the user turn and omitting `tools` lets the instruction-tuned
    weights synthesise a clean natural-language answer from the live tool output.
    """
    if not any(m.get("role") in ("tool", "function", "observation") for m in msgs):
        return msgs, tools

    bridged: list[dict[str, Any]] = []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = str(m.get("role", "")).lower()
        if (
            role == "assistant"
            and i + 1 < len(msgs)
            and str(msgs[i + 1].get("role", "")).lower()
            in ("tool", "function", "observation")
        ):
            _, calls = parse_tool_calls(str(m.get("content") or ""))
            fn_label = calls[0]["function"]["name"] if calls else "tool"
            tool_outs = []
            i += 1
            while i < len(msgs) and str(msgs[i].get("role", "")).lower() in (
                "tool",
                "function",
                "observation",
            ):
                tool_outs.append(str(msgs[i].get("content") or ""))
                i += 1
            joined_out = "\n".join(tool_outs)
            if bridged and bridged[-1].get("role") == "user":
                orig_q = bridged[-1]["content"]
                bridged[-1] = {
                    "role": "user",
                    "content": (
                        f"{orig_q}\n\n"
                        f"[Result from `{fn_label}` tool: {joined_out}]\n"
                        f"Answer the question concisely using this result."
                    ),
                }
            else:
                bridged.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Result from `{fn_label}` tool: {joined_out}]\n"
                            f"Summarise this result clearly."
                        ),
                    }
                )
            continue
        bridged.append(m)
        i += 1

    trailing_is_tool = str(msgs[-1].get("role", "")).lower() in (
        "tool",
        "function",
        "observation",
    )
    return bridged, (None if trailing_is_tool else tools)


async def _stream_from_thread(
    engine: LocalOSRTEngine,
    prompt_ids: list[int],
    stop_ev: threading.Event,
    **gen_kwargs: Any,
):
    """Run synchronous GPU generator on a worker thread without blocking asyncio."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[dict[str, Any] | BaseException | None] = asyncio.Queue()

    def _worker() -> None:
        try:
            for item in engine.stream_generate(
                prompt_ids, stop_event=stop_ev, **gen_kwargs
            ):
                loop.call_soon_threadsafe(q.put_nowait, item)
        except BaseException as exc:  # noqa: BLE001
            loop.call_soon_threadsafe(q.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=_worker, daemon=True).start()
    while True:
        ev = await q.get()
        if ev is None:
            break
        if isinstance(ev, BaseException):
            raise ev
        yield ev


# ── FastAPI App Wiring ───────────────────────────────────────────────────


def build_app(engine: LocalOSRTEngine) -> FastAPI:
    app = FastAPI(title="OSRT-Ostinato Local Chat Server")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return UI_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "device": str(engine.device), "step": engine.step}

    @app.get("/api/info")
    async def api_info() -> dict[str, Any]:
        return {
            "model": "OSRT-Ostinato-v7-full-sft-40k",
            "checkpoint": str(engine.ckpt_path),
            "step": engine.step,
            "device": str(engine.device),
            "dtype": str(engine.dtype).replace("torch.", ""),
            "total_params": engine.total_params,
            "recursive_loops": engine.cfg.recursive_loops,
            "num_blocks": engine.cfg.num_blocks,
            "max_ctx": engine.max_ctx,
            "system_presets": SYSTEM_PRESETS,
            "default_tools": DEFAULT_TOOLS,
        }

    @app.post("/api/reset_cache")
    def api_reset_cache() -> dict[str, str]:
        engine.reset_cache()
        return {"status": "cleared"}

    @app.post("/api/exec_tool")
    async def api_exec_tool(req: Request) -> JSONResponse:
        body = await req.json()
        name = str(body.get("name", ""))
        args = body.get("arguments", {})
        try:
            res = execute_demo_tool(name, args)
        except Exception as exc:  # noqa: BLE001
            res = {"error": str(exc)}
        return JSONResponse(res)

    @app.post("/api/chat")
    async def api_chat(req: Request) -> StreamingResponse:
        body = await req.json()
        raw_msgs = list(body.get("messages") or [])
        sys_prompt = str(body.get("system") or "").strip()
        tools = body.get("tools")

        msgs: list[dict[str, Any]] = []
        if sys_prompt and (not raw_msgs or raw_msgs[0].get("role") != "system"):
            msgs.append({"role": "system", "content": sys_prompt})
        msgs.extend(raw_msgs)
        msgs, eff_tools = _bridge_tool_results(msgs, tools)

        rendered = render_chat(msgs, tools=eff_tools, add_generation_prompt=True)
        if not rendered:
            raise HTTPException(
                status_code=400, detail="Invalid chat message sequence."
            )

        prompt_ids = encode_with_markers(engine.tok, rendered)
        max_new = int(body.get("max_new_tokens", 1024))
        temp = float(body.get("temperature", 0.20))
        min_p = float(body.get("min_p", 0.10))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 50))
        freq_pen = float(body.get("frequency_penalty", 1.06))
        num_loops = body.get("num_loops")

        stop_ev = threading.Event()

        async def event_gen():
            prompt_ev = {"type": "prompt", "rendered_prompt": rendered}
            yield f"data: {json.dumps(prompt_ev)}\n\n"
            try:
                async for ev in _stream_from_thread(
                    engine,
                    prompt_ids,
                    stop_ev,
                    max_new_tokens=max_new,
                    temperature=temp,
                    min_p=min_p,
                    top_p=top_p,
                    top_k=top_k,
                    frequency_penalty=freq_pen,
                    num_loops=num_loops,
                ):
                    if await req.is_disconnected():
                        stop_ev.set()
                        break
                    yield f"data: {json.dumps(ev)}\n\n"
            finally:
                stop_ev.set()

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v1/models")
    async def openai_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": "osrt-ostinato-v7-full-sft-40k",
                    "object": "model",
                    "owned_by": "local",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def openai_chat(req: Request) -> Any:
        body = await req.json()
        raw_msgs = list(body.get("messages") or [])
        msgs, tools = _bridge_tool_results(raw_msgs, body.get("tools"))
        rendered = render_chat(msgs, tools=tools, add_generation_prompt=True)
        if not rendered:
            raise HTTPException(
                status_code=400,
                detail="Messages failed OSRT chat contract.",
            )
        prompt_ids = encode_with_markers(engine.tok, rendered)

        max_new = int(body.get("max_tokens") or body.get("max_new_tokens") or 1024)
        temp = float(body.get("temperature", 0.20))
        min_p = float(body.get("min_p", 0.10))
        top_p = float(body.get("top_p", 0.95))
        freq_pen = float(body.get("frequency_penalty", 1.06))
        num_loops = body.get("num_loops")
        stream = bool(body.get("stream", False))
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        model_id = body.get("model", "osrt-ostinato-v7-full-sft-40k")

        if stream:
            stop_ev = threading.Event()

            async def sse():
                try:
                    async for ev in _stream_from_thread(
                        engine,
                        prompt_ids,
                        stop_ev,
                        max_new_tokens=max_new,
                        temperature=temp,
                        min_p=min_p,
                        top_p=top_p,
                        frequency_penalty=freq_pen,
                        num_loops=num_loops,
                    ):
                        if await req.is_disconnected():
                            stop_ev.set()
                            break
                        if ev["type"] == "delta":
                            chunk = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": ev["delta"]},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        elif ev["type"] == "done":
                            end_chunk = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(end_chunk)}\n\n"
                            yield "data: [DONE]\n\n"
                finally:
                    stop_ev.set()

            return StreamingResponse(sse(), media_type="text/event-stream")

        stop_ev = threading.Event()
        final_ev: dict[str, Any] = {}
        async for ev in _stream_from_thread(
            engine,
            prompt_ids,
            stop_ev,
            max_new_tokens=max_new,
            temperature=temp,
            min_p=min_p,
            top_p=top_p,
            frequency_penalty=freq_pen,
            num_loops=num_loops,
        ):
            if ev["type"] == "done":
                final_ev = ev

        raw_text = final_ev.get("text", "")
        clean_content, tcalls = parse_tool_calls(raw_text)
        msg_obj: dict[str, Any] = {
            "role": "assistant",
            "content": clean_content or None,
        }
        if tcalls:
            msg_obj["tool_calls"] = tcalls
        prompt_toks = final_ev.get("prompt_tokens", len(prompt_ids))
        comp_toks = final_ev.get("tokens", 0)
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": "tool_calls" if tcalls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve OSRT-Ostinato locally.")
    parser.add_argument("--ckpt", default=None, help="Path to local .pt checkpoint")
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="HF repo fallback")
    parser.add_argument("--tokenizer", default="./tokenizer", help="Tokenizer dir")
    parser.add_argument(
        "--device", default="auto", choices=["auto", "mps", "cuda", "cpu"]
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-ctx", type=int, default=4096)
    args = parser.parse_args()

    assert OSRT_V7["real_vocab_size"] > 0
    ckpt_path = _ensure_checkpoint(args.ckpt, args.hf_repo)
    engine = LocalOSRTEngine(
        ckpt_path=ckpt_path,
        tokenizer_path=args.tokenizer,
        device_str=args.device,
        max_ctx=args.max_ctx,
    )
    app = build_app(engine)
    url = f"http://{args.host}:{args.port}"
    print(f"\n  OSRT-Ostinato Chat Studio -> {url}\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
