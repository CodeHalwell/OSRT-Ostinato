"""The OSRT chat contract: one renderer, one Jinja template, one encoder.

Three things used to disagree about what a chat looks like in pretraining:
the shipped tokenizer had no `chat_template` (so `_extract_text` fell back to
`role: content` text with a stray EOS), the `format=` formatters emitted
`<|user|>q<|assistant|>a` without `<|end_turn|>`, and `instruction/output`
rows rendered with no markers at all. `<|system|>` and `<|end_turn|>` never
appeared in pretraining. Everything now goes through `render_chat`, and
`CHAT_TEMPLATE` is the byte-identical Jinja form for inference-time
`apply_chat_template`.

The canonical form has NO newlines between markers — every marker is a single
token, so a newline would be an extra token the model has to learn to emit
and would make `<|end_turn|>` detection depend on whitespace:

    <|system|>{system}<|user|>{q1}<|assistant|>{a1}<|end_turn|><|user|>{q2}...

Content is stripped of surrounding whitespace (Jinja `| trim` == `str.strip`).
"""

from __future__ import annotations

import json
import re

from osrt.tokenizer_contract import (
    OSTINATO_RESERVED_MARKER_ALIASES,
    OSTINATO_SPECIAL_TOKENS,
)

OSRT_MARKERS: tuple[str, ...] = OSTINATO_SPECIAL_TOKENS
_ENCODABLE_MARKERS: tuple[str, ...] = (
    *OSRT_MARKERS,
    *tuple(OSTINATO_RESERVED_MARKER_ALIASES.keys()),
)

SYSTEM = "<|system|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END_TURN = "<|end_turn|>"
TOOL_CALL = "<|tool_call|>"
TOOL_CALL_END = "<|/tool_call|>"
TOOL_RESULT = "<|tool_result|>"
TOOL_RESULT_END = "<|/tool_result|>"
IMAGE = "<|image|>"
UNTRUSTED = "<|untrusted|>"
UNTRUSTED_END = "<|/untrusted|>"
PLAN = "<|plan|>"
PLAN_END = "<|/plan|>"
CONFESSION = "<|confession|>"
CONFESSION_END = "<|/confession|>"

# Role spellings seen across the mix: ShareGPT (`human`/`gpt`), Gemini-style
# (`model`), OpenAI/Hermes tool roles (`tool`/`function`/`observation`), and
# the plain OpenAI names. Anything else is not part of the contract -> the row
# is unusable and renders as "".
_ROLE_ALIASES: dict[str, str] = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "model": "assistant",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}

# Jinja twin of `render_chat` for transformers' apply_chat_template. It applies
# the same normalisation and validation as the Python renderer — role aliases
# (human -> user, gpt/model -> assistant, function/observation -> tool,
# case-insensitive), content trimmed, optional `tools` schema block in
# <|system|>, assistant `tool_calls` rendered as <|tool_call|>...<|/tool_call|>,
# tool turns rendered as <|tool_result|>...<|/tool_result|>, no whitespace
# between markers, a trailing user/tool turn dropped unless
# add_generation_prompt, and "" for blank/non-string content (unless an
# assistant turn carries valid tool_calls), a system message anywhere but
# first, or a row with no adjacent user->assistant pair (with
# add_generation_prompt: no turns at all). The ONE deliberate difference: a
# role outside system/user/assistant/tool (or a missing role) raises here,
# where a caller is building a prompt and an error beats an empty string,
# while `render_chat` returns "" so the data stream skips the row.
CHAT_TEMPLATE: str = "".join([
    "{%- set ns = namespace(ok=true, turns=[], system=none, "
    "pair=false, render=false) -%}",
    "{%- for m in messages -%}",
    "{%- set r = m['role'] if m['role'] is string else '' -%}",
    "{%- set r = r | trim | lower -%}",
    "{%- if r == 'human' -%}{%- set r = 'user' -%}",
    "{%- elif r == 'gpt' or r == 'model' -%}{%- set r = 'assistant' -%}",
    "{%- elif r == 'function' or r == 'observation' -%}{%- set r = 'tool' -%}",
    "{%- endif -%}",
    "{%- if r not in ['system', 'user', 'assistant', 'tool'] -%}",
    "{{ raise_exception('OSRT chat template: unsupported role ' ~ m['role']) }}",
    "{%- endif -%}",
    "{%- set c = m['content'] if m['content'] is string else none -%}",
    "{%- set ct = (c | trim) if c is string else '' -%}",
    "{%- set tc_list = m['tool_calls'] if (r == 'assistant' and "
    "m['tool_calls'] is defined and m['tool_calls'] is iterable and "
    "m['tool_calls'] is not string and m['tool_calls'] is not mapping) "
    "else none -%}",
    "{%- set tns = namespace(buf='', valid=true, count=0) -%}",
    "{%- if tc_list is not none -%}",
    "{%- for tc in tc_list -%}",
    "{%- if tc is mapping -%}",
    "{%- set fn = tc['function'] if ('function' in tc and "
    "tc['function'] is mapping) else tc -%}",
    "{%- if 'name' in fn and fn['name'] is string and (fn['name'] | trim) != '' -%}",
    "{%- set args = fn['arguments'] if 'arguments' in fn else {} -%}",
    "{%- set payload = {'name': (fn['name'] | trim), 'arguments': args} -%}",
    "{%- set tns.buf = tns.buf ~ '<|tool_call|>' ~ (payload | tojson) ~ "
    "'<|/tool_call|>' -%}",
    "{%- set tns.count = tns.count + 1 -%}",
    "{%- else -%}{%- set tns.valid = false -%}{%- endif -%}",
    "{%- else -%}{%- set tns.valid = false -%}{%- endif -%}",
    "{%- endfor -%}",
    "{%- endif -%}",
    "{%- if not tns.valid -%}{%- set ns.ok = false -%}{%- endif -%}",
    "{%- if r == 'assistant' and tns.count > 0 -%}",
    "{%- if m['content'] is defined and m['content'] is not none and "
    "m['content'] is not string -%}{%- set ns.ok = false -%}{%- endif -%}",
    "{%- set body = (ct ~ tns.buf) if ct != '' else tns.buf -%}",
    "{%- else -%}",
    "{%- if c is none or ct == '' -%}{%- set ns.ok = false -%}{%- endif -%}",
    "{%- set body = ct -%}",
    "{%- endif -%}",
    "{%- if r == 'system' and not loop.first -%}{%- set ns.ok = false -%}{%- endif -%}",
    "{%- set ns.turns = ns.turns + [[r, body]] -%}",
    "{%- endfor -%}",
    "{%- if ns.turns and ns.turns[0][0] == 'system' -%}",
    "{%- set ns.system = ns.turns[0][1] -%}",
    "{%- set ns.turns = ns.turns[1:] -%}",
    "{%- endif -%}",
    "{%- if tools is defined and tools is not none -%}",
    "{%- if tools is string and (tools | trim) != '' -%}",
    "{%- set tblock = 'Available tools:\\n' ~ (tools | trim) -%}",
    "{%- set ns.system = (ns.system ~ '\\n' ~ tblock) if ns.system is not none "
    "else tblock -%}",
    "{%- elif tools is iterable and tools is not string and "
    "tools is not mapping and (tools | length) > 0 -%}",
    "{%- set tblock = 'Available tools:\\n' ~ (tools | tojson) -%}",
    "{%- set ns.system = (ns.system ~ '\\n' ~ tblock) if ns.system is not none "
    "else tblock -%}",
    "{%- endif -%}",
    "{%- endif -%}",
    "{%- if not add_generation_prompt and ns.turns and "
    "ns.turns[-1][0] in ['user', 'tool'] -%}",
    "{%- set ns.turns = ns.turns[:-1] -%}",
    "{%- endif -%}",
    "{%- for i in range(ns.turns | length - 1) -%}",
    "{%- if ns.turns[i][0] == 'user' and ns.turns[i + 1][0] == 'assistant' -%}",
    "{%- set ns.pair = true -%}",
    "{%- endif -%}",
    "{%- endfor -%}",
    "{%- if add_generation_prompt -%}",
    "{%- set ns.render = ns.ok and (ns.turns | length) > 0 -%}",
    "{%- else -%}",
    "{%- set ns.render = ns.ok and ns.pair -%}",
    "{%- endif -%}",
    "{%- if ns.render -%}",
    "{%- if ns.system is not none -%}<|system|>{{ ns.system }}{%- endif -%}",
    "{%- for t in ns.turns -%}",
    "{%- if t[0] == 'user' -%}<|user|>{{ t[1] }}",
    "{%- elif t[0] == 'tool' -%}<|tool_result|>{{ t[1] }}<|/tool_result|>",
    "{%- else -%}<|assistant|>{{ t[1] }}<|end_turn|>",
    "{%- endif -%}",
    "{%- endfor -%}",
    "{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}",
    "{%- endif -%}",
])


def _format_tool_calls(tool_calls: object) -> str | None:
    """Serialize assistant `tool_calls` into `<|tool_call|>...<|/tool_call|>`.

    Accepts OpenAI (`{"type": "function", "function": {"name": ..., "arguments": ...}}`)
    and flat (`{"name": ..., "arguments": ...}`) shapes. Returns "" when
    `tool_calls` is None/empty, or None when malformed.
    """
    if tool_calls is None:
        return ""
    if not isinstance(tool_calls, (list, tuple)):
        return None
    parts: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            return None
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        args = fn.get("arguments", {})
        payload = {"name": name.strip(), "arguments": args}
        dumped = json.dumps(payload, ensure_ascii=False)
        parts.append(f"{TOOL_CALL}{dumped}{TOOL_CALL_END}")
    return "".join(parts)


def _normalise(messages: object) -> list[tuple[str, str]] | None:
    """(role, content) turns, or None when any message makes the row unusable."""
    if not isinstance(messages, (list, tuple)):
        return None
    turns: list[tuple[str, str]] = []
    for m in messages:
        if not isinstance(m, dict):
            return None
        raw_role = m.get("role")
        role = _ROLE_ALIASES.get(raw_role.strip().lower()) if isinstance(
            raw_role, str) else None
        if role is None:
            return None
        raw_content = m.get("content")
        tc_str = ""
        if role == "assistant" and "tool_calls" in m and m["tool_calls"] is not None:
            formatted = _format_tool_calls(m["tool_calls"])
            if formatted is None:
                return None
            tc_str = formatted
        if role == "assistant" and tc_str:
            if raw_content is not None and not isinstance(raw_content, str):
                return None
            ct = raw_content.strip() if isinstance(raw_content, str) else ""
            body = f"{ct}{tc_str}" if ct else tc_str
        else:
            if not isinstance(raw_content, str):
                return None
            body = raw_content.strip()
            if not body:
                return None
        turns.append((role, body))
    return turns


def render_chat(
    messages: list[dict],
    *,
    tools: list[dict] | str | None = None,
    add_generation_prompt: bool = False,
) -> str:
    """Render a `messages` list into the canonical OSRT chat string.

    * optional leading `<|system|>{content}` (a system message anywhere else
      is unsupported -> ""); optional `tools` schema list/string is appended to
      `<|system|>` (or creates one);
    * user -> `<|user|>{content}`,
      assistant -> `<|assistant|>{content}<|end_turn|>` (with optional
      `<|tool_call|>{"name": ..., "arguments": ...}<|/tool_call|>` blocks),
      tool -> `<|tool_result|>{content}<|/tool_result|>`;
    * role aliases: human -> user, gpt/model -> assistant,
      function/observation -> tool;
    * a trailing user/tool turn with no reply is dropped, unless
      `add_generation_prompt`, in which case the string ends with `<|assistant|>`;
    * "" for rows with no complete user->assistant pair (the stream skips
      them), non-string or blank content (except assistant turns carrying valid
      `tool_calls`), non-dict messages, or unsupported roles.
    """
    turns = _normalise(messages)
    if turns is None:
        return ""
    system: str | None = None
    if turns and turns[0][0] == "system":
        system = turns[0][1]
        turns = turns[1:]
    if any(role == "system" for role, _ in turns):
        return ""
    if tools is not None:
        if isinstance(tools, str) and tools.strip():
            tblock = f"Available tools:\n{tools.strip()}"
            system = f"{system}\n{tblock}" if system is not None else tblock
        elif isinstance(tools, (list, tuple)) and len(tools) > 0:
            tblock = f"Available tools:\n{json.dumps(list(tools), ensure_ascii=False)}"
            system = f"{system}\n{tblock}" if system is not None else tblock
    if not add_generation_prompt and turns and turns[-1][0] in ("user", "tool"):
        turns = turns[:-1]
    if not add_generation_prompt:
        has_pair = any(
            turns[i][0] == "user" and turns[i + 1][0] == "assistant"
            for i in range(len(turns) - 1)
        )
        if not has_pair:
            return ""
    elif not turns:
        return ""
    parts: list[str] = []
    if system is not None:
        parts.append(f"{SYSTEM}{system}")
    for role, content in turns:
        if role == "user":
            parts.append(f"{USER}{content}")
        elif role == "tool":
            parts.append(f"{TOOL_RESULT}{content}{TOOL_RESULT_END}")
        else:
            parts.append(f"{ASSISTANT}{content}{END_TURN}")
    if add_generation_prompt:
        parts.append(ASSISTANT)
    return "".join(parts)


# Longest first so no marker can shadow another (none is a prefix of another
# today, but the sort makes that a non-assumption).
_MARKER_RE = re.compile(
    "|".join(re.escape(m) for m in sorted(_ENCODABLE_MARKERS, key=len, reverse=True))
)

# Role-scoped content marker whitelists for `encode_chat_messages`:
# structural turn/EOS markers (`<|system|>`, `<|user|>`, `<|assistant|>`,
# `<|end_turn|>`, `<|tool_result|>`, `<|/tool_result|>`, `<|end_of_text|>`,
# `<|begin_of_text|>`) are NEVER parsed from raw message bodies — only emitted
# by role framing or the stream packer. This prevents literal markers inside
# code/tool outputs from turning on assistant loss or splitting packed docs.
_USER_CONTENT_MARKERS: tuple[str, ...] = (
    IMAGE, "<|audio|>", UNTRUSTED, UNTRUSTED_END,
)
_ASSISTANT_CONTENT_MARKERS: tuple[str, ...] = (
    "<|think|>", "<|/think|>", "<|answer|>", "<|/answer|>",
    TOOL_CALL, TOOL_CALL_END, PLAN, PLAN_END, CONFESSION, CONFESSION_END,
)
_USER_CONTENT_RE = re.compile(
    "|".join(re.escape(m) for m in sorted(_USER_CONTENT_MARKERS, key=len, reverse=True))
)
_ASSISTANT_CONTENT_RE = re.compile(
    "|".join(
        re.escape(m) for m in sorted(_ASSISTANT_CONTENT_MARKERS, key=len, reverse=True)
    )
)


def _encode_with_re(tok, text: str, pattern: re.Pattern[str]) -> list[int]:
    if "<|" not in text:
        return _encode_plain(tok, text)
    ids: list[int] = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            ids.extend(_encode_plain(tok, text[pos:m.start()]))
        ids.append(_marker_id(tok, m.group(0)))
        pos = m.end()
    if pos < len(text):
        ids.extend(_encode_plain(tok, text[pos:]))
    return ids


def encode_chat_messages(
    tok,
    messages: list[dict],
    *,
    tools: list[dict] | str | None = None,
    add_generation_prompt: bool = False,
) -> list[int]:
    """Encode normalised chat `messages` directly to token IDs with role-safe
    framing so literal turn/EOS strings inside message content stay plain text.

    Returns [] for invalid rows (matching `render_chat(...) == ""`).
    """
    turns = _normalise(messages)
    if turns is None:
        return []
    system: str | None = None
    if turns and turns[0][0] == "system":
        system = turns[0][1]
        turns = turns[1:]
    if any(role == "system" for role, _ in turns):
        return []
    if tools is not None:
        if isinstance(tools, str) and tools.strip():
            tblock = f"Available tools:\n{tools.strip()}"
            system = f"{system}\n{tblock}" if system is not None else tblock
        elif isinstance(tools, (list, tuple)) and len(tools) > 0:
            tblock = (
                f"Available tools:\n{json.dumps(list(tools), ensure_ascii=False)}"
            )
            system = f"{system}\n{tblock}" if system is not None else tblock
    if not add_generation_prompt and turns and turns[-1][0] in ("user", "tool"):
        turns = turns[:-1]
    if not add_generation_prompt:
        has_pair = any(
            turns[i][0] == "user" and turns[i + 1][0] == "assistant"
            for i in range(len(turns) - 1)
        )
        if not has_pair:
            return []
    elif not turns:
        return []

    ids: list[int] = []
    if system is not None:
        ids.append(_marker_id(tok, SYSTEM))
        ids.extend(_encode_with_re(tok, system, _USER_CONTENT_RE))
    for role, content in turns:
        if role == "user":
            ids.append(_marker_id(tok, USER))
            ids.extend(_encode_with_re(tok, content, _USER_CONTENT_RE))
        elif role == "tool":
            ids.append(_marker_id(tok, TOOL_RESULT))
            ids.extend(_encode_with_re(tok, content, _USER_CONTENT_RE))
            ids.append(_marker_id(tok, TOOL_RESULT_END))
        else:
            ids.append(_marker_id(tok, ASSISTANT))
            ids.extend(_encode_with_re(tok, content, _ASSISTANT_CONTENT_RE))
            ids.append(_marker_id(tok, END_TURN))
    if add_generation_prompt:
        ids.append(_marker_id(tok, ASSISTANT))
    return ids


def _marker_id(tok, marker: str) -> int:
    tid = tok.convert_tokens_to_ids(marker)
    is_unk = tid is None or tid == tok.unk_token_id
    if is_unk and marker in OSTINATO_RESERVED_MARKER_ALIASES:
        tid = tok.convert_tokens_to_ids(OSTINATO_RESERVED_MARKER_ALIASES[marker])
    if tid is None or (tid == tok.unk_token_id and marker != "<|unknown|>"):
        raise ValueError(
            f"tokenizer {getattr(tok, 'name_or_path', tok)!r} has no single id "
            f"for OSRT marker {marker!r}; it does not satisfy the tokenizer contract"
        )
    return int(tid)


def _encode_plain(tok, segment: str) -> list[int]:
    # split_special_tokens=True: SmolLM2's legacy control strings
    # (`<|endoftext|>` etc. — still `special` in tokenizer.json) become
    # ordinary text instead of collapsing to ids 0-16 when they occur in raw
    # web/code text.
    return tok.encode(segment, add_special_tokens=False, split_special_tokens=True)


def encode_with_markers(tok, text: str) -> list[int]:
    """Encode `text` so OSRT markers are single ids and nothing else is special.

    The text is split on the 32 OSRT marker strings; each plain segment is
    BPE-encoded with `split_special_tokens=True` and each marker contributes
    exactly its id. Plain text (no `<|`) is a single encode call and equals
    `tok.encode(text, add_special_tokens=False)`.
    """
    if "<|" not in text:
        return _encode_plain(tok, text)
    ids: list[int] = []
    pos = 0
    for m in _MARKER_RE.finditer(text):
        if m.start() > pos:
            ids.extend(_encode_plain(tok, text[pos:m.start()]))
        ids.append(_marker_id(tok, m.group(0)))
        pos = m.end()
    if pos < len(text):
        ids.extend(_encode_plain(tok, text[pos:]))
    return ids
