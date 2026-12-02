"""SFT data: the pretraining token stream plus a loss mask on assistant turns.

Everything about streaming, retrying, weighting and packing is `TokenStream`
(`osrt.data`); SFT adds two things on top:

1. `format="sft"` — any chat-shaped row (messages / conversations /
   instruction+output / input+output / problem+generated_solution) rendered
   with `render_chat`, with Python indentation normalised in the ASSISTANT
   text first (the trunk emits tab-indented bodies under space-indented
   signatures; see roadmap §20.5).
2. `SFTStream` — the same packed windows as `TokenStream`, but `labels` are
   -100 everywhere except inside assistant spans, i.e. the tokens AFTER an
   `<|assistant|>` marker up to and including the following `<|end_turn|>`.
   Spans that cross a window boundary are carried over, so a long answer is
   trained in full across windows.

Labels stay ALIGNED with input_ids (the model shifts internally, like the
pretraining loader): labels[j] is the target that position j-1 predicts.
"""

from __future__ import annotations

import json
import re

import torch
from torch import Tensor

from osrt.chat_format import (
    ASSISTANT,
    END_TURN,
    TOOL_CALL,
    TOOL_CALL_END,
    render_chat,
)
from osrt.data import (
    FORMAT_FN_PRETRAIN,
    TokenStream,
    _load_tokenizer,
    _rewrite_reasoning_tags,
)

IGNORE_INDEX = -100

_FENCE_RE = re.compile(r"```(?P<lang>[^\n`]*)\n(?P<body>.*?)```", re.S)
_PY_LINE_START = re.compile(r"^(?:def |class |import |from \S+ import )", re.M)
_HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_HERMES_TOOL_RESP_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def _tabs_to_spaces(code: str) -> str:
    """Leading tabs -> 4 spaces, line by line; nothing else is touched."""
    out = []
    for line in code.split("\n"):
        n = len(line) - len(line.lstrip("\t"))
        out.append("    " * n + line[n:] if n else line)
    return "\n".join(out)


def normalise_python_indent(text: str) -> str:
    """Normalise leading tabs to 4 spaces in Python code inside `text`.

    Applied to assistant turns only. Python is found as a ```python / ```py
    fence, or — when the turn has no fence at all — as plain text that starts
    lines with def/class/import (OpenCodeInstruct answers are raw code). Other
    languages are left alone: Go and Makefiles are tab-indented on purpose.
    """
    if "\t" not in text:
        return text
    if "```" in text:
        def _fix(m: re.Match) -> str:
            lang = m.group("lang").strip().lower()
            if lang in ("python", "py", "python3"):
                return f"```{m.group('lang')}\n{_tabs_to_spaces(m.group('body'))}```"
            return m.group(0)
        return _FENCE_RE.sub(_fix, text)
    if _PY_LINE_START.search(text):
        return _tabs_to_spaces(text)
    return text


def _normalise_hermes_xml(role: str, content: str) -> tuple[str, str]:
    """Convert Hermes `<tool_call>` / `<tool_response>` XML into OSRT markers."""
    r = role.strip().lower()
    if r in ("assistant", "gpt", "model") and "<tool_call>" in content:
        def _sub_call(m: re.Match) -> str:
            raw = m.group(1).strip()
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict) and "name" in obj:
                    payload = {
                        "name": str(obj["name"]).strip(),
                        "arguments": obj.get("arguments", {}),
                    }
                    dumped = json.dumps(payload, ensure_ascii=False)
                    return f"{TOOL_CALL}{dumped}{TOOL_CALL_END}"
            except (json.JSONDecodeError, TypeError):
                pass
            return f"{TOOL_CALL}{raw}{TOOL_CALL_END}"
        content = _HERMES_TOOL_CALL_RE.sub(_sub_call, content)
    is_resp_role = r in ("user", "human", "tool", "function", "observation")
    if is_resp_role and "<tool_response>" in content:
        matches = _HERMES_TOOL_RESP_RE.findall(content)
        stripped_outside = _HERMES_TOOL_RESP_RE.sub("", content).strip()
        if matches and not stripped_outside:
            return "tool", "\n".join(m.strip() for m in matches if m.strip())
    return role, content


def _parse_json_maybe(val: object) -> object:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def _as_messages(example: dict) -> tuple[list[dict], list[dict] | str | None] | None:
    """Row of any supported layout -> (messages, optional tools), or None."""
    top_tools = _parse_json_maybe(example.get("tools")) if "tools" in example else None
    if not isinstance(top_tools, (list, str)):
        top_tools = None

    for key in ("messages", "conversations"):
        if key in example and isinstance(example[key], list):
            msgs = []
            for idx, m in enumerate(example[key]):
                if not isinstance(m, dict):
                    return None
                role = m.get("role", m.get("from"))
                content = m.get("content", m.get("value"))
                if (
                    idx == 0
                    and isinstance(role, str)
                    and role.strip().lower() == "system"
                    and (
                        content is None
                        or (isinstance(content, str) and not content.strip())
                    )
                ):
                    continue
                rc = m.get("reasoning_content")
                if (
                    isinstance(role, str)
                    and role.strip().lower() in ("assistant", "gpt", "model")
                    and isinstance(rc, str)
                    and rc.strip()
                    and isinstance(content, str)
                    and content.strip()
                    and "<|think|>" not in content
                ):
                    rc_clean = _rewrite_reasoning_tags(rc.strip())
                    ans_clean = _rewrite_reasoning_tags(content.strip())
                    content = (
                        f"<|think|>{rc_clean}<|/think|>"
                        f"<|answer|>{ans_clean}<|/answer|>"
                    )
                elif isinstance(content, str):
                    content = _rewrite_reasoning_tags(content)
                if isinstance(role, str) and isinstance(content, str):
                    role, content = _normalise_hermes_xml(role, content)
                entry: dict = {"role": role, "content": content}
                if "tool_calls" in m and m["tool_calls"] is not None:
                    raw_tcs = _parse_json_maybe(m["tool_calls"])
                    if isinstance(raw_tcs, list):
                        norm_tcs = []
                        for tc in raw_tcs:
                            if not isinstance(tc, dict):
                                norm_tcs.append(tc)
                                continue
                            tc_copy = dict(tc)
                            if isinstance(tc_copy.get("function"), dict):
                                fn_copy = dict(tc_copy["function"])
                                if isinstance(fn_copy.get("arguments"), str):
                                    fn_copy["arguments"] = _parse_json_maybe(
                                        fn_copy["arguments"],
                                    )
                                tc_copy["function"] = fn_copy
                            elif isinstance(tc_copy.get("arguments"), str):
                                tc_copy["arguments"] = _parse_json_maybe(
                                    tc_copy["arguments"],
                                )
                            norm_tcs.append(tc_copy)
                        entry["tool_calls"] = norm_tcs
                    else:
                        entry["tool_calls"] = raw_tcs
                msgs.append(entry)
            return msgs, top_tools

    # Salesforce xLAM function-calling schema: {query, tools, answers}
    if "query" in example and "answers" in example:
        query = example["query"]
        answers = _parse_json_maybe(example["answers"])
        if isinstance(query, str) and isinstance(answers, list) and answers:
            msgs = [
                {"role": "user", "content": query},
                {"role": "assistant", "content": None, "tool_calls": answers},
            ]
            return msgs, top_tools

    # SQL prompt + context + sql (gretelai/synthetic_text_to_sql)
    if "sql_prompt" in example and "sql" in example:
        sp, sq = example["sql_prompt"], example["sql"]
        if isinstance(sp, str) and sp.strip() and isinstance(sq, str) and sq.strip():
            ctx = example.get("sql_context")
            expl = example.get("sql_explanation")
            user = (
                f"{sp.strip()}\n\nSchema:\n{ctx.strip()}"
                if isinstance(ctx, str) and ctx.strip()
                else sp.strip()
            )
            answer = f"```sql\n{sq.strip()}\n```"
            if isinstance(expl, str) and expl.strip():
                answer = f"{answer}\n\n{expl.strip()}"
            return [
                {"role": "user", "content": user},
                {"role": "assistant", "content": answer},
            ], top_tools
        return None

    user = answer = None
    if "instruction" in example and "output" in example:
        user, answer = example["instruction"], example["output"]
        inp = example.get("input", "")
        if isinstance(inp, str) and inp.strip() and isinstance(user, str):
            user = f"{user.rstrip()}\n{inp.strip()}"
    elif "input" in example and "output" in example:
        user, answer = example["input"], example["output"]
    elif "problem" in example and "generated_solution" in example:
        user, answer = example["problem"], example["generated_solution"]
    elif "question" in example and "answer" in example:
        user, answer = example["question"], example["answer"]
    elif "query" in example and "answer" in example:
        user, answer = example["query"], example["answer"]
    elif "prompt" in example and "response" in example:
        p, r = example["prompt"], example["response"]
        if isinstance(r, str) and r.strip() != "None":
            user, answer = p, r
    elif "user" in example and "assistant" in example:
        user, answer = example["user"], example["assistant"]
    elif "user_input" in example and "chosen" in example:
        user, answer = example["user_input"], example["chosen"]
    if isinstance(user, str) and isinstance(answer, str):
        answer = _rewrite_reasoning_tags(answer)
        msgs = [{"role": "user", "content": user},
                {"role": "assistant", "content": answer}]
        sys_prompt = example.get("system")
        if isinstance(sys_prompt, str) and sys_prompt.strip():
            msgs.insert(0, {"role": "system", "content": sys_prompt})
        return msgs, top_tools
    return None


def parse_sft(
    example: dict, state: dict | None = None,
) -> tuple[list[dict], list[dict] | str | None] | None:
    """`format="sft"`: chat row -> normalised `(messages, tools)`."""
    parsed = _as_messages(example)
    if not parsed:
        return None
    msgs, tools = parsed
    for m in msgs:
        role = m.get("role")
        is_assistant = isinstance(role, str) and role.strip().lower() in (
            "assistant", "gpt", "model")
        if is_assistant and isinstance(m.get("content"), str):
            m["content"] = normalise_python_indent(m["content"])
    return msgs, tools


def format_sft(example: dict, state: dict | None = None) -> str:
    """`format="sft"`: chat row -> canonical chat text with assistant turns
    indentation-normalised. "" skips the row (the stream's convention)."""
    parsed = parse_sft(example, state)
    if not parsed:
        return ""
    msgs, tools = parsed
    return render_chat(msgs, tools=tools)


def parse_sft_opencodereasoning2(
    example: dict, state: dict | None = None,
) -> tuple[list[dict], None] | None:
    """`nvidia/OpenCodeReasoning-2`: verified R1 trace + clean solution."""
    if str(example.get("judgement", "")).strip().lower() != "right":
        return None
    q = example.get("question")
    r1 = example.get("r1_generation")
    sol = example.get("solution")
    if not (isinstance(q, str) and len(q.strip()) >= 16 and q.strip() != "-"):
        return None
    if not (isinstance(sol, str) and sol.strip()):
        return None
    sol_norm = normalise_python_indent(sol.strip())
    lang = "cpp" if str(example.get("split", "")).lower() == "cpp" else "python"
    ans = f"```{lang}\n{sol_norm}\n```"
    if isinstance(r1, str) and r1.strip():
        r1_clean = _rewrite_reasoning_tags(r1.strip())
        if "<|think|>" not in r1_clean:
            r1_clean = f"<|think|>{r1_clean}<|/think|>"
        body = f"{r1_clean}<|answer|>{ans}<|/answer|>"
    else:
        body = ans
    return [
        {"role": "user", "content": q.strip()},
        {"role": "assistant", "content": body},
    ], None


def format_sft_opencodereasoning2(example: dict, state: dict | None = None) -> str:
    parsed = parse_sft_opencodereasoning2(example, state)
    return render_chat(parsed[0]) if parsed else ""


def parse_sft_countdown_backtrack(
    example: dict, state: dict | None = None,
) -> tuple[list[dict], None] | None:
    """`yangxw/countdown-backtracking`: verified search + backtracking trace."""
    if str(example.get("is_find", "")).strip().lower() != "true":
        return None
    nums = example.get("nums")
    target = example.get("target")
    path = example.get("search_path")
    if nums is None or target is None or not (isinstance(path, str) and path.strip()):
        return None
    lines = [ln.strip() for ln in path.strip().splitlines() if ln.strip()]
    eq_lines = [ln for ln in lines if "=" in ln]
    final_ans = eq_lines[-1] if eq_lines else lines[-1]
    prompt = (
        f"Use the numbers {nums} with +, -, *, / (each at most once) to reach "
        f"{target}. Show your reasoning and backtrack immediately if a branch fails."
    )
    body = f"<|think|>{path.strip()}<|/think|><|answer|>{final_ans}<|/answer|>"
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": body},
    ], None


def format_sft_countdown_backtrack(example: dict, state: dict | None = None) -> str:
    parsed = parse_sft_countdown_backtrack(example, state)
    return render_chat(parsed[0]) if parsed else ""


def parse_sft_legal_rag_grounded(
    example: dict, state: dict | None = None,
) -> tuple[list[dict], None] | None:
    """`reglab/legal_rag_hallucinations`: keep ONLY verified Correct+Grounded rows."""
    if str(example.get("Correctness", "")).strip() != "Correct":
        return None
    if str(example.get("Groundedness", "")).strip() not in ("Grounded", "Correct"):
        return None
    q = example.get("Question")
    r = example.get("Response")
    if not (isinstance(q, str) and q.strip() and isinstance(r, str) and r.strip()):
        return None
    return [
        {"role": "user", "content": q.strip()},
        {"role": "assistant", "content": r.strip()},
    ], None


def format_sft_legal_rag_grounded(example: dict, state: dict | None = None) -> str:
    parsed = parse_sft_legal_rag_grounded(example, state)
    return render_chat(parsed[0]) if parsed else ""


def parse_sft_qa_abstention(
    example: dict, state: dict | None = None,
) -> tuple[list[dict], list[dict] | str | None] | None:
    """`Nemotron-RL-QA-Abstention-v1`: grounded answers + explicit abstentions."""
    msgs = example.get("messages")
    ans = example.get("answer")
    if isinstance(msgs, list) and msgs and isinstance(ans, str) and ans.strip():
        full_msgs = [dict(m) for m in msgs if isinstance(m, dict)]
        if full_msgs and full_msgs[-1].get("role") != "assistant":
            full_msgs.append({"role": "assistant", "content": ans.strip()})
        parsed = parse_sft({"messages": full_msgs})
        if parsed:
            return parsed
    q = example.get("question")
    if isinstance(q, str) and q.strip() and isinstance(ans, str) and ans.strip():
        return [
            {"role": "user", "content": q.strip()},
            {"role": "assistant", "content": ans.strip()},
        ], None
    return None


def format_sft_qa_abstention(example: dict, state: dict | None = None) -> str:
    parsed = parse_sft_qa_abstention(example, state)
    return render_chat(parsed[0], tools=parsed[1]) if parsed else ""


FORMAT_FN_PRETRAIN["sft"] = format_sft
FORMAT_FN_PRETRAIN["sft_opencodereasoning2"] = format_sft_opencodereasoning2
FORMAT_FN_PRETRAIN["sft_countdown_backtrack"] = format_sft_countdown_backtrack
FORMAT_FN_PRETRAIN["sft_legal_rag_grounded"] = format_sft_legal_rag_grounded
FORMAT_FN_PRETRAIN["sft_qa_abstention"] = format_sft_qa_abstention

from osrt.data import FORMAT_MSG_SFT  # noqa: E402

FORMAT_MSG_SFT["sft"] = parse_sft
FORMAT_MSG_SFT["sft_opencodereasoning2"] = parse_sft_opencodereasoning2
FORMAT_MSG_SFT["sft_countdown_backtrack"] = parse_sft_countdown_backtrack
FORMAT_MSG_SFT["sft_legal_rag_grounded"] = parse_sft_legal_rag_grounded
FORMAT_MSG_SFT["sft_qa_abstention"] = parse_sft_qa_abstention


def assistant_labels(
    input_ids: Tensor, assistant_id: int, end_turn_id: int, in_assistant: bool,
) -> tuple[Tensor, bool]:
    """Labels for one packed window: the token itself inside assistant spans,
    IGNORE_INDEX elsewhere. Returns the carried-over span state."""
    ids = input_ids.tolist()
    labels = [IGNORE_INDEX] * len(ids)
    for j, t in enumerate(ids):
        if in_assistant:
            labels[j] = t
        if t == assistant_id:
            in_assistant = True
        elif t == end_turn_id:
            in_assistant = False
    return torch.tensor(labels, dtype=torch.long), in_assistant


class SFTStream(TokenStream):
    """`TokenStream` windows with assistant-only labels and resume-safe span state."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._in_assistant = False

    def state_dict(self) -> dict | None:
        sd = super().state_dict()
        if sd is not None:
            sd["sft_in_assistant"] = bool(self._in_assistant)
        return sd

    def __iter__(self):  # noqa: ANN204
        tok = _load_tokenizer(self.tok_name)
        a_id = int(tok.convert_tokens_to_ids(ASSISTANT))
        e_id = int(tok.convert_tokens_to_ids(END_TURN))
        in_assistant = False
        if (
            isinstance(self.resume_state, dict)
            and self.resume_state.get("sources")
            == [d.get("name", d["hf_id"]) for d in self.dataset_configs]
        ):
            in_assistant = bool(self.resume_state.get("sft_in_assistant", False))
        self._in_assistant = in_assistant
        for input_ids, _ in super().__iter__():
            labels, in_assistant = assistant_labels(input_ids, a_id, e_id, in_assistant)
            self._in_assistant = in_assistant
            yield input_ids, labels


def make_sft_loader(
    dataset_configs: list[dict], seq_len: int, tokenizer_name: str,
    batch_size: int, seed: int, resume_state: dict | None = None,
):
    """In-process (num_workers=0) loader of assistant-masked packed windows."""
    from torch.utils.data import DataLoader

    ds = SFTStream(dataset_configs, seq_len, tokenizer_name, seed=seed,
                   resume_state=resume_state)
    return DataLoader(ds, batch_size=batch_size, num_workers=0)
