"""Track A: Tool-calling chat contract, Jinja parity, SFT masks, and normalisers."""
from __future__ import annotations

import json

import pytest
import torch
from transformers import AutoTokenizer

from osrt.chat_format import (
    ASSISTANT,
    END_TURN,
    SYSTEM,
    TOOL_CALL,
    TOOL_CALL_END,
    TOOL_RESULT,
    TOOL_RESULT_END,
    USER,
    encode_with_markers,
    render_chat,
)
from osrt.sft_data import IGNORE_INDEX, assistant_labels, format_sft
from osrt.train_config import FullSFTConfig


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("tokenizer")


SAMPLE_TOOLS = [
    {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
]


def test_tool_call_and_result_roundtrip_and_jinja_parity(tok):
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in London?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "London"},
                    },
                }
            ],
        },
        {"role": "tool", "content": '{"temp_c": 14}'},
        {"role": "assistant", "content": "It is 14°C in London."},
    ]
    for agp in (False, True):
        py_out = render_chat(messages, tools=SAMPLE_TOOLS, add_generation_prompt=agp)
        jinja_out = tok.apply_chat_template(
            messages, tools=SAMPLE_TOOLS, tokenize=False, add_generation_prompt=agp,
        )
        assert py_out == jinja_out
        assert f"{TOOL_CALL}" in py_out and f"{TOOL_CALL_END}" in py_out
        assert f"{TOOL_RESULT}" + '{"temp_c": 14}' + f"{TOOL_RESULT_END}" in py_out
        assert f"{SYSTEM}You are helpful.\nAvailable tools:\n" in py_out


def test_parallel_tool_calls_and_generation_prompt_after_tool_result(tok):
    messages = [
        {"role": "user", "content": "Weather in London and Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"name": "get_weather", "arguments": {"city": "London"}},
                {"name": "get_weather", "arguments": {"city": "Paris"}},
            ],
        },
        {"role": "tool", "content": '{"London": 14}'},
        {"role": "tool", "content": '{"Paris": 18}'},
    ]
    # Training mode drops trailing unanswered tool turns? Only the last one;
    # generation prompt mode keeps them and appends <|assistant|>.
    py_gen = render_chat(messages, tools=SAMPLE_TOOLS, add_generation_prompt=True)
    jinja_gen = tok.apply_chat_template(
        messages, tools=SAMPLE_TOOLS, tokenize=False, add_generation_prompt=True,
    )
    assert py_gen == jinja_gen
    assert py_gen.endswith(f"{TOOL_RESULT_END}{ASSISTANT}")
    assert py_gen.count(TOOL_CALL) == 2


def test_assistant_labels_supervises_tool_calls_and_masks_tool_results(tok):
    messages = [
        {"role": "user", "content": "Weather in London?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"name": "get_weather", "arguments": {"city": "London"}}],
        },
        {"role": "tool", "content": '{"temp_c": 14}'},
        {"role": "assistant", "content": "14°C."},
    ]
    text = render_chat(messages, tools=SAMPLE_TOOLS)
    ids = torch.tensor(encode_with_markers(tok, text))
    a_id = int(tok.convert_tokens_to_ids(ASSISTANT))
    e_id = int(tok.convert_tokens_to_ids(END_TURN))
    tc_id = int(tok.convert_tokens_to_ids(TOOL_CALL))
    tr_id = int(tok.convert_tokens_to_ids(TOOL_RESULT))

    labels, carried = assistant_labels(ids, a_id, e_id, False)
    assert carried is False
    # Tool call marker & payload are inside <|assistant|>...<|end_turn|> -> supervised
    tc_pos = (ids == tc_id).nonzero(as_tuple=True)[0].item()
    assert labels[tc_pos].item() == tc_id
    # Tool result marker & payload are outside assistant span -> masked (-100)
    tr_pos = (ids == tr_id).nonzero(as_tuple=True)[0].item()
    assert labels[tr_pos].item() == IGNORE_INDEX
    assert labels[tr_pos + 1].item() == IGNORE_INDEX


def test_format_sft_xlam_and_hermes_schemas():
    ans = [{"name": "get_weather", "arguments": {"city": "London"}}]
    xlam_row = {
        "query": "Check London weather",
        "tools": json.dumps(SAMPLE_TOOLS),
        "answers": json.dumps(ans),
    }
    xlam_out = format_sft(xlam_row)
    assert xlam_out.startswith(f"{SYSTEM}Available tools:\n")
    assert f"{USER}Check London weather{ASSISTANT}{TOOL_CALL}" in xlam_out
    assert xlam_out.endswith(f"{TOOL_CALL_END}{END_TURN}")

    call_xml = (
        '<tool_call>\n'
        '{"name": "get_weather", "arguments": {"city": "Rome"}}\n'
        '</tool_call>'
    )
    resp_xml = '<tool_response>\n{"temp_c": 22}\n</tool_response>'
    hermes_row = {
        "conversations": [
            {"from": "human", "value": "Weather in Rome?"},
            {"from": "gpt", "value": call_xml},
            {"from": "tool", "value": resp_xml},
            {"from": "gpt", "value": "It is 22°C in Rome."},
        ]
    }
    hermes_out = format_sft(hermes_row)
    assert "<tool_call>" not in hermes_out and "<tool_response>" not in hermes_out
    assert f"{TOOL_CALL}" in hermes_out
    assert f'{TOOL_RESULT}{{"temp_c": 22}}{TOOL_RESULT_END}' in hermes_out
    assert hermes_out.endswith(f"{ASSISTANT}It is 22°C in Rome.{END_TURN}")


def test_full_sft_config_includes_tool_datasets_and_weights_sum_to_one():
    cfg = FullSFTConfig()
    datasets = cfg.phases["sft"]["datasets"]
    names = {d["name"] for d in datasets}
    assert "xlam-function-calling" in names
    assert "hermes-function-calling" in names
    assert pytest.approx(sum(d["weight"] for d in datasets), abs=1e-6) == 1.0
