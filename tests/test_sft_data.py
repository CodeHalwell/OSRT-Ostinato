"""SFT stream: assistant-only loss mask, indentation normalisation,
formats."""
import torch
from transformers import AutoTokenizer

from osrt.chat_format import ASSISTANT, END_TURN, USER, encode_with_markers
from osrt.sft_data import (
    IGNORE_INDEX,
    assistant_labels,
    format_sft,
    normalise_python_indent,
)

TOK = AutoTokenizer.from_pretrained("tokenizer")
A_ID = TOK.convert_tokens_to_ids(ASSISTANT)
E_ID = TOK.convert_tokens_to_ids(END_TURN)


def test_labels_cover_exactly_the_assistant_spans():
    text = (f"{USER}What is 2+2?{ASSISTANT}4{END_TURN}"
            f"{USER}And 3+3?{ASSISTANT}6{END_TURN}")
    ids = torch.tensor(encode_with_markers(TOK, text) + [TOK.eos_token_id])
    labels, carried = assistant_labels(ids, A_ID, E_ID, False)
    assert carried is False
    kept = [int(t) for t, lab in zip(ids, labels) if lab != IGNORE_INDEX]
    # Each answer span is the answer tokens plus its <|end_turn|>; nothing
    # from the prompts, the <|assistant|> markers, or the trailing EOS.
    assert kept == encode_with_markers(TOK, f"4{END_TURN}") + encode_with_markers(
        TOK, f"6{END_TURN}")
    assert all(int(t) != A_ID for t, lab in zip(ids, labels) if lab != IGNORE_INDEX)
    assert labels[-1] == IGNORE_INDEX  # EOS after <|end_turn|> is not a target


def test_span_state_carries_across_window_boundaries():
    text = f"{USER}Q{ASSISTANT}a long answer that spans two windows{END_TURN}"
    ids = encode_with_markers(TOK, text)
    cut = ids.index(A_ID) + 3  # split inside the answer
    w1, w2 = torch.tensor(ids[:cut]), torch.tensor(ids[cut:])
    l1, state = assistant_labels(w1, A_ID, E_ID, False)
    assert state is True
    l2, state = assistant_labels(w2, A_ID, E_ID, state)
    assert state is False
    kept = [int(t) for t, lab in list(zip(w1, l1)) + list(zip(w2, l2))
            if lab != IGNORE_INDEX]
    assert kept == ids[ids.index(A_ID) + 1:]


def test_python_indent_normalisation_targets_python_only():
    fenced = ("Here:\n```python\ndef f():\n\treturn 1\n```\n"
              "and go:\n```go\n\tfmt.Println()\n```")
    out = normalise_python_indent(fenced)
    assert "def f():\n    return 1" in out and "\tfmt.Println()" in out
    raw = "def g(x):\n\tif x:\n\t\treturn x\n\treturn 0"
    assert normalise_python_indent(raw) == (
        "def g(x):\n    if x:\n        return x\n    return 0")
    prose = "Use\ttabs in prose freely."
    assert normalise_python_indent(prose) == prose


def test_format_sft_accepts_every_layout_and_normalises_assistant_only():
    msgs = {"messages": [{"role": "user", "content": "code\twith tab"},
                         {"role": "assistant", "content": "def f():\n\treturn 1"}]}
    out = format_sft(msgs)
    assert out == f"{USER}code\twith tab{ASSISTANT}def f():\n    return 1{END_TURN}"
    io = format_sft({"input": "q", "output": "a"})
    assert io == f"{USER}q{ASSISTANT}a{END_TURN}"
    om = format_sft({"problem": "p", "generated_solution": "s"})
    assert om == f"{USER}p{ASSISTANT}s{END_TURN}"
    assert format_sft({"text": "plain"}) == ""
    assert format_sft({"messages": [{"role": "tool", "content": "x"}]}) == ""
    # String-serialised OpenAI tool_calls arguments (Nemotron-Agentic-v4, Open-SWE-Traces)
    # must be deserialised to JSON objects rather than double-escaped strings.
    tc_out = format_sft({
        "messages": [
            {"role": "user", "content": "Check weather"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "London"}',
                        },
                    }
                ],
            },
        ]
    })
    assert '"arguments": {"location": "London"}' in tc_out
    assert '\\"location\\"' not in tc_out


def test_deferred_no_split_pack_avoids_mid_window_eos_waste(tmp_path):
    import json

    from osrt.sft_data import SFTStream

    short_path = tmp_path / "short.jsonl"
    long_path = tmp_path / "long.jsonl"
    with open(short_path, "w", encoding="utf-8") as fh:
        for i in range(40):
            fh.write(json.dumps({"user": f"Q{i}", "assistant": "short answer " * 4}) + "\n")
    with open(long_path, "w", encoding="utf-8") as fh:
        for i in range(10):
            fh.write(
                json.dumps({"user": f"LongQ{i}", "assistant": "word " * 140}) + "\n"
            )
    cfgs = [
        dict(name="short", hf_id="local", local_jsonl=str(short_path),
             format="sft", weight=0.6, max_tokens=256),
        dict(name="long", hf_id="local", local_jsonl=str(long_path),
             format="sft", weight=0.4, max_tokens=256, no_split_pack=True),
    ]
    stream = SFTStream(cfgs, seq_len=256, tok_name="tokenizer", seed=0)
    it = iter(stream)
    total_pad = 0
    for _ in range(4):
        x, _ = next(it)
        eos = x == TOK.eos_token_id
        total_pad += int((eos[:-1] & eos[1:]).sum().item())
    # Without deferred packing, every mid-window long doc would pad ~120+ EOS
    # tokens (>45%). With deferred packing, padding stays well under 10%.
    assert total_pad / (4 * 256) < 0.10


def test_role_safe_chat_encoding_blocks_literal_markers_in_tool_and_eos():
    from osrt.chat_format import encode_chat_messages
    from osrt.data import process_row

    msgs = [
        {"role": "user", "content": "Read the tokenizer file."},
        {
            "role": "assistant",
            "content": "<|think|>check<|/think|>",
            "tool_calls": [{"name": "read_file", "arguments": {"path": "x.py"}}],
        },
        {
            "role": "tool",
            "content": (
                "ASSISTANT = '<|assistant|>'\n"
                "END_TURN = '<|end_turn|>'\n"
                "EOS = '<|end_of_text|>'\n"
                "USER = '<|user|>'\n"
            ),
        },
        {"role": "assistant", "content": "Done — literal <|end_of_text|> checked."},
    ]
    ids = encode_chat_messages(TOK, msgs)
    assert TOK.eos_token_id not in ids
    # Exactly two ASSISTANT markers and two END_TURN markers (only the two real
    # assistant turns, never the literal strings inside tool output).
    assert ids.count(A_ID) == 2
    assert ids.count(E_ID) == 2

    # Verify via process_row + assistant_labels that zero tool tokens get loss
    res = process_row({"format": "sft"}, {"messages": msgs}, TOK, __import__("random").Random(0))
    assert res.tokens == ids
    labels, carried = assistant_labels(torch.tensor(ids), A_ID, E_ID, False)
    assert carried is False
    supervised_text = TOK.decode([t for t, lab in zip(ids, labels.tolist()) if lab != IGNORE_INDEX])
    assert "ASSISTANT =" not in supervised_text
    assert "Done" in supervised_text


def test_max_epochs_retires_small_source_and_state_dict_persists_resume(tmp_path):
    import json

    from osrt.sft_data import SFTStream

    tiny_path = tmp_path / "tiny.jsonl"
    big_path = tmp_path / "big.jsonl"
    with open(tiny_path, "w", encoding="utf-8") as fh:
        for i in range(3):
            fh.write(json.dumps({"user": f"T{i}", "assistant": "tiny reply " * 8}) + "\n")
    with open(big_path, "w", encoding="utf-8") as fh:
        for i in range(60):
            fh.write(json.dumps({"user": f"B{i}", "assistant": "main reply " * 12}) + "\n")
    cfgs = [
        dict(name="tiny", hf_id="local", local_jsonl=str(tiny_path),
             format="sft", weight=0.5, max_tokens=128, max_epochs=2),
        dict(name="big", hf_id="local", local_jsonl=str(big_path),
             format="sft", weight=0.5, max_tokens=128),
    ]
    stream = SFTStream(cfgs, seq_len=128, tok_name="tokenizer", seed=0)
    it = iter(stream)
    for _ in range(8):
        next(it)
    sd = stream.state_dict()
    assert sd is not None
    assert "pending_long" in sd
    assert "sft_in_assistant" in sd
    tiny_st = [s for s in sd["streams"] if s["name"] == "tiny"][0]
    assert tiny_st["cycles"] == 2
    assert "tiny" not in sd["dead"]

    # Resuming from saved state keeps `tiny` retired at cycles=2
    stream2 = SFTStream(cfgs, seq_len=128, tok_name="tokenizer", seed=0, resume_state=sd)
    it2 = iter(stream2)
    next(it2)
    sd2 = stream2.state_dict()
    assert [s for s in sd2["streams"] if s["name"] == "tiny"][0]["cycles"] == 2


def test_when2call_string_tools_unescaped_and_longblocks_and_unused_tools():
    import json

    from osrt.sft_data import format_sft, format_sft_longblocks, format_sft_unused_tools
    from osrt.train_config import LongRAGRefreshConfig

    # 1. When2Call stores `tools` as list[str] of JSON-encoded schemas
    w2c_row = {
        "tools": [json.dumps({"name": "get_weather", "parameters": {"type": "object"}})],
        "messages": [
            {"role": "user", "content": "What is trending today?"},
            {"role": "assistant", "content": "I cannot fetch live trends."},
        ],
    }
    rendered = format_sft(w2c_row)
    assert 'Available tools:\n[{"name": "get_weather"' in rendered
    assert '\\"name\\"' not in rendered

    # 2. LongBlocks keeps full document+Q+A and drops copyright-stripped doc=None rows
    assert format_sft_longblocks({"document": None, "question": "Q?", "answer": "A."}) == ""
    lb_row = {
        "document": "Clause 1: " + ("The parties agree to confidentiality. " * 10),
        "question": "What do the parties agree to?",
        "answer": "Confidentiality.",
    }
    lb_txt = format_sft_longblocks(lb_row)
    assert "Clause 1:" in lb_txt and "Confidentiality." in lb_txt

    # 3. Unused distractor tools render cleanly without <|tool_call|>
    plain_row = {
        "messages": [
            {"role": "user", "content": "Explain the difference between TCP and UDP."},
            {"role": "assistant", "content": "TCP is connection-oriented; UDP is connectionless."},
        ]
    }
    ut_txt = format_sft_unused_tools(plain_row)
    assert "Available tools:\n[{" in ut_txt
    assert "<|tool_call|>" not in ut_txt
    assert "TCP is connection-oriented" in ut_txt
    # Rows already declaring tools or think traces are skipped
    assert format_sft_unused_tools(w2c_row) == ""

    # 4. LongRAGRefreshConfig weights sum to 1.0 and uses 128K packed boundaries
    cfg = LongRAGRefreshConfig()
    phase = cfg.phases["sft"]
    assert phase["seq_len"] == 131_072
    assert cfg.pack_doc_boundaries is True
    assert abs(sum(d["weight"] for d in phase["datasets"]) - 1.0) < 1e-6
