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
