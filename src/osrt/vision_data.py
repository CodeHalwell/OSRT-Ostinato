"""Multimodal SFT data utilities for OSRT vision training.

Expands each `<|image|>` placeholder in user turns to `N_vis` consecutive
`<|image|>` tokens, renders the conversation through the canonical OSRT
`render_chat` + `encode_with_markers`, and masks everything outside assistant
spans (including all `<|image|>` and `<|tool_result|>` tokens) to `-100`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from osrt.chat_format import (
    ASSISTANT,
    END_TURN,
    IMAGE,
    encode_with_markers,
    render_chat,
)
from osrt.sft_data import IGNORE_INDEX, assistant_labels


def num_visual_tokens(
    image_size: int,
    patch_size: int,
    pixel_shuffle_scale: int = 2,
) -> int:
    """Number of visual tokens per image after `pixel_shuffle_2d`."""
    grid = image_size // patch_size
    pad = (pixel_shuffle_scale - (grid % pixel_shuffle_scale)) % pixel_shuffle_scale
    out_side = (grid + pad) // pixel_shuffle_scale
    return out_side * out_side


def expand_image_tokens(
    text: str,
    n_vis_tokens: int,
    image_token: str = IMAGE,
) -> str:
    """Replace each single `<|image|>` marker with `n_vis_tokens` copies."""
    if image_token not in text or n_vis_tokens <= 1:
        return text
    return text.replace(image_token, image_token * n_vis_tokens)


def build_vision_sft_example(
    messages: list[dict],
    images: list | None,
    tok,
    image_processor: Callable | None,
    n_vis_tokens: int,
    *,
    tools: list[dict] | str | None = None,
    max_seq_len: int = 4096,
    image_token: str = IMAGE,
) -> dict | None:
    """Convert one multimodal (or pure text/tool) conversation into tensors.

    Returns `{"input_ids", "labels", "pixel_values"}` (with `pixel_values=None`
    for text-only rows), or None if the conversation cannot be rendered or
    exceeds `max_seq_len` with truncated image spans.
    """
    rendered = render_chat(messages, tools=tools)
    if not rendered:
        return None
    img_list = list(images) if images else []
    n_markers = rendered.count(image_token)
    if n_markers != len(img_list):
        return None

    expanded = expand_image_tokens(rendered, n_vis_tokens, image_token=image_token)
    ids = encode_with_markers(tok, expanded)
    if len(ids) > max_seq_len:
        # Avoid silently truncating mid-image span (which would mismatch pixel_values).
        img_id = int(tok.convert_tokens_to_ids(image_token))
        if ids[:max_seq_len].count(img_id) != len(img_list) * n_vis_tokens:
            return None
        ids = ids[:max_seq_len]

    input_ids = torch.tensor(ids, dtype=torch.long)
    a_id = int(tok.convert_tokens_to_ids(ASSISTANT))
    e_id = int(tok.convert_tokens_to_ids(END_TURN))
    img_id = int(tok.convert_tokens_to_ids(image_token))
    labels, _ = assistant_labels(input_ids, a_id, e_id, False)
    labels[input_ids == img_id] = IGNORE_INDEX

    pixel_values: Tensor | None = None
    if img_list:
        if image_processor is None:
            raise ValueError("image_processor is required when images are provided")
        rgb_imgs = [
            im.convert("RGB") if hasattr(im, "convert") else im
            for im in img_list
        ]
        processed = image_processor(images=rgb_imgs, return_tensors="pt")
        pixel_values = (
            processed["pixel_values"]
            if isinstance(processed, dict) or hasattr(processed, "__getitem__")
            else processed
        )

    return {
        "input_ids": input_ids,
        "labels": labels,
        "pixel_values": pixel_values,
    }


@dataclass
class VisionCollator:
    """Pads variable-length multimodal/text examples and stacks `pixel_values`."""

    pad_token_id: int

    def __call__(self, batch: list[dict]) -> dict[str, Tensor | None]:
        max_len = max(item["input_ids"].shape[0] for item in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        pix_list: list[Tensor] = []

        for i, item in enumerate(batch):
            seq = item["input_ids"]
            lab = item["labels"]
            n = seq.shape[0]
            input_ids[i, :n] = seq
            labels[i, :n] = lab
            attention_mask[i, :n] = 1
            pv = item.get("pixel_values")
            if pv is not None:
                pix_list.append(pv)

        pixel_values = torch.cat(pix_list, dim=0) if pix_list else None
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
        }
