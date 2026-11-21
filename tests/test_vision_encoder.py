"""Track B: Vision encoder bolt-on unit tests (CPU, tiny dummy ViT, no HF downloads)."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from osrt.chat_format import ASSISTANT, END_TURN, IMAGE, USER
from osrt.config import OSRTConfig
from osrt.model import OSRTForCausalLM
from osrt.sft_data import IGNORE_INDEX
from osrt.vision import (
    OSRTVisionForCausalLM,
    VisionConfig,
    VisionProjector,
    pixel_shuffle_2d,
)
from osrt.vision_data import (
    VisionCollator,
    build_vision_sft_example,
    expand_image_tokens,
    num_visual_tokens,
)


def _tiny_lm_config() -> OSRTConfig:
    return OSRTConfig(
        vocab_size=49280,
        real_vocab_size=49184,
        dim=64,
        heads=4,
        head_dim=16,
        num_kv_heads=2,
        num_blocks=1,
        recursive_loops=2,
        spec_draft_loops=1,
        kv_latent_dim=32,
        q_latent_dim=32,
        rope_head_dim=8,
        num_routed_experts=4,
        top_k=2,
        shared_expert_dim=64,
        routed_expert_dim=64,
        max_position_embeddings=128,
        fused_cross_entropy_chunks=0,
    )


class _DummyVisionEncoder(nn.Module):
    """Emits (N_img, grid*grid, vision_dim) features from dummy (N_img, 3, H, W)."""

    def __init__(self, grid: int = 4, vision_dim: int = 32) -> None:
        super().__init__()
        self.grid = grid
        self.vision_dim = vision_dim
        self.proj = nn.Linear(3, vision_dim)
        self.layers = nn.ModuleList(
            [nn.Linear(vision_dim, vision_dim) for _ in range(2)]
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.shape[0]
        pooled = pixel_values.mean(dim=(-2, -1))  # (B, 3)
        n_patches = self.grid * self.grid
        x = self.proj(pooled).unsqueeze(1).expand(b, n_patches, self.vision_dim)
        for layer in self.layers:
            x = layer(x)
        return x


def test_inputs_embeds_matches_input_ids_exactly():
    torch.manual_seed(0)
    lm = OSRTForCausalLM(_tiny_lm_config()).eval()
    ids = torch.tensor([[10, 20, 30, 40]])
    embeds = lm.get_input_embeddings()(ids)
    with torch.no_grad():
        out_ids = lm(input_ids=ids, return_logits=True)
        out_emb = lm(inputs_embeds=embeds, return_logits=True)
    assert torch.allclose(out_ids.logits, out_emb.logits, atol=1e-5)
    with pytest.raises(ValueError):
        lm(input_ids=ids, inputs_embeds=embeds)
    with pytest.raises(ValueError):
        lm()


def test_pixel_shuffle_even_and_odd_grids():
    # Even: 24x24 (siglip2-base-patch16-384) -> 12x12 = 144 tokens
    x_even = torch.randn(2, 24 * 24, 16)
    y_even = pixel_shuffle_2d(x_even, scale=2)
    assert y_even.shape == (2, 144, 64)
    assert num_visual_tokens(384, 16, 2) == 144

    # Odd: 27x27 (siglip2-so400m-patch14-384) -> padded to 28x28 -> 14x14 = 196 tokens
    x_odd = torch.randn(2, 27 * 27, 16)
    y_odd = pixel_shuffle_2d(x_odd, scale=2)
    assert y_odd.shape == (2, 196, 64)
    assert num_visual_tokens(384, 14, 2) == 196


def test_projector_and_multimodal_splicing_masking_and_freeze(tmp_path):
    torch.manual_seed(1)
    tok = AutoTokenizer.from_pretrained("tokenizer")
    img_id = int(tok.convert_tokens_to_ids(IMAGE))

    lm = OSRTForCausalLM(_tiny_lm_config())
    vit = _DummyVisionEncoder(grid=4, vision_dim=32)  # 4x4 -> 2x2 = 4 visual tokens/img
    v_cfg = VisionConfig(
        vision_model_name="dummy-vit",
        vision_hidden_size=32,
        lm_hidden_size=64,
        pixel_shuffle_scale=2,
        freeze_vision_encoder=True,
    )
    model = OSRTVisionForCausalLM(lm, vit, v_cfg, image_token_id=img_id)

    def _dummy_proc(images, return_tensors="pt"):
        return {"pixel_values": torch.randn(len(images), 3, 16, 16)}

    # Two images in one turn -> 2 * 4 = 8 <|image|> tokens
    ex1 = build_vision_sft_example(
        messages=[
            {"role": "user", "content": f"{IMAGE}{IMAGE}Compare these."},
            {"role": "assistant", "content": "They match."},
        ],
        images=["img1", "img2"],
        tok=tok,
        image_processor=_dummy_proc,
        n_vis_tokens=4,
    )
    # Pure text example in the same batch (mixed batch support)
    ex2 = build_vision_sft_example(
        messages=[
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ],
        images=None,
        tok=tok,
        image_processor=None,
        n_vis_tokens=4,
    )
    assert ex1 is not None and ex2 is not None
    assert (ex1["input_ids"] == img_id).sum().item() == 8
    assert (ex1["labels"][ex1["input_ids"] == img_id] == IGNORE_INDEX).all()
    assert (ex1["labels"] != IGNORE_INDEX).any()

    batch = VisionCollator(pad_token_id=int(tok.pad_token_id or 0))([ex1, ex2])
    assert batch["pixel_values"].shape == (2, 3, 16, 16)

    # Stage 1 freeze policy: only projector gets gradients
    model.apply_freeze_policy(freeze_lm=True)
    out = model(
        input_ids=batch["input_ids"],
        pixel_values=batch["pixel_values"],
        labels=batch["labels"],
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert all(p.grad is not None for p in model.projector.parameters())
    assert all(p.grad is None for p in model.vision_encoder.parameters())
    assert all(p.grad is None for p in model.language_model.parameters())

    # Mismatch count raises cleanly
    with pytest.raises(ValueError, match="Image token count mismatch"):
        model(input_ids=batch["input_ids"], pixel_values=torch.randn(1, 3, 16, 16))

    # Checkpoint save/load round-trip (does not serialize frozen ViT)
    ckpt_path = tmp_path / "vision_step_10.pt"
    model.save_vision_checkpoint(str(ckpt_path), include_lm=False, step=10)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "projector_state_dict" in raw and "model_state_dict" not in raw
    loaded = model.load_vision_checkpoint(str(ckpt_path))
    assert loaded["step"] == 10

    # KV-cached generate works with pixel_values
    prompt_ids = ex1["input_ids"][:12].unsqueeze(0)
    gen = model.generate(prompt_ids, pixel_values=ex1["pixel_values"], max_new_tokens=3)
    assert gen.shape == (1, 15)


def test_expand_image_tokens_helper():
    assert expand_image_tokens(f"{USER}{IMAGE} hi{ASSISTANT}ok{END_TURN}", 3) == (
        f"{USER}{IMAGE}{IMAGE}{IMAGE} hi{ASSISTANT}ok{END_TURN}"
    )
    proj = VisionProjector(vision_dim=16, lm_dim=32, pixel_shuffle_scale=2)
    assert proj(torch.randn(1, 16, 16)).shape == (1, 4, 32)
