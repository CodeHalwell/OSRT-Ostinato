"""Vision encoder bolt-on for OSRT-Ostinato (SigLIP-2 + 2x2 pixel-shuffle MLP).

Keeps `OSRTForCausalLM` 100% text-only and backward-compatible with all
existing checkpoints. `OSRTVisionForCausalLM` wraps a frozen (or partially
unfrozen) vision tower, a 2x2 spatial pixel-shuffle + 2-layer GELU MLP
projector, and an `OSRTForCausalLM` trunk, splicing projected visual tokens
into `<|image|>` spans via `inputs_embeds`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from osrt.chat_format import IMAGE
from osrt.model import OSRTForCausalLM

IGNORE_INDEX = -100


@dataclass
class VisionConfig:
    """Configuration for the OSRT vision bolt-on."""

    vision_model_name: str = "google/siglip2-so400m-patch14-384"
    vision_hidden_size: int = 1152
    lm_hidden_size: int = 1536
    pixel_shuffle_scale: int = 2
    image_token: str = IMAGE
    freeze_vision_encoder: bool = True
    unfreeze_last_n_vision_blocks: int = 0


def pixel_shuffle_2d(x: Tensor, scale: int = 2) -> Tensor:
    """Spatial down-sampling by `scale x scale` via channel folding.

    Args:
        x: (B, N, D) patch sequence where N = H * W is a square grid.
        scale: spatial compression factor (2 folds 2x2 patches into 4*D).

    Returns:
        (B, ceil(H/scale) * ceil(W/scale), D * scale * scale)
    """
    if scale == 1:
        return x
    if scale < 1:
        raise ValueError(f"pixel_shuffle_scale must be >= 1, got {scale}")
    b, n, d = x.shape
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(
            f"pixel_shuffle_2d expects a square patch grid (N = H*H), got N={n}"
        )
    grid = x.view(b, side, side, d)
    pad = (scale - (side % scale)) % scale
    if pad > 0:
        grid = F.pad(grid, (0, 0, 0, pad, 0, pad))
    h = side + pad
    h_out = h // scale
    grid = grid.view(b, h_out, scale, h_out, scale, d)
    grid = grid.permute(0, 1, 3, 2, 4, 5).contiguous()
    return grid.view(b, h_out * h_out, d * scale * scale)


class VisionProjector(nn.Module):
    """2x2 spatial pixel-shuffle + 2-layer GELU MLP into the LM hidden dim."""

    def __init__(
        self,
        vision_dim: int,
        lm_dim: int,
        pixel_shuffle_scale: int = 2,
    ) -> None:
        super().__init__()
        self.pixel_shuffle_scale = pixel_shuffle_scale
        in_dim = vision_dim * (pixel_shuffle_scale ** 2)
        self.fc1 = nn.Linear(in_dim, lm_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(lm_dim, lm_dim)

    def forward(self, vision_features: Tensor) -> Tensor:
        folded = pixel_shuffle_2d(vision_features, self.pixel_shuffle_scale)
        return self.fc2(self.act(self.fc1(folded)))


def _extract_vision_hidden(output: object) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError(f"Unsupported vision encoder output type: {type(output)!r}")


def _find_vision_layers(vision_encoder: nn.Module) -> nn.ModuleList | None:
    """Locate transformer block list inside SigLIP / ViT / dummy encoders."""
    for attr_path in (
        ("encoder", "layers"),
        ("vision_model", "encoder", "layers"),
        ("layers",),
        ("blocks",),
    ):
        cur: object = vision_encoder
        for attr in attr_path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.ModuleList):
            return cur
    return None


class OSRTVisionForCausalLM(nn.Module):
    """Vision-language wrapper around `OSRTForCausalLM`."""

    def __init__(
        self,
        language_model: OSRTForCausalLM,
        vision_encoder: nn.Module,
        vision_config: VisionConfig,
        image_token_id: int,
    ) -> None:
        super().__init__()
        self.language_model = language_model
        self.vision_encoder = vision_encoder
        self.vision_config = vision_config
        self.image_token_id = int(image_token_id)
        self.projector = VisionProjector(
            vision_dim=vision_config.vision_hidden_size,
            lm_dim=vision_config.lm_hidden_size,
            pixel_shuffle_scale=vision_config.pixel_shuffle_scale,
        )
        self.apply_freeze_policy(freeze_lm=False)

    @classmethod
    def from_pretrained_vision(
        cls,
        language_model: OSRTForCausalLM,
        vision_config: VisionConfig,
        image_token_id: int,
        *,
        torch_dtype: torch.dtype | None = None,
    ) -> OSRTVisionForCausalLM:
        """Instantiate with a HuggingFace SigLIP-2 / ViT vision encoder."""
        from transformers import AutoModel

        kwargs = {}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        base = AutoModel.from_pretrained(vision_config.vision_model_name, **kwargs)
        vision_encoder = getattr(base, "vision_model", base)
        detected_dim = getattr(
            getattr(vision_encoder, "config", None), "hidden_size", None
        )
        cfg = dataclasses.replace(
            vision_config,
            vision_hidden_size=int(detected_dim or vision_config.vision_hidden_size),
            lm_hidden_size=int(language_model.config.dim),
        )
        return cls(language_model, vision_encoder, cfg, image_token_id)

    def apply_freeze_policy(self, *, freeze_lm: bool = False) -> None:
        """Configure trainable parameters for Stage 1 (align) or Stage 2 (SFT)."""
        for p in self.projector.parameters():
            p.requires_grad = True
        for p in self.language_model.parameters():
            p.requires_grad = not freeze_lm
        if self.vision_config.freeze_vision_encoder:
            for p in self.vision_encoder.parameters():
                p.requires_grad = False
            n_unfreeze = self.vision_config.unfreeze_last_n_vision_blocks
            if n_unfreeze > 0:
                layers = _find_vision_layers(self.vision_encoder)
                if layers is not None:
                    for layer in layers[-n_unfreeze:]:
                        for p in layer.parameters():
                            p.requires_grad = True
        else:
            for p in self.vision_encoder.parameters():
                p.requires_grad = True

    def encode_images(self, pixel_values: Tensor) -> Tensor:
        """Run vision tower + projector -> (N_img, N_vis_tokens, lm_dim)."""
        vision_trainable = any(
            p.requires_grad for p in self.vision_encoder.parameters()
        )
        if vision_trainable:
            out = self.vision_encoder(pixel_values=pixel_values)
        else:
            with torch.no_grad():
                out = self.vision_encoder(pixel_values=pixel_values)
        feats = _extract_vision_hidden(out)
        proj_dtype = self.projector.fc1.weight.dtype
        return self.projector(feats.to(dtype=proj_dtype))

    def splice_image_embeddings(
        self,
        input_ids: Tensor,
        pixel_values: Tensor | None,
    ) -> Tensor:
        """Embed `input_ids` and splice projected patches into `<|image|>` spans."""
        text_embeds = self.language_model.get_input_embeddings()(input_ids)
        if pixel_values is None:
            return text_embeds
        image_mask = input_ids == self.image_token_id
        n_placeholders = int(image_mask.sum().item())
        vis_embeds = self.encode_images(pixel_values)  # (N_img, N_vis, D)
        flat_vis = vis_embeds.reshape(-1, vis_embeds.shape[-1]).to(
            dtype=text_embeds.dtype,
        )
        if flat_vis.shape[0] != n_placeholders:
            n_imgs = pixel_values.shape[0]
            raise ValueError(
                f"Image token count mismatch: input_ids has {n_placeholders} "
                f"{self.vision_config.image_token} tokens, but vision projector "
                f"produced {flat_vis.shape[0]} tokens from {n_imgs} image(s)."
            )
        out = text_embeds.clone()
        out[image_mask] = flat_vis
        return out

    def forward(
        self,
        input_ids: Tensor,
        pixel_values: Tensor | None = None,
        labels: Tensor | None = None,
        past_key_values: list[Tensor | None] | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
        attention_mask: Tensor | None = None,
        **kwargs,
    ):
        inputs_embeds = self.splice_image_embeddings(input_ids, pixel_values)
        masked_labels = labels
        if labels is not None:
            image_mask = input_ids == self.image_token_id
            if image_mask.any():
                masked_labels = labels.clone()
                masked_labels[image_mask] = IGNORE_INDEX
        return self.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            labels=masked_labels,
            past_key_values=past_key_values,
            use_cache=use_cache,
            num_loops=num_loops,
            attention_mask=attention_mask,
            **kwargs,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        pixel_values: Tensor | None = None,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
        num_loops: int | None = None,
    ) -> Tensor:
        """Greedy KV-cached generation: multimodal prefill + text-only decode."""
        out = self.forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            use_cache=True,
            num_loops=num_loops,
            return_logits=True,
        )
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [input_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and bool((next_tok == eos_token_id).all()):
                break
            out = self.language_model(
                input_ids=next_tok,
                past_key_values=past,
                use_cache=True,
                num_loops=num_loops,
                return_logits=True,
            )
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
        return torch.cat(generated, dim=1)

    def save_vision_checkpoint(
        self,
        path: str,
        *,
        include_lm: bool = False,
        step: int = 0,
        extra: dict | None = None,
    ) -> None:
        """Persist projector + config (+ optional LM weights); skips frozen ViT."""
        payload: dict = {
            "step": int(step),
            "vision_config": dataclasses.asdict(self.vision_config),
            "image_token_id": self.image_token_id,
            "projector_state_dict": self.projector.state_dict(),
        }
        if include_lm:
            payload["model_state_dict"] = self.language_model.state_dict()
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load_vision_checkpoint(
        self,
        path: str,
        *,
        map_location: str | torch.device = "cpu",
        load_lm: bool = True,
    ) -> dict:
        """Load projector weights (and LM weights when present & requested)."""
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        self.projector.load_state_dict(ckpt["projector_state_dict"])
        if load_lm and "model_state_dict" in ckpt:
            self.language_model.load_state_dict(ckpt["model_state_dict"])
        return ckpt
