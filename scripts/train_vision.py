"""Train OSRT vision bolt-on: Stage 1 (projector alignment) or Stage 2 (multimodal SFT).

Examples:
    # Stage 1: freeze SigLIP-2 + OSRT trunk, train projector only
    python scripts/train_vision.py \
        --stage align \
        --init-lm-ckpt ./checkpoints/full_sft/osrt_step_2000.pt \
        --tokenizer-path ./tokenizer \
        --ckpt-dir ./checkpoints/vision_align \
        --hf-repo HallD/OSRT-Ostinato-vision-align

    # Stage 2: train projector + OSRT trunk on 50/50 multimodal + text/tool SFT
    python scripts/train_vision.py \
        --stage sft \
        --init-lm-ckpt ./checkpoints/full_sft/osrt_step_2000.pt \
        --init-projector-ckpt ./checkpoints/vision_align/osrt_vision_step_1500.pt \
        --tokenizer-path ./tokenizer \
        --ckpt-dir ./checkpoints/vision_sft \
        --hf-repo HallD/OSRT-Ostinato-vision-sft
"""

from __future__ import annotations

import argparse
import math
import os
import time

import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoImageProcessor, AutoTokenizer

from osrt.chat_format import IMAGE
from osrt.config import OSRTConfig
from osrt.model import OSRTForCausalLM
from osrt.train import load_model_state_or_raise
from osrt.train_config import FullSFTV2Config, VisionAlignConfig, VisionSFTConfig
from osrt.vision import OSRTVisionForCausalLM, VisionConfig
from osrt.vision_data import VisionCollator, build_vision_sft_example, num_visual_tokens


def _cosine_lr(
    step: int, total_steps: int, warmup_steps: int, peak: float, min_lr: float,
) -> float:
    if step < warmup_steps:
        return peak * (step + 1) / max(1, warmup_steps)
    prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * prog))


def _row_to_vision_messages(row: dict) -> tuple[list[dict], list] | None:
    """Normalise common HF vision-caption/VQA rows into (messages, images)."""
    img = row.get("image") or row.get("images") or row.get("image_sources")
    if img is None:
        return None
    images = img if isinstance(img, list) else [img]
    images = [im for im in images if im is not None]
    if not images:
        return None

    # Captioning rows (e.g. pixmo-cap)
    for cap_key in ("caption", "description", "text"):
        if isinstance(row.get(cap_key), str) and row[cap_key].strip():
            prefix = IMAGE * len(images)
            prompt = f"{prefix}\nDescribe this image in detail."
            return [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": row[cap_key].strip()},
            ], images

    # Structured QA dict (allenai/pixmo-docs: questions={'question': ..., ...})
    q_dict = row.get("questions")
    if isinstance(q_dict, dict):
        qs = q_dict.get("question")
        ans = q_dict.get("answer")
        if isinstance(qs, list) and isinstance(ans, list) and qs and ans:
            msgs_qa: list[dict] = []
            for idx, (q_txt, a_txt) in enumerate(zip(qs, ans)):
                if not (isinstance(q_txt, str) and isinstance(a_txt, str)):
                    continue
                u_str = q_txt.strip()
                if idx == 0 and IMAGE not in u_str:
                    u_str = f"{IMAGE * len(images)}\n{u_str}"
                msgs_qa.append({"role": "user", "content": u_str})
                msgs_qa.append({"role": "assistant", "content": a_txt.strip()})
            if msgs_qa:
                return msgs_qa, images

    # Multi-turn conversation rows (e.g. LLaVA-ReCap, the_cauldron)
    for conv_key in ("conversations", "messages", "texts"):
        conv = row.get(conv_key)
        if not isinstance(conv, list) or not conv:
            continue
        msgs: list[dict] = []
        if isinstance(conv[0], dict) and "user" in conv[0] and "assistant" in conv[0]:
            for idx, turn in enumerate(conv):
                u_txt = str(turn["user"]).strip()
                if idx == 0 and IMAGE not in u_txt:
                    u_txt = f"{IMAGE * len(images)}\n{u_txt}"
                msgs.append({"role": "user", "content": u_txt})
                a_txt = str(turn["assistant"]).strip()
                msgs.append({"role": "assistant", "content": a_txt})
            return msgs, images
        inserted = False
        for m in conv:
            if not isinstance(m, dict):
                continue
            role = m.get("role", m.get("from"))
            content = m.get("content", m.get("value"))
            if not isinstance(role, str) or not isinstance(content, str):
                continue
            content = content.replace("<image>", IMAGE)
            is_user = role.strip().lower() in ("user", "human")
            if not inserted and is_user and IMAGE not in content:
                content = f"{IMAGE * len(images)}\n{content}"
                inserted = True
            msgs.append({"role": role, "content": content})
        if msgs:
            return msgs, images
    return None


class StreamingVisionDataset(IterableDataset):
    """Streaming HF multimodal (+ SFTStream text/tool replay) iterable dataset."""

    def __init__(
        self,
        mm_specs: tuple[dict, ...],
        tok,
        image_processor,
        n_vis_tokens: int,
        seq_len: int,
        *,
        tokenizer_path: str = "./tokenizer",
        text_replay_specs: list[dict] | None = None,
        text_replay_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.mm_specs = mm_specs
        self.tok = tok
        self.tokenizer_path = tokenizer_path
        self.image_processor = image_processor
        self.n_vis_tokens = n_vis_tokens
        self.seq_len = seq_len
        self.text_replay_specs = text_replay_specs or []
        self.text_replay_prob = text_replay_prob
        self.seed = seed

    def __iter__(self):
        import random

        from datasets import load_dataset

        from osrt.sft_data import SFTStream

        rng = random.Random(self.seed)
        mm_iters = [
            iter(load_dataset(
                s["hf_id"], s.get("hf_config"),
                split=s.get("split", "train"), streaming=True,
            ))
            for s in self.mm_specs
        ]
        mm_weights = [float(s.get("weight", 1.0)) for s in self.mm_specs]

        # Route Stage-2 text replay through SFTStream so JSONL sources, holdout
        # `skip`, filters, `max_epochs`, and role-safe chat encoding are all
        # preserved identically to FullSFTV2 (zero holdout contamination).
        txt_iter = (
            iter(SFTStream(
                self.text_replay_specs,
                self.seq_len,
                self.tokenizer_path,
                seed=self.seed + 17,
            ))
            if self.text_replay_specs and self.text_replay_prob > 0.0
            else None
        )

        while True:
            use_text = (txt_iter is not None) and (
                not mm_iters or rng.random() < self.text_replay_prob
            )
            if use_text:
                input_ids, labels = next(txt_iter)
                yield {
                    "input_ids": input_ids,
                    "labels": labels,
                    "pixel_values": None,
                }
            else:
                idx = rng.choices(range(len(mm_iters)), weights=mm_weights, k=1)[0]
                try:
                    row = next(mm_iters[idx])
                except StopIteration:
                    spec = self.mm_specs[idx]
                    mm_iters[idx] = iter(load_dataset(
                        spec["hf_id"], spec.get("hf_config"),
                        split=spec.get("split", "train"), streaming=True,
                    ))
                    continue
                except Exception as exc:  # noqa: BLE001
                    spec = self.mm_specs[idx]
                    print(
                        f"[vision-data] {spec['name']} stream error "
                        f"({type(exc).__name__}: {str(exc)[:100]}) — reconnecting",
                        flush=True,
                    )
                    mm_iters[idx] = iter(load_dataset(
                        spec["hf_id"], spec.get("hf_config"),
                        split=spec.get("split", "train"), streaming=True,
                    ))
                    continue
                parsed = _row_to_vision_messages(row)
                if not parsed:
                    continue
                msgs, images = parsed
                if len(images) > 4:
                    continue
                try:
                    ex = build_vision_sft_example(
                        msgs, images, self.tok, self.image_processor,
                        self.n_vis_tokens, max_seq_len=self.seq_len,
                    )
                except Exception:  # noqa: BLE001 — skip corrupt PIL/image rows
                    continue
                if ex is not None:
                    yield ex


def _resolve_lm_config(lm_ckpt: dict, tokenizer_path: str) -> OSRTConfig:
    """Reconstruct exact LM config from saved `config` or `model_shape`."""
    saved = lm_ckpt.get("config")
    if isinstance(saved, dict) and saved:
        return OSRTConfig.from_dict(saved)
    from osrt.train_main import _build_model_config, _exp_loop_weights

    shape = lm_ckpt.get("model_shape") or {}
    return _build_model_config(
        tokenizer_path,
        legacy_gates=bool(shape.get("router_bias_in_gates", True)),
        mtp_loss_weight=0.0,
        per_loop_aux_weights=_exp_loop_weights(5, 3.0),
        max_position_embeddings=int(shape.get("max_position_embeddings", 262_144)),
        rope_theta=float(shape.get("rope_theta", 10_000.0)),
        rope_scaling=shape.get("rope_scaling") or {
            "type": "yarn",
            "factor": 32.0,
            "original_max_position_embeddings": 8192,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
        },
        attn_mscale=float(shape.get("attn_mscale", 1.0)),
        loop_sliding_window=shape.get("loop_sliding_window", 8192),
    )


def _latest_vision_ckpt(ckpt_dir: str) -> str | None:
    import glob
    import re

    best_step = -1
    best_path: str | None = None
    for path in glob.glob(os.path.join(ckpt_dir, "osrt_vision_step_*.pt")):
        m = re.search(r"osrt_vision_step_(\d+)\.pt$", path)
        if m and int(m.group(1)) > best_step:
            best_step = int(m.group(1))
            best_path = path
    return best_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OSRT-Ostinato Vision Bolt-On Trainer")
    p.add_argument("--stage", choices=("align", "sft"), required=True)
    p.add_argument(
        "--init-lm-ckpt", required=True,
        help="Path to OSRTForCausalLM checkpoint (.pt)",
    )
    p.add_argument(
        "--init-projector-ckpt", default=None,
        help="Stage 1 projector checkpoint for Stage 2",
    )
    p.add_argument("--tokenizer-path", default="./tokenizer")
    p.add_argument("--vision-model", default=None, help="Override SigLIP-2 HF model id")
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--hf-repo", default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--ckpt-interval", type=int, default=None)
    p.add_argument("--no-wandb", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cfg = VisionAlignConfig() if args.stage == "align" else VisionSFTConfig()
    if args.vision_model:
        cfg.vision_model_name = args.vision_model
    if args.total_steps:
        cfg.total_steps = args.total_steps
        cfg.warmup_steps = min(cfg.warmup_steps, max(1, cfg.total_steps // 10))
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.grad_accum_steps:
        cfg.grad_accum_steps = args.grad_accum_steps
    if args.seq_len:
        cfg.seq_len = args.seq_len
    if args.ckpt_interval:
        cfg.ckpt_interval = args.ckpt_interval

    tok = AutoTokenizer.from_pretrained(args.tokenizer_path)
    image_token_id = int(tok.convert_tokens_to_ids(IMAGE))
    image_processor = AutoImageProcessor.from_pretrained(cfg.vision_model_name)

    lm_ckpt = torch.load(args.init_lm_ckpt, map_location="cpu", weights_only=False)
    lm_cfg = _resolve_lm_config(lm_ckpt, args.tokenizer_path)
    lm = OSRTForCausalLM(lm_cfg)
    load_model_state_or_raise(
        lm, lm_ckpt["model_state_dict"],
        context=f"vision init {args.init_lm_ckpt}",
        allow_rope_recompute=True,
    )

    v_cfg = VisionConfig(
        vision_model_name=cfg.vision_model_name,
        lm_hidden_size=lm_cfg.dim,
        pixel_shuffle_scale=cfg.pixel_shuffle_scale,
        freeze_vision_encoder=cfg.freeze_vision_encoder,
        unfreeze_last_n_vision_blocks=cfg.unfreeze_last_n_vision_blocks,
    )
    model = OSRTVisionForCausalLM.from_pretrained_vision(
        lm, v_cfg, image_token_id, torch_dtype=amp_dtype,
    )
    if args.init_projector_ckpt:
        model.load_vision_checkpoint(
            args.init_projector_ckpt, map_location="cpu", load_lm=False,
        )
    model.apply_freeze_policy(freeze_lm=cfg.freeze_lm)
    # Keep trainable parameters in fp32 master precision (bf16 autocast in forward)
    # so small LRs like `lm_lr=1e-5` do not round to zero; cast only frozen subtrees
    # to bf16 on CUDA to save VRAM.
    model.vision_encoder.to(device=device, dtype=amp_dtype)
    model.projector.to(device=device, dtype=torch.float32)
    if cfg.freeze_lm:
        model.language_model.to(device=device, dtype=amp_dtype)
    else:
        model.language_model.to(device=device, dtype=torch.float32)
        model.language_model.model._osrt_grad_ckpt = device.type == "cuda"
    model.language_model.set_moe_telemetry(False)

    v_enc_cfg = getattr(model.vision_encoder, "config", None)
    img_sz = int(getattr(v_enc_cfg, "image_size", 384))
    patch_sz = int(getattr(v_enc_cfg, "patch_size", 14))
    n_vis = num_visual_tokens(img_sz, patch_sz, cfg.pixel_shuffle_scale)

    if args.stage == "align":
        param_groups = [
            {
                "params": list(model.projector.parameters()),
                "lr": cfg.peak_lr,
                "base_lr": cfg.peak_lr,
                "min_lr": cfg.min_lr,
            },
        ]
        mm_specs = cfg.datasets
        text_specs = None
        text_prob = 0.0
    else:
        lm_params = [
            p for p in model.language_model.parameters() if p.requires_grad
        ]
        param_groups = [
            {
                "params": list(model.projector.parameters()),
                "lr": cfg.projector_lr,
                "base_lr": cfg.projector_lr,
                "min_lr": cfg.projector_lr * cfg.min_lr_ratio,
            },
            {
                "params": lm_params,
                "lr": cfg.lm_lr,
                "base_lr": cfg.lm_lr,
                "min_lr": cfg.lm_lr * cfg.min_lr_ratio,
            },
        ]
        mm_specs = cfg.multimodal_datasets
        text_specs = FullSFTV2Config().phases["sft"]["datasets"]
        text_prob = cfg.text_replay_weight

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

    sync = None
    if args.hf_repo:
        from scripts import hf_ckpt_sync as sync
        sync.pull_latest(args.hf_repo, args.ckpt_dir, "osrt_vision")

    start_step = 0
    resume_path = _latest_vision_ckpt(args.ckpt_dir)
    if resume_path is not None:
        rck = model.load_vision_checkpoint(
            resume_path, map_location="cpu", load_lm=(args.stage == "sft"),
        )
        if "optimizer_state_dict" in rck:
            optimizer.load_state_dict(rck["optimizer_state_dict"])
        start_step = int(rck.get("step", 0))
        print(
            f"[vision-{args.stage}] resumed from {resume_path} (step {start_step})",
            flush=True,
        )

    ds = StreamingVisionDataset(
        mm_specs, tok, image_processor, n_vis, cfg.seq_len,
        tokenizer_path=args.tokenizer_path,
        text_replay_specs=text_specs, text_replay_prob=text_prob,
    )
    loader = DataLoader(
        ds, batch_size=cfg.batch_size,
        collate_fn=VisionCollator(pad_token_id=int(tok.pad_token_id or 0)),
    )
    data_iter = iter(loader)

    wandb_run = None
    if not args.no_wandb and os.environ.get("WANDB_API_KEY"):
        import wandb
        wandb_run = wandb.init(
            project="osrt", name=cfg.wandb_run_name, config=vars(cfg),
        )

    model.train()
    if cfg.freeze_vision_encoder:
        model.vision_encoder.eval()
    if cfg.freeze_lm:
        model.language_model.eval()
    t0 = time.time()
    for step in range(start_step + 1, cfg.total_steps + 1):
        for g in optimizer.param_groups:
            g["lr"] = _cosine_lr(
                step - 1, cfg.total_steps, cfg.warmup_steps,
                g["base_lr"], g["min_lr"],
            )
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            batch = next(data_iter)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pv = batch["pixel_values"]
            pixel_values = (
                pv.to(device, dtype=amp_dtype) if pv is not None else None
            )
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda",
            ):
                out = model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    labels=labels,
                    attention_mask=attention_mask,
                )
                loss = out.loss / cfg.grad_accum_steps
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0,
        )
        optimizer.step()

        if step % cfg.log_interval == 0 or step == start_step + 1:
            elapsed = time.time() - t0
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"[vision-{args.stage}] step {step}/{cfg.total_steps} | "
                f"loss {step_loss:.4f} | lr {cur_lr:.2e} | "
                f"elapsed {elapsed/60:.1f}m",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log(
                    {"vision/loss": step_loss, "vision/lr": cur_lr},
                    step=step,
                )

        if step % cfg.ckpt_interval == 0 or step == cfg.total_steps:
            ckpt_path = os.path.join(args.ckpt_dir, f"osrt_vision_step_{step}.pt")
            tmp_path = f"{ckpt_path}.tmp"
            is_final = step == cfg.total_steps
            extra_meta: dict = {"config": lm_cfg.to_dict()}
            if not is_final:
                extra_meta["optimizer_state_dict"] = optimizer.state_dict()
            model.save_vision_checkpoint(
                tmp_path,
                include_lm=(args.stage == "sft"),
                step=step,
                extra=extra_meta,
            )
            os.replace(tmp_path, ckpt_path)
            print(f"[vision-{args.stage}] saved {ckpt_path}", flush=True)
            if is_final:
                for old in os.listdir(args.ckpt_dir):
                    if (
                        old.startswith("osrt_vision_step_")
                        and old.endswith(".pt")
                        and old != os.path.basename(ckpt_path)
                    ):
                        os.remove(os.path.join(args.ckpt_dir, old))
            if sync is not None:
                if not sync.flush(
                    args.hf_repo, args.ckpt_dir, "osrt_vision",
                    keep_remote=(1 if is_final else 2),
                ):
                    raise RuntimeError(
                        f"[vision-{args.stage}] HF flush failed for {ckpt_path}"
                    )


if __name__ == "__main__":
    main()
    os._exit(0)
