"""Soup midtrain checkpoints from an HF mirror and score each + the soup on the
held-out slice (plain PyTorch, any CUDA card; Colab-friendly).

    PYTHONPATH=src python scripts/soup.py --repo HallD/OSRT-Ostinato-midtrain-v4 \\
        --ckpts osrt_step_12500.pt,osrt_step_13000.pt,osrt_step_13500.pt --push

Saves `osrt_soup_<steps>.pt` (weights only, step = highest) next to the
downloads and, with --push, uploads it to the repo under soup/.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from osrt.config import OSRTConfig  # noqa: E402
from osrt.model import OSRTForCausalLM  # noqa: E402
from osrt.presets import OSRT_V7, build_config  # noqa: E402
from osrt.soup import average_state_dicts  # noqa: E402
from osrt.train import (  # noqa: E402
    load_model_state_or_raise,
    run_eval,
    run_sft_eval,
)
from osrt.train_config import FullSFTV2Config  # noqa: E402
from osrt.train_main import _exp_loop_weights  # noqa: E402


def _config_from_checkpoint(ck: dict, tok) -> OSRTConfig:
    """Reconstruct exact OSRTConfig from saved `config` or `model_shape`."""
    saved_cfg = ck.get("config")
    if isinstance(saved_cfg, dict) and saved_cfg:
        return OSRTConfig.from_dict(saved_cfg)
    shape = ck.get("model_shape") or {}
    real = len(tok)
    assert real == OSRT_V7["real_vocab_size"], real
    return build_config(
        vocab_size=((real + 127) // 128) * 128,
        real_vocab_size=real,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        fused_cross_entropy_chunks=8,
        router_bias_in_gates=bool(shape.get("router_bias_in_gates", True)),
        mtp_loss_weight=0.0,
        per_loop_aux_weights=_exp_loop_weights(5, 3.0),
        max_position_embeddings=int(shape.get("max_position_embeddings", 262_144)),
        rope_theta=float(shape.get("rope_theta", 10_000.0)),
        rope_scaling=shape.get("rope_scaling"),
        attn_mscale=float(shape.get("attn_mscale", 1.0)),
        loop_sliding_window=shape.get("loop_sliding_window"),
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="")
    p.add_argument(
        "--ckpts", default="",
        help="comma-separated file names in --repo, or cross-repo specs 'org/repo::file.pt'",
    )
    p.add_argument(
        "--local-ckpts", default="",
        help="comma-separated local checkpoint paths (skips HF download)",
    )
    p.add_argument(
        "--weights", default="",
        help="optional comma-separated non-negative weights (normalised to sum=1)",
    )
    p.add_argument(
        "--out-name", default="",
        help="optional output soup filename (default: osrt_soup_<steps>.pt)",
    )
    p.add_argument("--tokenizer", default="./tokenizer")
    p.add_argument("--local-dir", default="./checkpoints/soup")
    p.add_argument("--eval-steps", type=int, default=20)
    p.add_argument("--eval-seq-len", type=int, default=8192)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--sft-eval", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--push", action="store_true")
    args = p.parse_args(argv)

    os.makedirs(args.local_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    paths: list[tuple[str, str]] = []
    if args.local_ckpts:
        for lp in args.local_ckpts.split(","):
            lp = lp.strip()
            if lp:
                paths.append((os.path.basename(lp), lp))
    else:
        if not args.ckpts:
            raise SystemExit("Provide either --local-ckpts or --ckpts")
        for spec in args.ckpts.split(","):
            spec = spec.strip()
            if not spec:
                continue
            if "::" in spec:
                src_repo, fname = spec.split("::", 1)
                src_repo, fname = src_repo.strip(), fname.strip()
                dl_dir = os.path.join(args.local_dir, "dl", src_repo.replace("/", "__"))
                label = f"{src_repo.split('/')[-1]}/{fname}"
            else:
                if not args.repo:
                    raise SystemExit("--repo is required for bare checkpoint names")
                src_repo, fname = args.repo, spec
                dl_dir = args.local_dir
                label = fname
            paths.append((label, hf_hub_download(src_repo, fname, local_dir=dl_dir)))

    weights: list[float] | None = None
    if args.weights.strip():
        weights = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
        if len(weights) != len(paths):
            raise SystemExit(
                f"--weights count ({len(weights)}) != checkpoints ({len(paths)})"
            )

    sds, steps = {}, []
    cfg: OSRTConfig | None = None
    last_shape = None
    last_stage = None
    for n, path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = _config_from_checkpoint(ck, tok)
        last_shape = ck.get("model_shape")
        last_stage = ck.get("training_stage")
        sds[n] = ck["model_state_dict"]
        steps.append(int(ck.get("step", 0)))
        del ck
    assert cfg is not None, "No checkpoints provided"
    names = [n for n, _ in paths]
    if args.out_name.strip():
        soup_name = os.path.basename(args.out_name.strip())
        if not soup_name.endswith(".pt"):
            soup_name += ".pt"
    else:
        soup_name = "osrt_soup_" + "_".join(str(s) for s in steps) + ".pt"
    sds[soup_name] = average_state_dicts([sds[n] for n in names], weights=weights)

    results: dict[str, dict[str, float]] = {}
    if not args.skip_eval:
        model = OSRTForCausalLM(cfg)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sft_cfg = FullSFTV2Config() if args.sft_eval else None
        for name, sd in sds.items():
            t0 = time.time()
            load_model_state_or_raise(
                model, sd, context=f"soup {name}", allow_rope_recompute=True,
            )
            model.to(device).eval()
            m = run_eval(
                model, args.tokenizer, args.eval_seq_len, args.eval_batch_size,
                args.eval_steps, device,
            )
            entry = {"fineweb_loss": m["eval/loss"], "fineweb_ppl": m["eval/perplexity"]}
            sft_msg = ""
            if sft_cfg is not None:
                sm = run_sft_eval(
                    model, args.tokenizer, sft_cfg.holdout_datasets(),
                    sft_cfg.sft_eval_seq_len, sft_cfg.sft_eval_batch_size,
                    sft_cfg.sft_eval_steps, device,
                    pack_eos_boundaries=True,
                )
                entry["sft_holdout_loss"] = sm["sft/holdout_loss"]
                sft_msg = f" | sft_holdout {sm['sft/holdout_loss']:.4f}"
            results[name] = entry
            print(
                f"{name:34s} fineweb {m['eval/loss']:.4f} ppl {m['eval/perplexity']:.1f}"
                f"{sft_msg} ({time.time() - t0:.0f}s)",
                flush=True,
            )
            model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out = os.path.join(args.local_dir, soup_name)
    torch.save(
        {
            "step": max(steps),
            "config": cfg.to_dict(),
            "model_shape": last_shape,
            "training_stage": last_stage,
            "model_state_dict": sds[soup_name],
            "soup_of": names,
            "soup_weights": weights,
            "heldout": results,
        },
        out,
    )
    print(f"saved {out}", flush=True)
    if args.push:
        if not args.repo:
            raise SystemExit("--push requires --repo")
        HfApi().upload_file(
            path_or_fileobj=out,
            path_in_repo=f"soup/{soup_name}",
            repo_id=args.repo,
            commit_message=soup_name,
        )
        print(f"pushed {args.repo}/soup/{soup_name}", flush=True)


if __name__ == "__main__":
    main()
