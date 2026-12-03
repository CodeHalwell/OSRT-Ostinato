"""Direct zero-gap evaluation of exported Track Q quantised `.safetensors` bundles.

Reconstructs weights directly from each exported `export/osrt_v7_<mode>.safetensors`
+ `export/osrt_v7_<mode>_manifest.json` (plus optional bf16 baseline checkpoint)
and measures:
  1. Held-out FineWeb-Edu validation loss & perplexity (`20` batches x `8192` tok)
  2. Full 24-probe `eval_weaknesses.py` pass rate & category breakdown
  3. Exact bundle size (MB) and mean weight reconstruction relative error

Usage (Modal H100):
    MODAL_PROFILE=inference-syn .venv/bin/modal run --detach scripts/eval_quant_bundles.py \\
        --base-repo HallD/OSRT-Ostinato-long-rag-refresh \\
        --base-file osrt_final.pt \\
        --modes q4,nvfp4,q2
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP = "osrt-v7-eval-quant"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .pip_install("torch==2.15.0")
    .pip_install(
        "transformers==5.3.0",
        "datasets==4.6.1",
        "triton~=3.9.0",
        "tokenizers==0.22.2",
        "safetensors==0.7.0",
        "huggingface_hub>=0.35",
        "numpy",
    )
    .add_local_dir("src", "/root/src")
    .add_local_dir("tokenizer", "/root/tokenizer")
    .add_local_dir("scripts", "/root/scripts")
)
app = modal.App(APP, image=image)


def build_dequant_eval_checkpoint(
    weight_path: str | Path,
    manifest_path: str | Path,
    base_config: dict[str, Any],
    out_ckpt: str | Path,
) -> dict[str, Any]:
    """Load an exported packed bundle + manifest and write a strict-loadable
    dequantised `.pt` checkpoint for exact downstream evaluation."""
    import torch
    from safetensors.torch import load_file

    from scripts.export_quant import dequantise_exported_state_dict

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    packed = load_file(str(weight_path), device="cpu")
    deq_sd = dequantise_exported_state_dict(packed, manifest)
    eval_cfg = dict(base_config)
    eval_cfg["num_mtp_heads"] = 0
    payload = {
        "step": 0,
        "mode": manifest.get("mode"),
        "group_size": manifest.get("group_size"),
        "config": eval_cfg,
        "model_state_dict": deq_sd,
    }
    torch.save(payload, str(out_ckpt))
    return manifest


@app.function(
    gpu="H100",
    timeout=45 * 60,
    secrets=[modal.Secret.from_name("hf-secret")],
)
def eval_bundles(
    base_repo: str = "HallD/OSRT-Ostinato-long-rag-refresh",
    base_file: str = "osrt_final.pt",
    modes: str = "q4,nvfp4,q2",
    repo_prefix: str = "HallD/OSRT-Ostinato-v7-qat-",
    eval_steps: int = 20,
    eval_seq_len: int = 8192,
    eval_batch_size: int = 2,
    run_base_fineweb: bool = True,
) -> dict[str, Any]:
    sys.path.insert(0, "/root/src")
    sys.path.insert(0, "/root")

    import torch
    from huggingface_hub import HfApi, hf_hub_download

    from osrt.config import OSRTConfig
    from osrt.model import OSRTForCausalLM
    from osrt.train import load_model_state_or_raise, run_eval

    device = torch.device("cuda")
    api = HfApi()

    base_path = hf_hub_download(base_repo, base_file, local_dir="/tmp/eval_base")
    base_ck = torch.load(base_path, map_location="cpu", weights_only=False)
    base_cfg_dict = dict(base_ck["config"])
    base_cfg_dict["fused_cross_entropy_chunks"] = 8

    report: dict[str, Any] = {
        "base": f"{base_repo}/{base_file}",
        "eval_steps": eval_steps,
        "eval_seq_len": eval_seq_len,
        "results": {},
    }

    if run_base_fineweb:
        t0 = time.time()
        cfg = OSRTConfig.from_dict(base_cfg_dict)
        model = OSRTForCausalLM(cfg)
        load_model_state_or_raise(
            model, base_ck["model_state_dict"], context="base bf16",
            allow_rope_recompute=True,
        )
        model.to(device=device, dtype=torch.bfloat16).eval()
        m = run_eval(
            model, "/root/tokenizer", eval_seq_len, eval_batch_size,
            eval_steps, device,
        )
        fw_loss = float(m["eval/loss"])
        report["results"]["bf16"] = {
            "total_mb": round(
                sum(t.numel() * 2 for t in base_ck["model_state_dict"].values()) / (1024 ** 2), 2,
            ),
            "mean_rel_error": 0.0,
            "fineweb_loss": round(fw_loss, 5),
            "fineweb_ppl": round(math.exp(fw_loss), 3),
            "sec": round(time.time() - t0, 1),
        }
        del model
        torch.cuda.empty_cache()
        print(
            f"[bf16] fineweb={fw_loss:.4f} (ppl={math.exp(fw_loss):.2f})",
            flush=True,
        )
    del base_ck

    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}
    for mode in [m.strip() for m in modes.split(",") if m.strip()]:
        t0 = time.time()
        repo = f"{repo_prefix}{mode}"
        w_path = hf_hub_download(
            repo, f"export/osrt_v7_{mode}.safetensors",
            local_dir=f"/tmp/eval_{mode}",
        )
        m_path = hf_hub_download(
            repo, f"export/osrt_v7_{mode}_manifest.json",
            local_dir=f"/tmp/eval_{mode}",
        )
        deq_ckpt = f"/tmp/osrt_v7_{mode}_dequant_eval.pt"
        manifest = build_dequant_eval_checkpoint(
            w_path, m_path, base_cfg_dict, deq_ckpt,
        )

        # 1. Exact FineWeb validation loss on reconstructed exported weights
        ck = torch.load(deq_ckpt, map_location="cpu", weights_only=False)
        cfg = OSRTConfig.from_dict(ck["config"])
        model = OSRTForCausalLM(cfg)
        load_model_state_or_raise(
            model, ck["model_state_dict"], context=f"export {mode}",
            allow_rope_recompute=True,
        )
        del ck
        model.to(device=device, dtype=torch.bfloat16).eval()
        fw = run_eval(
            model, "/root/tokenizer", eval_seq_len, eval_batch_size,
            eval_steps, device,
        )
        fw_loss = float(fw["eval/loss"])
        del model
        torch.cuda.empty_cache()

        # 2. Exact 24-probe weakness suite on reconstructed exported weights
        weak_json = f"/tmp/weaknesses_qat_{mode}.json"
        subprocess.run(
            [
                sys.executable,
                "/root/scripts/eval_weaknesses.py",
                "--ckpt", deq_ckpt,
                "--tokenizer", "/root/tokenizer",
                "--device", "cuda",
                "--out", weak_json,
            ],
            env=env,
            check=True,
        )
        weak_res = json.loads(Path(weak_json).read_text(encoding="utf-8"))
        api.upload_file(
            path_or_fileobj=weak_json,
            path_in_repo=f"evals/weaknesses_qat_{mode}.json",
            repo_id=repo,
            repo_type="model",
            commit_message=f"Add exported {mode} weakness eval",
        )

        entry = {
            "repo": repo,
            "total_mb": manifest.get("total_mb"),
            "mean_rel_error": manifest.get("mean_rel_error"),
            "mb_by_scheme": manifest.get("mb_by_scheme"),
            "fineweb_loss": round(fw_loss, 5),
            "fineweb_ppl": round(math.exp(fw_loss), 3),
            "weaknesses_passed": weak_res.get("total_passed"),
            "weaknesses_total": weak_res.get("total_probes"),
            "weaknesses_pass_rate": weak_res.get("pass_rate"),
            "weaknesses_categories": weak_res.get("categories"),
            "sec": round(time.time() - t0, 1),
        }
        report["results"][mode] = entry
        mode_summary = f"/tmp/export_eval_{mode}.json"
        Path(mode_summary).write_text(json.dumps(entry, indent=2), encoding="utf-8")
        api.upload_file(
            path_or_fileobj=mode_summary,
            path_in_repo=f"evals/export_eval_{mode}.json",
            repo_id=repo,
            repo_type="model",
            commit_message=f"Add exported {mode} FineWeb + weakness summary",
        )
        print(
            f"[{mode}] {entry['total_mb']} MB | rel_err={entry['mean_rel_error']} | "
            f"fineweb={fw_loss:.4f} (ppl={math.exp(fw_loss):.2f}) | "
            f"weaknesses={entry['weaknesses_passed']}/{entry['weaknesses_total']}",
            flush=True,
        )

    out_summary = "/tmp/qat_comparison.json"
    Path(out_summary).write_text(json.dumps(report, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=out_summary,
        path_in_repo="evals/qat_comparison.json",
        repo_id=base_repo,
        repo_type="model",
        commit_message="Add bf16 vs exported q4/nvfp4/q2 comparison report",
    )
    return report


@app.local_entrypoint()
def main(
    base_repo: str = "HallD/OSRT-Ostinato-long-rag-refresh",
    base_file: str = "osrt_final.pt",
    modes: str = "q4,nvfp4,q2",
    eval_steps: int = 20,
) -> None:
    res = eval_bundles.remote(
        base_repo=base_repo, base_file=base_file, modes=modes, eval_steps=eval_steps,
    )
    print(json.dumps(res, indent=2))
