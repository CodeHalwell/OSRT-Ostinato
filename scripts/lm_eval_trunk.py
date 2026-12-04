"""lm-evaluation-harness pass over a trunk checkpoint, GPU-side (Modal).

Runs on `main` with `legacy_gates=True` (the trunk's routing function).

    MODAL_PROFILE=danielhalwell uv run modal run scripts/lm_eval_trunk.py \\
        --ckpt osrt_final.pt --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande \\
        --limit 0

Results land in /vol/evals/<ckpt>_<tag>.json on the workspace volume and the
summary table is printed. `--limit 0` means the full task.
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "HF_ALLOW_CODE_EVAL": "1", "TORCHINDUCTOR_CACHE_DIR": "/vol/inductor_cache"})
    .pip_install(
        "torch==2.15.0",  # PyPI wheel, CUDA 13.2 (PROGRESS §9f)
    )
    .pip_install(
        "transformers==5.3.0", "datasets>=4.8.0", "triton~=3.9.0",
        "tokenizers==0.22.2", "safetensors==0.7.0", "huggingface_hub>=0.35", "numpy",
        "lm-eval>=0.4.11", "wandb==0.25.1", "langdetect", "immutabledict", "nltk",
    )
    .run_commands(
        "python -c \"import nltk; nltk.download('punkt'); "
        "nltk.download('punkt_tab')\""
    )
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), "/root/src")
    .add_local_dir(
        str(Path(__file__).resolve().parent.parent / "tokenizer"), "/root/tokenizer")
)
vol = modal.Volume.from_name("osrt-v7-ladder-ckpt", create_if_missing=True)
app = modal.App("osrt-lm-eval", image=image)
EVAL_VERSION = "2.0"


@app.function(gpu="H100", timeout=4 * 3600, volumes={"/vol": vol}, memory=32768,
              secrets=[modal.Secret.from_name("hf-secret")])
def evaluate(ckpt: str, tasks: str, limit: int, tag: str, num_fewshot: int | None,
             batch_size: int, max_gen_toks: int, hf_repo: str,
             log_samples: bool = True, gen_prefix: str = "",
             legacy_gates: bool = True, keep_text: bool = False,
             hf_subdir: str = "trunk", chat: bool = False,
             fast: bool = False, git_sha: str = "") -> str:
    import json
    import os
    import time

    os.environ["HF_HUB_DISABLE_XET"] = "1"

    sys.path.insert(0, "/root/src")
    from lm_eval import simple_evaluate

    from osrt.eval_provenance import collect_eval_provenance
    from osrt.lm_eval_wrapper import OSRTLMEval

    vol.reload()
    sub = hf_subdir.strip("/")
    rel = f"{sub}/{ckpt}" if sub else ckpt
    path = f"/vol/{rel}"
    if not os.path.exists(path) and hf_repo:
        # Not on this workspace's volume: pull the full checkpoint from the
        # private HF mirror (Modal -> HF is fast; the laptop path is not).
        from huggingface_hub import hf_hub_download
        print(f"[lm_eval] {path} absent; downloading {rel} from "
              f"{hf_repo}", flush=True)
        path = hf_hub_download(hf_repo, rel, local_dir="/root/ckpt")
    assert os.path.exists(path), path
    wrapper = OSRTLMEval(ckpt_path=path, tokenizer_path="/root/tokenizer",
                         batch_size=batch_size, base_model=not chat,
                         max_gen_toks=max_gen_toks,
                         gen_prefix=gen_prefix.encode().decode("unicode_escape"),
                         legacy_gates=legacy_gates, fast=fast)
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    t0 = time.time()
    res = simple_evaluate(model=wrapper, tasks=task_list,
                          limit=(None if limit == 0 else limit),
                          num_fewshot=num_fewshot, log_samples=log_samples,
                          confirm_run_unsafe_code=True)
    results = res.get("results", {})
    # Complete per-item outcomes (every doc, every metric) so checkpoints can
    # be compared with paired statistics later; prompt/response text only
    # with keep_text (it is large for the multiple-choice sets).
    samples = {}
    if log_samples:
        skip = {"arguments", "resps", "filtered_resps", "prompt_hash",
                "target_hash", "doc"}
        for task, rows in (res.get("samples") or {}).items():
            out_rows = []
            for r in rows:
                rec = {k: v for k, v in r.items() if k not in skip}
                rec["target"] = str(r.get("target"))
                if keep_text:
                    rec["prompt"] = str((r.get("arguments") or [[""]])[0][0])
                    rec["resps"] = [str(x) for x in (r.get("resps") or [])]
                    rec["filtered_resps"] = [str(x) for x in
                                             (r.get("filtered_resps") or [])]
                out_rows.append(rec)
            samples[task] = out_rows
    os.makedirs("/vol/evals", exist_ok=True)
    out = f"/vol/evals/{ckpt.removesuffix('.pt')}_{tag}.json"
    provenance = collect_eval_provenance(
        path,
        "lm_eval_trunk",
        EVAL_VERSION,
        settings={
            "ckpt": ckpt,
            "hf_repo": hf_repo,
            "hf_subdir": hf_subdir,
            "tasks": task_list,
            "limit": limit,
            "tag": tag,
            "num_fewshot": num_fewshot,
            "batch_size": batch_size,
            "max_gen_toks": max_gen_toks,
            "legacy_gates": legacy_gates,
            "chat": chat,
            "fast": fast,
        },
        git_sha=git_sha or None,
    )
    with open(out, "w") as f:
        json.dump({"ckpt": ckpt, "tasks": task_list, "limit": limit,
                   "num_fewshot": num_fewshot, "results": results,
                   "provenance": provenance,
                   "wrapper_config": wrapper.resolved_config,
                   "task_configs": res.get("configs"),
                   "versions": res.get("versions"),
                   "n_samples": res.get("n-samples"),
                   "lm_eval_config": res.get("config"),
                   "samples": samples, "secs": time.time() - t0}, f, indent=1,
                  default=str)
    vol.commit()
    if hf_repo:
        from huggingface_hub import HfApi
        HfApi().upload_file(
            path_or_fileobj=out,
            path_in_repo=f"evals/{os.path.basename(out)}",
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Add lm-eval {tag} for {ckpt}",
        )
    lines = [f"{ckpt} | limit={limit or 'full'} | fewshot={num_fewshot} | "
             f"{time.time() - t0:.0f}s | -> {out}"]
    for task, r in results.items():
        keep = {k: v for k, v in r.items()
                if any(k.startswith(m) for m in (
                    "acc", "exact_match", "pass@", "prompt_level_", "inst_level_",
                ))
                and "stderr" not in k}
        cells = [f"{k}={v:.4f}" for k, v in keep.items() if isinstance(v, (int, float))]
        lines.append(f"  {task:22s} " + "  ".join(cells))
    if keep_text:
        for task, rows in samples.items():
            for r in rows[:3]:
                lines.append(f"--- {task} sample | target={r['target'][:80]!r}")
                lines.append("PROMPT TAIL: " + repr(r["prompt"][-200:]))
                lines.append("RESP: " + repr(r["resps"][0] if r["resps"] else ""))
    return "\n".join(lines)


@app.local_entrypoint()
def main(ckpt: str = "osrt_final.pt",
         tasks: str = "hellaswag,arc_easy,arc_challenge,piqa,winogrande",
         limit: int = 0, tag: str = "base", num_fewshot: int = -1,
         batch_size: int = 8, max_gen_toks: int = 256,
         hf_repo: str = "HallD/OSRT-Ostinato-trunk", log_samples: bool = True,
         gen_prefix: str = "", legacy_gates: bool = True, keep_text: bool = False,
         hf_subdir: str = "trunk", chat: bool = False, fast: bool = False,
         spawn: bool = False):
    """--chat: v7 chat mode (render_chat wrap, <|end_turn|> stop, boxed/code
    extraction) for SFT'd checkpoints; --hf-subdir sft pulls `sft/<ckpt>`.
    --fast: compiled forward (8x decode; inductor cache on the volume).
    --spawn: use `evaluate.spawn(...)` and exit immediately without `.get()`.

    Run detached generation tasks with `modal run --detach ... --spawn`: under
    Modal 1.3.5, `--detach` does not detach `.remote()` calls inside a
    `local_entrypoint`, so a disconnected client cancels `.remote()` inputs."""
    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from osrt.eval_provenance import resolve_git_sha

    args = (ckpt, tasks, limit, tag,
            None if num_fewshot < 0 else num_fewshot,
            batch_size, max_gen_toks, hf_repo, log_samples,
            gen_prefix, legacy_gates, keep_text, hf_subdir, chat,
            fast, resolve_git_sha())
    if spawn:
        call = evaluate.spawn(*args)
        print(f"Spawned detached Modal FunctionCall: {call.object_id}")
        return
    print(evaluate.remote(*args))
