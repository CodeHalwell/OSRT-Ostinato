"""Modal entry point — v7 ladder runs.

Deliberately narrow. The v6 app.py dispatched a registry of ~20 stages
(pretrain, midtrain x3, SFT v1-v4, GRPO x4, evals); none of those pipelines
survived into v7, so rebuilding that surface would be recreating debt. This
runs the trunk, its 30-step gate, and the ladder arms.

    modal run --detach app.py --trunk-run        # THE run, detached, resumable
    modal run --detach app.py --trunk-run --hf-repo u/r   # ...also mirrored to HF
    modal run --detach app.py --trunk-run --trunk-steps 2000 --micro-batch-scale 0.5
    modal run app.py --sanity                    # 30-step gate
    modal run --detach app.py --arm a --spawn    # one ladder arm: a b c dense hra g4

    --detach is REQUIRED with --trunk-run / --spawn: without it the CLI stops the
    ephemeral app the moment the entrypoint returns and cancels the spawned call
    ("Stopping app - local entrypoint completed."). Bit the first ladder launch.

The trunk is ~45 h against Modal's 24 h function ceiling: when the trainer
returns "rescued" at the 23 h boundary, `trunk` spawns itself again with the
same arguments, and every link logs to ONE W&B run whose id is persisted at
/vol/trunk/wandb_run_id.txt (or given with --wandb-run-id).

Each arm is a separate invocation on purpose: with N x $30 workspaces the arms
run in parallel, one per workspace, and a arm that dies takes only itself down.

Secrets required: `hf-secret` (HF_TOKEN) and `wandb-secret` (WANDB_API_KEY) —
the names every existing workspace already carries from v6.
"""
from __future__ import annotations

import modal

APP = "osrt-v7-ladder"
GPU = "H100"  # ladder arms + sanity
TRUNK_GPU = "B200"  # trunk: 192 GB -> 32K tokens/micro-batch, ~33K tok/s (roadmap §13b)
TIMEOUT_H = 8
TRUNK_TIMEOUT_H = 24   # Modal's ceiling; the trunk chains across invocations

# Image ported from the v6 app.py that trained the whole v6 lineage. Two parts
# are load-bearing, learned the hard way:
#   * torch 2.10.0+cu128 from the PyTorch index. The first ladder launch pinned
#     torch==2.8.0 and every arm died in Inductor's C++ codegen at the first
#     compiled forward ("'zuf3' was not declared in this scope"): 2.8.0 cannot
#     emit unbacked *float* symbols, which the router telemetry's .item() calls
#     become under capture_scalar_outputs (needed for grouped GEMM). v6 ran the
#     same code path on 2.10 without incident.
#   * TOKENIZERS_PARALLELISM=false and expandable_segments — a fork deadlock at
#     "Fetching first batch..." and a fragmentation OOM respectively, both seen
#     on v6 and both fixed by these.
base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .pip_install(
        "torch==2.15.0",  # PyPI wheel, CUDA 13.2 (PROGRESS §9f)
    )
    .pip_install(
        "transformers==5.3.0",
        "datasets==4.6.1",
        "triton~=3.9.0",
        "wandb==0.25.1",
        "tokenizers==0.22.2",
        "safetensors==0.7.0",
        "huggingface_hub>=0.35",
        "numpy",
    )
)
image = (
    base_image
    .add_local_dir("src", "/root/src")
    .add_local_dir("tokenizer", "/root/tokenizer")
    .add_local_dir("scripts", "/root/scripts")
)

app = modal.App(APP, image=image)
vol = modal.Volume.from_name("osrt-v7-ladder-ckpt", create_if_missing=True)


@app.function(
    gpu=GPU,
    timeout=TIMEOUT_H * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def ladder_arm(arm: str, total_steps: int, seq_len: int) -> dict:
    """Run one G3a arm. Active params are identical across arms; only the
    expert count (and hence total) changes, so any loss-per-token difference
    is attributable to total capacity alone."""
    import os
    import sys

    sys.path.insert(0, "/root/src")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch

    from osrt.presets import LADDER_ARMS, build_config
    from osrt.train import run_training
    from osrt.train_config import PretrainConfig

    if arm not in LADDER_ARMS:
        raise SystemExit(f"unknown arm {arm!r}; expected one of {list(LADDER_ARMS)}")

    cfg = build_config(LADDER_ARMS[arm])
    with torch.device("meta"):
        from osrt.model import OSRTForCausalLM
        n_total = sum(p.numel() for p in OSRTForCausalLM(cfg).parameters())
    print(f"[ladder {arm}] experts={cfg.num_routed_experts} total={n_total:,}",
          flush=True)

    train_cfg = PretrainConfig()
    train_cfg.total_steps = total_steps
    train_cfg.warmup_steps = max(total_steps // 20, 10)
    # WSD's stable phase is the point of the switch, but a ladder arm is a
    # COMPLETE short run, not a chunk of a longer one — so it should anneal.
    train_cfg.lr_schedule = "wsd"
    train_cfg.wsd_decay_frac = 0.3
    train_cfg.dataloader_num_workers = 0  # workers SIGABRT at phase switch; see git log
    train_cfg.wandb_run_name = f"osrt-v7-ladder-{arm}"
    for phase in getattr(train_cfg, "phases", {}).values():
        if isinstance(phase, dict) and "seq_len" in phase:
            phase["seq_len"] = seq_len

    ckpt_dir = f"/vol/ladder_{arm}"
    os.makedirs(ckpt_dir, exist_ok=True)

    class _Vol:
        def commit(self) -> None:
            vol.commit()

    run_training(
        model_config=cfg,
        train_cfg=train_cfg,
        vol=_Vol(),
        tokenizer_name="/root/tokenizer",
        ckpt_dir=ckpt_dir,
    )
    vol.commit()
    return {"arm": arm, "experts": cfg.num_routed_experts, "total_params": n_total}


@app.function(
    gpu=GPU,
    timeout=45 * 60,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def v7_sanity(steps: int = 30) -> dict:
    """The launch gate: a hard-capped run of the REAL committed v7 shape.

    Distinct from a ladder arm — those are ~123M-active proxies, this is the
    968M shape itself. It answers the questions a proxy cannot: does the real
    config build, fit, compile, and step on an H100 with loss going down.

    Capped deliberately. There is NO full-trunk stage in this file, so no
    invocation here can start a paid multi-month run by accident; the trunk is
    launched explicitly, on a box, after G3a reports.
    """
    import os
    import shutil
    import sys

    sys.path.insert(0, "/root/src")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from transformers import AutoTokenizer

    from osrt.model import OSRTForCausalLM
    from osrt.presets import OSRT_V7, build_config
    from osrt.train import run_training
    from osrt.train_config import V7SanityConfig

    steps = min(steps, 100)          # hard ceiling, not a default

    tok = AutoTokenizer.from_pretrained("/root/tokenizer")
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    if real != OSRT_V7["real_vocab_size"]:
        raise SystemExit(
            f"tokenizer has {real} tokens, preset expects "
            f"{OSRT_V7['real_vocab_size']}. Refusing: a shape mismatch here "
            f"means the sanity run does not test the committed model."
        )

    cfg = build_config(
        vocab_size=padded,           # padded rows...
        real_vocab_size=real,        # ...but logits sliced to the true vocab
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        fused_cross_entropy_chunks=8,
    )
    with torch.device("meta"):
        n = sum(p.numel() for p in OSRTForCausalLM(cfg).parameters())
    print(f"[v7_sanity] {steps} steps | {n:,} params | vocab {real}->{padded} | "
          f"E={cfg.num_routed_experts} top-{cfg.top_k_experts} "
          f"situ_glu={cfg.situ_glu} balance={cfg.router_balance_mode}", flush=True)

    # V7SanityConfig IS the gate recipe (no W&B, no final save, 10-step ckpts);
    # only the length is a parameter here.
    train_cfg = V7SanityConfig()
    train_cfg.total_steps = steps
    if train_cfg.warmup_steps >= steps:
        train_cfg.warmup_steps = max(steps // 5, 1)
    # The phases are B200-sized (32K tokens per micro-batch, roadmap §13b) and
    # OOM on this 80 GB H100. Quarter micro-batches, 4x accumulation: the same
    # tokens per step, so the gate still exercises the committed recipe.
    train_cfg.scale_micro_batches(0.25)
    train_cfg.dataloader_num_workers = 0  # workers SIGABRT at phase switch; see git log
    ckpt_dir = "/vol/v7_sanity"
    # A gate is a throwaway. V7SanityConfig checkpoints every 10 steps, and a
    # leftover osrt_step_30.pt would make the next gate resume straight into
    # "already_complete" without stepping once.
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    class _Vol:
        def commit(self) -> None:
            vol.commit()

    status = run_training(
        model_config=cfg, train_cfg=train_cfg, vol=_Vol(),
        tokenizer_name="/root/tokenizer", ckpt_dir=ckpt_dir,
    )
    vol.commit()
    print(f"[v7_sanity] run_training -> {status}", flush=True)
    return {"stage": "v7_sanity", "steps": steps, "params": n, "status": status}


@app.function(
    gpu=TRUNK_GPU,
    timeout=TRUNK_TIMEOUT_H * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def trunk(hf_repo: str = "", total_steps: int | None = None,
          micro_batch_scale: float = 1.0, wandb_run_id: str = "") -> dict:
    """The v7 pretraining run. Committed without gates — see roadmap §19 for
    the bets this embodies and what would falsify each.

    Resumable by design: checkpoints land on the volume, so re-invoking picks
    up from the highest step. Set hf_repo to ALSO mirror them to a private HF
    repo, which is what lets the same run continue from Colab.

    Chains itself across Modal's 24 h ceiling: when `run_training` returns
    "rescued" (23 h boundary, `osrt_rescue_step_N.pt` written) this function
    spawns itself again with the same arguments. No other status re-spawns.
    One W&B run id is persisted at /vol/trunk/wandb_run_id.txt (minted on the
    first invocation unless `wandb_run_id` is given) so every link of the
    chain — and a Colab continuation via the HF mirror — logs to one run.
    """
    import os
    import sys

    sys.path.insert(0, "/root/src")
    sys.path.insert(0, "/root")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from transformers import AutoTokenizer

    from osrt.presets import OSRT_V7, build_config
    from osrt.tokenizer_contract import validate_tokenizer_contract
    from osrt.train import run_training
    from osrt.train_config import PretrainConfig
    from osrt.train_main import persisted_wandb_run_id

    # The previous link of the chain may still have been committing its rescue
    # checkpoint when this container started: see the volume as it is NOW,
    # before the resume scan (and before anything here opens a file on it).
    vol.reload()

    tok = AutoTokenizer.from_pretrained("/root/tokenizer")
    validate_tokenizer_contract(tok)
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    if real != OSRT_V7["real_vocab_size"]:
        raise SystemExit(f"tokenizer {real} != preset {OSRT_V7['real_vocab_size']}")
    cfg = build_config(
        vocab_size=padded, real_vocab_size=real,
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id, fused_cross_entropy_chunks=8,
    )
    train_cfg = PretrainConfig()
    if total_steps is not None:
        train_cfg.total_steps = total_steps
    # Tokens/step is what the resume drift check digests, and scaling holds
    # it — so a run can move between the B200 (1.0) and a smaller card.
    train_cfg.scale_micro_batches(micro_batch_scale)
    train_cfg.dataloader_num_workers = 0  # workers SIGABRT at phase switch; see git log
    train_cfg.wandb_run_name = "osrt-v7-trunk"

    ckpt_dir = "/vol/trunk"
    os.makedirs(ckpt_dir, exist_ok=True)
    sync = None
    if hf_repo:
        from scripts import hf_ckpt_sync as sync
        # Also brings over wandb_run_id.txt when a Colab session minted it.
        sync.pull_latest(hf_repo, ckpt_dir, "osrt")
    run_id = persisted_wandb_run_id(ckpt_dir, wandb_run_id or None)
    vol.commit()  # the id file must outlive this container
    train_cfg.wandb_run_id = run_id
    if sync is not None:
        # Fails fast (before any GPU time) if the token cannot write.
        sync.start_push_daemon(hf_repo, ckpt_dir, "osrt")
    print(f"[trunk] {train_cfg.total_steps} steps ≈ "
          f"{train_cfg.total_tokens()/1e9:.2f}B tokens | "
          f"E={cfg.num_routed_experts} top-{cfg.top_k_experts} h{cfg.expert_hidden} | "
          f"vocab {real}->{padded} | micro-batch x{micro_batch_scale} | "
          f"wandb run {run_id}", flush=True)

    class _Vol:
        def commit(self) -> None:
            vol.commit()

    try:
        status = run_training(model_config=cfg, train_cfg=train_cfg, vol=_Vol(),
                              tokenizer_name="/root/tokenizer", ckpt_dir=ckpt_dir)
    finally:
        vol.commit()
        if sync is not None:
            if not sync.flush(hf_repo, ckpt_dir, "osrt"):
                raise RuntimeError(
                    f"[trunk] HF checkpoint flush to {hf_repo} failed!"
                )
    print(f"[trunk] run_training -> {status}", flush=True)
    result = {"stage": "trunk", "steps": train_cfg.total_steps, "status": status,
              "wandb_run_id": run_id}
    if status == "rescued":
        # 23h boundary. The rescue checkpoint is committed (and mirrored) by the
        # `finally` above; the next link resumes from it with the same
        # arguments and the same W&B run. Nothing else re-spawns: "complete",
        # "already_complete", "early_stop" and "data_dead" all end the chain.
        call = trunk.spawn(hf_repo, total_steps, micro_batch_scale, run_id)
        print(f"[trunk] rescued at the 23h boundary — re-spawned as "
              f"{call.object_id}", flush=True)
        result["next_call_id"] = call.object_id
    return result


@app.function(
    gpu=TRUNK_GPU,
    timeout=6 * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def sft_probe(steps: int = 0, run_name: str = "", push_hf: bool = True) -> dict:
    """The bounded SFT probe (docs/specs/2026-10-03-sft-probe.md): HRA adapters
    on the FROZEN soup, assistant-only loss, ~0.26B tokens. Pulls the base from
    the private HF mirror, trains, merges the adapters into the base and pushes
    the merged checkpoint (+ bf16 safetensors) back to the mirror, so
    scripts/lm_eval_trunk.py can score it in chat mode with nothing new.
    """
    import os
    import sys

    sys.path.insert(0, "/root/src")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer

    from osrt.presets import OSRT_V7, build_config
    from osrt.sft_train import run_sft
    from osrt.tokenizer_contract import validate_tokenizer_contract
    from osrt.train_config import SFTProbeConfig

    vol.reload()
    cfg = SFTProbeConfig()
    if steps:
        cfg.total_steps = steps
    if run_name:
        cfg.wandb_run_name = run_name
    tok = AutoTokenizer.from_pretrained("/root/tokenizer")
    validate_tokenizer_contract(tok)
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    if real != OSRT_V7["real_vocab_size"]:
        raise SystemExit(f"tokenizer {real} != preset {OSRT_V7['real_vocab_size']}")
    model_cfg = build_config(
        vocab_size=padded, real_vocab_size=real,
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id, fused_cross_entropy_chunks=8,
        router_bias_in_gates=cfg.legacy_gates, mtp_loss_weight=0.0,
    )
    base_path = f"/vol/trunk/{os.path.basename(cfg.base_file)}"
    if not os.path.exists(base_path):
        print(f"[sft] pulling {cfg.base_file} from {cfg.base_hf_repo}", flush=True)
        base_path = hf_hub_download(cfg.base_hf_repo, cfg.base_file,
                                    local_dir="/root/base")
    out_dir = f"/vol/sft/{cfg.wandb_run_name}"
    print(f"[sft] {cfg.total_steps} steps x {cfg.tokens_per_step():,} tokens "
          f"= {cfg.total_steps * cfg.tokens_per_step() / 1e9:.2f}B | base {base_path}",
          flush=True)
    result = run_sft(model_cfg, cfg, "/root/tokenizer", base_path, out_dir, vol=vol)
    vol.commit()
    if push_hf:
        import torch
        from safetensors.torch import save_file
        api = HfApi()
        merged = result["merged"]
        name = f"sft/{cfg.wandb_run_name}_merged_step_{cfg.total_steps}"
        api.upload_file(path_or_fileobj=merged, path_in_repo=f"{name}.pt",
                        repo_id=cfg.base_hf_repo, commit_message=f"{name}")
        ck = torch.load(merged, map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"]
        bf = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
              for k, v in sd.items()}
        st = f"/tmp/{os.path.basename(name)}_bf16.safetensors"
        save_file(bf, st, metadata={"format": "pt", "sft": cfg.wandb_run_name})
        api.upload_file(path_or_fileobj=st, path_in_repo=f"{name}_bf16.safetensors",
                        repo_id=cfg.base_hf_repo, commit_message=f"{name} bf16")
        result["hf"] = f"{cfg.base_hf_repo}/{name}.pt"
    return result


MIDTRAIN_HF_REPO = "HallD/OSRT-Ostinato-midtrain-v4"   # private; created on first run
# v4 widens v3's mix (new sources = new recipe), so it starts from v3's newest
# mirrored checkpoint with a fresh optimizer. "latest" = highest osrt_step_*.pt.
MIDTRAIN_INIT = ("HallD/OSRT-Ostinato-midtrain-v3", "latest")

MIDTRAIN_V5_HF_REPO = "HallD/OSRT-Ostinato-midtrain-v5"
MIDTRAIN_V5_INIT = ("HallD/OSRT-Ostinato-midtrain-v4", "osrt_step_40000.pt")


@app.function(
    gpu=TRUNK_GPU,
    timeout=TRUNK_TIMEOUT_H * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def midtrain(hf_repo: str = MIDTRAIN_HF_REPO, total_steps: int | None = None,
             micro_batch_scale: float = 1.0, wandb_run_id: str = "") -> dict:
    """Midtrain of the soup (MidtrainConfig): same chain-of-invocations shape
    as `trunk` — resumes from /vol/midtrain, mirrors to a PRIVATE HF repo of
    its own (never the trunk's: same `osrt_step_N.pt` names), re-spawns at the
    23 h boundary. The first invocation pulls the soup and starts at step 0
    with a fresh optimizer (`init_weights_path`).
    """
    import glob
    import os
    import sys

    sys.path.insert(0, "/root/src")
    sys.path.insert(0, "/root")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer

    from osrt.presets import OSRT_V7, build_config
    from osrt.tokenizer_contract import validate_tokenizer_contract
    from osrt.train import run_training
    from osrt.train_config import MidtrainConfig
    from osrt.train_main import persisted_wandb_run_id

    vol.reload()
    tok = AutoTokenizer.from_pretrained("/root/tokenizer")
    validate_tokenizer_contract(tok)
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    if real != OSRT_V7["real_vocab_size"]:
        raise SystemExit(f"tokenizer {real} != preset {OSRT_V7['real_vocab_size']}")
    cfg = build_config(
        vocab_size=padded, real_vocab_size=real,
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id, fused_cross_entropy_chunks=8,
        router_bias_in_gates=True,   # the trunk's routing function (loader gate)
    )
    train_cfg = MidtrainConfig()
    if total_steps is not None:
        train_cfg.total_steps = total_steps
    train_cfg.scale_micro_batches(micro_batch_scale)
    train_cfg.dataloader_num_workers = 0

    ckpt_dir = "/vol/midtrain_v4"
    os.makedirs(ckpt_dir, exist_ok=True)
    sync = None
    if hf_repo:
        HfApi().create_repo(hf_repo, private=True, exist_ok=True)
        from scripts import hf_ckpt_sync as sync
        sync.pull_latest(hf_repo, ckpt_dir, "osrt")
    if not glob.glob(f"{ckpt_dir}/osrt_*step_*.pt"):
        base_repo, base_file = MIDTRAIN_INIT
        # Always from the mirror: a same-named file on a workspace volume
        # (e.g. the TRUNK's osrt_step_500.pt) would be the wrong weights.
        print(f"[midtrain] pulling {base_file} from {base_repo}", flush=True)
        if base_file == "latest":
            from scripts import hf_ckpt_sync
            base_file = hf_ckpt_sync.pull_latest(base_repo, "/root/base", "osrt")
            train_cfg.init_weights_path = f"/root/base/{base_file}"
        else:
            train_cfg.init_weights_path = hf_hub_download(
                base_repo, base_file, local_dir="/root/base")
    run_id = persisted_wandb_run_id(ckpt_dir, wandb_run_id or None)
    vol.commit()
    train_cfg.wandb_run_id = run_id
    if sync is not None:
        sync.start_push_daemon(hf_repo, ckpt_dir, "osrt")
    print(f"[midtrain] {train_cfg.total_steps} steps ≈ "
          f"{train_cfg.total_tokens()/1e9:.2f}B tokens | init "
          f"{train_cfg.init_weights_path or 'resume'} | wandb run {run_id}",
          flush=True)

    class _Vol:
        def commit(self) -> None:
            vol.commit()

    try:
        status = run_training(model_config=cfg, train_cfg=train_cfg, vol=_Vol(),
                              tokenizer_name="/root/tokenizer", ckpt_dir=ckpt_dir)
    finally:
        vol.commit()
        if sync is not None:
            if not sync.flush(hf_repo, ckpt_dir, "osrt"):
                raise RuntimeError(
                    f"[midtrain] HF checkpoint flush to {hf_repo} failed!"
                )
    print(f"[midtrain] run_training -> {status}", flush=True)
    result = {"stage": "midtrain", "steps": train_cfg.total_steps, "status": status,
              "wandb_run_id": run_id}
    if status == "rescued":
        call = midtrain.spawn(hf_repo, total_steps, micro_batch_scale, run_id)
        print(f"[midtrain] rescued at the 23h boundary — re-spawned as "
              f"{call.object_id}", flush=True)
        result["next_call_id"] = call.object_id
    return result


@app.function(
    gpu=TRUNK_GPU,
    timeout=TRUNK_TIMEOUT_H * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def midtrain_v5(
    hf_repo: str = MIDTRAIN_V5_HF_REPO,
    total_steps: int | None = None,
    micro_batch_scale: float = 1.0,
    wandb_run_id: str = "",
) -> dict:
    """Widened 7-pillar Midtrain v5 (`20k` `4K` plateau + `3k` `8K` WSD cooldown)
    branching from `HallD/OSRT-Ostinato-midtrain-v4/osrt_step_40000.pt`."""
    import glob
    import os
    import sys

    sys.path.insert(0, "/root/src")
    sys.path.insert(0, "/root")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer

    from osrt.presets import OSRT_V7, build_config
    from osrt.tokenizer_contract import validate_tokenizer_contract
    from osrt.train import run_training
    from osrt.train_config import MidtrainV5Config
    from osrt.train_main import _exp_loop_weights, persisted_wandb_run_id

    vol.reload()
    tok = AutoTokenizer.from_pretrained("/root/tokenizer")
    validate_tokenizer_contract(tok)
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    if real != OSRT_V7["real_vocab_size"]:
        raise SystemExit(f"tokenizer {real} != preset {OSRT_V7['real_vocab_size']}")
    cfg = build_config(
        vocab_size=padded,
        real_vocab_size=real,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        fused_cross_entropy_chunks=8,
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        per_loop_aux_weights=_exp_loop_weights(5, 3.0),
        loop_improvement_loss_weight=0.05,
    )
    train_cfg = MidtrainV5Config()
    if total_steps is not None:
        train_cfg.total_steps = total_steps
    train_cfg.scale_micro_batches(micro_batch_scale)
    train_cfg.dataloader_num_workers = 0

    ckpt_dir = "/vol/midtrain_v5"
    os.makedirs(ckpt_dir, exist_ok=True)
    sync = None
    if hf_repo:
        HfApi().create_repo(hf_repo, private=True, exist_ok=True)
        from scripts import hf_ckpt_sync as sync
        sync.pull_latest(hf_repo, ckpt_dir, "osrt")
    if not glob.glob(f"{ckpt_dir}/osrt_*step_*.pt"):
        base_repo, base_file = MIDTRAIN_V5_INIT
        print(f"[midtrain_v5] pulling {base_file} from {base_repo}", flush=True)
        train_cfg.init_weights_path = hf_hub_download(
            base_repo, base_file, local_dir="/root/base_v5",
        )
    run_id = persisted_wandb_run_id(ckpt_dir, wandb_run_id or None)
    vol.commit()
    train_cfg.wandb_run_id = run_id
    if sync is not None:
        sync.start_push_daemon(hf_repo, ckpt_dir, "osrt")
    print(
        f"[midtrain_v5] {train_cfg.total_steps} steps ≈ "
        f"{train_cfg.total_tokens()/1e9:.2f}B tokens | init "
        f"{train_cfg.init_weights_path or 'resume'} | wandb run {run_id}",
        flush=True,
    )

    class _Vol:
        def commit(self) -> None:
            vol.commit()

    try:
        status = run_training(
            model_config=cfg,
            train_cfg=train_cfg,
            vol=_Vol(),
            tokenizer_name="/root/tokenizer",
            ckpt_dir=ckpt_dir,
        )
    finally:
        vol.commit()
        if sync is not None:
            if not sync.flush(hf_repo, ckpt_dir, "osrt"):
                raise RuntimeError(
                    f"[midtrain_v5] HF checkpoint flush to {hf_repo} failed!"
                )
    print(f"[midtrain_v5] run_training -> {status}", flush=True)
    result = {
        "stage": "midtrain_v5",
        "steps": train_cfg.total_steps,
        "status": status,
        "wandb_run_id": run_id,
    }
    if status == "rescued":
        call = midtrain_v5.spawn(hf_repo, total_steps, micro_batch_scale, run_id)
        print(
            f"[midtrain_v5] rescued at the 23h boundary — re-spawned as "
            f"{call.object_id}",
            flush=True,
        )
        result["next_call_id"] = call.object_id
    return result


@app.function(
    gpu=TRUNK_GPU,
    timeout=TRUNK_TIMEOUT_H * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def run_stage(
    config_name: str,
    hf_repo: str,
    init_hf_repo: str = "",
    init_hf_file: str = "",
    total_steps: int | None = None,
    micro_batch_scale: float = 1.0,
    wandb_run_id: str = "",
    stop_step: int | None = None,
    require_resume: bool = False,
) -> dict:
    """Generic Modal B200 stage launcher for Track LC (`long_ctx_32k/128k/256k`)
    and Track A (`full_sft_v2`, `full_sft_long`)."""
    import glob
    import os
    import sys

    sys.path.insert(0, "/root/src")
    sys.path.insert(0, "/root")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    from huggingface_hub import HfApi, hf_hub_download

    from osrt.train import run_training
    from osrt.train_main import (
        CONFIGS,
        _build_model_config,
        _exp_loop_weights,
        persisted_wandb_run_id,
    )

    if config_name not in CONFIGS:
        raise ValueError(f"Unknown config_name={config_name!r}; valid={sorted(CONFIGS)}")

    vol.reload()
    train_cfg = CONFIGS[config_name]()
    if total_steps is not None:
        train_cfg.total_steps = total_steps
    train_cfg.scale_micro_batches(micro_batch_scale)
    train_cfg.dataloader_num_workers = 0

    v5_lineage = {
        "midtrain_v5", "long_ctx_32k", "long_ctx_128k",
        "long_ctx_256k", "full_sft_v2", "full_sft_long",
        "long_rag_refresh",
    }
    pretrain_v5 = {"midtrain_v5", "long_ctx_32k", "long_ctx_128k", "long_ctx_256k"}
    cfg = _build_model_config(
        "/root/tokenizer",
        legacy_gates=config_name in {"midtrain", "full_sft", *v5_lineage},
        mtp_loss_weight=0.0 if config_name in {"full_sft", *v5_lineage} else None,
        per_loop_aux_weights=_exp_loop_weights(5, 3.0) if config_name in v5_lineage else None,
        loop_improvement_loss_weight=0.05 if config_name in pretrain_v5 else None,
        max_position_embeddings=getattr(train_cfg, "max_position_embeddings", None),
        rope_theta=getattr(train_cfg, "rope_theta", None),
        rope_scaling=getattr(train_cfg, "rope_scaling", None),
        attn_mscale=getattr(train_cfg, "attn_mscale", None),
        loop_sliding_window=getattr(train_cfg, "loop_sliding_window", None),
        fused_cross_entropy_chunks=int(getattr(train_cfg, "fused_cross_entropy_chunks", 8)),
    )

    ckpt_dir = f"/vol/{config_name}"
    os.makedirs(ckpt_dir, exist_ok=True)
    sync = None
    if hf_repo:
        HfApi().create_repo(hf_repo, private=True, exist_ok=True)
        from scripts import hf_ckpt_sync as sync
        sync.pull_latest(hf_repo, ckpt_dir, "osrt")
    if not glob.glob(f"{ckpt_dir}/osrt_*step_*.pt"):
        if require_resume:
            raise RuntimeError(
                f"[{config_name}] require_resume=True but no checkpoint found "
                f"in {ckpt_dir} after pulling from {hf_repo!r}; refusing to "
                f"restart at step 0"
            )
        if init_hf_repo and init_hf_file:
            print(f"[{config_name}] pulling init {init_hf_file} from {init_hf_repo}", flush=True)
            train_cfg.init_weights_path = hf_hub_download(
                init_hf_repo, init_hf_file, local_dir=f"/root/base_{config_name}",
            )
    run_id = persisted_wandb_run_id(ckpt_dir, wandb_run_id or None)
    vol.commit()
    train_cfg.wandb_run_id = run_id
    if sync is not None:
        sync.start_push_daemon(hf_repo, ckpt_dir, "osrt")

    class _Vol:
        def commit(self) -> None:
            vol.commit()

    try:
        status = run_training(
            model_config=cfg,
            train_cfg=train_cfg,
            vol=_Vol(),
            tokenizer_name="/root/tokenizer",
            ckpt_dir=ckpt_dir,
            stop_step=stop_step,
        )
    finally:
        vol.commit()
        if sync is not None:
            if not sync.flush(hf_repo, ckpt_dir, "osrt"):
                raise RuntimeError(
                    f"[{config_name}] HF checkpoint flush to {hf_repo} failed!"
                )
    print(f"[{config_name}] run_training -> {status}", flush=True)
    result = {
        "stage": config_name,
        "steps": train_cfg.total_steps,
        "status": status,
        "wandb_run_id": run_id,
    }
    if status == "rescued":
        call = run_stage.spawn(
            config_name, hf_repo, init_hf_repo, init_hf_file,
            total_steps, micro_batch_scale, run_id, stop_step, require_resume,
        )
        result["next_call_id"] = call.object_id
    return result


vision_image = (
    base_image.pip_install("pillow")
    .add_local_dir("src", "/root/src")
    .add_local_dir("tokenizer", "/root/tokenizer")
    .add_local_dir("scripts", "/root/scripts")
)
rlvr_image = (
    base_image.pip_install("vllm")
    .add_local_dir("src", "/root/src")
    .add_local_dir("tokenizer", "/root/tokenizer")
    .add_local_dir("scripts", "/root/scripts")
    if __import__("os").environ.get("OSRT_MODAL_VLLM") == "1"
    else image
)


@app.function(
    gpu=TRUNK_GPU,
    timeout=4 * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_soup(
    hf_repo: str,
    ckpts: str,
    sft_eval: bool = True,
    push: bool = True,
    eval_steps: int = 20,
    weights: str = "",
    out_name: str = "",
) -> dict:
    """Average checkpoints from an HF repo (or cross-repo `org/repo::file.pt`
    specs, with optional weights), score constituents + soup on FineWeb
    (+ optional 64K SFT holdout), push soup/<name>.pt, and return results."""
    import os
    import subprocess
    import sys

    import torch

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    local_dir = "/tmp/soup_work"
    os.makedirs(local_dir, exist_ok=True)
    cmd = [
        sys.executable,
        "/root/scripts/soup.py",
        "--repo", hf_repo,
        "--ckpts", ckpts,
        "--tokenizer", "/root/tokenizer",
        "--local-dir", local_dir,
        "--eval-steps", str(eval_steps),
    ]
    if weights:
        cmd.extend(["--weights", weights])
    if out_name:
        cmd.extend(["--out-name", out_name])
    if sft_eval:
        cmd.append("--sft-eval")
    if push:
        cmd.append("--push")
    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}
    subprocess.run(cmd, env=env, check=True)

    if out_name:
        soup_name = os.path.basename(out_name)
        if not soup_name.endswith(".pt"):
            soup_name += ".pt"
    else:
        soup_files = sorted(
            f for f in os.listdir(local_dir) if f.startswith("osrt_soup_") and f.endswith(".pt")
        )
        if not soup_files:
            raise RuntimeError(f"soup.py did not produce osrt_soup_*.pt in {local_dir}")
        soup_name = soup_files[-1]
    ck = torch.load(
        os.path.join(local_dir, soup_name), map_location="cpu", weights_only=False,
    )
    heldout = ck.get("heldout") or {}
    metric_key = "sft_holdout_loss" if sft_eval else "fineweb_loss"
    ranked = sorted(
        ((name, vals) for name, vals in heldout.items() if metric_key in vals),
        key=lambda kv: kv[1][metric_key],
    )
    winner = ranked[0][0] if ranked else soup_name
    winner_repo_path = f"soup/{winner}" if winner == soup_name else winner
    return {
        "hf_repo": hf_repo,
        "soup_file": f"soup/{soup_name}",
        "winner": winner,
        "winner_repo_path": winner_repo_path,
        "metric": metric_key,
        "heldout": heldout,
    }


@app.function(
    gpu=TRUNK_GPU,
    timeout=4 * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_eval_long_ctx(
    init_hf_repo: str,
    init_hf_file: str,
    lengths: str = "4096,32768,65536,131072,262144",
    max_pos: int = 0,
    yarn_factor: float = 0.0,
    loop_sliding_window: int = 0,
    kv_quant: str = "",
    longwriter_tokens: int = 4096,
    n_per_task: int = 25,
    chat_format: bool = True,
    run_weaknesses: bool = False,
    upload_hf_repo: str = "",
) -> dict:
    """Run RULER + LongWriter (and optional weakness suite) directly on Modal B200."""
    import json
    import os
    import subprocess
    import sys

    from huggingface_hub import HfApi, hf_hub_download

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    ckpt_path = hf_hub_download(
        init_hf_repo, init_hf_file, local_dir="/root/eval_ckpt",
    )
    out_json = "/tmp/eval_long_ctx.json"
    cmd = [
        sys.executable,
        "/root/scripts/eval_long_context.py",
        "--ckpt", ckpt_path,
        "--tokenizer-path", "/root/tokenizer",
        "--lengths", lengths,
        "--n-per-task", str(n_per_task),
        "--out-json", out_json,
    ]
    if chat_format:
        cmd.append("--chat-format")
    if max_pos > 0:
        cmd.extend(["--max-pos", str(max_pos)])
    if yarn_factor > 1.0:
        rope_scaling = {
            "type": "yarn",
            "factor": yarn_factor,
            "original_max_position_embeddings": 8192,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
        }
        cmd.extend(["--rope-scaling-json", json.dumps(rope_scaling)])
    if loop_sliding_window > 0:
        cmd.extend(["--loop-sliding-window", str(loop_sliding_window)])
    if kv_quant:
        cmd.extend(["--kv-quant", kv_quant])
    if longwriter_tokens > 0:
        cmd.extend(["--longwriter-tokens", str(longwriter_tokens)])

    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}
    subprocess.run(cmd, env=env, check=True)
    with open(out_json, encoding="utf-8") as fh:
        result = json.load(fh)

    stem = os.path.splitext(os.path.basename(init_hf_file))[0]
    target_repo = upload_hf_repo or init_hf_repo
    api = HfApi()
    if target_repo:
        api.upload_file(
            path_or_fileobj=out_json,
            path_in_repo=f"evals/long_ctx_{stem}.json",
            repo_id=target_repo,
            repo_type="model",
            commit_message=f"Add long-context eval for {init_hf_file}",
        )

    if run_weaknesses:
        weak_json = "/tmp/eval_weaknesses.json"
        subprocess.run(
            [
                sys.executable,
                "/root/scripts/eval_weaknesses.py",
                "--ckpt", ckpt_path,
                "--tokenizer", "/root/tokenizer",
                "--device", "cuda",
                "--out", weak_json,
            ],
            env=env,
            check=True,
        )
        with open(weak_json, encoding="utf-8") as fh:
            weak_res = json.load(fh)
        result["weaknesses"] = {
            "pass_rate": weak_res.get("pass_rate"),
            "passed": weak_res.get("passed"),
            "total": weak_res.get("total"),
            "categories": weak_res.get("categories"),
        }
        if target_repo:
            api.upload_file(
                path_or_fileobj=weak_json,
                path_in_repo=f"evals/weaknesses_{stem}.json",
                repo_id=target_repo,
                repo_type="model",
                commit_message=f"Add weakness eval for {init_hf_file}",
            )
    return result


RLVR_GPU = __import__("os").environ.get("OSRT_RLVR_GPU", TRUNK_GPU)


@app.function(
    gpu=RLVR_GPU,
    image=rlvr_image,
    timeout=TRUNK_TIMEOUT_H * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def run_rlvr(
    init_hf_repo: str,
    init_hf_file: str,
    hf_repo: str = "HallD/OSRT-Ostinato-rlvr-v3",
    steps: int = 500,
    group_size: int = 8,
    prompts_per_step: int = 4,
    lr: float = 2e-6,
    use_vllm: bool = False,
    vllm_gpu_util: float = 0.35,
    rollout_backend: str = "static_latent",
    kv_quant: str = "",
    task_mix: str = "full",
    dynamic_sampling: bool = True,
    kl_coeff: float = 0.001,
    clip_eps_low: float = 3e-3,
    clip_eps_high: float = 4e-3,
    gdpo: bool = True,
    max_turn_tokens: int = 512,
    max_total_tokens: int = 2560,
    ckpt_interval: int = 250,
    log_interval: int = 10,
    keep_remote: int = 4,
) -> dict:
    """Track R: Optimised Dual-Span GSPO + GDPO + DAPO 5-Domain RLVR on Modal GPU."""
    import os
    import subprocess
    import sys

    from huggingface_hub import HfApi, hf_hub_download

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/vol/inductor_cache"
    vol.reload()
    if hf_repo:
        HfApi().create_repo(hf_repo, private=True, exist_ok=True)
    ckpt_path = hf_hub_download(
        init_hf_repo, init_hf_file, local_dir="/root/base_rlvr",
    )
    out_dir = f"/vol/{hf_repo.split('/')[-1]}" if hf_repo else "/tmp/rlvr_smoke"
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable,
        "/root/scripts/train_grpo.py",
        "--ckpt", ckpt_path,
        "--tokenizer-path", "/root/tokenizer",
        "--out-dir", out_dir,
        "--steps", str(steps),
        "--group-size", str(group_size),
        "--prompts-per-step", str(prompts_per_step),
        "--lr", str(lr),
        "--kl-coeff", str(kl_coeff),
        "--clip-eps-low", str(clip_eps_low),
        "--clip-eps-high", str(clip_eps_high),
        "--max-turn-tokens", str(max_turn_tokens),
        "--max-total-tokens", str(max_total_tokens),
        "--ckpt-interval", str(ckpt_interval),
        "--log-interval", str(log_interval),
        "--rollout-backend", rollout_backend,
        "--task-mix", task_mix,
        "--weights-only-final",
        "--keep-remote", str(keep_remote),
    ]
    if gdpo:
        cmd.append("--gdpo")
    if kv_quant:
        cmd.extend(["--kv-quant", kv_quant])
    if dynamic_sampling:
        cmd.append("--dynamic-sampling")
    if use_vllm:
        cmd.extend([
            "--use-vllm",
            "--vllm-gpu-util", str(vllm_gpu_util),
        ])
    if hf_repo:
        cmd.extend(["--hf-repo", hf_repo])
    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        vol.commit()
    return {
        "stage": "rlvr",
        "steps": steps,
        "hf_repo": hf_repo,
        "rollout_backend": "vllm" if use_vllm else rollout_backend,
        "task_mix": task_mix,
        "gpu": RLVR_GPU,
    }


@app.function(
    gpu=TRUNK_GPU,
    image=vision_image,
    timeout=TRUNK_TIMEOUT_H * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def run_vision(
    stage: str,
    init_hf_repo: str,
    init_hf_file: str,
    hf_repo: str = "",
    init_proj_repo: str = "",
    init_proj_file: str = "",
    total_steps: int | None = None,
    grad_accum_steps: int | None = None,
    ckpt_interval: int | None = None,
) -> dict:
    """Track B: SigLIP-2 projector alignment (`align`) or multimodal SFT (`sft`)."""
    import os
    import subprocess
    import sys

    from huggingface_hub import HfApi, hf_hub_download

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    vol.reload()
    target_repo = hf_repo or f"HallD/OSRT-Ostinato-vision-{stage}"
    HfApi().create_repo(target_repo, private=True, exist_ok=True)
    lm_ckpt = hf_hub_download(
        init_hf_repo, init_hf_file, local_dir=f"/root/base_vision_{stage}",
    )
    ckpt_dir = f"/vol/vision_{stage}"
    os.makedirs(ckpt_dir, exist_ok=True)
    cmd = [
        sys.executable,
        "/root/scripts/train_vision.py",
        "--stage", stage,
        "--init-lm-ckpt", lm_ckpt,
        "--tokenizer-path", "/root/tokenizer",
        "--ckpt-dir", ckpt_dir,
        "--hf-repo", target_repo,
    ]
    if init_proj_repo and init_proj_file:
        proj_ckpt = hf_hub_download(
            init_proj_repo, init_proj_file, local_dir=f"/root/base_proj_{stage}",
        )
        cmd.extend(["--init-projector-ckpt", proj_ckpt])
    if total_steps:
        cmd.extend(["--total-steps", str(total_steps)])
    if grad_accum_steps:
        cmd.extend(["--grad-accum-steps", str(grad_accum_steps)])
    if ckpt_interval:
        cmd.extend(["--ckpt-interval", str(ckpt_interval)])
    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        vol.commit()
    return {"stage": f"vision_{stage}", "hf_repo": target_repo}


@app.function(
    gpu=TRUNK_GPU,
    timeout=12 * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def run_qat(
    mode: str,
    init_hf_repo: str,
    init_hf_file: str,
    hf_repo: str = "",
    steps: int = 500,
    group_size: int = 0,
    batch_size: int = 4,
    grad_accum: int = 4,
) -> dict:
    """Track Q: Self-distilled STE QAT-KD (`q4`, `nvfp4`, `q2`) + packed export
    + direct weakness eval on the reconstructed exported bundle."""
    import json
    import os
    import subprocess
    import sys

    from huggingface_hub import HfApi, hf_hub_download

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    vol.reload()
    eff_group = group_size if group_size > 0 else (16 if mode == "nvfp4" else 64)
    target_repo = hf_repo or f"HallD/OSRT-Ostinato-v7-qat-{mode}"
    api = HfApi()
    api.create_repo(target_repo, private=True, exist_ok=True)
    ckpt_path = hf_hub_download(
        init_hf_repo, init_hf_file, local_dir=f"/root/base_qat_{mode}",
    )
    out_dir = f"/vol/qat_{mode}"
    export_dir = f"/vol/qat_{mode}/export"
    os.makedirs(export_dir, exist_ok=True)
    deq_ckpt = f"/tmp/osrt_v7_{mode}_dequant_eval.pt"
    weak_json = f"/tmp/weaknesses_qat_{mode}.json"
    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}
    try:
        subprocess.run(
            [
                sys.executable,
                "/root/scripts/train_qat.py",
                "--ckpt", ckpt_path,
                "--tokenizer-path", "/root/tokenizer",
                "--mode", mode,
                "--group-size", str(eff_group),
                "--steps", str(steps),
                "--batch-size", str(batch_size),
                "--grad-accum", str(grad_accum),
                "--out-dir", out_dir,
                "--hf-repo", target_repo,
            ],
            env=env,
            check=True,
        )
        qat_ckpt = f"{out_dir}/osrt_qat_{mode}_final.pt"
        subprocess.run(
            [
                sys.executable,
                "/root/scripts/export_quant.py",
                "--ckpt", qat_ckpt,
                "--mode", mode,
                "--group-size", str(eff_group),
                "--out-dir", export_dir,
                "--write-dequant-ckpt", deq_ckpt,
            ],
            env=env,
            check=True,
        )
        api.upload_folder(
            folder_path=export_dir,
            repo_id=target_repo,
            repo_type="model",
            path_in_repo="export",
        )
        api.upload_file(
            path_or_fileobj=qat_ckpt,
            path_in_repo=f"osrt_qat_{mode}_final.pt",
            repo_id=target_repo,
            repo_type="model",
        )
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
        api.upload_file(
            path_or_fileobj=weak_json,
            path_in_repo=f"evals/weaknesses_qat_{mode}.json",
            repo_id=target_repo,
            repo_type="model",
            commit_message=f"Add exported {mode} weakness eval",
        )
    finally:
        vol.commit()
    manifest_path = f"{export_dir}/osrt_v7_{mode}_manifest.json"
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
    weak_res = {}
    if os.path.exists(weak_json):
        with open(weak_json, encoding="utf-8") as fh:
            weak_res = json.load(fh)
    return {
        "stage": f"qat_{mode}",
        "steps": steps,
        "group_size": eff_group,
        "hf_repo": target_repo,
        "total_mb": manifest.get("total_mb"),
        "mean_rel_error": manifest.get("mean_rel_error"),
        "weaknesses_passed": weak_res.get("total_passed"),
        "weaknesses_total": weak_res.get("total_probes"),
    }


KD_GPU = __import__("os").environ.get("OSRT_KD_GPU", TRUNK_GPU)


@app.function(
    gpu=KD_GPU,
    timeout=TRUNK_TIMEOUT_H * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def run_kd(
    init_hf_repo: str,
    init_hf_file: str,
    hf_repo: str = "HallD/OSRT-Ostinato-kd-v1",
    teacher_model: str = "HuggingFaceTB/SmolLM2-1.7B",
    steps: int = 2500,
    stop_step: int = 0,
    seq_len: int = 4096,
    batch_size: int = 8,
    know_micros: int = 3,
    replay_micros: int = 1,
    peak_lr: float = 2e-5,
    muon_lr: float = 6e-4,
    lr_schedule: str = "wsd",
    wsd_decay_frac: float = 0.15,
    ckpt_interval: int = 250,
    eval_interval: int = 250,
    eval_steps: int = 20,
    log_interval: int = 10,
    wandb_run_name: str = "osrt-v7-kd-v1",
) -> dict:
    """Track KD: Exact-vocab dual-teacher knowledge distillation (SmolLM2-1.7B
    + frozen OSRT replay anchor) with chunked exact full-vocab CE + KL."""
    import os
    import subprocess
    import sys

    from huggingface_hub import HfApi, hf_hub_download

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/vol/inductor_cache"
    vol.reload()
    if hf_repo:
        HfApi().create_repo(hf_repo, private=True, exist_ok=True)
    ckpt_path = hf_hub_download(
        init_hf_repo, init_hf_file, local_dir="/root/base_kd",
    )
    out_dir = f"/vol/{hf_repo.split('/')[-1]}" if hf_repo else "/tmp/kd_smoke"
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable,
        "/root/scripts/train_kd.py",
        "--ckpt", ckpt_path,
        "--tokenizer-path", "/root/tokenizer",
        "--teacher-model", teacher_model,
        "--out-dir", out_dir,
        "--steps", str(steps),
        "--stop-step", str(stop_step),
        "--seq-len", str(seq_len),
        "--batch-size", str(batch_size),
        "--know-micros", str(know_micros),
        "--replay-micros", str(replay_micros),
        "--peak-lr", str(peak_lr),
        "--min-lr", str(peak_lr * 0.1),
        "--muon-lr", str(muon_lr),
        "--muon-min-lr", str(muon_lr * 0.1),
        "--lr-schedule", lr_schedule,
        "--wsd-decay-frac", str(wsd_decay_frac),
        "--ckpt-interval", str(ckpt_interval),
        "--eval-interval", str(eval_interval),
        "--eval-steps", str(eval_steps),
        "--log-interval", str(log_interval),
        "--wandb-run-name", wandb_run_name,
        "--keep-remote", "2",
    ]
    if hf_repo:
        cmd.extend(["--hf-repo", hf_repo])
    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        vol.commit()
    return {
        "hf_repo": hf_repo,
        "teacher_model": teacher_model,
        "steps": steps,
        "stop_step": stop_step,
        "out_dir": out_dir,
    }


@app.function(
    gpu=KD_GPU,
    timeout=6 * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def run_kd_chat(
    init_hf_repo: str,
    init_hf_file: str,
    hf_repo: str = "HallD/OSRT-Ostinato-kd-chat-v2",
    teacher_model: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    steps: int = 600,
    qa_batch_size: int = 16,
    qa_max_len: int = 512,
    qa_micros: int = 2,
    replay_seq_len: int = 4096,
    replay_batch_size: int = 4,
    replay_micros: int = 2,
    peak_lr: float = 1.2e-5,
    muon_lr: float = 3.5e-4,
    ckpt_interval: int = 300,
    log_interval: int = 10,
    wandb_run_name: str = "osrt-v7-kd-chat-v2",
) -> dict:
    """Privileged-Context Chat-Format Exact-Vocab KD (SmolLM2-1.7B-Instruct +
    frozen OSRT self-anchor replay)."""
    import os
    import subprocess
    import sys

    from huggingface_hub import HfApi, hf_hub_download

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/vol/inductor_cache"
    vol.reload()
    if hf_repo:
        HfApi().create_repo(hf_repo, private=True, exist_ok=True)
    ckpt_path = hf_hub_download(
        init_hf_repo, init_hf_file, local_dir="/root/base_kd_chat",
    )
    out_dir = f"/vol/{hf_repo.split('/')[-1]}" if hf_repo else "/tmp/kd_chat_smoke"
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable,
        "/root/scripts/train_kd_chat.py",
        "--ckpt", ckpt_path,
        "--tokenizer-path", "/root/tokenizer",
        "--teacher-model", teacher_model,
        "--out-dir", out_dir,
        "--steps", str(steps),
        "--qa-batch-size", str(qa_batch_size),
        "--qa-max-len", str(qa_max_len),
        "--qa-micros", str(qa_micros),
        "--replay-seq-len", str(replay_seq_len),
        "--replay-batch-size", str(replay_batch_size),
        "--replay-micros", str(replay_micros),
        "--peak-lr", str(peak_lr),
        "--min-lr", str(peak_lr * 0.1),
        "--muon-lr", str(muon_lr),
        "--muon-min-lr", str(muon_lr * 0.1),
        "--ckpt-interval", str(ckpt_interval),
        "--log-interval", str(log_interval),
        "--wandb-run-name", wandb_run_name,
    ]
    if hf_repo:
        cmd.extend(["--hf-repo", hf_repo])
    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        vol.commit()
    return {
        "hf_repo": hf_repo,
        "teacher_model": teacher_model,
        "steps": steps,
        "out_dir": out_dir,
    }


@app.local_entrypoint()
def main(arm: str = "a", total_steps: int = 8000, seq_len: int = 2048,
         spawn: bool = False, sanity: bool = False, sanity_steps: int = 30,
         trunk_run: bool = False, trunk_steps: int = 0, hf_repo: str = "",
         sft_probe_run: bool = False, sft_steps: int = 0,
         midtrain_run: bool = False, midtrain_steps: int = 0,
         midtrain_v5_run: bool = False,
         stage_config: str = "", init_hf_repo: str = "", init_hf_file: str = "",
         stage_steps: int = 0, stage_stop_step: int = 0,
         stage_require_resume: bool = False,
         soup_run: bool = False, soup_ckpts: str = "",
         soup_weights: str = "", soup_out_name: str = "",
         soup_sft_eval: bool = True, soup_push: bool = True,
         eval_long_ctx: bool = False,
         eval_lengths: str = "4096,32768,65536,131072,262144",
         eval_max_pos: int = 0, eval_yarn_factor: float = 0.0,
         eval_window: int = 0, eval_kv_quant: str = "",
         eval_longwriter: int = 4096, eval_n_per_task: int = 25,
         eval_chat_format: bool = True, eval_weaknesses: bool = False,
         rlvr_run: bool = False, rlvr_steps: int = 500,
         rlvr_group_size: int = 8, rlvr_prompts: int = 4,
         rlvr_lr: float = 2e-6,
         rlvr_use_vllm: bool = False, rlvr_vllm_gpu_util: float = 0.35,
         rlvr_backend: str = "static_latent", rlvr_kv_quant: str = "",
         rlvr_task_mix: str = "full",
         rlvr_dynamic_sampling: bool = True, rlvr_kl_coeff: float = 0.001,
         rlvr_clip_eps_low: float = 3e-3, rlvr_clip_eps_high: float = 4e-3,
         rlvr_gdpo: bool = True,
         rlvr_max_turn_tokens: int = 512, rlvr_max_total_tokens: int = 2560,
         rlvr_ckpt_interval: int = 250, rlvr_log_interval: int = 10,
         rlvr_keep_remote: int = 4,
         vision_stage: str = "", vision_steps: int = 0,
         vision_grad_accum: int = 0, vision_ckpt_interval: int = 0,
         init_proj_repo: str = "", init_proj_file: str = "",
         qat_mode: str = "", qat_steps: int = 500, qat_group_size: int = 0,
         qat_batch_size: int = 4, qat_grad_accum: int = 4,
         kd_run: bool = False, kd_teacher: str = "HuggingFaceTB/SmolLM2-1.7B",
         kd_steps: int = 2500, kd_stop_step: int = 0, kd_seq_len: int = 4096,
         kd_batch_size: int = 8, kd_know_micros: int = 3,
         kd_replay_micros: int = 1, kd_peak_lr: float = 2e-5,
         kd_muon_lr: float = 6e-4, kd_lr_schedule: str = "wsd",
         kd_wsd_decay_frac: float = 0.15, kd_ckpt_interval: int = 250,
         kd_eval_interval: int = 250, kd_eval_steps: int = 20,
         kd_log_interval: int = 10, kd_wandb_name: str = "osrt-v7-kd-v1",
         kd_chat_run: bool = False,
         kd_chat_teacher: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct",
         kd_chat_steps: int = 600, kd_chat_qa_bs: int = 16,
         kd_chat_qa_max_len: int = 512, kd_chat_qa_micros: int = 2,
         kd_chat_replay_bs: int = 4, kd_chat_replay_micros: int = 2,
         kd_chat_peak_lr: float = 1.2e-5, kd_chat_muon_lr: float = 3.5e-4,
         kd_chat_ckpt_interval: int = 300,
         kd_chat_wandb_name: str = "osrt-v7-kd-chat-v2",
         micro_batch_scale: float = 1.0, wandb_run_id: str = "") -> None:
    """Stages: --stage-config <name> (long_ctx_32k/128k/256k, full_sft_v2/long),
    --eval-long-ctx, --rlvr-run, --vision-stage align|sft, --qat-mode q4|q2,
    --midtrain-v5-run, --trunk-run (the run), --sanity (30-step gate), or one
    ladder --arm (a, b, c, dense, hra, g4)."""
    if soup_run:
        res = run_soup.remote(
            hf_repo, soup_ckpts, soup_sft_eval, soup_push,
            weights=soup_weights, out_name=soup_out_name,
        )
        print(res)
        return
    if eval_long_ctx:
        res = run_eval_long_ctx.remote(
            init_hf_repo, init_hf_file, eval_lengths, eval_max_pos,
            eval_yarn_factor, eval_window, eval_kv_quant, eval_longwriter,
            eval_n_per_task, eval_chat_format, eval_weaknesses, hf_repo,
        )
        print(res)
        return
    if kd_run:
        target_repo = (
            ""
            if hf_repo.lower() == "none"
            else (hf_repo or "HallD/OSRT-Ostinato-kd-v1")
        )
        call = run_kd.spawn(
            init_hf_repo, init_hf_file, target_repo,
            kd_teacher, kd_steps, kd_stop_step, kd_seq_len,
            kd_batch_size, kd_know_micros, kd_replay_micros,
            kd_peak_lr, kd_muon_lr, kd_lr_schedule, kd_wsd_decay_frac,
            kd_ckpt_interval, kd_eval_interval, kd_eval_steps,
            kd_log_interval, kd_wandb_name,
        )
        print(
            f"spawned kd: {call.object_id} — mirrors to {target_repo} "
            f"(init={init_hf_repo}/{init_hf_file}, teacher={kd_teacher}, "
            f"steps={kd_steps}, stop={kd_stop_step}, gpu={KD_GPU})"
        )
        return
    if kd_chat_run:
        target_repo = (
            ""
            if hf_repo.lower() == "none"
            else (hf_repo or "HallD/OSRT-Ostinato-kd-chat-v2")
        )
        call = run_kd_chat.spawn(
            init_hf_repo, init_hf_file, target_repo,
            kd_chat_teacher, kd_chat_steps, kd_chat_qa_bs, kd_chat_qa_max_len,
            kd_chat_qa_micros, 4096, kd_chat_replay_bs, kd_chat_replay_micros,
            kd_chat_peak_lr, kd_chat_muon_lr, kd_chat_ckpt_interval,
            10, kd_chat_wandb_name,
        )
        print(
            f"spawned kd-chat: {call.object_id} — mirrors to {target_repo} "
            f"(init={init_hf_repo}/{init_hf_file}, teacher={kd_chat_teacher}, "
            f"steps={kd_chat_steps}, gpu={KD_GPU})"
        )
        return
    if rlvr_run:
        target_repo = (
            ""
            if hf_repo.lower() == "none"
            else (hf_repo or "HallD/OSRT-Ostinato-rlvr-v3")
        )
        call = run_rlvr.spawn(
            init_hf_repo, init_hf_file, target_repo,
            rlvr_steps, rlvr_group_size, rlvr_prompts,
            rlvr_lr, rlvr_use_vllm, rlvr_vllm_gpu_util,
            rlvr_backend, rlvr_kv_quant, rlvr_task_mix, rlvr_dynamic_sampling,
            rlvr_kl_coeff, rlvr_clip_eps_low, rlvr_clip_eps_high, rlvr_gdpo,
            rlvr_max_turn_tokens, rlvr_max_total_tokens,
            rlvr_ckpt_interval, rlvr_log_interval, rlvr_keep_remote,
        )
        print(
            f"spawned rlvr: {call.object_id} — mirrors to {target_repo} "
            f"(init={init_hf_repo}/{init_hf_file}, backend={'vllm' if rlvr_use_vllm else rlvr_backend}, "
            f"mix={rlvr_task_mix}, gdpo={rlvr_gdpo}, lr={rlvr_lr}, kl={rlvr_kl_coeff}, "
            f"clip={rlvr_clip_eps_low}/{rlvr_clip_eps_high}, gpu={RLVR_GPU})"
        )
        return
    if vision_stage:
        target_repo = hf_repo or f"HallD/OSRT-Ostinato-vision-{vision_stage}"
        call = run_vision.spawn(
            vision_stage, init_hf_repo, init_hf_file, target_repo,
            init_proj_repo, init_proj_file, vision_steps or None,
            vision_grad_accum or None, vision_ckpt_interval or None,
        )
        print(
            f"spawned vision-{vision_stage}: {call.object_id} — mirrors to {target_repo} "
            f"(init={init_hf_repo}/{init_hf_file})"
        )
        return
    if qat_mode:
        target_repo = hf_repo or f"HallD/OSRT-Ostinato-v7-qat-{qat_mode}"
        call = run_qat.spawn(
            qat_mode, init_hf_repo, init_hf_file, target_repo,
            qat_steps, qat_group_size, qat_batch_size, qat_grad_accum,
        )
        print(
            f"spawned qat-{qat_mode}: {call.object_id} — mirrors to {target_repo} "
            f"(init={init_hf_repo}/{init_hf_file})"
        )
        return
    if stage_config:
        target_repo = hf_repo or f"HallD/OSRT-Ostinato-{stage_config.replace('_', '-')}"
        call = run_stage.spawn(
            stage_config,
            target_repo,
            init_hf_repo,
            init_hf_file,
            stage_steps or None,
            micro_batch_scale,
            wandb_run_id,
            stage_stop_step or None,
            stage_require_resume,
        )
        print(
            f"spawned {stage_config}: {call.object_id} — mirrors to {target_repo} "
            f"(init={init_hf_repo}/{init_hf_file})"
        )
        return
    if midtrain_v5_run:
        call = midtrain_v5.spawn(
            hf_repo or MIDTRAIN_V5_HF_REPO,
            midtrain_steps or None,
            micro_batch_scale,
            wandb_run_id,
        )
        print(
            f"spawned midtrain_v5: {call.object_id} — resumes from /vol/midtrain_v5, "
            f"mirrors to {hf_repo or MIDTRAIN_V5_HF_REPO}"
        )
        return
    if midtrain_run:
        call = midtrain.spawn(hf_repo or MIDTRAIN_HF_REPO, midtrain_steps or None,
                              micro_batch_scale, wandb_run_id)
        print(f"spawned midtrain: {call.object_id} — resumes from /vol/midtrain_v4, "
              f"mirrors to {hf_repo or MIDTRAIN_HF_REPO}")
        return
    if sft_probe_run:
        call = sft_probe.spawn(sft_steps)
        print(f"spawned sft_probe: {call.object_id} — writes /vol/sft/<run> and "
              "pushes the merged checkpoint to the HF mirror")
        return
    if trunk_run:
        call = trunk.spawn(hf_repo, trunk_steps or None, micro_batch_scale,
                           wandb_run_id)
        print(f"spawned trunk: {call.object_id} — resumes from /vol/trunk on "
              "re-invoke and re-spawns itself at the 23h boundary")
        return
    if sanity:
        print(v7_sanity.remote(sanity_steps))
        return
    if spawn:
        call = ladder_arm.spawn(arm, total_steps, seq_len)
        print(f"spawned ladder arm {arm}: {call.object_id}")
        print("Detached. Watch it in the Modal dashboard or W&B.")
    else:
        print(ladder_arm.remote(arm, total_steps, seq_len))
