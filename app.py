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
            "HF_HUB_DISABLE_XET": "1",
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
star_image = (
    base_image.pip_install("pytest")
    .add_local_dir("src", "/root/src")
    .add_local_dir("tokenizer", "/root/tokenizer")
    .add_local_dir("scripts", "/root/scripts")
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

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi, hf_hub_download
    vol.reload()
    ckpt_path = _resolve_vol_or_hf_file(
        init_hf_repo,
        init_hf_file,
        "/root/eval_ckpt",
        "checkpoint",
        hf_hub_download,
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

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi, hf_hub_download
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


def _build_eval_harness_cmd(
    ckpt_path: str,
    out_json: str,
    *,
    max_turns: int = 6,
    max_tokens: int = 512,
    max_len: int = 16384,
    compile_cuda: bool = True,
    python_exe: str | None = None,
) -> list[str]:
    import sys

    cmd = [
        python_exe or sys.executable,
        "/root/scripts/eval_agent_harness.py",
        "--ckpt", ckpt_path,
        "--tokenizer", "/root/tokenizer",
        "--backend", "cuda",
        "--max-len", str(max_len),
        "--max-turns", str(max_turns),
        "--max-tokens", str(max_tokens),
        "--out", out_json,
    ]
    if compile_cuda:
        cmd.append("--compile-cuda")
    return cmd


def _build_eval_weaknesses_cmd(
    ckpt_path: str,
    out_json: str,
    *,
    python_exe: str | None = None,
) -> list[str]:
    import sys

    return [
        python_exe or sys.executable,
        "/root/scripts/eval_weaknesses.py",
        "--ckpt", ckpt_path,
        "--tokenizer", "/root/tokenizer",
        "--device", "cuda",
        "--out", out_json,
    ]


def _build_collect_rollouts_cmd(
    *,
    mode: str,
    out_trajectories: str,
    out_stats: str,
    out_replay: str = "",
    ckpt_path: str = "",
    num_tasks: int = 0,
    samples_per_task: int = 4,
    temperature: float = 0.6,
    max_turns: int = 6,
    max_tokens: int = 512,
    max_len: int = 16384,
    seed: int = 42,
    compile_cuda: bool = True,
    python_exe: str | None = None,
) -> list[str]:
    import sys

    cmd = [
        python_exe or sys.executable,
        "/root/scripts/collect_star_rollouts.py",
        "--mode", mode,
        "--tokenizer", "/root/tokenizer",
        "--seed", str(seed),
        "--out-trajectories", out_trajectories,
        "--out-stats", out_stats,
    ]
    if out_replay:
        cmd.extend(["--out-replay", out_replay])
    if num_tasks > 0:
        cmd.extend(["--num-tasks", str(num_tasks)])
    if mode != "scripted":
        cmd.extend([
            "--ckpt", ckpt_path,
            "--backend", "cuda",
            "--max-len", str(max_len),
            "--samples-per-task", str(samples_per_task),
            "--temperature", str(temperature),
            "--max-turns", str(max_turns),
            "--max-tokens", str(max_tokens),
        ])
        if compile_cuda:
            cmd.append("--compile-cuda")
    return cmd


def _build_train_star_cmd(
    *,
    ckpt_path: str,
    out_dir: str,
    run_id: str,
    trajectories_jsonls: list[str],
    replay_jsonl: str,
    steps: int,
    lr: float,
    batch_size: int,
    grad_accum: int,
    max_seq_len: int,
    replay_ratio: float,
    wiseft_alphas: str,
    seed: int = 42,
    save_bf16: bool = True,
    no_scripted_seeds: bool = True,
    python_exe: str | None = None,
) -> list[str]:
    import sys

    cmd = [
        python_exe or sys.executable,
        "/root/scripts/train_star_agent.py",
        "--ckpt", ckpt_path,
        "--tokenizer-path", "/root/tokenizer",
        "--out-dir", out_dir,
        "--run-id", run_id,
        "--steps", str(steps),
        "--warmup-steps", str(max(5, steps // 10)),
        "--lr", str(lr),
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--max-seq-len", str(max_seq_len),
        "--replay-ratio", str(replay_ratio),
        "--seed", str(seed),
    ]
    if no_scripted_seeds:
        cmd.append("--no-scripted-seeds")
    if save_bf16:
        cmd.append("--save-bf16")
    if wiseft_alphas:
        cmd.extend(["--wiseft-alphas", wiseft_alphas])
    for path in trajectories_jsonls:
        cmd.extend(["--trajectories-jsonl", path])
    if replay_jsonl:
        cmd.extend(["--replay-jsonl", replay_jsonl])
    return cmd


def _summarise_harness_report(report: dict) -> dict:
    summary = report.get("summary") or {}
    violations = dict(summary.get("protocol_violations") or {})
    total_violations = sum(int(v) for v in violations.values())
    return {
        "total_tasks": int(summary.get("total_tasks", 0)),
        "passed_tasks": int(summary.get("passed_tasks", 0)),
        "overall_pass_rate": float(summary.get("overall_pass_rate", 0.0)),
        "by_bucket": dict(summary.get("by_bucket") or {}),
        "protocol_violations": violations,
        "total_violations": total_violations,
    }


def _summarise_weaknesses_report(report: dict) -> dict:
    return {
        "total_passed": int(report.get("total_passed", 0)),
        "total_probes": int(report.get("total_probes", 0)),
        "pass_rate": float(report.get("pass_rate", 0.0)),
        "categories": dict(report.get("categories") or {}),
    }


def _select_best_star_candidate(
    candidates: list[dict],
    *,
    baseline_weak_rate: float | None = None,
    max_weak_drop: float = 0.10,
) -> dict:
    if not candidates:
        raise ValueError("Cannot select best STaR candidate from an empty list")
    pool = candidates
    if baseline_weak_rate is not None:
        guarded = [
            c for c in candidates
            if float((c.get("weaknesses") or {}).get("pass_rate", 0.0)) >= baseline_weak_rate - max_weak_drop
        ]
        if guarded:
            pool = guarded

    def _score(cand: dict) -> tuple[float, int, float, int]:
        h = cand.get("harness") or {}
        w = cand.get("weaknesses") or {}
        return (
            float(h.get("overall_pass_rate", 0.0)),
            -int(h.get("total_violations", 0)),
            float(w.get("pass_rate", 0.0)),
            int(h.get("passed_tasks", 0)),
        )

    return max(pool, key=_score)


def _upload_hf_artifact(
    api,
    local_path: str,
    path_in_repo: str,
    repo_id: str,
    commit_message: str,
) -> str | None:
    import os

    if not repo_id or not os.path.isfile(local_path):
        return None
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    return path_in_repo


def _resolve_vol_or_hf_file(
    hf_repo: str,
    hf_file: str,
    local_dir: str,
    label: str,
    download_fn,
) -> str:
    import os

    vol_cached = (
        hf_file
        if hf_file.startswith("/vol/")
        else f"/vol/base_ckpts/{os.path.basename(hf_file)}"
    )
    if os.path.isfile(vol_cached):
        print(f"[star] using Modal volume {label} -> {vol_cached}", flush=True)
        return vol_cached
    print(f"[star] downloading {hf_repo}/{hf_file}...", flush=True)
    path = download_fn(hf_repo, hf_file, local_dir=local_dir)
    print(f"[star] downloaded -> {path}", flush=True)
    return path


def _evaluate_star_candidate(
    *,
    ckpt_path: str,
    label: str,
    hf_filename: str,
    eval_dir: str,
    env: dict,
    api,
    hf_repo: str,
    round_tag: str,
    max_turns: int = 6,
    max_tokens: int = 512,
    compile_cuda: bool = True,
) -> dict:
    import json
    import os
    import subprocess

    os.makedirs(eval_dir, exist_ok=True)
    stem = f"{round_tag}_{label}" if label else round_tag
    harness_json = os.path.join(eval_dir, f"{stem}_agent_harness.json")
    weak_json = os.path.join(eval_dir, f"{stem}_weaknesses.json")

    print(f"[star] eval {stem}: running 40-task harness on {ckpt_path}...", flush=True)
    subprocess.run(
        _build_eval_harness_cmd(
            ckpt_path,
            harness_json,
            max_turns=max_turns,
            max_tokens=max_tokens,
            compile_cuda=compile_cuda,
        ),
        env=env,
        check=True,
    )
    print(f"[star] eval {stem}: running weakness probes...", flush=True)
    subprocess.run(
        _build_eval_weaknesses_cmd(ckpt_path, weak_json),
        env=env,
        check=True,
    )
    with open(harness_json, encoding="utf-8") as fh:
        harness_raw = json.load(fh)
    with open(weak_json, encoding="utf-8") as fh:
        weak_raw = json.load(fh)

    harness_summary = _summarise_harness_report(harness_raw)
    weak_summary = _summarise_weaknesses_report(weak_raw)
    print(
        f"[star] eval {stem} done: harness={harness_summary.get('overall_pass_rate')} "
        f"({harness_summary.get('passed_tasks')}/{harness_summary.get('total_tasks')}, "
        f"viols={harness_summary.get('total_violations')}) "
        f"weak={weak_summary.get('pass_rate')}",
        flush=True,
    )

    harness_hf = _upload_hf_artifact(
        api,
        harness_json,
        f"evals/{stem}_agent_harness.json",
        hf_repo,
        f"Add agent harness eval for {stem}",
    )
    weak_hf = _upload_hf_artifact(
        api,
        weak_json,
        f"evals/{stem}_weaknesses.json",
        hf_repo,
        f"Add weakness eval for {stem}",
    )
    return {
        "label": label or round_tag,
        "ckpt_path": ckpt_path,
        "hf_filename": hf_filename,
        "harness": harness_summary,
        "weaknesses": weak_summary,
        "harness_eval_hf": harness_hf,
        "weaknesses_eval_hf": weak_hf,
    }


def _comparison_row(entry: dict) -> dict:
    h = entry.get("harness") or {}
    w = entry.get("weaknesses") or {}
    return {
        "checkpoint": entry.get("hf_filename"),
        "overall_pass_rate": h.get("overall_pass_rate"),
        "passed_tasks": h.get("passed_tasks"),
        "total_tasks": h.get("total_tasks"),
        "by_bucket": {
            b: stats.get("pass_rate")
            for b, stats in (h.get("by_bucket") or {}).items()
        },
        "protocol_violations": h.get("protocol_violations"),
        "total_violations": h.get("total_violations"),
        "weaknesses_pass_rate": w.get("pass_rate"),
        "weaknesses_passed": w.get("total_passed"),
        "weaknesses_total": w.get("total_probes"),
    }


def _run_star_round(
    *,
    round_idx: int,
    current_best_ckpt: str,
    work_dir: str,
    scripted_traj: str,
    replay_jsonl: str,
    acc_self_star_trajs: list[str],
    extra_traces_path: str,
    steps: int,
    lr: float,
    batch_size: int,
    grad_accum: int,
    max_seq_len: int,
    replay_ratio: float,
    samples_per_task: int,
    rollout_tasks: int,
    rollout_temp: float,
    wiseft_alphas: str,
    baseline_weak_rate: float | None,
    env: dict,
    api,
    hf_repo: str,
) -> tuple[dict, dict]:
    import json
    import os
    import subprocess

    r_tag = f"r{round_idx}"
    r_dir = os.path.join(work_dir, r_tag)
    ckpt_dir = os.path.join(r_dir, "ckpts")
    eval_dir = os.path.join(r_dir, "evals")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    self_star_traj = os.path.join(r_dir, f"{r_tag}_self_star_trajectories.jsonl")
    self_star_stats_path = os.path.join(r_dir, f"{r_tag}_self_star_stats.json")
    print(
        f"[star {r_tag}] start | ckpt={current_best_ckpt} steps={steps} lr={lr} "
        f"| collecting self-STaR rollouts ({rollout_tasks}x{samples_per_task})...",
        flush=True,
    )
    subprocess.run(
        _build_collect_rollouts_cmd(
            mode="self_star",
            ckpt_path=current_best_ckpt,
            num_tasks=rollout_tasks,
            samples_per_task=samples_per_task,
            temperature=rollout_temp,
            seed=100 * round_idx,
            out_trajectories=self_star_traj,
            out_stats=self_star_stats_path,
        ),
        env=env,
        check=True,
    )
    _upload_hf_artifact(
        api,
        self_star_stats_path,
        f"data/{r_tag}_self_star_stats.json",
        hf_repo,
        f"Add self-STaR rollout stats ({r_tag})",
    )
    if os.path.isfile(self_star_traj) and os.path.getsize(self_star_traj) > 0:
        acc_self_star_trajs.append(self_star_traj)
        _upload_hf_artifact(
            api,
            self_star_traj,
            f"data/{r_tag}_self_star_trajectories.jsonl",
            hf_repo,
            f"Add verified self-STaR trajectories ({r_tag})",
        )

    rollout_stats: dict = {}
    if os.path.isfile(self_star_stats_path):
        with open(self_star_stats_path, encoding="utf-8") as fh:
            rollout_stats = json.load(fh)
    print(f"[star {r_tag}] rollouts done: {rollout_stats}", flush=True)

    traj_inputs = [scripted_traj, *acc_self_star_trajs]
    if extra_traces_path:
        traj_inputs.append(extra_traces_path)
    run_id = f"star-v1-{r_tag}"
    print(
        f"[star {r_tag}] training {run_id} ({steps} steps, {len(traj_inputs)} trajectory files)...",
        flush=True,
    )
    subprocess.run(
        _build_train_star_cmd(
            ckpt_path=current_best_ckpt,
            out_dir=ckpt_dir,
            run_id=run_id,
            trajectories_jsonls=traj_inputs,
            replay_jsonl=replay_jsonl,
            steps=steps,
            lr=lr,
            batch_size=batch_size,
            grad_accum=grad_accum,
            max_seq_len=max_seq_len,
            replay_ratio=replay_ratio,
            wiseft_alphas=wiseft_alphas,
            seed=42 + round_idx,
            save_bf16=True,
            no_scripted_seeds=True,
        ),
        env=env,
        check=True,
    )

    summary_path = os.path.join(ckpt_dir, f"osrt_star_{run_id}_summary.json")
    with open(summary_path, encoding="utf-8") as fh:
        train_summary = json.load(fh)
    print(
        f"[star {r_tag}] training done: val_loss {train_summary.get('val_loss_start')} -> "
        f"{train_summary.get('val_loss_end')} | evaluating candidates...",
        flush=True,
    )
    _upload_hf_artifact(
        api,
        summary_path,
        f"evals/{r_tag}_train_summary.json",
        hf_repo,
        f"Add STaR train summary ({r_tag})",
    )

    candidate_specs: list[tuple[str, str, str]] = [
        ("final", train_summary["final_ckpt"], f"{r_tag}_final.pt"),
    ]
    for alpha_key, w_path in (train_summary.get("wiseft_ckpts") or {}).items():
        candidate_specs.append((f"wiseft_{alpha_key}", w_path, f"{r_tag}_wiseft_{alpha_key}.pt"))

    evaluated: list[dict] = []
    for label, cand_path, hf_name in candidate_specs:
        _upload_hf_artifact(
            api,
            cand_path,
            hf_name,
            hf_repo,
            f"Upload STaR checkpoint {hf_name}",
        )
        ev = _evaluate_star_candidate(
            ckpt_path=cand_path,
            label=label,
            hf_filename=hf_name,
            eval_dir=eval_dir,
            env=env,
            api=api,
            hf_repo=hf_repo,
            round_tag=r_tag,
        )
        evaluated.append(ev)

    winner = _select_best_star_candidate(evaluated, baseline_weak_rate=baseline_weak_rate)
    print(f"[star {r_tag}] winner -> {winner['label']} ({winner['hf_filename']})", flush=True)
    round_report = {
        "round": round_idx,
        "run_id": run_id,
        "steps": steps,
        "lr": lr,
        "rollout_seed": 100 * round_idx,
        "rollout_stats": rollout_stats,
        "train_summary": {
            "train_loss": train_summary.get("train_loss"),
            "val_loss_start": train_summary.get("val_loss_start"),
            "val_loss_end": train_summary.get("val_loss_end"),
            "train_examples": train_summary.get("train_examples"),
            "val_examples": train_summary.get("val_examples"),
            "dropped_for_length": train_summary.get("dropped_for_length", 0),
        },
        "candidates": evaluated,
        "winner": winner,
    }
    return round_report, winner


@app.function(
    gpu=GPU,
    image=star_image,
    timeout=4 * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_eval_agent_harness(
    init_hf_repo: str,
    init_hf_file: str,
    hf_repo: str = "",
    out_name: str = "evals/agent_harness_eval.json",
    max_turns: int = 6,
    max_tokens: int = 512,
    compile_cuda: bool = True,
) -> dict:
    """Run the 40-task coding-agent harness eval on Modal CUDA and upload provenance-stamped JSON."""
    import json
    import os
    import subprocess

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/vol/inductor_cache"
    from huggingface_hub import HfApi, hf_hub_download
    vol.reload()

    target_repo = "" if hf_repo.lower() == "none" else (hf_repo or init_hf_repo)
    out_json = "/tmp/agent_harness_eval.json"
    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}
    try:
        ckpt_path = _resolve_vol_or_hf_file(
            init_hf_repo,
            init_hf_file,
            "/root/eval_agent_harness_ckpt",
            "checkpoint",
            hf_hub_download,
        )
        subprocess.run(
            _build_eval_harness_cmd(
                ckpt_path,
                out_json,
                max_turns=max_turns,
                max_tokens=max_tokens,
                max_len=16384,
                compile_cuda=compile_cuda,
            ),
            env=env,
            check=True,
        )
        with open(out_json, encoding="utf-8") as fh:
            report = json.load(fh)
        if target_repo:
            api = HfApi()
            api.create_repo(target_repo, private=True, exist_ok=True)
            _upload_hf_artifact(
                api,
                out_json,
                out_name,
                target_repo,
                f"Add 40-task agent harness eval for {init_hf_file}",
            )
    finally:
        vol.commit()

    summary = _summarise_harness_report(report)
    return {
        "init_hf_repo": init_hf_repo,
        "init_hf_file": init_hf_file,
        "hf_repo": target_repo,
        "out_name": out_name,
        **summary,
        "provenance": report.get("provenance"),
    }


@app.function(
    gpu=TRUNK_GPU,
    image=star_image,
    timeout=6 * 3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-secret"),
             modal.Secret.from_name("wandb-secret")],
)
def run_star_agent(
    init_hf_repo: str,
    init_hf_file: str,
    hf_repo: str = "HallD/OSRT-Ostinato-star-v1",
    rounds: int = 2,
    steps_r1: int = 200,
    steps_r2: int = 150,
    lr_r1: float = 5e-6,
    lr_r2: float = 3e-6,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_seq_len: int = 8192,
    replay_ratio: float = 0.25,
    samples_per_task: int = 4,
    rollout_tasks: int = 80,
    rollout_temp: float = 0.6,
    wiseft_alphas: str = "0.5,0.7",
    extra_traces_hf_repo: str = "",
    extra_traces_hf_file: str = "",
) -> dict:
    """End-to-end multi-round STaR flywheel on Modal B200 with 40-task harness + weakness evals."""
    import json
    import os
    import subprocess

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/vol/inductor_cache"
    from huggingface_hub import HfApi, hf_hub_download
    vol.reload()

    hf_repo = "" if hf_repo.lower() == "none" else hf_repo
    if bool(extra_traces_hf_repo) != bool(extra_traces_hf_file):
        raise ValueError(
            "Provide both extra_traces_hf_repo and extra_traces_hf_file, or neither"
        )
    api = HfApi()
    if hf_repo:
        api.create_repo(hf_repo, private=True, exist_ok=True)

    run_slug = hf_repo.split("/")[-1] if hf_repo else "star_v1"
    work_dir = f"/vol/{run_slug}"
    data_dir = os.path.join(work_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": "/root/src:/root"}

    try:
        base_ckpt = _resolve_vol_or_hf_file(
            init_hf_repo,
            init_hf_file,
            "/root/base_star",
            "checkpoint",
            hf_hub_download,
        )
        print(f"[star] baseline eval start ({base_ckpt})...", flush=True)
        baseline = _evaluate_star_candidate(
            ckpt_path=base_ckpt,
            label="",
            hf_filename=init_hf_file,
            eval_dir=os.path.join(work_dir, "baseline_evals"),
            env=env,
            api=api,
            hf_repo=hf_repo,
            round_tag="baseline",
        )
        baseline_weak_rate = baseline["weaknesses"]["pass_rate"]
        print(
            f"[star] baseline eval done: harness={baseline['harness'].get('overall_pass_rate')} "
            f"weak={baseline_weak_rate}",
            flush=True,
        )

        scripted_traj = os.path.join(data_dir, "scripted_trajectories.jsonl")
        replay_jsonl = os.path.join(data_dir, "general_replay.jsonl")
        scripted_stats = os.path.join(data_dir, "scripted_stats.json")
        print("[star] collecting scripted seeds...", flush=True)
        subprocess.run(
            _build_collect_rollouts_cmd(
                mode="scripted",
                out_trajectories=scripted_traj,
                out_replay=replay_jsonl,
                out_stats=scripted_stats,
                seed=42,
            ),
            env=env,
            check=True,
        )
        print(f"[star] scripted seeds done -> {scripted_traj}", flush=True)
        _upload_hf_artifact(
            api,
            scripted_stats,
            "data/scripted_stats.json",
            hf_repo,
            "Add execution-verified scripted seed stats",
        )

        extra_traces_path = ""
        if extra_traces_hf_repo and extra_traces_hf_file:
            extra_traces_path = _resolve_vol_or_hf_file(
                extra_traces_hf_repo,
                extra_traces_hf_file,
                os.path.join(data_dir, "extra_traces"),
                "extra traces",
                hf_hub_download,
            )

        current_best_ckpt = base_ckpt
        acc_self_star_trajs: list[str] = []
        round_reports: list[dict] = []
        all_candidates: list[dict] = [baseline]
        comparison: dict[str, dict] = {"baseline": _comparison_row(baseline)}

        for r in range(1, max(1, int(rounds)) + 1):
            r_steps = steps_r1 if r == 1 else steps_r2
            r_lr = lr_r1 if r == 1 else lr_r2
            r_report, r_winner = _run_star_round(
                round_idx=r,
                current_best_ckpt=current_best_ckpt,
                work_dir=work_dir,
                scripted_traj=scripted_traj,
                replay_jsonl=replay_jsonl,
                acc_self_star_trajs=acc_self_star_trajs,
                extra_traces_path=extra_traces_path,
                steps=r_steps,
                lr=r_lr,
                batch_size=batch_size,
                grad_accum=grad_accum,
                max_seq_len=max_seq_len,
                replay_ratio=replay_ratio,
                samples_per_task=samples_per_task,
                rollout_tasks=rollout_tasks,
                rollout_temp=rollout_temp,
                wiseft_alphas=wiseft_alphas,
                baseline_weak_rate=baseline_weak_rate,
                env=env,
                api=api,
                hf_repo=hf_repo,
            )
            round_reports.append(r_report)
            all_candidates.extend(r_report["candidates"])
            comparison[f"r{r}"] = _comparison_row(r_winner)
            current_best_ckpt = r_winner["ckpt_path"]
            vol.commit()

        overall_winner = _select_best_star_candidate(
            all_candidates, baseline_weak_rate=baseline_weak_rate,
        )
        result = {
            "hf_repo": hf_repo,
            "init_hf_repo": init_hf_repo,
            "init_hf_file": init_hf_file,
            "rounds": rounds,
            "baseline": baseline,
            "round_results": round_reports,
            "comparison": comparison,
            "winning_checkpoint": overall_winner["hf_filename"],
            "winning_summary": _comparison_row(overall_winner),
        }
        summary_out = os.path.join(work_dir, "star_flywheel_summary.json")
        with open(summary_out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
            fh.write("\n")
        _upload_hf_artifact(
            api,
            summary_out,
            "evals/star_flywheel_summary.json",
            hf_repo,
            "Add STaR flywheel comparison summary",
        )
        print(
            f"[star] flywheel complete | overall winner -> {overall_winner['hf_filename']}",
            flush=True,
        )
        return result
    finally:
        vol.commit()


def _dispatch_eval_and_star(
    *,
    soup_run: bool,
    hf_repo: str,
    soup_ckpts: str,
    soup_sft_eval: bool,
    soup_push: bool,
    soup_weights: str,
    soup_out_name: str,
    eval_long_ctx: bool,
    init_hf_repo: str,
    init_hf_file: str,
    eval_lengths: str,
    eval_max_pos: int,
    eval_yarn_factor: float,
    eval_window: int,
    eval_kv_quant: str,
    eval_longwriter: int,
    eval_n_per_task: int,
    eval_chat_format: bool,
    eval_weaknesses: bool,
    eval_agent_harness: bool,
    eval_harness_out_name: str,
    eval_harness_max_turns: int,
    eval_harness_max_tokens: int,
    eval_harness_compile_cuda: bool,
    spawn: bool,
    star_run: bool,
    star_rounds: int,
    star_steps_r1: int,
    star_steps_r2: int,
    star_lr_r1: float,
    star_lr_r2: float,
    star_batch_size: int,
    star_grad_accum: int,
    star_max_seq_len: int,
    star_replay_ratio: float,
    star_rollout_tasks: int,
    star_samples_per_task: int,
    star_rollout_temp: float,
    star_wiseft_alphas: str,
    star_extra_traces_repo: str,
    star_extra_traces_file: str,
) -> bool:
    if soup_run:
        res = run_soup.remote(
            hf_repo, soup_ckpts, soup_sft_eval, soup_push,
            weights=soup_weights, out_name=soup_out_name,
        )
        print(res)
        return True
    if eval_long_ctx:
        if spawn:
            call = run_eval_long_ctx.spawn(
                init_hf_repo, init_hf_file, eval_lengths, eval_max_pos,
                eval_yarn_factor, eval_window, eval_kv_quant, eval_longwriter,
                eval_n_per_task, eval_chat_format, eval_weaknesses, hf_repo,
            )
            print(
                f"spawned eval-long-ctx: {call.object_id} "
                f"(init={init_hf_repo}/{init_hf_file}, lengths={eval_lengths}, "
                f"upload={hf_repo or init_hf_repo})"
            )
        else:
            res = run_eval_long_ctx.remote(
                init_hf_repo, init_hf_file, eval_lengths, eval_max_pos,
                eval_yarn_factor, eval_window, eval_kv_quant, eval_longwriter,
                eval_n_per_task, eval_chat_format, eval_weaknesses, hf_repo,
            )
            print(res)
        return True
    if eval_agent_harness:
        if spawn:
            call = run_eval_agent_harness.spawn(
                init_hf_repo, init_hf_file, hf_repo,
                eval_harness_out_name, eval_harness_max_turns,
                eval_harness_max_tokens, eval_harness_compile_cuda,
            )
            print(
                f"spawned eval-agent-harness: {call.object_id} "
                f"(init={init_hf_repo}/{init_hf_file}, out={eval_harness_out_name})"
            )
        else:
            res = run_eval_agent_harness.remote(
                init_hf_repo, init_hf_file, hf_repo,
                eval_harness_out_name, eval_harness_max_turns,
                eval_harness_max_tokens, eval_harness_compile_cuda,
            )
            print(res)
        return True
    if star_run:
        target_repo = (
            ""
            if hf_repo.lower() == "none"
            else (hf_repo or "HallD/OSRT-Ostinato-star-v1")
        )
        call = run_star_agent.spawn(
            init_hf_repo, init_hf_file, target_repo,
            star_rounds, star_steps_r1, star_steps_r2,
            star_lr_r1, star_lr_r2, star_batch_size, star_grad_accum,
            star_max_seq_len, star_replay_ratio,
            star_samples_per_task, star_rollout_tasks, star_rollout_temp,
            star_wiseft_alphas, star_extra_traces_repo, star_extra_traces_file,
        )
        print(
            f"spawned star-agent: {call.object_id} — mirrors to {target_repo} "
            f"(init={init_hf_repo}/{init_hf_file}, rounds={star_rounds}, "
            f"steps={star_steps_r1}/{star_steps_r2}, tasks={star_rollout_tasks}x{star_samples_per_task}, "
            f"wiseft={star_wiseft_alphas}, gpu={TRUNK_GPU})"
        )
        return True
    return False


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
         eval_agent_harness: bool = False,
         eval_harness_out_name: str = "evals/agent_harness_eval.json",
         eval_harness_max_turns: int = 6, eval_harness_max_tokens: int = 512,
         eval_harness_compile_cuda: bool = True,
         star_run: bool = False, star_rounds: int = 2,
         star_steps_r1: int = 200, star_steps_r2: int = 150,
         star_lr_r1: float = 5e-6, star_lr_r2: float = 3e-6,
         star_batch_size: int = 2, star_grad_accum: int = 4,
         star_max_seq_len: int = 8192, star_replay_ratio: float = 0.25,
         star_rollout_tasks: int = 80, star_samples_per_task: int = 4,
         star_rollout_temp: float = 0.6, star_wiseft_alphas: str = "0.5,0.7",
         star_extra_traces_repo: str = "", star_extra_traces_file: str = "",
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
    --eval-long-ctx, --eval-agent-harness, --star-run, --rlvr-run,
    --vision-stage align|sft, --qat-mode q4|q2, --midtrain-v5-run,
    --trunk-run (the run), --sanity (30-step gate), or one ladder --arm."""
    if _dispatch_eval_and_star(
        soup_run=soup_run, hf_repo=hf_repo, soup_ckpts=soup_ckpts,
        soup_sft_eval=soup_sft_eval, soup_push=soup_push,
        soup_weights=soup_weights, soup_out_name=soup_out_name,
        eval_long_ctx=eval_long_ctx, init_hf_repo=init_hf_repo,
        init_hf_file=init_hf_file, eval_lengths=eval_lengths,
        eval_max_pos=eval_max_pos, eval_yarn_factor=eval_yarn_factor,
        eval_window=eval_window, eval_kv_quant=eval_kv_quant,
        eval_longwriter=eval_longwriter, eval_n_per_task=eval_n_per_task,
        eval_chat_format=eval_chat_format, eval_weaknesses=eval_weaknesses,
        eval_agent_harness=eval_agent_harness,
        eval_harness_out_name=eval_harness_out_name,
        eval_harness_max_turns=eval_harness_max_turns,
        eval_harness_max_tokens=eval_harness_max_tokens,
        eval_harness_compile_cuda=eval_harness_compile_cuda,
        spawn=spawn, star_run=star_run, star_rounds=star_rounds,
        star_steps_r1=star_steps_r1, star_steps_r2=star_steps_r2,
        star_lr_r1=star_lr_r1, star_lr_r2=star_lr_r2,
        star_batch_size=star_batch_size, star_grad_accum=star_grad_accum,
        star_max_seq_len=star_max_seq_len, star_replay_ratio=star_replay_ratio,
        star_rollout_tasks=star_rollout_tasks,
        star_samples_per_task=star_samples_per_task,
        star_rollout_temp=star_rollout_temp,
        star_wiseft_alphas=star_wiseft_alphas,
        star_extra_traces_repo=star_extra_traces_repo,
        star_extra_traces_file=star_extra_traces_file,
    ):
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
