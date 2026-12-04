# RTX 3090 Training Setup Guide

Turnkey onboarding and operations guide for running OSRT Ostinato knowledge midtraining on a local Ubuntu/Linux host with a `24 GB` NVIDIA RTX 3090 (`sm_86`), with seamless checkpoint handoff to and from Colab G4 (`RTX PRO 6000 96 GB`).

## Project and Current State Snapshot

- **Architecture:** `968.5M` physical parameters (`963.7M` deployed when `mtp_loss_weight=0.0`), `263M` active per token (`27.16%`, `~1.20B` 6-loop FLOP-equivalent). `3` physical blocks × `6` recursive loops (`18` effective layers), `dim=1536`, `24` Q / `8` KV GQA (`head_dim=64`, QK-Norm), `512`-d single-latent KDV cache, `28` routed experts (`h=2112`, top-`4`) + `1` shared expert (`h=3840`), `49,184` real vocab (`49,280` padded).
- **Current locked release:** `HallD/OSRT-Ostinato-star-v1` (`r2_final.pt`). Leave this release untouched while base knowledge midtraining runs.
- **Branch point (`HallD/OSRT-Ostinato-midtrain-v5/osrt_final.pt`):** Pre-SFT native `8K` RoPE base at `23.81B` cumulative base tokens (`FineWeb-Edu 2.6222` at `8192×2`, `2.6899` at `4096×6`). Midtraining branches here rather than from post-SFT/RLVR weights because SFT/RLVR narrows base entropy (`FineWeb-Edu` rose to `3.16–3.24`) and injects short-turn assistant biases, while native `8K` RoPE runs compiled Flash SDPA without `256K` YaRN/FlexAttention overhead.
- **Target recipe (`knowledge_midtrain`):** `43` preflighted commercial-clean streams across five pillars — Maths `22%`, Code `26%` (including Rust `4.0%` and Go `2.5%`), Science/STEM `16%`, General `22%`, UK Regulated `14%` — syncing checkpoints to private HF repo `HallD/OSRT-Ostinato-knowledge`.

## Hardware and Environment Setup

**Requirements:** Ubuntu/Linux, NVIDIA driver supporting CUDA 12.4+, RTX 3090 (`24 GB`, `sm_86`), Python `3.11+`, and at least **`25 GB` free disk** (`~8.0 GB` cached init weights + `~8.0 GB` per local checkpoint + `.venv` and HF cache).

### 1. Clone and create virtual environment

```bash
git clone https://github.com/CodeHalwell/OSRT-Ostinato.git
cd OSRT-Ostinato

# With uv (preferred) — or substitute `python3.11 -m venv .venv && .venv/bin/pip`
uv venv --python 3.11 .venv
source .venv/bin/activate

# Install CUDA PyTorch (use cu128 instead of cu124 if your driver is CUDA 12.8+)
uv pip install torch --index-url https://download.pytorch.org/whl/cu124

# Pinned runtime dependencies matching notebooks/knowledge_midtrain_colab.ipynb
# Do NOT upgrade datasets>=5 or pyarrow>=24.
uv pip install \
    "datasets>=4.6.1,<5.0" \
    "pyarrow<24" \
    "huggingface_hub>=0.35,<2.0" \
    "transformers>=5.3.0" \
    "tokenizers>=0.22.2" \
    "safetensors>=0.7.0" \
    "wandb>=0.25.1" \
    python-dotenv
uv pip install --no-deps -e .
```

### 2. Configure environment variables

Create `.env` in the repo root (`train_main.py` loads it automatically via `python-dotenv`) and lock its permissions:

```bash
cat <<'EOF' > .env
HF_TOKEN=<your_hf_write_token>
WANDB_API_KEY=<your_wandb_api_key>
TOKENIZERS_PARALLELISM=false
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HF_HUB_DISABLE_XET=1
EOF
chmod 600 .env
```

`HF_TOKEN` must have **write** access to `HallD/OSRT-Ostinato-knowledge` and read access to the gated Nvidia repos already unlocked on `HallD`. The push daemon runs a write probe at startup and aborts before spending GPU time if the token is read-only.

### 3. Persistent terminal session

Always run training in the foreground inside `tmux` (never `nohup` or `&`):

```bash
tmux new -s osrt
# Detach: Ctrl+b then d
# Reattach: tmux attach -t osrt
```

## Zero-Spend Preflight and VRAM Smoke Test

### 1. GPU, tokeniser contract, and config validation

```bash
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

set -a && source .env && set +a
PYTHONPATH=src .venv/bin/python - <<'EOF'
import torch
from transformers import AutoTokenizer
from osrt.tokenizer_contract import validate_tokenizer_contract
from osrt.train_config import KnowledgeMidtrainConfig
from osrt.train_main import apply_micro_batch_size

assert torch.cuda.is_available(), "CUDA GPU not visible"
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print(f"GPU: {name} | compute_cap={cap[0]}.{cap[1]} (expect 8.6 / sm_86)")

validate_tokenizer_contract(AutoTokenizer.from_pretrained("tokenizer"))
cfg = KnowledgeMidtrainConfig()
cfg.validate()
apply_micro_batch_size(cfg, 1)
ph = cfg.phases["knowledge_midtrain"]
assert (ph["batch_size"], ph["grad_accum_steps"], ph["seq_len"]) == (1, 66, 4096)
print(
    f"Preflight OK | streams={len(ph['datasets'])} | "
    f"tok/step={ph['batch_size'] * ph['grad_accum_steps'] * ph['seq_len']:,} | "
    f"eval={cfg.eval_batch_size}x{cfg.eval_steps}"
)
EOF
```

### 2. Short 24 GB VRAM smoke test (`--stop-step 2`)

Runs step-0 held-out eval plus three compiled optimiser steps (`0`, `1`, `2`) into a throwaway directory with W&B and HF sync disabled. Expect `~5–8 min` initial `torch.compile` warmup, peak VRAM **`~17–19 GB / 24 GB`**, and a clean `run_training -> stopped` exit:

```bash
set -a && source .env && set +a
PYTHONPATH=src .venv/bin/python -m osrt.train_main \
    --config knowledge_midtrain \
    --tokenizer-path ./tokenizer \
    --ckpt-dir /tmp/osrt_smoke_3090 \
    --init-hf-repo HallD/OSRT-Ostinato-midtrain-v5 \
    --init-hf-file osrt_final.pt \
    --micro-batch-size 1 \
    --grad-ckpt \
    --no-wandb \
    --stop-step 2
```

Confirm in stdout:
- `Gradient checkpointing: ENABLED (model._osrt_grad_ckpt=True)`
- `micro-batch size 1 (exact; eval_batch_size=1, eval_steps=120)`
- `step 0/... | ... | vram 17.x–19.xGB`
- `run_training -> stopped`

Clean up the throwaway directory afterwards: `rm -rf /tmp/osrt_smoke_3090`.

## Launch and Auto-Resume

Run inside `tmux` (`tmux new -s osrt`). Re-running this **exact same command** auto-resumes from the highest local or remote checkpoint in `HallD/OSRT-Ostinato-knowledge`, ignores `--init-hf-*` once a step checkpoint exists, restores the `TokenStream` cursor and `wandb_run_id.txt`, and continues one W&B run:

```bash
set -a && source .env && set +a
PYTHONPATH=src .venv/bin/python -m osrt.train_main \
    --config knowledge_midtrain \
    --tokenizer-path ./tokenizer \
    --ckpt-dir ./checkpoints/knowledge_midtrain \
    --hf-repo HallD/OSRT-Ostinato-knowledge \
    --init-hf-repo HallD/OSRT-Ostinato-midtrain-v5 \
    --init-hf-file osrt_final.pt \
    --micro-batch-size 1 \
    --grad-ckpt \
    --stop-step 18500
```

### Expected numbers and operational cadence

- **Effective batch:** `1 × 4096 × 66 = 270,336` tokens/step (exact integer division, zero float-rounding drift).
- **Held-out eval:** `eval_at_start=True`, `eval_interval=500`, automatically clamped to `eval_batch_size=1, eval_steps=120` (`491,520` identical `CC-MAIN-2025-26` tokens as Colab G4's `6 × 20`, avoiding 24 GB eval OOM).
- **Throughput:** `~4.5K–6.5K tok/s` (`~42–60 s/step`, `~0.4–0.55B` tokens/day).
- **Checkpoints:** saved and synced to HF every `500` steps (`~6–8.5 h`), keeping the newest `3` checkpoints remote and purging stale LFS objects automatically.
- **23 h rescue timer:** `OSRT_RESCUE_AFTER_SEC` defaults to `82800` (23 h), writing `osrt_rescue_step_N.pt`, flushing to HF, and exiting with `run_training -> rescued`. Re-run the launch command to continue, or export `OSRT_RESCUE_AFTER_SEC=604800` (7 days) on a persistent box.

### Stage gates

- **Gate 0 (Stability, steps `0–3,000`):** Watch `FineWeb-Edu` (`4K`) at `eval_interval=500`. Target `< 2.94`, turning downward by step `3,000`. If flat above `2.94`, stop cleanly and lower `peak_lr` from `4e-5` to `3e-5` (and `muon_lr` proportionally from `1.2e-3` to `9e-4`) before spending further compute.
- **Gate 1 (Leg 1 target, step `18,500`):** `+5.0B` new tokens (`~28.8B` cumulative base tokens). Branch a `1,500`-step mini-cooldown (`--cooldown-steps 1500` to `HallD/OSRT-Ostinato-knowledge-cooldown`) and run the Modal H100 stage-gate eval (`FineWeb-Edu <= 2.52`, MMLU `>= 27.5%`, HellaSwag `>= 38.0%`).

## Seamless Handoff Between RTX 3090 and Colab G4

> **Never run the RTX 3090 and Colab G4 simultaneously on `HallD/OSRT-Ostinato-knowledge`.** Two concurrent writers will overwrite checkpoints, diverge the data stream cursor, and corrupt the W&B run.

`_STRICT_TRAIN_RECIPE_KEYS` and `_phase_plan_digest` (`src/osrt/train.py`) verify `tokens_per_step = 270,336`, `seq_len = 4096`, schedule, LRs, dataset entries, and tokeniser SHA-256 — and deliberately omit per-device `(batch_size, grad_accum_steps)`, `gradient_checkpointing`, and `eval_batch_size`. Handing off between RTX 3090 (`1×4096×66`, `--grad-ckpt`, `eval 1×120`) and Colab G4 (`3×4096×22`, `--micro-batch-scale 0.5`, `eval 6×20`) passes fail-closed resume checks with **no** `OSRT_ALLOW_RECIPE_DRIFT=1`.

### Moving from RTX 3090 to Colab G4

1. Let the run reach `--stop-step` (a multiple of `500`), or wait for a `-> Checkpoint saved: .../osrt_step_N.pt` line and press `Ctrl+C` **once** (`SIGINT`).
2. Wait for the `finally` sync flush to print `[hf-sync] flush complete` and for the process to exit. **Never `kill -9` during an upload.**
3. Open `notebooks/knowledge_midtrain_colab.ipynb` on Colab G4 and run top-to-bottom (`pull_latest` pulls the newest checkpoint and `wandb_run_id.txt`).

### Moving from Colab G4 back to RTX 3090

1. Stop the Colab G4 cell cleanly after a checkpoint save and wait until `[hf-sync] flush complete` prints.
2. On the RTX 3090 host, re-run the exact launch command from **Launch and Auto-Resume** above. `pull_latest` detects that the remote step is ahead of local disk, downloads it, refreshes `wandb_run_id.txt`, and resumes automatically.

## Guardrails and Reference Pointers

- **Dependency pins:** Never install `datasets>=5` or `pyarrow>=24` (breaks `TokenStream.state_dict()` resume and spikes Arrow memory buffers).
- **Single-process loader:** Keep `dataloader_num_workers=0` (required for `TokenStream.state_dict()` cursor persistence and prevents semaphore leaks / connection storms across 43 HF streams).
- **Secret hygiene:** Never print `HF_TOKEN`, `WANDB_API_KEY`, or `.env` contents in shell commands, logs, or commits.
- **Protected eval harness:** Keep `src/osrt/agent_harness_eval.py` untouched.
- **Tracked in git (present in every clone):**
  - `docs/COLAB_V7_KNOWLEDGE_EXTENSION_PLAN.md` — full 5-pillar data mixture, stage-gate thresholds, and token/compute maths.
  - `notebooks/knowledge_midtrain_colab.ipynb` — Colab G4 launch and cooldown notebook.
  - `RUNBOOK.md` — general training, health gates, and W&B signal reference.
  - `src/osrt/train_main.py`, `src/osrt/train_config.py`, `scripts/hf_ckpt_sync.py`.
- **Local-only on Daniel's workstation (untracked in git — not present in a fresh clone unless pushed):**
  - `docs/research/2026-12-foundation-training/README.md` — broader foundation-training research brief and experiment register.
