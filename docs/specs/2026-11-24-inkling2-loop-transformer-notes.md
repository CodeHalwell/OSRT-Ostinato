# Thinking Machines Inkling 2 Mini & `TML-d24-varloop-research` — Analysis & OSRT Mapping

**Date:** 2026-11-24
**Status:** Research & design note (verified against `thinkingmachines/Inkling-2-Mini` & `thinkingmachines/TML-d24-varloop-research` model cards, `config.json`, and Hugging Face `transformers` `modular_inkling2_loop.py`; nothing active in `src/osrt/` changed).
**Companions:** `docs/RESEARCH.md` §11–12, `docs/specs/2026-11-24-glm54-loop-transformer-notes.md`, `docs/specs/2026-08-11-v7-roadmap.md` §6.2, `src/osrt/model.py`, `src/osrt/presets.py`.

---

## 1. Source & Architecture Summary (Verified from `config.json` + `modular_inkling2_loop.py`)

Thinking Machines Lab released **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`, Apache-2.0, 2026-11-20) alongside an open-weights variable-depth sibling **`TML-d24-varloop-research`** (`thinkingmachines/TML-d24-varloop-research`). Both use `model_type="inkling2_loop"`:

- **Parameter budget & native low-bit training:** `26.4B` total / `3.4B` physical active (`5.4B` effective weight activations/token at 3 passes; `+1.0B` per extra pass; `~20 GB` checkpoint). Hidden size `d = 2304`, `128` routed experts (`top-8`, `d_ff = 1152`, `0` shared experts, sigmoid router with correction bias and `route_scale = 8.0`, `mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`). Trained end-to-end from pretraining through RL in native **NVFP4** (layers `0–19`) + **MXFP8** (layers `20–23`), deployed without post-training quantization loss.
- **Prelude–Core–Coda topology (`6 + 12×3 + 6 = 48` logical layers from `24` physical):**
  - Four 6-layer **Attention-Residual** blocks (`n_layers_per_attn_res_block = 6`): Prelude (`0–5`) runs once, middle Core (`6–17`, 12 layers) runs `3` passes (`1..5` passes configurable via `loop_num_passes` in `varloop`), Coda (`18–23`) runs once.
  - Controlled loop-placement ablation (step `2,000`, equal training compute, 3 passes): looping middle layers (`7–18`) beat looping final layers (`13–24`) on **27 / 28 evaluations** (`1.51–1.91×` compute-equivalent loss gain vs `1.24–1.36×`).
  - Scaling-ladder comparison (unpruned looped vs unpruned non-looped): non-looped cost `7.5%` less training compute, **but needed `+140%` (`2.4×`) inference compute** to match looped loss on `512K`-token agentic traces.
- **Cross-pass stability via Prelude reset + Attention-Residual Messages + Rank-64 Gates (`modular_inkling2_loop.py:172-217, 535-561`):**
  - Unlike standard recurrent loops (`h <- f(h)`), **every pass `k >= 2` resets `(hidden_states, block_states)` back to the Prelude output `(pre_loop_hidden_states, pre_loop_block_states)`**.
  - Pass `k >= 2` reads Pass `k - 1` strictly via `Inkling2LoopMessageAttentionResidual`: 4 zero-initialised learned query vectors per loop layer (`shape = (12, 4, 2304)`) attend over Pass `k - 1`'s block-boundary states + final loop state to produce `(q_msg, k_msg, v_msg, mlp_msg)`.
  - Four fp32 rank-64 bottleneck gates (`Inkling2LoopMessageGate`, `loop_gate_rank = 64`) mix each sub-block input (`Q`, `K`, `V`, `MLP`) separately:
    $$g = W_{\text{down}}\big[\text{RMSNorm}(h),\, \text{RMSNorm}(\text{msg})\big] \in \mathbb{R}^{64}, \qquad \tilde{h} = \big(1 - \tanh(W_f g)\big) \odot h + \tanh(W_m g) \odot \text{msg}$$
  - At step 0 of loop conversion (`W_f = W_m = 0`), `forget_gate = message_gate = 0`, so **every pass starts exact-identity to Pass 1**, preventing residual norm blowup when introducing loops mid-training.
- **KV cache & hybrid `5:1` SWA:Global attention (`config.json` `local_layer_ids`, `modular_inkling2_loop.py:491-495, 542`):**
  - Each pass maintains **independent** KV and `Conv1d` (`sconv_kernel_size = 4`) cache slots (`total_num_hidden_layers = 24 + (P - 1) × 12 = 48` at `P = 3`; no cross-loop KV sharing in canonical HF `transformers`).
  - `1M` context stays tractable because **`20 / 24` physical layers (`10 / 12` looped layers) use `1,024`-token Sliding Window Attention**. Only physical layers `5, 11, 17, 23` run full global attention (`24 Q / 8 KV, d_head = 128`, relative bias `d_rel = 16, rel_extent = 1024`, `qk_l2_clip = 22.63`, parameterless V-norm, log-length scaling above `8,192`) — leaving **only `8` full-context KV caches across all 48 logical layers** at `P = 3`.
- **Cross-pass MTP drafter (`config.json:90-116`):** 3-layer MTP head (`block_size = 8`, `markov_rank = 256`, `markov_head_type = "rnn_hidden"`) tapping logical layers `[5, 23, 41, 48]` (Prelude end, Loop Pass 1 end, Loop Pass 3 end, Coda end).
- **Training, pruning & RL:** Started at `8 / 384` experts -> pruned `2/3` least-used experts mid-training to `8 / 128` -> healed for `1T` tokens via teacher distillation -> SFT -> **`2,000` steps (`2.2T` tokens) RL + On-Policy Distillation (OPD)**. `TML-d24-varloop-research` sampled `1..5` passes in a **`1:2:6:2:1`** ratio during midtraining (`RL` fixed at `3` passes).

---

## 2. Single-Checkpoint Variable-Depth Ablations (`TML-d24-varloop-research`)

Holding weights fixed on `TML-d24-varloop-research` and sweeping `loop_num_passes` at inference (beside fixed-3-pass `Inkling 2 Mini`):

| Benchmark | Inkling 2 Mini (`3p`) | `varloop` `1` pass | `2` passes | `3` passes | `4` passes | `5` passes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSWE v1.1** (Agentic SWE) | 48.2% | 0.7% | 28.3% | 47.4% | 46.9% | **48.2%** |
| **SWE-bench Pro v2 (Hard)** | 77.9% | 39.7% | 69.1% | **78.9%** | 76.0% | 78.4% |
| **SWE-bench Verified** (bash) | 79.2% | 56.3% | 76.5% | 78.7% | 79.3% | **79.6%** |
| **PMPP-Hard** (CUDA kernel opt AUC) | 455.8 | 49.5 | 315.3 | 401.8 | **437.2** | 424.0 |
| **BrowseComp** (no compaction) | 76.0% | 29.4% | 53.8% | 65.7% | 69.4% | **71.0%** |
| **MCP Atlas** (Tool calling) | 82.7% | 70.0% | 77.6% | 79.4% | 79.7% | **80.0%** |
| **GPQA Diamond** | 86.6% | 69.6% | 79.2% | **84.2%** | 81.9% | 83.1% |
| **GraphWalks BFS (1M ctx)** | 50.0% | 5.7% | 39.4% | 52.1% | 56.2% | **57.8%** |
| **MRCR v2 (8-needle, 512K–1M)** | 37.7% | 20.6% | 49.7% | 72.3% | **81.4%** | 79.9% |
| **ARC-AGI-1 / ARC-AGI-2** | 90.5 / 51.3% | 29.5 / 0.8% | 59.3 / 12.2% | 71.5 / 22.1% | 72.6 / 20.3% | **75.3 / 27.1%** |
| **SimpleQA Verified** (closed-book) | 8.4% | 6.3% | 6.5% | **7.3%** | 6.8% | 6.7% |

**CoT compression & no-CoT serial horizon (`TML-d24-varloop-research`):**
- **No-CoT 50% human time horizon (*Think Fast*):** `16s` (`1p`) -> `26s` (`2p`) -> `37s` (`3p`) -> `42s` (`5p`) -> `40s` (`10p` — stable at `2×` max training depth). On no-CoT **N-Hop Lookup**, accuracy continued rising monotonically out to **`10` passes**.
- **GPQA Diamond CoT compression (matched questions solved across all depths):** mean CoT tokens dropped **`>2.2×`** (`3,703` at `1p` -> `1,731` at `3p` -> **`1,661` at `5p`**), uncertainty/backtracking markers (`"wait"`, `"actually"`, `"hmm"`) dropped **`2.7×`** (`9.7` -> `3.9` -> `3.6`), while English dictionary rate (`94.6% -> 94.4%`) and words/sentence (`8.9 -> 8.7`) stayed invariant.

---

## 3. Three-Way Comparison: OSRT v7 vs GLM-5.4 vs Inkling 2 Mini

| Axis | OSRT v7 (`OSRT_V7`) | Z.ai GLM-5.4 | Thinking Machines Inkling 2 Mini / `varloop` |
| :--- | :--- | :--- | :--- |
| **Loop topology** | `3` blocks × `6` passes = `18` layers (all blocks looped from step 1) | `28` middle layers × `2` passes (retrofitted post-pretrain) | `6` Prelude + `12` Core × `3` (`1..5`) passes + `6` Coda = `48` logical layers |
| **Cross-loop state update** | Direct residual stream + `norm_loop` (`RMSNorm`) + `loop_embeddings` into router + `aux_loop_loss=0.05` | Per-token, per-pass **Gated Progressive Updates** on residual stream | **Reset `h` to Prelude** each pass; inject Pass `k-1` via **Attention Residuals + zero-init rank-64 `(1 - forget) * h + msg * m` gates** on `Q/K/V/MLP` |
| **MoE + activation caps** | `28` routed (`top-4`) + `1` shared, **SiTU-GLU** smooth cap, Quantile Balancing | Sparse MoE | `128` routed (`top-8`, pruned from `384`), `0` shared, **`mlp_gate_softcap=4.0` / `mlp_up_softcap=25.0`** |
| **KV cache strategy** | `18` MLA `c_kv` latents (`18 KB/tok`) in train; `18` post-RoPE `(K, V)` GQA (`24/8, d=64`, `36 KB/tok`) in `StaticKVCache` | Pass 2 reuses Pass 1 global KV + adds Pass 2 local sliding window | `48` separate caches, but `20/24` layers are `SWA-1024` -> **only `8` global GQA (`24/8, d=128`) caches** |
| **CoT length dynamics** | Untested in RL yet (`FullSFT` is no-think + tools) | Suffers from **"marathon thinking"** over-long CoT loops | **`>2×` shorter, cleaner CoTs** (`3,703 -> 1,661` tok) via `2,000` RL steps + OPD |

---

## 4. Concrete Implications for OSRT (RL Rollout Stack & v8)

### 4.1 RL / GRPO Rollout Throughput & KV Kernel Choice (Immediate — v7)
1. **No custom Triton KV-cache kernel needed for v7 RL:** Although OSRT's training latent `c_kv` (`model.py:1606-1635`) is bespoke (per-head `RMSNorm` + `RoPE` directly on `c_kv` + cross-head `v_from_k` prevents DeepSeek FlashMLA matrix absorption), `StaticKVCache` (`model.py:1411-1452, 1738-1746`) materialises position-frozen `(K, V)` once per generated token into **standard `24 Q / 8 KV, head_dim = 64` GQA** at **`36 KB/token`** (`144 MB` at `4,096` ctx -> `9.2 GB` total at `B = 64`).
2. **Swap `_attention_static` SDPA mask for `flash_attn_with_kvcache` / `FlashInfer`:** `_attention_static` (`model.py:1750-1754`) currently passes `attn_mask=(view.kpos <= pos)` over the full `max_len` buffer, disabling PyTorch FlashAttention and scanning unused KV slots. Off-the-shelf `flash_attn_with_kvcache(..., cache_seqlens=seqlens)` / `FlashInfer` handles standard `24/8, d=64` GQA with variable per-row lengths and CUDA graphs out of the box.
3. **Gate `_compiled_decode` on `B * top_k <= 32` + add active-row compaction + shared prompt prefill** (`model.py:1229, 2504-2508`); if we write **one** custom Triton kernel for RL, target **fused MoE + SiTU-GLU** (`model.py:854-905`) so `B = 32..128` becomes CUDA-graph capturable.

### 4.2 Post-SFT RL Recipe Guardrails (Immediate — v7)
1. **Tool calling is mandatory for small-active looped models:** Inkling 2's flat `SimpleQA` (`6.3% -> 6.7%`) vs steep `SWE-bench` / `MCP Atlas` / `MRCR` gains proves loop depth scales state-tracking and reasoning, not factual storage — directly validating OSRT's `14%` tool-calling Full SFT mix ahead of RL.
2. **Pair `K = 6` GRPO with mild length control + On-Policy Distillation (OPD):** Inkling 2 avoided GLM-5.4's marathon-thinking failure and achieved `2.2×` shorter CoTs because `K >= 3` resolves local mistakes inside the loop and post-training combined `2,000` RL steps with OPD (`docs/specs/2026-08-11-v7-roadmap.md` §7).
3. **`1:2:6:2:1` variable-pass curriculum if elastic `num_loops` or loop-speculative decoding is enabled:** OSRT already supports `num_loops=K` + `aux_loop_loss_weight=0.05` (`model.py:2532-2540`); sampling `num_loops` during a short adaptation phase (centred on the deployment loop count) is what gave `varloop` smooth `1..10`-pass generalisation.

### 4.3 Architectural Candidates for OSRT v8 / UK AIRR
1. **Unshared Prelude / Coda + Prelude-reset rank-64 cross-pass message gates** (`(1 - tanh(W_f g)) * h + tanh(W_m g) * msg`, zero-init): cleaner separation of token/readout translation from iterative reasoning than looping all blocks from layer 0, and enables zero-shock mid-training loop expansion (`1.51–1.91×` compute multiplier on middle layers).
2. **Heterogeneous `SWA:Global` across physical blocks:** making 2 of OSRT's 3 physical blocks `sliding_window = 1024` and keeping 1 block global cuts long-context KV memory `3×` (`12` SWA + `6` global across `18` logical layers) while retaining `100%` standard GQA kernels.
