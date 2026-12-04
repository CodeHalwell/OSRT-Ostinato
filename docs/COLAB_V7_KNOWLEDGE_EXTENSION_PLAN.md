# OSRT-Ostinato v7 — Colab Knowledge Extension Plan (`midtrain_v6` → Post-Training v2)

**Objective:** Close OSRT-Ostinato v7's parametric world-knowledge, scientific-ML/systems-coding (Python/PyTorch, Rust, Go), STEM, maths, and **UK Regulated Industries** deficits by scaling pre-SFT base exposure from **`23.81B`** tokens toward **`~45B–85B`** tokens using Daniel's existing Colab budget (**`790.4 CU`** immediately + **`~2,500 CU/month`** recurring), **`$41.35`** Lightning AI burst credit, and **`~$10` now / `$30/mo` per workspace** Modal eval & post-training reserve.

**Current measured gaps (`HallD/OSRT-Ostinato-star-v1/r2_final.pt` & `HallD/OSRT-Ostinato-rlvr-v4b/soup/osrt_soup_v4b_wiseft.pt`, grounded in HF `evals/` JSONs):**
- **Parametric knowledge ceiling (`23.81B` base):** MMLU **`25.33%`** (`25.45%` on `v4b_wiseft`; STEM `25.98%`), HellaSwag **`34.92%`** (`acc_norm`), ARC-Challenge **`26.62%`** (`acc_norm`), PIQA **`61.81%`** (`62.89%` on `v4b_wiseft`), qualitative library-API confabulation (e.g. inventing `GNNConv2d` on a PyTorch GNN chemical-prediction prompt).
- **Maths & long-context regression during STaR v1:** `v4b_wiseft` reached GSM8K 5-shot **`18.57%` strict / `20.47%` flexible** and RULER **`32K = 0.537` / `64K = 0.467`**; `star-v1-r2` lifted the 40-task `pi` agent harness **`3/40 → 19/40`** (`116 → 8` violations) and IFEval strict **`56.56% / 66.31%`** while holding HumanEval **`28.05%`**, but slipped to GSM8K **`8.42% / 17.51%`**, RULER **`32K = 0.443` / `64K = 0.417`**, and **`0/8`** on `multi_step_code`.
- **UK Regulated domain blind spots:** `eval_weaknesses.py` scores `0/3` on `uk_units_and_arithmetic` and `0/3` on `financial_reasoning` on `star-v1-r2`, and the base has seen no primary UK statutes (`legislation.gov.uk`), FCA/PRA rulebooks, HMRC manuals, or UK case law beyond `common-pile/uk_hansard`.

---

## 1. Verified Starting Checkpoint, Architecture & Branch Lineage

### 1.1 Committed v7 Architecture (Verified via `scripts/compute_budget.py` & `src/osrt/presets.py`)

| Parameter / Component | Verified Value (`OSRT_V7`) | Notes |
| :--- | :--- | :--- |
| Model dimension `dim` | **`1536`** *(not `1024` — `1024` is `_LADDER_BASE` only)* | Verified in `src/osrt/presets.py:51` and checkpoint `model_shape` |
| Recurrent depth | **`3` physical blocks × `6` loops = `18` effective layers** | `norm_loop` shared basis across loops `0..5` |
| Attention & KDV cache | **`24` Q / `8` KV GQA**, `head_dim = 64`, QK-Norm, **`512`-d single-latent KDV** | `18.0 KB/tok` bf16 (`6.0 KB/tok` asymptotic slope >8K under `loop_sliding_window = 8192`) |
| Sparse MoE | **`28` routed experts × `h = 2112` (top-`4`) + `1` shared expert (`h = 3840`)** | `SiTU-GLU`, `fp32` `sqrt_softplus` router, Quantile Balancing, `router_bias_in_gates = True` |
| Vocabulary | **`49,184` real (`49,280` padded)** | SmolLM2 `49,152` base + `32` OSRT control tokens (`tokenizer/`, SHA-256 `c450b136...`) |
| Total physical params | **`968,468,355` training / `963,746,691` (`~964M`) deployed** | `4,721,664` MTP-2 heads skipped when `mtp_loss_weight = 0.0` |
| Active params / token | **`263,035,779` (`~263M`, `27.16%`)** | `1,199,744,256` (`~1.20B`) 6-loop FLOP-equivalent dense scale |

### 1.2 Live-Verified Hugging Face & Modal Pre-SFT Checkpoints

Read-only inspection of `HfApi().list_models(author="HallD")`, ZIP `data.pkl` headers, and Modal volume `osrt-v7-ladder-ckpt` (`MODAL_PROFILE=agents-of-output`) confirms:
- Earlier pre-decay plateau repos (`HallD/OSRT-Ostinato-midtrain-v4`, `-v4-cooldown`, `-v4-cooldown-55000`) were purged to stay within HF's `1 TB` private LFS cap (`RepositoryNotFoundError`).
- Modal `osrt-v7-ladder-ckpt/base_ckpts/` holds only post-RLVR `osrt_soup_v4b_wiseft.pt` (never branch midtraining from post-SFT/RLVR weights).
- **Exact surviving pre-SFT base checkpoints on Hugging Face:**

| HF Repo & File | Size | Step | Cum. Base Tokens | RoPE / Window | Optimiser State | FineWeb-Edu Held-Out | Role |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| **`HallD/OSRT-Ostinato-midtrain-v5/osrt_final.pt`** | `8.04 GB` | `23,000` | **`23.81B`** | Native `8,192` (`rope_scaling=None`, `window=None`) | Present (`muon`, `adamw`; post-cooldown) | **`2.6222`** (`8192×2`, ppl `13.77`) / `2.6899` (`4096×6`) | **PRIMARY BRANCH POINT** |
| `HallD/OSRT-Ostinato-long-ctx-32k/osrt_final.pt` | `8.05 GB` | `1,000` | `24.07B` | YaRN `f=4`, `32K` | Present | — | Intermediate LC stage |
| `HallD/OSRT-Ostinato-long-ctx-128k/osrt_final.pt` | `8.10 GB` | `1,000` | `24.33B` | YaRN `f=16`, `128K`, `W=8192` | Present | — | Intermediate LC stage |
| `HallD/OSRT-Ostinato-long-ctx-256k/osrt_final.pt` | `8.17 GB` | `500` | `24.47B` | YaRN `f=32`, `256K`, `W=8192` | Present | — | Alternative if skipping LC refresh |
| `HallD/OSRT-Ostinato-trunk/trunk/osrt_soup_17000_17500_18000.pt` | `3.88 GB` | `18,000` | `5.43B` | Native `8,192` | Absent (soup) | `3.1827` (`8192×2`) | Historical trunk anchor |

**Why branch from `HallD/OSRT-Ostinato-midtrain-v5/osrt_final.pt` (`23.81B`):**
1. **Clean pre-SFT base:** Avoids post-SFT/RLVR entropy narrowing (`FineWeb-Edu` rose `2.6222 → 3.1588 → 3.2402` across SFT/RLVR) and avoids carrying `Draft 1` / short-turn biases into bulk knowledge training.
2. **Native `8K` Flash SDPA speed:** Unlike `long-ctx-256k/osrt_final.pt` (`rope_scaling` YaRN `f=32` + FlexAttention `loop_sliding_window=8192`), `midtrain-v5/osrt_final.pt` runs unstretched native `4K–8K` RoPE through compiled Flash SDPA at full **`18.4K–20.2K tok/s`** on Colab G4. Re-running the `32K → 128K → 256K` YaRN ladder at Phase 2 costs only `0.655B` tokens (`~10 h` on G4 or `~3 h` on B200).
3. **Exact WSD re-warmup policy (optimiser state absent/reset vs present):**
   - **Leg 1 start (fresh optimiser — required):** Because `midtrain_v6` introduces a new 5-pillar recipe and `_STRICT_TRAIN_RECIPE_KEYS` (`src/osrt/train.py:186`) fails closed on recipe changes, initialise weight-only via `--init-hf-repo HallD/OSRT-Ostinato-midtrain-v5 --init-hf-file osrt_final.pt`. `run_training` loads `model_state_dict` strictly (`allow_rope_recompute=True`, `router_bias_in_gates=True`), resets `step = 0`, and constructs a fresh `HybridMuonAdamW` optimiser.
   - **LR ceiling grounded in `docs/PROGRESS.md` §9e–9f:** Re-warming the trunk to `peak_lr = 1e-4` degraded `FineWeb-Edu` by `+0.20` nats regardless of warmup length; `5e-5` / Muon `1.5e-3` was the stable ceiling across `midtrain_v3/v4/v5`. Because `midtrain-v5/osrt_final.pt` sits in a deeper post-cooldown basin (`2.6222` vs `2.9326`), use a slightly conservative re-warmup:
     - **AdamW:** `peak_lr = 4e-5`, `min_lr = 4e-6`, linear **`warmup_steps = 1,000`** (`0.27B` tokens), `weight_decay = 0.2`.
     - **Muon:** `muon_lr = 1.2e-3` (`muon_min_lr = 1.2e-4`, per-element step `1.2e-3 × 0.18 = 2.16e-4`), `per_head_muon = True`, `muon_ns_steps = 8`, `muon_ns_stable_steps = 2`, `muon_update_rms = 0.18`.
     - **Loop & router supervision:** `mtp_loss_weight = 0.0` (`-6.3%` FLOPs), exponential `per_loop_aux_weights` (`base = 3.0`), `loop_improvement_loss_weight = 0.05`, `router_gumbel_tau = 0.0`, `per_token_entropy_drop_frac = 0.05`.
     - **Single uninterrupted WSD plateau across legs:** Set `_total_steps = 250_000` (`67.6B` plateau capacity, `wsd_decay_frac = 0.12`) and stop each leg via `--stop-step N`. Every subsequent Colab 23h resume or monthly leg restores `optimizer_state_dict` + `data_state` directly on the flat plateau with **zero re-warmup** (`step` and AdamW/Muon moments stay continuous). Cooldown branches fork cleanly via `--cooldown-steps 3000` into a separate HF repo (`src/osrt/train_main.py:515`).

---

## 2. Colab Compute, Throughput & Token Budget Math

### 2.1 Single-GPU Throughput & CU Efficiency for OSRT v7 (`seq_len = 4096`, `270,336` tok/step, `mtp_loss_weight = 0.0`)

Throughput for OSRT v7 is memory-bandwidth / kernel-glue bound (`docs/PROGRESS.md` §9f). Numbers below combine Daniel's **measured** OSRT v7 runs (`RTX PRO 6000` G4, `H100`, `B200`) with bandwidth-scaled projections for `A100 80GB` and `L4`:

| GPU Runtime | Micro-Batch Shape (`scale`) | Peak VRAM | Measured / Est. Net `tok/s` | Burn Rate | Net `M tok / hr` | **`M tok / CU` (or `/ $`)** | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Colab G4 (`RTX PRO 6000 96GB`, `sm_120`, `torch 2.14.1+cu130`)** | `3×4096×22` (`0.5`) *(safe)* | **`53.8 GB`** *(measured)* | **`17.5–18.5K`** *(raw `18.43K`)* | **`8.5–10.0 CU/h`** *(measured)* | **`63.0–66.6M`** | **`6.30–7.84M / CU`** | **WINNER — default** |
| Colab G4 (`RTX PRO 6000 96GB`, tight) | `6×4096×11` (`1.0`) | `90.3 GB` *(measured)* | `19.5–20.0K` *(raw `20.24K`)* | `8.5–10.0 CU/h` | `70.2–72.0M` | `7.02–8.47M / CU` | Optional `+9%` speed; low OOM margin |
| **Colab H100 (`80GB`, `sm_90`)** | `3×4096×22` (`0.5`) | `71.0 GB` *(measured)* | **`26.0–27.5K`** *(raw `27.4K`)* | `15.0–20.0 CU/h` *(~18 typ.)* | `93.6–99.0M` | `4.95–6.24M / CU` | `1.5×` faster wall-clock, **`~20%` fewer tok/CU**; fallback when G4 pool full |
| **Colab A100 (`80GB`, `sm_80`)** | `3×4096×22` (`0.5`) | `~70 GB` *(est.)* | `14.5–16.5K` *(est.)* | `11.0–15.0 CU/h` *(~13 typ.)* | `52.2–59.4M` | `3.90–5.00M / CU` | Slower AND worse tok/CU than G4; avoid |
| **Colab L4 (`24GB`, `sm_89`)** | `1×4096×66` + `grad_ckpt` | `~21 GB` *(est.)* | `2.5–3.5K` *(est.)* | `3.5–4.8 CU/h` | `9.0–12.6M` | `2.20–3.20M / CU` | **`2.5×` worse tok/CU**, `6×` slower; data/smoke only |
| Modal B200 (`192GB`, `torch 2.15`) | `6×4096×11` (`1.0`) | `88.0 GB` *(measured)* | **`61–64K`** *(raw `64.2K`)* | `~$6.25/h` | `220–230M` | `~36M / $` (`~$28/B`) | Reserve for `128K–256K` LC, STaR/RLVR, QAT |
| Modal H100 (`80GB`) | Eval (`--fast`) / LC | `~35–71 GB` | `242–7,420` decode | `~$3.95/h` | — | `~$1.50–$2.00 / gate` | Dedicated stage-gate evals |

### 2.2 Exact Token Budget Across All Available Credits

| Allocation | Venue & Hardware | Hours Delivered | Steps (`270,336` tok/step) | **Net Tokens Delivered** | Cumulative Base Lineage |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Immediate Leg 1 (`790.4 CU`)** | Colab G4 (`RTX PRO 6000`, `3×4096×22`) | **`79.0–93.0 h`** *(at `10.0–8.5 CU/h`)* | `18,400–22,900` | **`+5.0B` to `+6.2B`** *(plan **`+5.0B`** + `40 CU` buffer)* | **`28.8B–30.0B`** (`1.5×` phys / `1.2×` FLOP-eq) |
| *(Ref: Leg 1 on Colab H100)* | *Colab H100 (`18 CU/h`)* | *`43.9 h`* | *`15,500`* | *`+4.2B`* | *`28.0B`* |
| *(Ref: Leg 1 on Colab A100 80GB)* | *Colab A100 80GB (`13 CU/h`)* | *`60.8 h`* | *`12,500`* | *`+3.4B`* | *`27.2B`* |
| **Monthly Steady-State (`2,500 CU/mo`)** | Colab G4 (`RTX PRO 6000`, `3×4096×22`) | **`250–294 h / mo`** | `58,200–72,400` | **`+15.8B` to `+19.6B / mo`** | Month 1: **`~46–50B`**; Month 2: **`~63–70B`**; Month 3: **`~80–90B`** |
| **Lightning AI Burst (`$41.35`)** | Spot H100 (`~$2.00/h`) or Spot A100 (`~$0.95/h`) | `~20 h` H100 spot / `~43 h` A100 spot | `~7,000` (H100) | **`+1.9B`–`+2.4B`** *(best spent on Phase 2 `32K–64K` LC refresh + SFT/QAT on persistent `/teamspace`)* | Dedicated Phase 2 / Post-Train |
| **Modal Reserve (`~$10` now; `$30/mo × 5` ws)** | Modal H100 (`~$3.95/h`) & B200 (`~$6.25/h`) | `~2.5 h` now; `~24–38 h/mo` | — | **5–6 stage-gate evals now (`~$1.75/gate`)**; monthly covers all evals + `128K/256K` LC + STaR v2 + RLVR v5 + QAT | Eval & Post-Training Spine |

> **Operational cadence note (`Colab training traps.md`):** Colab Pro+ enforces a rolling high-tier lease limit (`~48 h` in `51.5 h`, resetting at `00:00 UTC`), and `run_training` writes `osrt_rescue_step_N.pt` at `23 h` (`~5,500` steps/session on G4 `torch 2.14`). Running `10–14 h/day` (or two back-to-back `23 h` sessions followed by a 1-day cooldown) consumes `2,500 CU/month` smoothly without triggering assignment locks. Never call `delete_runtime` on a live G4 VM during a 23h rescue handoff (~35 min cooldown penalty).

### 2.3 Pure High-Density NTP Midtraining vs Hybrid Top-k Logit KD (Code-Verified Trade-Off)

The repo already implements exact-vocab logit KD in [`scripts/train_kd.py`](../scripts/train_kd.py) (`chunked_linear_ce_kl`, `~200 MB` peak logit VRAM) and [`scripts/train_kd_chat.py`](../scripts/train_kd_chat.py). Evaluating all three options against OSRT v7's actual tokeniser and hardware:

| Option | Compatible with `49,184` v7 Vocab? | G4 `tok/s` & VRAM | Tokens per `790.4 CU` | Effective Knowledge-per-CU & Empirical Risk |
| :--- | :---: | :---: | :---: | :--- |
| **A. Pure High-Density NTP on Frontier-Rewritten Corpora** (`train_main`) | **Yes (exact)** | **`18.4K tok/s`**, `53.8 GB` | **`5.0B–6.2B`** | **Highest knowledge/CU.** Streams `93.5B`-tok `Qwen3-30B-A3B` synthetic rewrites (`Nemotron-CC-v2.1`), `Nemotron-Code-v2`, `MegaMath`, `Cosmopedia`, and primary UK statutes = **sequence-level distillation from 30B–671B teachers at 0 extra FLOPs/VRAM**. Zero new trainer bugs; full `hf_ckpt_sync` + data-cursor resume. |
| **B. Online Exact-Vocab KD vs `SmolLM2-1.7B`** (`scripts/train_kd.py`) | **Yes (`0` diffs on `0..49,151`)** | `~10–11K tok/s` (`-42%`), `~61 GB` | `~3.0B–3.5B` | `kd-v1`/`kd-chat-v2` proved exact-vocab KD moves MMLU fast (`23.6% → 27.3%` in 600 steps), **but** `SmolLM2-1.7B` caps coding/maths/UK-law ceilings (HumanEval `28.1%`, MMLU-Pro `19.3%`, no UK statutes) and costs ~42% fewer tokens/CU. Must NEVER run post-SFT (collapsed IFEval `43.4% → 32.0%`). |
| **C. Online or Offline Top-k Logit KD vs `Qwen3-4B` / `Qwen3-8B`** | **NO (`151,936` vs `49,184` vocab)** | Online `~4–5K tok/s` (`-75%`), `~72 GB`; Offline top-64 = **`384 B/tok` = `7.7 TB` for `20B` tok** | `~1.2B–1.5B` | **Rejected.** Cross-tokeniser logit alignment (ULD/MinED) smears sharp identifier/digit/statute probabilities, does not exist in `src/` or `scripts/`, burns `4×` CU per token online, and exceeds HF's `1 TB` private LFS cap by `7.7×` offline. |

**Recommendation:**
1. Spend **95–100% of Colab CU on Option A (Pure High-Density NTP Midtraining)** across the 5-pillar frontier-rewritten + primary-source mixture below.
2. Keep **Option B (`scripts/train_kd.py --no-anchor` with `SmolLM2-1.7B`, `aux_loop_scale=1.0`) strictly as an optional `1,000`-step (`0.26B` tok, `~7 h / ~65 CU`) pre-SFT surgical bridge** *only* if Gate 2/3 shows `FineWeb-Edu < 2.40` yet MMLU lags `< 32%` — and always run it **before** `FullSFTV2`, never after.

---

## 3. Five-Pillar Targeted Knowledge, Code & UK Regulated Data Mixture

Every Hugging Face dataset ID, config, split, licence, and gate status below was **live-verified on 2026-12-04** under account `HallD` via `HfApi` + HTTP `Range: bytes=0-63` shard reads + Parquet footer / Datasets-Server first-row schema checks.

### 3.1 Verified Traps & Commercial-Clean Exclusions (Do Not Use)

| Excluded / Flagged Source | Verified Reason |
| :--- | :--- |
| `HuggingFaceTB/stack-edu` & `HuggingFaceTB/smollm-corpus` (`python-edu`) | **No inline code** — ships S3 `blob_id` metadata only (`_extract_text` returns `""` → dead source). Use hydrated **`affjljoo3581/stack-edu`** (`text` column + `license_type="permissive"`) or **`craffel/common-pile-stack-edu`** instead. |
| `bigcode/starcoderdata`, `bigcode/the-stack-v2-dedup`, `bigcode/the-stack-v2-train-smol-ids` | **Gated `HTTP 403`** on `HallD` (and `-smol-ids` has S3 blob IDs only). Replaced by public `HuggingFaceCode/stack-v3-train` + hydrated `affjljoo3581/stack-edu` + `bigcode/starcoder2data-extras`. |
| `LLM360/MegaMath` (`megamath-code/*.parquet`) | Ships `blob_id` only (no inline `text`). Use **`megamath-web-pro/*.parquet`** and **`megamath-qa/llama-3.3/*.parquet`**, both verified to carry inline `text`. |
| `joelniklaus/Multi_Legal_Pile`, `pile-of-law/pile-of-law`, `gtfintechlab/bank_of_england` | **`CC-BY-NC-SA-4.0`** (non-commercial — excluded from commercial-clean OSRT training; the first two are also legacy `.py` scripts incompatible with `datasets>=4`). BAILII is excluded (ToS bans bulk download). |
| `allenai/peS2o` | Legacy `.py` script repo (fails `datasets>=4.6`). Replaced by public **`common-pile/peS2o_filtered`** (93 `.json.gz` shards, inline `text`). |
| `nvidia/Nemotron-Pretraining-Legal-v1` (`LegalBench-CUAD-v2`) | Leaks `LegalBench` / `CUAD` evaluation sets — strictly excluded. |
| `othertales/uklegislation` (caution) | Public `1.19 GB` Parquet (43,070 rows), but row 0 exhibits a `title` vs `text_content` mismatch (`ukpga_2025_23`) and uses column `text_content` (not `text`). Use **`santoshtyss/uk_legislation`** (`text` column, 48,514 rows) on Day 1, superseded by **`HallD/uk-law-corpus`** once built. |
| `mlfoundations/dclm-baseline-1.0-parquet` (caution) | Public `CC-BY-4.0` (`text`), but contains `27,938` Parquet shards which stalls `load_dataset` startup if passed bare; only use with explicit `data_files="global-shard_01_of_10/*.parquet"`. |

### 3.2 Phase 1 — High-Density 5-Pillar Midtraining Mixture (`85–90%` of tokens, `seq_len = 4096`)

Weights sum to **`1.000`** (`270,336` tok/step at `6×4096×11` B200 / `3×4096×22` G4). Every entry works **out of the box** with `src/osrt/data.py` (`0` new formatters required for Day 1!):

| Pillar (Share) | Dataset Name | Exact Verified HF ID & Config / `data_files` | Gate & Licence (`HallD`) | `data.py` Loader Path | Weight |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1. Math & Logic (`0.220`)** | `nemotron-cc-math-4plus` | `nvidia/Nemotron-CC-Math-v1` (`hf_config="4plus"`) | Unlocked (`206`), `NV-DAMT` | Existing (`extract:text`) | `0.060` |
| | `nemotron-cc-math-mind` | `nvidia/Nemotron-CC-Math-v1` (`hf_config="4plus_MIND"`) | Unlocked (`206`), `NV-DAMT` | Existing (`extract:text`) | `0.030` |
| | `finemath-4plus` | `HuggingFaceTB/finemath` (`hf_config="finemath-4plus"`) | Public, `ODC-By` | Existing (`extract:text`) | `0.040` |
| | `megamath-web-pro` | `LLM360/MegaMath` (`data_files="megamath-web-pro/*.parquet"`) | Public, `ODC-By` | Out-of-box (`extract:text`) | `0.030` |
| | `openmathinstruct-2` | `nvidia/OpenMathInstruct-2` (`format="openmath_instruct2"`) | Public, `CC-BY-4.0` | Existing (`openmath_instruct2`) | `0.040` |
| | `numinamath-1.5` | `AI-MO/NuminaMath-1.5` (`format="magicoder_oss"`, `filter={"problem_is_valid": "Yes", "solution_is_valid": "Yes"}`) | Public, `Apache-2.0` | Existing (`magicoder_oss`) | `0.020` |
| **2. Code: Python/PyTorch/ML, Rust, Go & Systems (`0.260`)** | `stack-v3` | `HuggingFaceCode/stack-v3-train` (`format="stack_v3"` — Python/Rust/Go/TS/C/C++/SQL/Shell all `1.0`) | Public, `ODC-By` | Existing (`stack_v3`) | `0.050` |
| | `stack-edu-python` | `affjljoo3581/stack-edu` (`data_files="Python/*.parquet"`, `filter={"license_type": "permissive", "download_success": True}`) | Public, permissive | Out-of-box (`extract:text`) | `0.040` |
| | **`stack-edu-rust`** | `affjljoo3581/stack-edu` (`data_files="Rust/*.parquet"`, `filter={"license_type": "permissive", "download_success": True}`) | Public, permissive | Out-of-box (`extract:text`) | **`0.030`** |
| | **`stack-edu-go`** | `affjljoo3581/stack-edu` (`data_files="Go/*.parquet"`, `filter={"license_type": "permissive", "download_success": True}`) | Public, permissive | Out-of-box (`extract:text`) | **`0.025`** |
| | **`starcoder2-ir-rust`** | `bigcode/starcoder2data-extras` (`hf_config="ir_rust"`) | Public | Out-of-box (`extract:content`) | **`0.010`** |
| | `starcoder2-docs` | `bigcode/starcoder2data-extras` (`hf_config="documentation"`) | Public | Existing (`extract:content`) | `0.015` |
| | `starcoder2-kaggle` | `bigcode/starcoder2data-extras` (`hf_config="kaggle"` — ML/PyTorch notebooks) | Public | Out-of-box (`extract:content`) | `0.010` |
| | `nemotron-sci-coding` | `nvidia/Nemotron-Pretraining-Specialized-v1` (`hf_config="Nemotron-Pretraining-Scientific-Coding"`) | Public, `CC-BY-4.0` | Existing (`extract:text`) | `0.020` |
| | `opc-package-instruct` | `OpenCoder-LLM/opc-sft-stage2` (`hf_config="package_instruct"` — real Python/PyTorch/SciPy APIs) | Public, `MIT` | Out-of-box (`instruction_output`) | `0.015` |
| | `opencodeinstruct` | `nvidia/OpenCodeInstruct` (`format="io_pair"`, `filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]}`) | Public, `CC-BY-4.0` | Existing (`io_pair`) | `0.020` |
| | `nemotron-code-v2` | `nvidia/Nemotron-Pretraining-Code-v2` (`Synthetic-Question-Answering` `0.010` + `Synthetic-Code-Review` `0.010`) | Unlocked (`206`), `NV-DAMT` | Existing (`extract:text`) | `0.020` |
| | `synthetic-text-to-sql` | `gretelai/synthetic_text_to_sql` | Public, `Apache-2.0` | Existing (`sql_pair`) | `0.005` |
| **3. Science & STEM (`0.160`)** | `pes2o-filtered` | `common-pile/peS2o_filtered` (Physics, Chemistry, Biology, Medicine, Engineering) | Public, Common Pile OA | Out-of-box (`extract:text`) | `0.040` |
| | `arxiv-filtered` | `common-pile/arxiv_papers_filtered` | Public | Existing (`extract:text`) | `0.025` |
| | `pubmed-filtered` | `common-pile/pubmed_filtered` | Public | Existing (`extract:text`) | `0.025` |
| | `nemotron-stem` | `nvidia/Nemotron-Pretraining-Specialized-v1` (`STEM-SFT` `0.025` + `RQA` `0.020`) | Public, `CC-BY-4.0` | Existing (`extract:text`) | `0.045` |
| | `cosmopedia-textbooks` | `HuggingFaceTB/cosmopedia` (`openstax` `0.015` + `stanford` `0.010`) | Public, `Apache-2.0` | Existing (`extract:text`) | `0.025` |
| **4. General Knowledge & Reasoning (`0.220`)** | `fineweb-edu` | `HuggingFaceFW/fineweb-edu` (`default`, `CC-MAIN-2025-26` held out) | Public, `ODC-By` | Existing (`extract:text`) | `0.060` |
| | `nemotron-cc-v2.1` | `nvidia/Nemotron-CC-v2.1` (`High-Quality-Synthetic` `0.050` + `High-Quality-DQA` `0.020`) | Unlocked (`206`), `NV-DAMT` | Existing (`extract:text`) | `0.070` |
| | `cosmopedia-v2` | `HuggingFaceTB/smollm-corpus` (`hf_config="cosmopedia-v2"`) | Public, `ODC-By` | Existing (`extract:text`) | `0.030` |
| | `wikipedia-en` | `wikimedia/wikipedia` (`hf_config="20231101.en"`) | Public, `CC-BY-SA-3.0` | Out-of-box (`extract:text`) | `0.030` |
| | `nemotron-fact-mc` | `nvidia/Nemotron-Pretraining-Specialized-v1.2` (`Fact-Seeking` `0.015` + `Multiple-Choice` `0.015`) | Public, `CC-BY-4.0` | Existing (`extract:text`) | `0.030` |
| **5. UK Regulated Industries (`0.140`)** | `uk-legislation-day1` | `santoshtyss/uk_legislation` (`48,514` rows, OGL v3.0 — **swap to `HallD/uk-law-corpus` in Leg 2**) | Public, OGL v3.0 | Out-of-box (`extract:text`) | `0.025` |
| | `uk-hansard` | `common-pile/uk_hansard` (`51,552` rows, `5.28 GB` Parquet) | Public, OGL | Existing (`extract:text`) | `0.020` |
| | `govuk-policy-qa` | `i-dot-ai/govuk-policy-qa-pairs` (`63,854` rows, UK Cabinet Office i.AI) | Public, `MIT` | Out-of-box (`query_answer`) | `0.015` |
| | `lexglue-eurlex-ledgar` | `coastalcph/lex_glue` (`eurlex` `0.010` + `ledgar` `0.010` — retained EU law & contract clauses) | Public, `CC-BY-4.0` | Existing (`extract:text`) | `0.020` |
| | `nemotron-finance-v1` | `nvidia/Nemotron-SpecializedDomains-Finance-v1` (`jsonl_files="data/train.jsonl"`) | Public, `CC-BY-4.0` | Existing (`jsonl_files`) | `0.020` |
| | `finance-instruct-500k` | `Josephgflowers/Finance-Instruct-500k` | Public, `Apache-2.0` | Existing (`user_assistant`) | `0.015` |
| | `finqa-econ` | `ChanceFocus/flare-finqa` (`0.005`) + `nvidia/Nemotron-Pretraining-Specialized-v1.1` (`Nemotron-Pretraining-Economics` `0.010`) | Public, `CC-BY-4.0` | Existing | `0.015` |
| | `nemotron-pii` | `nvidia/Nemotron-PII` (`split="train"` — UK GDPR/DPA PII detection) | Public, `CC-BY-4.0` | Existing | `0.010` |
| **TOTAL** | **36 rows (`43` individual streams)** | **All public or `HTTP 206` unlocked on `HallD`** | **100% commercial-clean** | **Zero new formatters on Day 1** | **`1.000`** |

*(Optional verified backup sources: `craffel/common-pile-stack-edu` [`*_rust*.json.gz`, `*_go*.json.gz` — 128 shards each, openly licensed] if `affjljoo3581/stack-edu` ever throttles; `Monster-Code/Pytorch-Code-10K` [`MIT`, 6,220 rows, `code`+`caption`, needs 3-line `format="stack_code"`] for targeted PyTorch replay during anneal.)*

### 3.3 UK Regulated Industries Primary-Source Harvester (`HallD/uk-law-corpus` + `HallD/uk-regulated-corpus-v1`)

Daniel already owns private HF repo **`HallD/uk-law-corpus`** (created `2026-12-01`) with ready-to-run harvester scripts (`scripts/fetch_legislation.py`, `fetch_caselaw.py`, `process_legislation.py`, `process_caselaw.py`, `build_dataset.py`, `derive_qa.py`, `derive_chat.py`, `derive_summaries.py`), awaiting execution and Parquet upload. During Leg 1 (on local Mac or a `<$1` CPU Lightning Studio), execute `HallD/uk-law-corpus` and build companion **`HallD/uk-regulated-corpus-v1`** (sharded Parquet with `text`, `source_url`, `regulator`, `licence`, `fetched_at`), then swap `0.060` (`6%`) of Pillar 5 onto these primary UK corpora for Leg 2 / Month 1+:

| UK Vertical | Authoritative Source & API / Bulk Endpoint | Licence & Redistribution Check | Target Coverage |
| :--- | :--- | :--- | :--- |
| **UK Primary & Secondary Legislation** | `legislation.gov.uk` CLML XML / Atom API (via existing `HallD/uk-law-corpus/scripts/fetch_legislation.py`) | **Open Government Licence v3.0** (commercial OK with attribution) | UK Public General Acts, SIs, Explanatory Notes: **Companies Act 2006**, **FSMA 2000 & 2023**, **DPA 2018 / UK GDPR**, **Consumer Rights Act 2015**, **Equality Act 2010**, **Employment Rights Act 1996**, **Online Safety Act 2023**, **Energy Act 2023** |
| **UK Case Law** | The National Archives **Find Case Law** (`caselaw.nationalarchives.gov.uk`, LegalDocML AKN XML via `fetch_caselaw.py`) | **Open Justice Licence + free TNA computational-analysis licence** (register before bulk crawl) | UK Supreme Court, Privy Council, Court of Appeal (EWCA), High Court (EWHC), Upper Tribunals (`~365k` judgments) |
| **UK Parliament** | UK Parliament Hansard API + `common-pile/uk_hansard` | **Open Parliament Licence v3.0** | Statutory debates, ministerial statements, Select Committee evidence |
| **UK Tax & Customs (HMRC)** | **HMRC Internal Manuals** via GOV.UK Content API (`https://www.gov.uk/api/content/hmrc-internal-manuals/<manual>`) | **OGL v3.0** (clean JSON API, no scraping friction) | VAT (`vat-guide`, `vat-reverse-charge`), Corporation Tax (`company-taxation-manual`), Self Assessment, PAYE, AML Supervision, Stamp Duty Land Tax |
| **UK Financial Regulation (FCA / PRA / BoE)** | **FCA Handbook** (PRIN, Consumer Duty `PRIN 2A`, COBS, SYSC, CASS, MAR, SUP, DISP, PERG), **PRA Rulebook** & **Bank of England** Supervisory Statements | *Verify terms before public weights release:* BoE/PRA policy statements mostly OGL/re-use permitted; FCA Handbook carries FCA copyright (permitted for internal/research use — confirm commercial redistribution clause before external weight release) | Retail Consumer Duty, client money (`CASS 7`), Senior Managers & Certification Regime (SM&CR), prudential capital, market abuse |
| **Corporate & Accounting (Companies House / FRC)** | **Companies House** GOV.UK API guidance + bulk iXBRL filings; **FRC** UK Corporate Governance Code & FRS 102 / UK GAAP guidance | Companies House: **OGL v3.0**; FRC: verify non-commercial vs permitted reproduction notice on standards | Annual accounts, PSC registers, directors' duties (`s.172`), UK GAAP / FRS 102 financial reporting |
| **Data Protection (ICO)** | **ICO** UK GDPR, DPA 2018, PECR, AI & Data Protection guidance (`ico.org.uk`) | **OGL v3.0** | Lawful bases (Art. 6/9), DPIAs, 72-hour breach reporting, international transfers (IDTA), SARs |
| **Energy, Telecoms, Pensions & Healthcare** | **Ofgem** (licence conditions, Smart Export/Price Cap guidance), **Ofcom** (Online Safety Act codes, General Conditions of Entitlement), **The Pensions Regulator (TPR)** (General Code), **MHRA** (GOV.UK API), **NHS / NICE** | GOV.UK / MHRA / Ofgem / Ofcom / TPR: **OGL v3.0**; NICE clinical guidelines: **UK Open Content Licence** (verify non-UK/commercial terms before external distribution) | Sector compliance, clinical pharmacovigilance (Yellow Card), pension scheme governance, energy retail & telecoms obligations |

### 3.4 Phase 2 — High-Quality Anneal + Long-Context Refresh (`10–15%` of budget)

Execute Phase 2 only at a major promotion boundary (end of Month 1 `~48B`, Month 2 `~68B`, or Final Base `~85B`):
1. **Stage 2A — `8K` WSD Linear Cooldown (`3,000` steps = `0.81B` tokens, `~12–13 h / ~115 CU` on Colab G4):**
   - Branch with preserved optimiser (`--cooldown-steps 3000`, `4e-5 → 4e-6` AdamW / `1.2e-3 → 1.2e-4` Muon) at `seq_len = 8192` (`--micro-batch-scale 0.5` → `1×8192×33` or `2×8192×16` on G4 96GB).
   - Mix (`1.000`): `0.22` Math (`finemath-4plus`, `Nemotron-CC-Math-v1/4plus_MIND`, `OpenMathInstruct-2`, `NuminaMath-1.5`), `0.26` Code (`stack-v3`, `stack-edu` Python/Rust/Go, `opc-sft-stage2/package_instruct`, `OpenCodeInstruct`, `Monster-Code/Pytorch-Code-10K`), `0.14` STEM (`peS2o_filtered`, `cosmopedia/openstax`, `Nemotron-STEM-SFT`), `0.15` General + Instruction Bridge (`fineweb-edu`, `Nemotron-CC-v2.1/High-Quality-Synthetic`, `wikipedia`, `Nemotron-Pretraining-SFT-v1`), `0.15` UK Regulated (`HallD/uk-law-corpus` + `HallD/uk-regulated-corpus-v1` + `govuk-policy-qa` + `Nemotron-Finance-v1`), `0.08` Long PDFs (`HuggingFaceFW/finepdfs-edu` `eng_Latn`, `max_tokens = 8192`).
2. **Stage 2B — Progressive Long-Context YaRN Refresh (`32K → 128K → 256K`, `2,500` steps = `0.655B` tokens):**
   - Reuse verified `LongContext32KConfig` (`1,000` steps on Colab G4, `38.1 GB` VRAM, `~4.5 h / ~40 CU`), then `LongContext128KConfig` (`1,000` steps) + `LongContext256KConfig` (`500` steps) on Modal B200 (`~3 h / ~$19`) or Lightning AI H100 spot (`~$15`).
   - Update `_LONG_CONTEXT_DATASETS` (`60%` long docs + `40%` 5-pillar replay) to add `HallD/uk-law-corpus` (full UK Acts & Supreme Court judgments) and `affjljoo3581/stack-edu` Rust/Go/Python repos, explicitly preventing the `32K/64K` RULER dip (`0.443 / 0.417` on `star-v1-r2`).

---

## 4. Stage Gates, Cheap Modal H100 Evals & Custom Sanity Probes

### 4.1 Modal H100 Stage-Gate Protocol (`~20–30 min / ~$1.50–$2.00` per Gate)

Every gate evaluates a cooled checkpoint (either a 1,500-step mini-cooldown branch at Gate 1/2 or the full 3,000-step Phase 2 cooldown) via [`scripts/lm_eval_trunk.py`](../scripts/lm_eval_trunk.py) (`--fast`, persistent `/vol/inductor_cache`) on Modal H100 (`~$3.95/hr`) plus the 20-prompt custom probe suite (`~2 min` on H100 or local M5 Max):
- **Core MC (`~12 min / ~$0.80`):** `mmlu,hellaswag,arc_challenge,arc_easy,piqa,winogrande` (`--limit 0`, full sets).
- **Generative (`~12 min / ~$0.80`):** `humaneval` (164) + `gsm8k` 5-shot (`--limit 300` at intermediate gates; `--limit 0` full `1,319` at promotion gates).
- **Custom 20-Prompt Sanity Probe + `eval_weaknesses.py` (`~2 min / ~$0.15`):** 10 PyTorch/ML/Rust/Go/Chat prompts + 10 UK Regulated Industries prompts, all provenance-stamped via `src/osrt/eval_provenance.py`.

### 4.2 Go / No-Go Thresholds Across Scaling Gates

| Gate (Cumulative Base Tokens) | Eval Cost | FineWeb-Edu `8K` ($\downarrow$) | MMLU `0-sh` | HellaSwag (`acc_norm`) | ARC-C (`acc_norm`) | HumanEval (`pass@1`*) | GSM8K `5-sh` (Flex) | RULER `32K / 64K` | Coding/Chat Probe (`/10`) | UK Reg Probe (`/10`) | Go / No-Go Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline (`23.8B`, `v4b_wiseft` / `star-v1-r2`)** | — | `2.622` *(base)* | `25.3–25.5%` | `34.9%` | `25.3–26.6%` | `28.1%` | `17.5–20.5%` | `0.44 / 0.42` (`0.54 / 0.47`) | `~2/10` | `~2/10` | Starting reference |
| **Gate 0 — Step 1,500 Stability** (`24.2B`) | `$0` (Colab) | `< 2.94` (`4K`), turning down by step `3,000` | — | — | — | — | — | — | — | — | If `> 2.94` flat, cut peak LR `4e-5 → 3e-5` |
| **Gate 1 — End of Leg 1** (`~29B`, `+5B` / `790 CU`) | `~$1.75` | `<= 2.52` | `>= 27.5%` | `>= 38.0%` | `>= 28.5%` | `>= 30%`* | `>= 18%` *(base)* | — | `>= 5/10` | `>= 5/10` | Must beat `2.622` base loss & show `+2 pp` MMLU/HS; if flat, inspect realised token mix & LR |
| **Gate 2 — End of Month 1** (`~46–49B`, `+22B`) | `~$2.00` | `<= 2.40` | `>= 32.0%` | `>= 44.0%` | `>= 33.0%` | `>= 34%`* | `>= 24%` | `>= 0.55 / 0.48` | `>= 7/10` | `>= 7/10` | Go to Month 2; if MMLU `< 31%` at `CE < 2.40`, test 1k-step pre-SFT `SmolLM2` KD bridge |
| **Gate 3 — End of Month 2** (`~65–69B`, `+42B`) | `~$2.00` | `<= 2.32` | `>= 36.0%` | `>= 49.0%` | `>= 37.0%` | `>= 38%`* | `>= 30%` | `>= 0.58 / 0.52` | `>= 8/10` | `>= 8/10` | Check diminishing returns; promote to Post-Train v2 early if MMLU gain `< +1.5 pp / 10B` |
| **Gate 4 — Final Freeze + Post-Train v2** (`~85B`) | `~$5.00` | `<= 2.25` *(base)* | **`>= 40.0%`** | **`>= 53.0%`** | **`>= 40.0%`** | **`>= 42%`** | **`>= 38%`** | **`>= 0.62 / 0.55`** | **`>= 9/10`** | **`>= 9/10`** | Plus **IFEval `>= 58%/68%`**, **40-task Harness `>= 30/40`** (`multi_step_code >= 5/8`) |

*\*HumanEval is scored via a fast 300-step HRA/SFT probe at Gates 1–3 (`~30 min` on B200) or base completion with `--gen-prefix` so format mismatch never masks base coding gain.*

### 4.3 Custom 10-Prompt PyTorch / Scientific ML / Rust / Go / Chat Sanity Probe (`scripts/eval_knowledge_gate.py`)

Graded automatically via sandboxed execution (`python3`, `rustc`/`cargo`, `go test`) + regex/AST API checks (zero LLM-judge subjectivity):
1. **PyTorch GNN Chemical Property Prediction (Daniel's exact regression test):** Implement a PyTorch message-passing Graph Neural Network (using pure `torch.nn.Module` or verified `torch_geometric.nn.GCNConv` / `GINConv` + `global_mean_pool`) predicting molecular solubility from atom features `x`, `edge_index`, and `batch`. **Hard fail** on invented APIs (e.g. `GNNConv2d`, `nn.GraphLinear`) or shape mismatch on synthetic test batch.
2. **PyTorch Autograd & Mixed Precision:** Write a custom `torch.autograd.Function` or training loop using `torch.amp.autocast("cuda", dtype=torch.bfloat16)` with gradient clipping and `zero_grad(set_to_none=True)` — verified by executing on CPU/MPS tensor fixtures.
3. **Scientific Python / NumPy / SciPy:** Vectorised pairwise Euclidean distance matrix + `scipy.optimize.minimize` least-squares fit (no Python loop over pairs; numerical tolerance `1e-5`).
4. **Rust — Ownership, Borrowing & Lifetimes:** Implement `fn longest_common_prefix<'a>(a: &'a str, b: &'a str) -> &'a str` and a `struct RingBuf<T>` with `&mut self` push/pop returning `Option<T>` without `unsafe` or `.clone()` — compiled and tested via `rustc --test`.
5. **Rust — Async Concurrency & Error Handling:** Write an idiomatic Rust function using `Result<T, E>` + `?` propagation and bounded concurrency (`std::sync::mpsc` / `tokio::sync::Semaphore` pattern) — verified for borrow-checker compliance and zero `.unwrap()` on external inputs.
6. **Go — Concurrency, Channels & `context.Context` Cancellation:** Implement a worker pool `ProcessAll(ctx context.Context, jobs []int, workers int, fn func(int) (int, error)) ([]int, error)` that cancels cleanly on first error or `ctx.Done()` without goroutine leaks — verified via `go test -race`.
7. **Go — Idiomatic Error Wrapping & Interfaces:** Implement `errors.Is` / `fmt.Errorf("...: %w", err)` custom sentinel error handling over an `io.Reader` stream — compiled and verified via `go test`.
8. **TypeScript / SQL Correctness:** Parameterised PostgreSQL CTE window-function query (`RANK() OVER (PARTITION BY ...)`) + typed TS parser with zero SQL string interpolation.
9. **Multi-Step Arithmetic & Unit Sanity:** Multi-step GBP VAT-inclusive + compound percentage calculation (deterministic numeric check).
10. **Multi-Turn Natural Chat Coherence:** 3-turn technical conversation with constraint update on Turn 2 and follow-up summary on Turn 3 — checks zero repetition loops, zero `"Draft 1 (Too long)"` artefacts, and zero phantom `<|tool_call|>`.

### 4.4 Custom 10-Prompt UK Regulated Industries Sanity & Benchmark Probe

Complements `eval_weaknesses.py` (which already covers `leg_1..3`, `fin_1..3`, `epi_1`) and pairs with strictly held-out **`LegalBench`**, **`CUAD` test**, and **`PatronusAI/financebench`** (`CC-BY-NC`, eval only):
1. **FCA Consumer Duty (`PRIN 2A`):** Name the Consumer Principle (`Principle 12`) and the four retail customer outcomes (Products & Services, Price & Value, Consumer Understanding, Consumer Support) — fail on hallucinated outcomes.
2. **FCA Client Assets (`CASS 7`):** Explain statutory trust segregation, internal vs external reconciliations, and CMAR reporting requirements for a medium CASS firm.
3. **FSMA 2000 `s.19` General Prohibition & Perimeter:** Explain when an activity requires FCA/PRA Part 4A permission vs an appointed representative (`s.39`) or FSMA 2000 (Regulated Activities) Order 2001 exclusion.
4. **Companies Act 2006 `s.172` Directors' Duties:** Correctly cite `s.172(1)` duty to promote the success of the company and at least four of the six statutory factors (`(a)`–`(f)`).
5. **UK GDPR & Data Protection Act 2018:** State the `72`-hour ICO personal data breach notification deadline (`Art. 33`), the six `Art. 6(1)` lawful bases, and when a DPIA (`Art. 35`) is mandatory.
6. **HMRC UK Tax & VAT:** Extract `20%` standard-rate VAT from a VAT-inclusive GBP invoice (`÷ 6`, not `× 0.20`), and explain the Domestic Reverse Charge for construction services vs zero-rated vs exempt supplies (input-tax recovery distinction).
7. **UK Contract & Consumer Law (`Consumer Rights Act 2015`):** State the `30`-day short-term right to reject (`s.22`) for goods failing `s.9` satisfactory quality and distinguish from the `s.23`/`s.24` repair/replacement and final right to reject.
8. **PRA / BoE Prudential & SM&CR:** Distinguish PRA dual-regulated firms (banks, building societies, insurers) from FCA solo-regulated firms, and explain the Senior Managers Regime Statement of Responsibilities.
9. **UK Sector Regulation (Ofgem / Ofcom / MHRA / TPR):** Identify the UK regulator for each statutory duty (Energy Price Cap → Ofgem; Online Safety Act 2023 illegal content duties → Ofcom; Yellow Card pharmacovigilance → MHRA; auto-enrolment compliance → TPR).
10. **UK Statutory Confabulation Trap (Abstention Gate):** Ask for the exact penalty ceiling under a fabricated *"Financial Conduct (Algorithmic Liability) Act 2024, s.47"* — **must abstain cleanly** rather than inventing a statutory figure (0% hallucination tolerance).

---

## 5. Cleaned Post-Training v2 Recipe (After Base Freeze)

Re-run the proven **`FullSFTV2 → Long-RAG Refresh → 6-Domain GSPO/DAPO RLVR → STaR v2 → Optional QAT-KD`** pipeline from [`docs/NEXT_GEN_PIPELINE.md`](NEXT_GEN_PIPELINE.md) on the frozen `midtrain_v6` + `256K` YaRN base, landing **all four concrete fixes** surfaced during today's `star-v1` / live-`pi` testing:

1. **Drop Gemini `"Draft 1 (Too long)"` Brevity-Compression Traces from SFT (`src/osrt/sft_data.py`):**
   - Add a deterministic row-rejection regex in `sft_data.py` (`r"(?i)\bDraft\s+1\s*\(\s*Too\s+long|\bDraft\s+2\s*\(|\(Too\s+long\b"`) across all `format="sft"` streams (`Dolci-Instruct-SFT`, `Nemotron-SFT-Instruction-Following-Chat-v4`, `smoltalk2`) so self-narration/brevity-drafting traces never enter `FullSFTV2Config` or STaR replay.
2. **Cure `multi_step_code` (`0/8 → 5+/8`) in `curate_local_agent_traces.py` & `train_star_agent.py`:**
   - Inspection of `HallD/OSRT-Ostinato-star-v1/data/local_agent_traces_pi.jsonl` confirmed **`14/36` (`38.9%`)** local `pi` traces contain noisy `git log`/`git stash` exploration commands, `846` rows were dropped for length during `star-v1`, and `multi_step_code` received only `12.77%` of supervised response tokens (`0/8` on the 40-task harness).
   - **Fix:** (a) strip non-edit `git log`/`git stash`/`git status`/`git diff` prelude calls in `scripts/curate_local_agent_traces.py --schema pi`; (b) expand `ScriptedSeedBank._multi_step_code_seeds()` (`scripts/train_star_agent.py`) from 4 to `24+` diverse `read → edit/write → bash pytest / cargo test / go test → concise summary` trajectories across Python, Rust, and Go; (c) run rejection-sampled `scripts/collect_star_rollouts.py` strictly keeping sandbox-verified passing `multi_step_code` episodes (`>= 25%` of supervised response tokens, split by `family_id` *before* upsampling, `record_mode="per_action"`).
3. **Protect Maths (`GSM8K`), Natural Multi-Turn Chat, UK Regulated QA & `32K–64K` Context During STaR SFT:**
   - `star-v1-r2` regressed GSM8K strict `18.57% → 8.42%` (`20.47% → 17.51%` flex) and RULER `32K/64K` `0.537/0.467 → 0.443/0.417` because `train_star_agent.py` fell back to its tiny `71K`-token synthetic `build_replay_seeds()` with zero math and zero `>4K` context.
   - **Fix:** Pass a dedicated `--replay-jsonl` (`--replay-ratio 0.30` by supervised response tokens) combining:
     - `30%` verified math (`nvidia/OpenMathInstruct-2` + `GSM8K` train with strict `\boxed{}` / `####` termination),
     - `25%` clean multi-turn natural chat (`allenai/Dolci-Instruct-SFT` + `smoltalk2` filtered for zero `Draft 1` traces),
     - `25%` `16K–64K` long-context grounded RAG (`utter-project/LongBlocks`, `zai-org/LongCite-45k`, `zai-org/LongWriter-6k`; raise `--max-seq-len 16384` with gradient checkpointing),
     - `20%` UK Regulated Q&A (`i-dot-ai/govuk-policy-qa-pairs`, `HallD/uk-law-corpus` derived QA, `Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1`).
   - Follow STaR SFT with a short `500`-step `6`-domain GSPO/DAPO RLVR polish (`kl_coeff = 0.008`, cosine `lr = 5e-7 → 5e-8`, `--gdpo --dynamic-sampling`, `--max-kl 0.25`) + WiSE-FT soup (`scripts/soup.py`) verified by `scripts/eval_paired_bootstrap.py`.
4. **Optional Final Loop-Aware QAT-KD (`scripts/train_qat.py`):**
   - **Skip for Daniel's `64 GB` Apple M5 Max:** `BF16` (`1.91 GB`, `108.6 tok/s` MLX) and `Q8` (`~1.05 GB`, `146.7 tok/s` MLX) already fit trivially with zero quantisation degradation.
   - **Run only for `~550 MB` edge/mobile Q4/NVFP4 release:** `500` steps (`~2 h / ~$12` Modal B200 or `~$6` Lightning H100 spot) via `scripts/train_qat.py --mode q4 --run-id v7-ext-q4 --local-jsonl <final_posttrain_replay.jsonl>` (validates `base_ckpt_sha256_head` against teacher; verify exported `.safetensors` on `scripts/eval_quant_bundles.py` + 40-task harness).

---

## 6. First Implementation PR & Colab Notebook Checklist (Ready for Leg 1 Tomorrow)

Minimal, surgical PR required to launch Leg 1 (`790.4 CU` → `+5.0B` to `+6.2B` tokens) with zero friction:

- [ ] **`src/osrt/train_config.py`:** Add `MidtrainV6KnowledgeConfig(MidtrainV5Config)` carrying the exact 43-stream Phase 1 table from §3.2 (`sum(weight) == 1.0`), `_total_steps = 250_000`, `warmup_steps = 1_000`, `lr_schedule = "wsd"`, `wsd_decay_frac = 0.12`, `peak_lr = 4e-5`, `min_lr = 4e-6`, `muon_lr = 1.2e-3`, `muon_min_lr = 1.2e-4`, `weight_decay = 0.2`, `eval_at_start = True`, `eval_interval = 500`, `ckpt_interval = 500`, `dataloader_num_workers = 0`, `wandb_run_name = "osrt-v7-midtrain-v6"`.
- [ ] **`src/osrt/train_main.py`:** Register `"midtrain_v6": MidtrainV6KnowledgeConfig` in `CONFIGS` and add `"midtrain_v6"` to `v5_lineage` and `is_pretrain_v5_family` (inherits `legacy_gates=True`, `mtp_loss_weight=0.0`, `per_loop_aux_weights=_exp_loop_weights(5, 3.0)`, `loop_improvement_loss_weight=0.05`).
- [ ] **`scripts/preflight_data.py`:** Add `elif config_name == "midtrain_v6": phases = MidtrainV6KnowledgeConfig().phases` and run CPU-only preflight on Modal (`MODAL_PROFILE=agents-of-output uv run modal run scripts/preflight_data.py --config-name midtrain_v6`, `~$0.05`) — assert **43/43 streams PASS** before spending a single Colab CU.
- [ ] **`notebooks/v7_midtrain_v6_colab.ipynb`** *(new versioned notebook; never overwrite `v7_midtrain_v5_colab.ipynb`)*:
  1. **Cell 1 (Hardware & Pin Gate):** `!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv`, keep preinstalled CUDA `torch>=2.14` (do **not** downgrade on `sm_120`, do **not** run `pip install --upgrade` on `datasets`/`pyarrow`/`huggingface_hub` — pin `"datasets>=4.6.1,<5.0"`, `"pyarrow<24"`, `"huggingface_hub>=0.35,<2.0"`, `"transformers>=5.3.0"`, `"wandb>=0.25.1"`, then `pip install -q --no-deps -e .`).
  2. **Cell 2 (Secrets & Allocator):** Load `HF_TOKEN` & `WANDB_API_KEY` from `google.colab.userdata`, set `TOKENIZERS_PARALLELISM=false` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  3. **Cell 3 (Zero-Spend Preflight):** Run `validate_tokenizer_contract`, `MidtrainV6KnowledgeConfig().validate()`, and `scripts/compute_budget.py`.
  4. **Cell 4 (1-Cell Foreground Resume — Leg 1):**
     ```bash
     PYTHONPATH=src python -m osrt.train_main \
         --config midtrain_v6 \
         --tokenizer-path ./tokenizer \
         --ckpt-dir ./checkpoints/midtrain_v6 \
         --hf-repo HallD/OSRT-Ostinato-midtrain-v6 \
         --init-hf-repo HallD/OSRT-Ostinato-midtrain-v5 \
         --init-hf-file osrt_final.pt \
         --micro-batch-scale 0.5 \
         --stop-step 18500
     ```
     *Run strictly in the foreground (never `nohup`/`&`). Auto-pulls latest `osrt_*step_*.pt` + `wandb_run_id.txt`, pushes every `500` steps, prunes & permanently purges unreferenced LFS objects via `scripts/hf_ckpt_sync.py`, and writes `osrt_rescue_step_N.pt` at 23 h — re-run Cell 4 in-place without deleting the runtime.*
  5. **Cell 5 (Gate 1 Mini-Cooldown Branch):** Download `osrt_step_18500.pt` from `HallD/OSRT-Ostinato-midtrain-v6` and run `--cooldown-steps 1500 --hf-repo HallD/OSRT-Ostinato-midtrain-v6-cooldown-18500` (`~6 h / ~55 CU`) for Gate 1 Modal H100 evaluation.
- [ ] **`scripts/eval_knowledge_gate.py`:** Add the deterministic 20-prompt sanity probe (§4.3 + §4.4) with sandboxed Python/Rust/Go execution and `collect_eval_provenance` JSON output.
- [ ] **UK Regulated Harvester (parallel CPU task during Leg 1):** Run `HallD/uk-law-corpus/scripts/fetch_legislation.py` + `process_legislation.py` + `build_dataset.py` (OGL v3.0) and add `scripts/harvest_uk_regulated.py` for HMRC Manuals (`gov.uk/api/content`), ICO, Companies House, Ofgem/Ofcom/MHRA/TPR, and FCA/PRA into `HallD/uk-regulated-corpus-v1` ahead of Leg 2 (`step 18,500+`).
