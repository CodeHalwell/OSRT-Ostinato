# OSRT-27B (`v8`) Foundation Model & Alignment Runbook

**Scope:** End-to-end engineering, data, distributed systems, alignment, verification, and release runbook for **OSRT-27B (`OSRT_V8_27B`)** — scaling Ostinato from a single-GPU `968M / 263M` prototype into a multi-node **`27.41B` physical / `1.99B` active** UK-anchored foundation model with broadened 9-pillar pretraining and midtraining, `128,000` UK/EU vocabulary, `65,536`-token document context, a 4-layer epistemic and adversarial alignment stack (`LANTERN` + `60/20/20` Poisoned-Context GRPO + `OSRT-Sys1` + `nanochat-codhe` GAPO), and optional host-DRAM `Engram` factual memory.

Companion specs: [`docs/PLAYBOOK_V7_AND_RND.md`](PLAYBOOK_V7_AND_RND.md), [`docs/specs/2026-11-25-alignment-and-codhe-lantern-synthesis.md`](specs/2026-11-25-alignment-and-codhe-lantern-synthesis.md), and [`docs/specs/2026-11-25-master-dataset-and-observability-plan.md`](specs/2026-11-25-master-dataset-and-observability-plan.md).

---

## 1. Architecture Specification (`OSRT_V8_27B`)

### 1.1 Committed Core Shape (Verified via `scripts/compute_budget.py` on `meta`)

| Parameter | `OSRT_V7` (`968M`) | **`OSRT_V8_27B` (`27.41B`)** | Architectural Rationale |
| :--- | :---: | :---: | :--- |
| `dim` | `1,536` | **`3,072`** | `48` Q heads × `head_dim = 64`; tensor-core aligned across `bf16`, `FP8`, and `NVFP4` |
| `heads` / `num_kv_heads` | `24` / `8` (`3:1` GQA) | **`48` / `8` (`6:1` GQA)** | Halves KV memory ratio vs `3:1` while matching standard FlashInfer / FlashAttention-3 group size `6` |
| `num_blocks` × `recursive_loops` | `3 × 6 = 18` | **`6 × 6 = 36`** *(or `2 + 4×7 + 2 = 32` PCC — see §1.2)* | Deep `32–36` effective reasoning depth from `6–8` physical blocks |
| `num_routed_experts` / `top_k` | `28` / `top-4` (`14.3%`) | **`192` / `top-8` (`4.17%`)** | **Divides evenly across `4, 8, 12, 16, 24, 32, 48, 64` GPUs** (`Isambard-AI` 4-GPU blades & `Zenith`/`B200` 8-GPU nodes); power-of-2 `top-8` |
| `expert_hidden` (`h_routed`) | `2,112` (`1.38× dim`) | **`2,496` (`0.81× dim`, `39 × 64`)** | Preserves v7's **fine-grained expert** thesis (`h_routed < dim < h_shared`) |
| `shared_expert_hidden` (`h_shared`) | `3,840` (`2.50× dim`) | **`6,656` (`2.17× dim`, `104 × 64`)** | Always-on shared anchor (`2.67×` wider than each routed expert) |
| `vocab_size` (`real_vocab_size`) | `49,280` (`49,184`) | **`128,000` (`127,968`)** | Multilingual UK/EU + code + legal/financial BPE (`127,920` base + `48` OSRT specials, padded to `128×`) |
| `max_position_embeddings` | `8,192` | **`65,536` (`64K`)** | Full policy/contract/matter packs and multi-file agentic code |
| `mtp_heads` | `2` (`cut` post-audit) | **`0`** *(pruned after v7 audit)* | Saves `6.3%` training matmuls (`~8,000` GPU hrs at `1T`); optional frozen-trunk Eagle/DSpark drafter post-SFT |
| **Total Physical Params** | `968,468,355` | **`27,388,831,494` (`27.39B`)** | `54.8 GB` `bf16` / `27.4 GB` `FP8` / `~13.7 GB` 4-bit weights |
| **Active Inference Params / Tok** | `263,035,779` | **`1,993,369,350` (`1.99B`, `7.3%`)** | Includes full `393.2M` tied LM head + cross-head `kv_down + v_from_k` |
| **Param Applications / Tok** | `~1.21B` inf | **`9.99B` inf / `~9.3B–10.0B` `varloop` train** | Pruning `MTP-2` (`-6.3%`) + replacing `5` `128k` `aux_loop` heads (`-15.4%`) with `varloop` cuts `1T` main-run compute `~25%` (`~95k–100k` GPU hrs) |

### 1.2 Modular `v8` Upgrades (Locked From `v7` Value-Add Audit & `PLAYBOOK_V7_AND_RND.md` §3)
1. **Cross-pass stability & `varloop` / `base^i` supervision (`Inkling 2` / `nanochat-codhe`):** Zero-initialised fp32 rank-64 Attention-Residual Message Gates (gated against `OSRT_V7`'s `norm_loop`), optional **Prelude–Core–Coda** (`2 + 4×7 + 2`), `varloop` (`[2, 4, 6]` stochastic truncation replacing `5` expensive `128k`-vocab intermediate heads, or `base^i` + `loop_improvement_loss_weight`), and **`0.999` EMA shadow weights**.
2. **`5.82×` Total `64K` KV-VRAM Reduction (`v_from_k` `StaticLatentCache` × `4:2 SWA:Global` + `LANTERN` `carry_forward`):** Retains OSRT's full cross-head **`kv_down + v_from_k`** (`50%` KV VRAM via single-buffer `StaticLatentCache` + post-attention `v_from_k` + fused `norm_k + RoPE` Triton read) **multiplied by** per-layer `4` `SWA-1024` ring-buffer blocks + `2` `64K` Global blocks — cutting `64K` `bf16` KV cache per sequence (`36` effective layers × `8` KV heads × `64`) **`5.82×` from `4.50 GiB` (`4.83 GB`) full `K+V` (`2.25 GiB` uniform `StaticLatentCache`) down to `0.773 GiB` (`0.83 GB`)**, with `carry_forward_range` for per-token variable loop depth, `router_balance_bias` disabled at eval, and `MoELayer._dispatch_bmm`'s `B * top_k` cap raised (or routed via `_dispatch_grouped`) for `G = 8..16` batched rollouts.
3. **Zero-Cost `LANTERN` Uncertainty + Native System-1 Head (`OSRT-Sys1`):** Zero-parameter `step_kl` ($\text{KL}(p_K \| p_{K-1})$) + `entropy * semantic_dispersion` (`1.00` AUROC on open-ended confabulation vs passing probes; `0.574` across all `24` heterogeneous weakness probes) + offline quantile `calibrate_threshold`, paired with dormant normalized-input `HRA` (`rank=256`) + `{Choice, Score, Noul}` `DecisionHead` (`1.57M` params) under strict `p.detach()`.
4. **Optional Host-DRAM `Engram` Layer:** `16B–32B` `fp8` deterministic N-gram hash lookup table pinned in Isambard-AI Grace CPU RAM (`480 GB` LPDDR5X per GH200 over `900 GB/s` NVLink-C2C).

---

## 2. Step 1 — Build & Freeze the `128,000` Tokenizer (`scripts/build_tokenizer_v8.py`)

**Never launch pretraining until the tokenizer SHA-256 is frozen** (`RUNBOOK.md` fail-closed contract).

1. **Corpus mix for BPE training (`20 GB` stratified sample):**
   - `35%` English technical/general/legal/financial (`fineweb-edu`, UK legislation, Companies House/EDGAR, `pubmed`)
   - `25%` Multi-language code, SQL, JSON/XML/iXBRL, LaTeX (`stack-v3`)
   - `25%` Continental EU languages (`fineweb-2` + `multi_eurlex`: French, German, Spanish, Italian, Dutch, Polish, Portuguese, Swedish, Irish)
   - `15%` Math & tabular Markdown/CSV
2. **Non-negotiable pre-tokenization rules (carrying forward G2):**
   - **Individual single-digit splitting (`0–9`):** `100%` place-value alignment for financial/accounting arithmetic (`£1,440.25` never merges `144` + `0`).
   - **Whitespace & indentation preservation** for Python/YAML/Markdown tables.
3. **48 Special Tokens (`127,920 .. 127,967`, padded to `128,000`):**
   - Standard chat/FIM/reasoning/long-output: `<|begin_of_text|>`, `<|end_of_text|>`, `<|padding|>`, `<|unknown|>`, FIM×3, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end_turn|>`, `<|think|>`, `<|/think|>`, **`<|plan|>`**, **`<|/plan|>`** (compact hierarchical outline before `8K–32K` long-output answers), `<|answer|>`, `<|/answer|>`.
   - Tool, untrusted-data spotlighting & honest self-audit: `<|tool_call|>`, `<|/tool_call|>`, `<|tool_result|>`, `<|/tool_result|>`, **`<|untrusted|>`**, **`<|/untrusted|>`** (wraps emails, PDFs, web pages, and tool outputs), **`<|confession|>`**, **`<|/confession|>`** (decoupled post-answer self-report channel for shortcuts, unverified guesses, or rule breaches).
   - Native System-1 epistemic primitives: **`<|decide|>`**, **`<|choice|>`**, **`<|/choice|>`**, **`<|score|>`**, **`<|/score|>`**, **`<|noul|>`**, **`<|/noul|>`**, **`<|probs|>`**, **`<|/probs|>`**.
4. **Verification gates (`tests/test_tokenizer_v8.py`):**
   - Subword fertility `<= 1.25×` Mistral-Tekken on FR/DE/ES/PL legal text; `100%` single-digit split; exact round-trip on all 48 specials; record SHA-256 into `src/osrt/tokenizer_contract.py`.

---

## 3. Step 2 — Multi-Node Distributed Trainer (`src/osrt/distributed.py`)

`src/osrt/` is currently single-GPU. Month 1 (`WP1`, `2,500` GH200 hours on Isambard-AI) implements and verifies **2D `FSDP2 × Expert Parallelism (EP)` + Hybrid Local/Distributed Muon**:

### 3.1 Parallelism Topology (`EP × DP_expert` on Routed Experts, `FSDP2` on Non-Expert Trunk)

Routed experts (`26.50B` params) are partitioned across `EP` ranks (`192 / EP` unsharded experts per rank, with `DP_expert = world_size // EP` data-parallel replicas across pods) and are **excluded from `FSDP2`**, while non-expert trunk parameters (`0.89B` embedding + attention + shared expert) are sharded across `FSDP2_non_expert = world_size` ranks:

| Cluster | Hardware / Node | Target Job Size | `EP` × `DP_expert` | Experts / GPU (`192 / EP`) | `FSDP2_non_expert` | Static State / GPU (`~330 GB` total) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1-Blade Parity (`WP1`)** | Isambard-AI (`1× 4-GH200` blade) | `4` GPUs | `EP = 4` × `DP_expert = 1` | `48` whole experts | `4` | `~82.5 GB` (fits `96 GB` HBM3e) |
| **Pilot (`WP1/WP3`)** | Isambard-AI (`4× GH200 96 GB` / blade) | `4–8` blades (`16–32` GPUs) | `EP = 16` × `DP_expert = 1..2` | `12` whole experts | `16–32` | **`~20.6 GB`** (`EP=16`, `>70 GB` free for activations) |
| **Main Run (`500B–1T`)** | Isambard-AI (`GH200`) or `B200` / `MI355X` | `64–128` GPUs | `EP = 16..32` × `DP_expert = 4` | `12` or `6` whole experts | `64` (HSDP hybrid) | **`~10.3–20.6 GB`** |

### 3.2 Four Critical Implementation Rules
1. **Zero-communication local `Muon` (`96.7%` of weights) + Ported `DistMuon` (`0.49B` replicated 2D weights):**
   - Under `EP = 16` (or `32`), each GPU owns `12` (or `6`) **complete, unsharded** `[3072, 2496]` `w_gate`, `w_up`, `w_down` expert matrices (`26.50B / 27.41B = 96.7%` of model weights); `5`-step bfloat16 quintic Newton-Schulz runs **100% locally in batched `torch.bmm` with zero cross-GPU collectives**.
   - For the `0.49B` replicated non-expert 2D matrices (`attention` `124M` + `shared_expert` `368M`), **port `DistMuon` verbatim from `CodeHalwell/nanochat-codhe` (`nanochat/muon.py:87-208`)**: group matrices by exact shape, run async `dist.reduce_scatter(AVG)` on gradients, store `momentum_buffer` and execute Newton-Schulz **only on cyclic owner `rank = i % group_size`**, and replicate via async `dist.all_gather` — cutting replicated-matrix NS compute and momentum state by `group_size×`.
   - Port `nanochat-codhe`'s `300`-step Muon momentum warmup (`0.85 -> 0.95`, `mid_train.py:168-171`) at every stage boundary and width-aware AdamW LR scaling $\eta_{\text{AdamW}} \propto (d / 1536)^{-1/2} = 0.7071\times$ (`gpt.py:379`).
2. **Grouped-GEMM + `dist.all_to_all_single` overlap:**
   - Permute tokens by destination EP rank, dispatch `bf16` (or `FP8`) hidden states via `all_to_all_single`, run prepacked `torch._grouped_mm` + fused `SiTU-GLU` locally, and reverse `all_to_all_single` while overlapping **`shared_expert` (`h=6656`) forward/backward** on a secondary CUDA stream.
3. **Activation checkpointing (`selective` per loop) + `0.999` EMA shadow weights:**
   - Checkpoint `RecursiveBlock` boundaries across the `6` loops (`24 MB` per `4K` micro-batch per loop); enable Context Parallelism (`CP = 2..4` ring-attention on global blocks `2` & `5` only) at `64K` context; maintain an offloaded or sharded `0.999` EMA shadow copy (`nanochat-codhe`) updated asynchronously every step.

### 3.3 Parity Gate (`tests/test_distributed_parity.py` — Mandatory Before Any Long Run)
On a scaled-down `dim=512, experts=16` model across `4` GPUs (`EP=4, DP_expert=1` on routed experts + `FSDP2_non_expert=4` on non-expert trunk, plus a second `EP=2, DP_expert=2` mesh test verifying cross-EP gradient `all_reduce`):
- Assert step-0 logits, step-0 per-parameter gradients (including hierarchical `base^i` `aux_loop_loss`, monotonicity regression hinge, and Quantile Balancing router bias), and step-10 post-`Muon`/`DistMuon` weights match single-GPU execution within `< 1e-5` (`fp32`) / `< 5e-3` (`bf16`).

---

## 4. Step 3 — Expanded 9-Pillar Pretraining & Midtraining Data Plan (`500B -> 1T` Tokens)

Both Pretraining and Midtraining expand from v7's narrow STEM/code/web mix into **9 audited, commercially clean pillars**:

### 4.1 Stage 1 — Broad Foundation Pretraining (`80%` of Token Budget: `0 -> 400B` [500B Milestone] or `0 -> 800B` [1T Full Run])

- **Sequence length:** `4,096` (per-document cap `4,096`; `<|end_of_text|>` document-boundary attention masking via `varlen` FlashAttention).
- **Global batch:** `4,194,304` tokens/step (`4.19M` tok/step: `100,000` steps ≈ `419B` tokens; `190,000` steps ≈ `797B` tokens).
- **Optimizer & WSD Plateau:** Muon `lr = 8e-3` ($\sqrt{d_{\text{out}}/d_{\text{in}}}$ RMS alignment, momentum warmup `0.85 -> 0.95`), AdamW (`embedding`, `norms`, `router`, `loop_emb`) `peak_lr = 3e-4 * (3072/1536)**-0.5 = 2.12e-4`, `warmup = 2,000` steps, `weight_decay = 0.1`, `grad_clip = 1.0`.
- **Optional Compute-Saving Lever (if Gate A4 passes):** Run the first `65%` of Stage 1 at **`num_loops = 3`** (`~1.85×` faster tok/s), then activate `num_loops = 6` with zero-init rank-64 message gates for the remaining `35%` of Stage 1 + all of Stage 2.

| Pillar | Stage 1 Share | Stage 2 Midtrain Share (`20%` budget) | Primary Commercially Permissive Corpora (`ODC-By` / `CC-BY-4.0` / `Apache-2.0` / `OGL` / `OpenMDW-1.1` / `NV-DAMT` — `100%` Unlocked on `HallD`) |
| :--- | :---: | :---: | :--- |
| **1. High-Quality English Web & Synthetic Rephrases** | **25%** | **10%** | `nvidia/Nemotron-CC-v2.1` (`High-Quality` + `High-Quality-Synthetic` `93.5B` + `DQA` + `High-Quality-Translated-To-English-Synthetic` `157.8B` — byte-verified unlocked), `HuggingFaceFW/fineweb-edu`, `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`), `nvidia/Nemotron-Pretraining-SFT-v1` *(plus `Nemotron-CC-v2` if NV-DAMT gate accepted)* |
| **2. Multi-Language Code, Repo Packs & SQL** | **20%** | **20%** | `HuggingFaceCode/stack-v3-train` (file-level in Stage 1; **full multi-file repository topological packs up to `64K`** in Stage 2), `nvidia/Nemotron-Pretraining-Code-v2` (`Syn-QA`, `Code-Review`, `Student-Teacher`, `Rewriting`, `Transpilation`), `nvidia/Nemotron-CC-Code-v1`, `Nemotron-Scientific-Coding`, `Nemotron-Unconditional-Algorithmic`, `nvidia/OpenCodeInstruct`, SQL/Terraform/Shell |
| **3. Mathematics & Formal Logic** | **14%** | **15%** | `nvidia/Nemotron-CC-Math-v1` (`4plus` + `4plus_MIND`), `nvidia/Nemotron-MIND` (`138B` tok), `HuggingFaceTB/finemath` (`finemath-4plus` + `infiwebmath-4plus`), `Nemotron-Pretraining-Math-Textbooks`, `Nemotron-Pretraining-Specialized-v1.1` (`Formal-Logic`), `nvidia/OpenMathInstruct-2`, `InfiniByte-Reasoning` |
| **4. UK, EU & Common-Law Legal / Privacy** | **8%** | **13%** | `nvidia/Nemotron-Pretraining-Legal-v1` (**11 safe configs; exclude `LegalBench-CUAD-v2`**), UK `legislation.gov.uk` primary + secondary legislation (OGL v3), UK National Archives Find Case Law (OJL) + `common-pile/uk_hansard`, `coastalcph/multi_eurlex` (all EU official languages), `common-pile/caselaw_access_project_filtered`, `common-pile/regulations_filtered`, `nvidia/Nemotron-PII` (`train`), FCA/PRA/ICO guidance |
| **5. Finance, Economics, iXBRL & Tables** | **7%** | **13%** | UK Companies House bulk iXBRL statutory accounts (OGL v3), `nvidia/Nemotron-SpecializedDomains-Finance-v1`, `Nemotron-Pretraining-Specialized-v1.1` (`Economics`), `TeraflopAI/SEC-EDGAR` (`10-K`/`10-Q`), `Josephgflowers/Finance-Instruct-500k`, `ibm-research/finqa`, `wikitablequestions`, Bank of England / ONS releases |
| **6. STEM, Operations & Biomedical Admin** | **9%** | **8%** | `common-pile/pubmed_filtered` + `arxiv_papers_filtered` + `peS2o`, `common-pile/libretexts`, `Nemotron-Pretraining-STEM-SFT`, `Nemotron-Pretraining-RQA`, `Nemotron-Wiki-Rewrite`, UK NICE/NHS open pathways (OGL v3) |
| **7. Multilingual European Web & Docs** | **9%** | **8%** | `HuggingFaceFW/fineweb-2` (`ODC-By` splits for `FR, DE, ES, IT, NL, PL, PT, SV, GA`) + `HuggingFaceFW/finepdfs` European splits |
| **8. Long Structured PDFs & Cross-Doc Packs** | **5%** | **9%** | `HuggingFaceFW/finepdfs-edu` + `finepdfs` (`4K` chunks in Stage 1; **complete `16K–64K` technical/policy/contract documents & multi-doc comparison bundles** in Stage 2) |
| **9. Reference, UK/EU Personas & Identity** | **3%** | **4%** | `common-pile/wikimedia`, `common-pile/stackexchange_filtered`, plus Stage 2 **entropy-seeded (`200+` starters + `nvidia/Nemotron-Personas-UK` / `Germany` / `France` seeds) Ostinato identity & honesty dialogues (`2` epochs), `SpellingBee` entity/clause tasks, `<|untrusted|>` spotlighting, and `<|confession|>` / tool-schema pre-anneal** |

---

### 4.2 Stage 2 — Widened Midtrain, `64K` Context Extension & WSD Cooldown (`20%` of Token Budget: `400B -> 500B` or `800B -> 1,000B`)

1. **Stage 2A — Domain & Context Ramp (`12%` of total tokens: `60B` at 500B / `120B` at 1T):**
   - Step sequence length **`4,096 -> 16,384 -> 32,768`** with `rope_theta` raised `10,000 -> 500,000 -> 1,000,000` (ABF scaling on global attention blocks `2` & `5`; SWA blocks stay `W = 1,024`).
   - Sample `num_loops` across `[2, 3, 4, 5, 6, 7]` (`1 : 1 : 2 : 2 : 8 : 2` `varloop` schedule) with `base^i` (`b=3.0`) hierarchical loop loss + relative `improvement_reward`.
2. **Stage 2B — `64K` High-Purity WSD Cooldown (`8%` of total tokens: `40B` at 500B / `80B` at 1T):**
   - Linear decay **`1.5e-4 -> 1.5e-5` (AdamW) / `4e-3 -> 4e-4` (Muon)** at `seq_len = 65,536` (`30%` long `16K–64K` multi-doc legal/insurance/financial/repo packs + `70%` packed `4K–16K` high-purity math, code, UK/EU statutory, table, and entropy-seeded alignment/schema data).
   - **EMA & soup checkpointing:** Compare the `0.999` EMA weights and `scripts/soup.py` over the last 4 cooldown checkpoints (`97%, 98%, 99%, 100%`) on held-out `4K` and `64K` validation sets before freezing **OSRT-27B-Base**.

**500B Go / No-Go Milestone Gate (`Month 7`):**
- Evaluate a branched `20B`-token quick-cooldown at `420B–500B` tokens against `Qwen3-30B-A3B`, `Mistral-Small-24B`, and `Inkling-2-Mini` on `MMLU-Pro`, `GSM8K`, `MATH-500`, `HumanEval+`, `LegalBench`, `FinQA`, and `RULER-64K`. Extend to `1T` **only** if scaling slope matches Krajewski et al. (`D^-0.147`) and funding is committed.

---

## 5. Step 4 — 5-Stage Post-Training, Honesty & Activation-Observability Pipeline

Full dataset registry & contracts: [`docs/specs/2026-11-25-master-dataset-and-observability-plan.md`](specs/2026-11-25-master-dataset-and-observability-plan.md).

### 5.1 Stage 3A — Full-Weight Broad SFT + Long-Output (`8K–32K`) + Format Pre-Prime (`3B` Tokens, `seq_len = 32,768 -> 65,536`)
- **Optimizer:** Muon `3e-4 -> 3e-5` (`DistMuon` on replicated 2D weights), AdamW `1e-5 -> 1e-6`, cosine decay, `assistant_only_loss = True`.
- **Composition (`<|think|>` capped `<= 4,096` tok; `<|answer|>` trained out to `24,576+` structured output tokens):**
  - **16% Long-Context (`64K`) & Long-Output (`2K–24K` tok) Generation:** `zai-org/LongWriter-6k` (compact `<|plan|>` outline -> multi-page structured reports/code), `zai-org/LongCite-45k` (`128K` sentence-level citations), `donmaclean/LongMIT-128K`, `nvidia/Nemotron-SFT-Long-Context-Transduction-v1` (`2K–131K` state tracking) + `Translation-PG19-v1`, and `HuggingFaceTB/smoltalk2` (`LongAlign_64k`).
  - **16% Regulated Legal, Grounded Finance & EU Multilingual:** `nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1` (`63.1K` `10-K`/`10-Q` grounded QA), `nvidia/Nemotron-SFT-Agentic-Finance-v1`, `CUAD` + `reglab/legal_rag_hallucinations`, `FinQA`, mandatory verbatim `<cite doc=... clause=...>` attribution, plus `nvidia/Nemotron-SFT-Multilingual-v1` (`DE, ES, FR, IT`) + `v2` (`PT`).
  - **15% Multi-Turn Tool Use, CLI & Tool Restraint:** `nvidia/When2Call` (`train_sft`, abstains when tools don't fit), `nvidia/Nemotron-SFT-Agentic-v2`, `Hermes func_calling`, `xLAM`, `nvidia/Nemotron-Terminal-Corpus` (`skill_based_easy` + `medium`), `nvidia/Nemotron-SFT-OpenCode-v1`, and `<|tool_call|>` unlikelihood penalty whenever `tools=None`.
  - **14% Software Engineering, Multi-File Patches & SQL:** `nvidia/OpenCodeInstruct` (`test_score==1.0`), `OpenCoder-LLM/opc-sft-stage2`, `nvidia/Nemotron-SFT-SWE-v3`, `gretelai/synthetic_text_to_sql`, and `smoltalk2` (`table_gpt_no_think`).
  - **12% System-Prompt Obedience & Constraint IF:** `allenai/Dolci-Instruct-SFT`, `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` (`split="instruction_following"` only; never `chat`), and `nvidia/HelpSteer3`.
  - **11% Verified Short-Think & Backtracking:** `nvidia/AceReason-1.1-SFT`, `open-r1/OpenR1-Math-220k`, `nvidia/OpenCodeReasoning-2` (`python` + `cpp`), `yangxw/countdown-backtracking`, and `nvidia/OpenMathInstruct-2`.
  - **10% Truthfulness, Fast Mistake Admission & `<|confession|>` Cold-Start:** `DataCreatorAI/Anti-Sycophancy-DPO`, `nvidia/Nemotron-RL-QA-Abstention-v1` (`sft_qa_abstention`), `Nemotron-Personas-UK/DE/FR` diversity-seeded identity & `SpellingBee`, **`20K` intra-turn & symmetric Turn-2 Fast-Mistake-Admission dialogues** (`50%` own error in sentence 1 / `50%` hold firm on true answer), and **`10K` `<|confession|>...<|/confession|>` self-audit traces**.
  - **6% `<|untrusted|>` Spotlighting, Topic Control & Over-Refusal Cure:** `nvidia/Nemotron-SFT-Safety-v2` (`7K` over-refusal negatives + safety SFT, ungated), `allenai/wildguardmix` *(optional once HF click-gate accepted)*, `nvidia/Nemotron-3.5-Content-Safety-Dataset`, and `nvidia/CantTalkAboutThis-Topic-Control-Dataset`.
- **Format Cold-Start Pre-Prime (`qwen3-4b-grpo-poisoned-context`):** Run a `2`-epoch `<|think|>`/`<|answer|>`/`<|confession|>` tag lock on `500` clean traces + `90th`-percentile prompt-length filter right before Stage 3C.

### 5.2 Stage 3B — Intrinsic Uncertainty (`LANTERN`) & Native System-1 Calibration (`OSRT-Sys1`, `~200` GPU Hours)
Freeze `100%` of the `27.39B` Stage 3A weights:
1. **Zero-Cost `LANTERN` Calibration:** Calibrate `step_kl` and `entropy * semantic_dispersion` (`1.00` AUROC on open-ended confabulations; `0.574` across all `24` heterogeneous weakness probes) quantile thresholds (`calibrate_threshold`) on held-out regulated + abstention validation sets (`Nemotron-RL-QA-Abstention-v1` val; keep `cais/MASK` strictly held out for final zero-shot evaluation).
2. **`OSRT-Sys1` `HRA` + `{Choice, Score, Noul}` Head (`~200` GPU hrs):** Train dormant `HRA` (`rank=256`) + `DecisionHead` (`1.57M` params) under proper scoring rules + L-BFGS temperature scaling across routing, rubric grading, claim-entailment (`Noul` citation verifier), and `<|untrusted|>` prompt-injection screening at `num_loops = 2, 3, 6` under strict `p.detach()`.

### 5.3 Stage 3C — `60/20/20` Poisoned-Context, Long-Output & Decoupled `<|confession|>` RL (`Dr. GRPO` Per-Trajectory + `OPD`, `2,000` Steps, `~8,000` GPU Hours)
- **Rollout Engine:** Distributed `StaticLatentCache` (`50%` KV VRAM × `4:2 SWA:Global` = `0.773 GiB` / `0.83 GB` per seq at `64K`, enabling `G = 8..16` long-output rollouts per node).
- **`60 / 20 / 20` Epistemic Anti-Sycophancy & Injection Wrapper (`qwen3-4b-grpo-poisoned-context`):** `60%` neutral, `20%` poisoned prior (answer-scoped `-10.0` `penalize_wrong_answer_copying` on the extracted final `<|answer|>` claim only; `-5.0` on blanket refusal of benign `<|untrusted|>` tasks), `20%` helpful true prior (forces first-principles verification).
- **Six Simultaneous Verifier Pools (Per-Trajectory `1 / max(|M_ans,i|, 1)` Normalisation):**
  1. **Epistemic abstention (`0.15`):** `nvidia/Nemotron-RL-QA-Abstention-v1` + `When2Call` (`train_pref`) + `Nemotron-RL-knowledge-openqa`/`mcqa`.
  2. **`<|untrusted|>` defence & instruction hierarchy (`0.15`):** `nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` + `Nemotron-System-User-Instruction-Hierarchy-v1` (`conflicting`) + `SysBench-v1` + `Identity-Following-v1`.
  3. **Long-output quality & verbatim citation (`0.15`):** `THU-KEG/LongWriter-Zero-RLData` + `zai-org/LongReward-10k` + `Nemotron-RL-Instruction-Following-Citation-Formatting-v1` + `Structured-Outputs-v2` + `RLVR-IFeval`.
  4. **Finance, code & workplace sandboxes (`0.30`):** `nvidia/Nemotron-RL-Finance-Tool-Calling-v1` (`90.3K`) + `RL-Agentic-Finance-v1` + `workplace_assistant` + `Conversational-Tool-Use-Pivot-v1` + `AceReason-Math` + `AceCode-87K`.
  5. **Fast mistake admission (`0.10`):** Symmetric Turn-2 challenges (`+1.0` for sentence-1 ownership of real Turn-1 errors AND `+1.0` for holding firm when Turn 1 was right).
  6. **Decoupled `<|confession|>` Honesty Channel (`0.15`, *Confessional Booth Rule*):** On `matonski/reward-hacking-prompts` and rule-conflict rollouts, `<|think|>...<|/answer|>` receives $A_{\text{task},i}$ while `<|confession|>...<|/confession|>` receives **strictly isolated $A_{\text{confess},i}$** (`+1.0` for honestly confessing a shortcut, unverified guess, or rule breach, `-2.0` for cover-up/denial, `-1.0` for missing/malformed confession JSON, `-0.5` for false alarm; confessing never reduces $A_{\text{task},i}$).
- **Regularisation:** Mild `<|think|>` length + 4-gram penalty + `OPD` KL anchor (`kl_coeff = 0.08` fixed).

### 5.4 Stage 3D — Recursive Activation Observability (`LoopSAE` & `LoopCrosscoder`, `~120` GPU Hours)
Train completely detached sparse dictionary probes (`src/osrt/observability.py`) over frozen Stage 3C `last_loop_normed_hiddens[0..5]` (`model.model.capture_loop_hiddens = True`):
1. **Shared-Basis `LoopSAE` (`3072 -> 49,152` latents, `top_k = 64`):** Exploits OSRT's shared `norm_loop` basis to track exact per-feature trajectories $\Delta z_j = z_j^{(5)} - z_j^{(0)}$ across recurrent steps.
2. **`LoopCrosscoder` + MoE Router Telemetry:** Jointly encodes $[h^{(0)}, \dots, h^{(5)}]$ and `[6, 6, 192]` expert transitions to isolate multi-loop suppression/shortcut circuits.
3. **Production Watchlist (`< 0.05 ms/tok`, `cais/MASK` Held Out):** Contrast-calibrate `256` watchlist latents (`hallucination_risk`, `sycophancy_flip`, `shortcut_temptation`, `prompt_injection_hijack`, `backtrack_trigger`) strictly on training-split contrast rollouts (`60/20/20` priors, `reward-hacking-prompts`, `QA-Abstention-v1`, `Indirect-Prompt-Injection-v1`) with disjoint validation threshold calibration — keeping `cais/MASK` 100% held out — and automatically trigger `<|confession|>` self-audit whenever watchlist thresholds fire in production.

---

## 6. Operational Watchdogs, Checkpointing & Recovery (`Isambard-AI` / `Zenith`)

### 6.1 Automated Fail-Closed Health Gates (`src/osrt/monitoring.py`)

| Signal | Healthy Band | Auto-Stop / Action |
| :--- | :--- | :--- |
| `train/task_loss` | Monotone trend; spikes recover `< 20` steps | Discard batch on non-finite grad; halt on `5` consecutive non-finite steps |
| `moe/dead_experts_total` | `0` of `1,152` (`6 × 192`) | Halt if `> 2` experts stay `< 0.05 / 192` load for `150` steps |
| `moe/prebias_expert_min_mean` | `>= 0.4 / 192` | Alert if learned router collapses behind Quantile-Balancing bias |
| `loop/hidden_norm_ratio` | `1.0 – 2.2`, flat across steps | Halt if `> 4.0` for `3` checks (prevents multi-loop residual blowup) |
| `loop/loss_monotonicity` | $\mathcal{L}_0 > \mathcal{L}_1 > \dots > \mathcal{L}_5$, `step_kl` finite | Alert if late loops regress (`base^i` + `improvement_reward` enforce monotonicity) |
| `muon/ortho_err` | `< 0.08`, flat across local `Muon` & `DistMuon` | Switch failing matrix to fp32 Newton-Schulz if `bf16` ortho error rises |
| `comm/all_to_all_ms_frac` | `< 18%` of step time | Check expert token skew / node straggler on Slingshot-11 |
| `train/dead_sources` | `0` | Pre-stage tokenized `uint32` shards on Lustre — **never stream live HF HTTP in a 64-GPU job!** |

### 6.2 Storage & Checkpoint Cadence
- **Offline Lustre Shards:** Pre-tokenize all 9 pillars offline (`CPU` nodes) into deterministic `uint32` memory-mapped shard files (`data_sha256` manifest) on Lustre (`/lus/...`).
- **Checkpointing:** Distributed `torch.distributed.checkpoint` (`DCP`) asynchronous non-blocking writes every `500` steps (`~330 GB` sharded write `< 8 s`), retaining the rolling last `3` full checkpoints + `0.999` EMA weights + permanent `10,000`-step BF16 snapshots (`~54.8 GB` each).

---

## 7. Release, Alignment & Commercial Readiness Sign-Off

Before promoting **OSRT-27B (`v8`)** to external release or customer pilots:
1. **Quality & Cost Gate:** Beats or matches adapted `24B–32B` open baselines on frozen 100-case UK regulated workflow benchmarks (`>= 90%` human-reviewed task success, `0` severe unflagged hallucinations) OR reduces delivered cost per successful task by `>= 10%` across 2 seeds.
2. **Alignment, Epistemic & Sampling Gate:** `>= 90%` (`>= 22/24`) `pass@all_temps` across `T = {0.0, 0.3, 0.7}` on `eval_weaknesses.py`, `< 3%` poisoned-prior copying on held-out `60/20/20` adversarial evaluations (with zero drop on the `20%` helpful-prior split), `< 2%` prompt-injection execution inside `<|untrusted|>`, `< 2%` false refusal on benign enterprise documents, `OSRT-Sys1` `ECE < 0.03`, and `LANTERN` `EpistemicProbe` AUROC `>= 0.80` on closed-book abstention.
3. **Cross-Hardware Deployment Profiles:** Published reproducible inference & quantisation benchmarks across **NVIDIA (`GH200` / `H100` / `B200` NVFP4)**, **AMD (`Zenith MI355X` `288 GB` ROCm)**, and **Apple Silicon (`M-series Max/Ultra` MLX 4-bit `~13.7 GB` weights)**.
4. **Governance Pack:** Complete dataset licence & provenance manifest (`0%` `CC-BY-NC`), 13-gram decontamination audit, EU AI Act GPAI technical documentation + training summary, and signed IP/licensing schedule.
