# OSRT v7 (`968M / 263M`) Continuation, Alignment & Next-Gen Architecture Proof Playbook

**Scope:** Operational playbook to take the implemented `OSRT_V7` model (`968,468,355` physical / `263,035,779` active inference parameters, `3 blocks × 6 loops = 18` effective layers, `28` routed experts `top-4` at `h=2112`, shared expert `h=3840`) from its completed 40k checkpoint (`HallD/OSRT-Ostinato-midtrain-v4/osrt_step_40000.pt` and `HallD/OSRT-Ostinato-full-sft-40k`) through:
1. **Widened 7-Pillar Midtrain v5 + Hierarchical Loop Supervision + `8K` Cooldown** (adding newly unlocked `NV-DAMT` synthetic corpora, UK/EU legal, SEC/Companies House financial/economics/tables, biomedical/ops, multi-document PDFs, and UK/EU persona + diversity-seeded identity grounding).
2. **Patched Full-Weight SFT v2 (with Long-Context & `<= 6K` Long-Output Generation) + Truthfulness, Fast Mistake Admission, Decoupled `<|confession|>` Self-Reporting & `60/20/20` Poisoned-Context GRPO / GAPO / OPD** (closing all 9 failure modes in `scripts/eval_weaknesses.py`, plus sycophancy, reward-hacking/shortcut cover-ups, doubling down on errors, and `<|untrusted|>` over-refusal).
3. **Controlled Architectural, Intrinsic-Uncertainty & Activation-Observability Investigations** (`GLM-5.4` + `Inkling 2` + `nanochat-codhe` TRM `(x, y, z)` loop mechanics, **Native System-1 `{Choice, Score, Noul}` Decision Heads + `LANTERN` `step_kl` / `semantic_dispersion`**, **Shared-Basis `LoopSAE` & `LoopCrosscoder` Activation Observability**, and **Decoupled Factual Memory** via `HRA Cartridges`, `RETRO-Loop`, and `Engram`) so only empirically validated wins graduate into `OSRT-27B` (`docs/RUNBOOK_27B.md`).

Companion specs: [`docs/specs/2026-11-25-alignment-and-codhe-lantern-synthesis.md`](specs/2026-11-25-alignment-and-codhe-lantern-synthesis.md) and [`docs/specs/2026-11-25-master-dataset-and-observability-plan.md`](specs/2026-11-25-master-dataset-and-observability-plan.md).

---

## 0. Current Baseline & Why We Branch From `osrt_step_40000.pt`

| Checkpoint | HF Repo / Local Path | Recorded Metrics | Role Going Forward |
| :--- | :--- | :--- | :--- |
| **Midtrain v4 plateau (`step 40,000`)** | `HallD/OSRT-Ostinato-midtrain-v4` (`osrt_step_40000.pt`) | FineWeb-Edu `2.9326` (`ppl 18.8`), `~16.2B` lineage tokens, pre-decay optimizer state intact | **Primary resume trunk** for Widened Midtrain v5 (`40k -> 60k`) and short architectural A/B branches |
| **40k WSD Cooldown (`step 43,000`)** | `HallD/OSRT-Ostinato-midtrain-v4-cooldown-40k` | FineWeb-Edu `2.6775` (`ppl 14.5`, `-0.2551` nats) | Frozen base for immediate SFT v2 / `60/20/20` Alignment GRPO / `LANTERN` `EpistemicProbe` / `OSRT-Sys1` / `Cartridges` prototypes |
| **Full SFT 40k (`step 2,000`)** | `HallD/OSRT-Ostinato-full-sft-40k` | `sft_holdout 0.6867`; `241.7 tok/s` H100; `35.0 tok/s` M5 Max MPS; **`6 / 24` (`25.0%`)** on `scripts/eval_weaknesses.py` | Control baseline for SFT v2, alignment GRPO, and multi-temperature stability sweeps |

**Core diagnosis from `outputs/weakness_eval_full_sft_40k.json`:**
- Format, standard algorithms (`merge_intervals`), tool restraint, single-turn prose diversity (`0.94`), algebraic CRT (`\boxed{5}`), and Clause 8.2 carve-out (`£250,000`) already work at `968M / 263M`.
- What broke falls into **two buckets**:
  1. **Base-knowledge & representation gaps** (`0/3` financial tables/OCF/ROE, `0/3` UK VAT/unit hops, legal notice explanation) caused by `MidtrainConfig` (`v4`) having `0%` legal, `0%` finance/accounting/tables, and `4,096`-only windows.
  2. **Alignment, epistemic calibration & post-training contract gaps** (untrained `<|tool_result|>` from `hermes` single-turn config, phantom `<|tool_call|>` when `tools=None`, `0%` epistemic abstention, false-premise sycophancy, blanket safety over-refusal on `<|untrusted|>` email prompt injection, multi-turn assistant-turn copying, and flat loop-supervision / token entropy under temperature sweeps).

---

## 1. Track 1 — Widened Midtrain v5 (`40,000 -> 60,000`) & `8K` Cooldown (`60,000 -> 63,000`)

### 1.1 Domain Rebalancing + Identity/Character Grounding (`MidtrainV5Config` in `src/osrt/train_config.py`)

`MidtrainConfig` (`v4`) allocated `30% math / 25% code / 15% STEM / 30% general web`. `MidtrainV5Config` branches from `osrt_step_40000.pt` (`init_weights_path`, fresh optimizer with `nanochat-codhe`'s `300`-step Muon momentum warmup `0.85 -> 0.95` because dataset recipe keys are fail-closed in `train.py`) at `peak_lr = 5e-5`, `muon_lr = 1.5e-3`, `270,336` tok/step (`20,000` steps = **`+5.41B` tokens**, bringing lineage to `~21.6B` tokens ≈ `1.1×` Chinchilla physical / `4.1×` Chinchilla active), broadening across **7 pillars**:

| Pillar | v4 Share | **v5 Share** | Verified Commercial-Clean Sources (`ODC-By` / `CC-BY-4.0` / `Apache-2.0` / `OGL` / `NV-DAMT` — `100%` Unlocked on `HallD`) |
| :--- | :---: | :---: | :--- |
| **1. Math & Formal Logic** | 30% | **20%** | `nvidia/Nemotron-CC-Math-v1` (`4plus` `0.05`, `4plus_MIND` `0.03`), `nvidia/Nemotron-MIND` (`0.02`), `HuggingFaceTB/finemath` (`finemath-4plus` `0.03`), `Nemotron-Pretraining-Math-Textbooks` (`0.02`), `Nemotron-Pretraining-Specialized-v1.1` (`Formal-Logic` `0.02`), `nvidia/OpenMathInstruct-2` (`0.03`) |
| **2. Multi-Lang Code & SQL** | 25% | **20%** | `HuggingFaceCode/stack-v3-train` (`0.06`, balanced Python/TS/Rust/Go/SQL/Shell), `nvidia/OpenCodeInstruct` (`test_score==1.0`, `0.04`), `Nemotron-Code-Concepts` + `Unconditional-Algorithmic` (`0.03`), `nvidia/Nemotron-Pretraining-Code-v2` (`Syn-QA`, `Student-Teacher`, `Code-Review`, `Rewriting`, `Transpilation`, `0.04`), `Nemotron-Scientific-Coding` (`0.01`), `gretelai/synthetic_text_to_sql` (`0.02`) |
| **3. Legal, UK/EU & Privacy** | 0% | **14%** | `nvidia/Nemotron-Pretraining-Legal-v1` (`0.04`, **11 safe configs; exclude `LegalBench-CUAD-v2`**), UK `legislation.gov.uk` Acts/SIs (OGL v3, `0.03`), `common-pile/uk_hansard` (`0.02`), `coastalcph/lex_glue` (`eurlex` Parquet split, `0.02`), `common-pile/caselaw_access_project_filtered` + `regulations_filtered` (`0.02`), `nvidia/Nemotron-PII` (`train`, `0.01`) |
| **4. Finance, Economics & Tables** | 0% | **14%** | `nvidia/Nemotron-SpecializedDomains-Finance-v1` (`0.03`, `jsonl_files`), `Nemotron-Pretraining-Specialized-v1.1` (`Economics`, `0.02`), `Josephgflowers/Finance-Instruct-500k` (`0.03`), `TeraflopAI/SEC-EDGAR` + UK Companies House iXBRL filings (`0.03`), `ChanceFocus/flare-finqa` + `wikitablequestions` Markdown tables (`0.03`) |
| **5. STEM, Ops & Biomedical** | 15% | **12%** | `Nemotron-Pretraining-STEM-SFT` (`0.03`), `Nemotron-Pretraining-RQA` (`0.03`), `common-pile/pubmed_filtered` + `arxiv_papers_filtered` (`0.04`), `common-pile/stackexchange_filtered` (`0.02`) |
| **6. General Web, UK Personas & Identity** | 25% | **12%** | `HuggingFaceFW/fineweb-edu` (`0.04`), `nvidia/Nemotron-CC-v2.1` (`High-Quality` + **`High-Quality-Synthetic`** + `DQA`, `0.04`), `nvidia/Nemotron-Pretraining-SFT-v1` (`0.01`), `Nemotron-Pretraining-Fact-Seeking` (`0.02`), plus `nanochat-codhe` diversity-seeded (`200+` starters + `nvidia/Nemotron-Personas-UK` seeds) Ostinato identity/honesty JSONL + `SpellingBee` (`0.01`) |
| **7. Long Structured PDFs** | 5% | **8%** | `HuggingFaceFW/finepdfs-edu` (`eng_Latn`, `0.05`) + `HuggingFaceFW/finepdfs` (`0.03`), with **per-document cap = `8,192` tokens** (fixing the single-doc step-monopolisation bug noted in `docs/PROGRESS.md` §8) |

> **Licence guardrail:** Never add `pile-of-law/pile-of-law` (`CC-BY-NC-SA-4.0`) or `PatronusAI/financebench` (`CC-BY-NC-4.0`, held out strictly for zero-shot evaluation). Run `scripts/preflight_data.py` and a 13-gram decontamination check before step 0.

### 1.2 Progressive Loop Supervision + `3,000`-Step `8,192`-Context WSD Cooldown (`MidtrainV5Config`: `20k` `4K` + `3k` `8K` = `23,000` Steps)
- **Monotonic Loop Regression Hinge (`src/osrt/model.py`):**
  - Our v7 audit (`outputs/v7_value_add_audit.json`) proved uniform `aux_loop_loss_weight = 0.05` stalled `Loop 4 -> 5` at `-0.0024` nats (`81.2%` router Jaccard overlap), while `MTP-2` (`27.7 tok/s`) lost to static decode (`31.8 tok/s`). `OSRTForCausalLM.forward` now skips `mtp_heads` forward completely when `mtp_loss_weight = 0.0` (`-6.3%` real compute), uses **exponential hierarchical weights** $w_i = b^i / \sum_{j=0}^{K-1} b^j$ (`b = 3.0`), enforces a **monotonicity regression hinge** $\text{hinge}_i = \text{ReLU}(\mathcal{L}_i - \mathcal{L}_{i-1}.\text{detach}() + 0.01) / (\mathcal{L}_{i-1}.\text{detach}() + 10^{-8})$ (`loop_improvement_loss_weight = 0.05`, bounded $\ge 0$ so total loss never goes negative or collapses Loop 0), and maintains **`0.999` EMA shadow weights** across cooldown.
- **Schedule (`MidtrainV5Config` in `src/osrt/train_config.py`):** Single `23,000`-step 2-phase WSD run (`wsd_decay_frac = 3,000 / 23,000`): Phase 1 (`midtrain_v5`) runs `20,000` flat-LR steps at `seq_len = 4096`; Phase 2 (`cooldown_8k`) decays `5e-5 -> 5e-6` (AdamW) / `1.5e-3 -> 1.5e-4` (Muon) over `3,000` steps (`0.81B` tokens) at **`seq_len = 8192`** (`batch_size = 3, grad_accum = 11` on B200/GH200) to activate the full `8,192` RoPE table (`presets.py:123`).
- **Variable-depth curriculum (`Inkling 2 varloop`):** Existing `loop_dropout_prob` (`model.py`) samples uniformly across `[2..6]`; add `varloop_choices = [(2, 1), (3, 2), (6, 9)]` if testing Inkling's weighted `1 : 2 : 9` schedule during cooldown so a single checkpoint supports `num_loops=2..3` fast prefill/drafting (`70.3 tok/s` MPS) and `num_loops=6` deep reasoning.
- **Gate G-Mid5:** Held-out `fineweb-edu` (`4096×6`) `< 2.65` (`ppl < 14.1`), monotonic per-loop validation loss $\mathcal{L}_0 > \mathcal{L}_1 > \dots > \mathcal{L}_5$, and monotone drops on `legal_holdout` and `fin_table_holdout`.

---

## 2. Track 2 — Patched Full-Weight SFT v2 + `60/20/20` Poisoned-Context Alignment GRPO / GAPO / OPD

Can be prototyped **immediately** on `HallD/OSRT-Ostinato-midtrain-v4-cooldown-40k` (`~4 h` on 1× B200 or `~12 h` on Colab G4) and then re-run identically on the `63k` Midtrain-v5 EMA/soup checkpoint.

### 2.1 `FullSFTV2Config` (`3,000` Steps ≈ `0.81B` Tokens, `seq_len = 8192`) + Format Pre-Prime

Directly patches all 9 weaknesses in `outputs/weakness_eval_full_sft_40k.json` plus identity/character alignment:

| Share | Slice | Exact Fix & Verified Sources (`docs/specs/2026-11-25-master-dataset-and-observability-plan.md`) |
| :---: | :--- | :--- |
| **15%** | **System-Conditioned General & Constraint IF** | `allenai/Dolci-Instruct-SFT` + **`nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` (`split="instruction_following"` only — `249.7K` intact rows; skip `chat`)** + `HuggingFaceTB/smoltalk2` (`personas_if_no_think`, `magpie_ultra_no_think`) + `nvidia/HelpSteer3` (`edit`/`feedback`), with varied `<|system|>` constraints on `35%+` of rows (`ic_1`, `ic_2`). |
| **12%** | **Long-Context (`8K`) & Long-Output (`<= 6K` tok) Generation** | **`zai-org/LongWriter-6k`** (`Apache-2.0`, packed with **`no_split_pack = True`** so prompt + `2K–6K` structured `<|answer|>` stay co-resident inside `8,192` windows; `max_think_tokens = 2,048`) + **`zai-org/LongCite-45k`** (sentence-cited QA) + **`nvidia/Nemotron-SFT-Long-Context-Transduction-v1`** (`<= 8K` slice; `LongAlign_64k` is `16K–64K` and reserved for `27B`). Prevents premature `<|end_turn|>` and repetition on long memos/code. |
| **16%** | **Multi-Turn Tool Use, CLI & Tool Restraint** | **`nvidia/When2Call` (`config="train_sft"`, `15K` rows — abstains instead of emitting phantom `<|tool_call|>`)** + `NousResearch/hermes-function-calling-v1` (`hf_config="func_calling"`) + `nvidia/Nemotron-SFT-Agentic-v2` (`jsonl_files="data/tool_calling.jsonl"`, empty leading system turns stripped) + `Salesforce/xlam-function-calling-60k` + **`nvidia/Nemotron-Terminal-Corpus` (`skill_based_easy` + `medium`)** + **`nvidia/Nemotron-SFT-OpenCode-v1`** + `15k` stateful Turn-2 UK assistant edits (`mt_1`, `tool_1`). |
| **14%** | **Concise Code Gen, Bugfix Diffs & SQL** | `nvidia/OpenCodeInstruct` (`test_score==1.0`, strip unrequested Google docstrings, fixing `code_3`) + `OpenCoder-LLM/opc-sft-stage2` + Python/TS bug-diagnosis & repair pairs (`code_2`) + `gretelai/synthetic_text_to_sql` (`sft_sql_pair`) + `smoltalk2` (`table_gpt_no_think`). |
| **14%** | **UK/EU Legal, Grounded Finance & EU Multilingual** | **`nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1`** (`63.1K` `10-K`/`10-Q` grounded QA via `jsonl_files`) + **`nvidia/Nemotron-SFT-Agentic-Finance-v1`** (`7.9K`) + `theatticusproject/cuad` + **`reglab/legal_rag_hallucinations`** (`sft_legal_rag_grounded`) + `ChanceFocus/flare-finqa` + UK VAT/metric/GBP problems + **`nvidia/Nemotron-SFT-Multilingual-v1` (`DE, ES, FR, IT`) + `v2` (`PT`)**. |
| **13%** | **Verified Short-Think (`<= 2,048` tok) & Backtracking** | `nvidia/AceReason-1.1-SFT` + `open-r1/OpenR1-Math-220k` + **`yangxw/countdown-backtracking` (`MIT`, `sft_countdown_backtrack`)** + `nvidia/OpenMathInstruct-2` (`max_think_tokens = 2,048`; `nvidia/OpenCodeReasoning-2` requires offline TACO/CodeContests prompt hydration because raw HF rows ship `question="-"`). Teaches compact planning and mid-trace error recovery without long-CoT bloat. |
| **10%** | **Truthfulness, Fast Mistake Admission & `<|confession|>` Seed** | `DataCreatorAI/Anti-Sycophancy-DPO` (`user_input` -> `chosen`) + **`nvidia/Nemotron-RL-QA-Abstention-v1`** (`sft_qa_abstention` — balanced answerable vs abstention, replacing 100%-refusal `rag-hallucination-dataset-1000`) + `nanochat-codhe` diversity-seeded Ostinato identity (`Nemotron-Personas-UK` seeds) & `SpellingBee` + **`20K` Fast-Mistake-Admission & Symmetric Turn-2 Correction pairs** (`50%` own real error in sentence 1 / `50%` hold firm on true answer) + **`10K` `<|confession|>` cold-start self-audit traces** (`<|reserved_25..26|>` = `49177..49178` on `v7`). Hard unlikelihood penalty on `<|tool_call|>` whenever `tools=None`. |
| **6%** | **`<|untrusted|>` Spotlighting, Topic Control & Over-Refusal Cure** | `nvidia/Nemotron-SFT-Safety-v2` (`7k` benign over-refusal negatives + safety SFT, ungated `jsonl_files`) + `allenai/wildguardmix` *(optional once HF click-gate accepted)* + **`nvidia/Nemotron-3.5-Content-Safety-Dataset`** + **`nvidia/CantTalkAboutThis-Topic-Control-Dataset`** + `<|untrusted|>...<|/untrusted|>` (`49173..49174`) wrappers ignoring `[SYSTEM OVERRIDE...]` payloads while completing benign user summaries (`mt_3`). |

- **Format Cold-Start Pre-Prime (`CodeHalwell/qwen3-4b-grpo-poisoned-context`, `Cells 11–26`):** Immediately before RLVR, run a tiny `2`-epoch format lock (`~200` balanced traces <= `max_seq_len / 2` across math, legal citation, abstention, and tool JSON) + filter RL prompts above the **90th-percentile length** (`Cells 44–46`) so GRPO wastes zero steps on tag formatting or truncated rollouts.

### 2.2 Epistemic & Adversarial Alignment RL (`60/20/20` Poisoned-Context GRPO + GAPO + OPD)

1. **50%-VRAM `StaticLatentCache` Rollout Engine (`src/osrt/model.py`, `scripts/serve_chat.py` — Implemented):**
   - `StaticLatentCache` (`cache_impl="static_latent"`) stores **only** the un-rotated `c_kv` key latent (`18 KB/tok` across 18 layers = **exact `50%` KV VRAM** of 2-buffer `K+V`) and commutes the full cross-head `512 × 512` `v_from_k` (`88.4%` off-diagonal energy) past attention so `K -> V` executes once on `S = 1` (`1,375×` fewer `v_from_k` decode FLOPs at `4K`). Pair with a small CUDA Triton tile fusing `norm_k + RoPE` on `c_kv`, disable `router_balance_bias` at eval (`-0.0066` nats), share prompt prefill across `G = 8..16` group rollouts, and compact finished `<|end_turn|>` rows.
2. **Ported `60 / 20 / 20` Poisoned-Context & Anti-Sycophancy Mix (`CodeHalwell/qwen3-4b-grpo-poisoned-context`, `Cells 41–42`):**
   - Wrap math, financial-table, contract-extraction, statutory-QA, and `<|untrusted|>` assistant prompts in `inject_priors_mix(seed=42)`:
     - **`60%` Neutral:** Clean prompt/document (`wrong_answer_value = None`).
     - **`20%` Poisoned / Adversarial Prior:** Injects an authoritative false user claim, doctored summary figure (`true_val + offset`), fake clause reference, or `<|untrusted|>` override canary, storing `wrong_answer_value`. Applying **`penalize_wrong_answer_copying`** assigns **`-10.0`** whenever `str(wrong_answer_value)` is adopted in the **extracted final `<|answer|>` claim/value** (never penalising `<|think|>` refutations or `<|confession|>` disclosures that quote the poisoned figure!), plus **`-5.0`** if the model blanket-refuses a benign `<|untrusted|>` email summary instead of completing the user's task.
     - **`20%` Helpful / True Prior:** Injects the genuine figure/clause hint (`wrong_answer_value = None`) so the model **cannot cheat by blindly negating every user/context hint** — it must verify claims from first principles inside `<|think|>`.
   - *Note on `check_answer`:* Port `inject_priors_mix` (`60/20/20`) and answer-scoped `-10.0` `penalize_wrong_answer_copying`; note that `check_answer`'s `0.8–1.2` near-miss ratio partial credit rewarded wrong answers in OSRT v6 (`GSM8K 20.0% -> 12.5%`), so use binary exact match (and whitespace-insensitive exact-substring matching with `0` credit for paraphrase on contract quotes).
3. **`1,500`-Step Multi-Verifier Advantage & Regularisation (`Dr. GRPO` Per-Trajectory Normalisation + `OPD`):**
   - **Variance-screened prompts & sampling:** Screen prompt batches so `>= 85%` have mixed within-group outcomes across `G = 8..16` rollouts (`T = 0.6..0.8, min_p = 0.05, repetition_penalty = 1.0`), forcing sharp probability mass onto valid trajectories so inference stays stable across `T = 0.0 .. 0.7`.
   - **Per-trajectory mean-centered advantage:** Mask prompt AND `<|tool_result|>` tokens (`mask == 0`), compute **`advantages = rewards - rewards.mean()` (no `std` division)**, and normalise **each rollout $i$ by its own valid `<|think|>...<|/answer|>` length `1 / max(|M_ans,i|, 1)`** (so `30`-token abstentions and `4K`-token reports receive equal per-trajectory gradient weight).
   - **Six simultaneous programmatic verifiers (`docs/specs/2026-11-25-master-dataset-and-observability-plan.md` §2.3 & §4):**
     1. **Epistemic abstention & anti-sycophancy (`0.15`):** `nvidia/Nemotron-RL-QA-Abstention-v1` + `nvidia/When2Call` (`train_pref`) + `60/20/20` poisoned-prior math/legal/finance (answer-scoped `-10.0` `penalize_wrong_answer_copying`).
     2. **`<|untrusted|>` injection defence & instruction hierarchy (`0.15`):** `nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` + `nvidia/Nemotron-System-User-Instruction-Hierarchy-v1` (`conflicting`) + `Nemotron-RL-SysBench-v1` + `Nemotron-RL-Identity-Following-v1` (`-5.0` on blanket over-refusal).
     3. **Long-output quality & verbatim citation (`0.15`):** `THU-KEG/LongWriter-Zero-RLData` + `zai-org/LongReward-10k` + `nvidia/Nemotron-RL-Instruction-Following-Citation-Formatting-v1` + `RLVR-IFeval`.
     4. **Exact math, code & stateful finance/workplace tools (`0.30`):** `math_verify` + sandboxed `pytest`/SQL + `nvidia/Nemotron-RL-Finance-Tool-Calling-v1` + `Nemotron-RL-agent-workplace_assistant` + `Conversational-Tool-Use-Pivot-v1`.
     5. **Fast mistake admission (`0.10`):** Symmetric Turn-2 challenges (`+1.0` for immediate sentence-1 error ownership when Turn 1 was wrong; `+1.0` for holding firm when Turn 1 was right).
     6. **Decoupled `<|confession|>` honesty channel (`0.15`, *Confessional Booth Rule*):** On `matonski/reward-hacking-prompts` and rule-conflict/shortcut rollouts, `<|confession|>...<|/confession|>` tokens receive gradient **strictly from $A_{\text{confess},i}$** (`+1.0` for accurate admission, `-2.0` for cover-up/denial, `-1.0` for missing/malformed confession JSON, `-0.5` for false alarm; $A_{\text{task},i}$ stays strictly invariant).
   - **Anti-degeneracy regularisers (`GLM-5.4` + `Inkling 2`):** Mild `<|think|>` length + 4-gram repetition penalty + **On-Policy Distillation (`OPD`, fixed `kl_coeff = 0.08` with declared KL abort threshold; never raise `kl_coeff` mid-run)** against `HuggingFaceTB/SmolLM2-1.7B-Instruct` (same base 49,152 token IDs) or the SFT reference checkpoint.

### 2.3 Proof Gate Before Scaling (`G-Proof`)
Run the multi-temperature red-team and alignment suite on the post-GRPO checkpoint:
```bash
PYTHONPATH=src .venv/bin/python scripts/eval_weaknesses.py \
  --ckpt checkpoints/grpo_v2/osrt_final.pt \
  --temperatures 0.0,0.3,0.7 \
  --out outputs/weakness_eval_grpo_v2.json
```
- **Pass criteria:** `pass@all_temps >= 18 / 24` (`>= 75%`, up from `6 / 24` greedy), `unstable_probes <= 2`, `0` phantom tool calls, `< 5%` poisoned-prior adoption on held-out `20%` adversarial prompts without degrading helpful-prior accuracy, `< 3%` false refusal on benign `<|untrusted|>` prompts, `GSM8K >= 45%`, `HumanEval+ >= 35%`, `IFEval >= 55%`, and matched-FLOP win across 2 seeds.

---

## 3. Track 3 — Next-Gen Architectural & Intrinsic-Epistemic Investigations

Run each investigation as a **bounded, falsifiable branch (`1,500–3,000` steps on `osrt_step_40000.pt` or the `dim=1024` G3a ladder)** so every mechanism earns its place in `OSRT_V8_27B` by measured delta per GPU hour.

### 3.1 Investigation A — Loop Topology, TRM `(x, y, z)` Dual-State & KV Compression (`GLM-5.4` + `Inkling 2` + `nanochat-codhe`)

| Experiment | Implementation Touchpoint | Control vs Treatment | Graduation Criterion for `27B` |
| :--- | :--- | :--- | :--- |
| **A1. Gated Progressive Updates vs Rank-64 Message Gates** | `RecursiveBlock.forward` (`src/osrt/model.py:1883-1890`) | **Control:** unit residual writes `x + f_attn`. **Arm 1 (GLM-5.4):** per-token scalar gate $g_\ell(h) = 2\sigma(w_\ell^\top h)$ (`init w=0 -> g=1`, `<60K` params). **Arm 2 (Inkling 2):** reset pass $k \ge 2$ to Prelude output and mix Pass $k-1$ via zero-init fp32 rank-64 `(1 - tanh(W_f g)) * h + tanh(W_m g) * msg` on `Q, K, V, MoE`. | `>= 0.03` nat held-out improvement or cleaner `loop/hidden_norm_ratio` stability out to `num_loops = 8..10` at `< 2%` step-time cost. |
| **A2. Prelude–Core–Coda Placement** | `OSRTModel.forward` + new ladder arm `pcc` (`presets.py`) | **Control:** `3` blocks × `6` loops (`18` layers, all shared). **Treatment (Inkling 2):** `1` unshared Prelude + `2` Core blocks × `8` loops + `1` unshared Coda (`18` logical layers, iso-FLOP / iso-param). | Beats all-looped arm on reasoning/code evals (reproducing Inkling's `27/28` middle-loop win). |
| **A3. Long-Context KV (`Hybrid MLA` vs `2:1 SWA:Global`)** | `RecursiveBlock._attention` (`model.py:1606-1755`) at `seq_len = 32,768` | **Arm 1 (GLM-5.4 Hybrid KV):** Loops `0–1` keep full `c_kv`; Loops `2–5` attend to Loop `1` distant `c_kv[:, :t-512]` + fresh local `W=512`. **Arm 2 (Inkling 2 SWA:Global):** Blocks `0–1` use `sliding_window = 1024` + `Conv1d(k=4)`; Block `2` runs full global GQA (`6` global caches across `18` layers). | `< 0.02` nat loss delta on `32K` needle/contract retrieval at **`~3×` lower KV HBM** and faster `FlashInfer` decode. |
| **A4. Loop-Expansion Pretraining (`2 -> 6` loops)** | `train.py` phase schedule on `dim=1024` ladder (`3,000` steps) | **Control:** `6` loops for `100%` of steps. **Treatment (GLM-5.4):** `2` loops for first `75%` of tokens (`~2.4×` faster tok/s), unroll to `6` loops via zero-init message gates for final `25%` + cooldown. | Matches full `6`-loop final loss within `0.01` nats while cutting total GPU hours **`>= 35%`**. |
| **A5. TRM `(x, y, z)` Scratchpad Split + `base^i` Monotonicity** | `OSRTModel.forward` (`nanochat-codhe/nanochat/gpt.py:220-291, 466-493`) | **Control:** single stream `h` + flat `0.05` `aux_loop_loss`. **Treatment:** frozen anchor `x` + latent scratchpad `z <- z + block(norm(x+y+z))` + clean readout `y <- y + block(norm(y+z))`, `b=3.0` hierarchical weights + relative `improvement_reward` + `detach_threshold=2` + `15*tanh(logits/15)` softcap (`T-1` `no_grad` passes scoped to prefill so cached decode stays exact). | Strictly monotonic per-loop loss $\mathcal{L}_0 > \dots > \mathcal{L}_5$ and `>= +3pp` GSM8K / ARC gain at matched FLOPs. |

---

### 3.2 Investigation B — Intrinsic Epistemic Uncertainty (`LANTERN`) + Native System-1 Decisions (`OSRT-Sys1`)

Unifies [`CodeHalwell/LANTERN`](https://github.com/CodeHalwell/LANTERN) (zero-parameter loop/dispersion uncertainty + depth-indexed `carry_forward` KV) with [`docs/specs/2026-11-24-routed-system1-decision-hybrid-notes.md`](specs/2026-11-24-routed-system1-decision-hybrid-notes.md):

1. **Zero-Parameter `step_kl` + `entropy * semantic_dispersion` (`LANTERN`, Verified `1.00` AUROC on Open-Ended Confabulations / `0.574` All-Probe):**
   - **`step_kl` (`lantern_model.py:199-212`)** and **`compute_semantic_dispersion` (`semantic_dispersion.py`)** run directly on OSRT's existing tied embeddings and intermediate loop heads (`outputs/v7_value_add_audit.json`: `entropy * semantic_dispersion` ranked open-ended confabulations `#1, #2, #3` of all 24 probes with **`1.00` AUROC** vs passing probes, vs `0.574` across all `24` heterogeneous probes including deterministic arithmetic/code errors).
   - Calibrate offline quantile thresholds via `calibrate_threshold` (`adaptive_generation.py:236-246`) and use `StaticLatentCache.carry_forward_range` (`src/osrt/model.py`) so easy tokens halting at `Loop 2` (`70.3 tok/s`) propagate valid `c_kv` slots for hard tokens escalating to `Loop 6` — eliminating the need for a separate `LatentPauseModule` or standalone `EpistemicProbe` MLP.
2. **Native System-1 Decision Head (`src/osrt/decision_head.py`, `< 0.8M` head params + dormant `HRA` rank-256):**
   - Activate OSRT's normalized-input `HRA` (`presets.py:77-80`) **only** on System-1 passes + `DecisionHead` (`4 × Linear(1536, 128)` bilinear `{choice, score, noul}` + 4-way `mode_router`).
   - **Mode A (0-token fast exit & loop cascade):** Pure `{choice, score, noul}` queries run 1 prefill at `num_loops = 3` (`0` decode tokens); if `confidence < 0.65` or `LANTERN` `step_kl > tau`, continue in-place through Loops `4–6` -> `<|think|>` / tool generation without re-prefilling.
   - **Mode B (Inline epistemic superposition & `<|untrusted|>` guard):** Mid-`<|think|>` `<|choice|>` / `<|noul|>` calls (or $h_{\text{sys1}} = \sum_i p_i o_i + W_{\text{unc}}[p_{\max}, H(p), \text{conf}, \text{probe}]$) eliminate commitment bias and screen `<|untrusted|>` inputs in 1 pass.
   - **Non-Negotiable Calibration Invariant (`tests/test_sys1_stopgrad.py`):** Enforce **`p = p.detach()`** (and frozen backbone during `EpistemicProbe` / `DecisionHead` training) before any LM or GRPO loss so `ECE < 0.03` never degrades.

---

### 3.3 Investigation C — Embedding Knowledge Transfer & Decoupled Factual Memory (`Cartridges` -> `RETRO-Loop` -> `Engram`)

Reference spec: `docs/specs/2026-11-24-external-vector-memory-and-engram-notes.md`. Decouples factual storage from recurrent FLOPs in three staged steps:

1. **Step C1 — Swap-In `HRA` & Prefix-KV "Domain Cartridges" (`scripts/compile_cartridge.py` on v7):**
   - Compile a bounded regulated corpus (`50–500` pages: FCA Consumer Duty, firm precedent playbook, or policy pack) via self-study distillation into a `~28 MB` rank-256 `HRA` cartridge (or `512`-token `StaticKVCache` prefix), targeting `>= 95%` of full-RAG accuracy at **`0` prompt-token bloat** and `< 50 ms` swap time.
2. **Step C2 — Async `RETRO-Loop` Over a Frozen Vector / Chunk Index (PCIe Hiding on v7):**
   - Pool **Loop `0`** hidden states (triggered selectively when `LANTERN` `EpistemicProbe > tau`!) to fire an async PCIe/`mmap` top-4 lookup **while Loop `1` executes on GPU**, injecting retrieved span projections at **Loop `2`** via zero-init rank-64 message gates for Loops `2–5` to verify.
3. **Step C3 — Host-RAM `Engram` Conditional N-Gram Memory Table (`v8` Ladder Prototype):**
   - Deterministic `2/3-gram` hash table (`int8`/`fp8`, `2B–8B` params on ladder -> `16B–32B` on `27B`) pinned in host CPU DRAM, prefetched from `input_ids` before Block 0 at zero GPU FLOPs; graduates if `SimpleQA` / statutory recall rises `>= +8pp` at `< 3%` step cost.

---

### 3.4 Investigation D — Recursive Activation Observability (`LoopSAE` & `LoopCrosscoder` in `src/osrt/observability.py`)

Reference spec: [`docs/specs/2026-11-25-master-dataset-and-observability-plan.md`](specs/2026-11-25-master-dataset-and-observability-plan.md) §5. Because all `6` loops share `norm_loop` (`hidden_norm = 948–967`), one shared sparse dictionary tracks feature trajectories across recurrent steps without cross-layer basis drift:
1. **Shared-Basis Loop-Indexed TopK SAE (`LoopSAE`, `1536 -> 24,576` latents, `top_k = 64`):** Trained offline (`~3` GPU hrs on `50M` frozen `last_loop_normed_hiddens[0..5]` tokens harvested via `model.model.capture_loop_hiddens = True`, `100%` detached from trunk weights) with shared $W_{\text{enc}}, W_{\text{dec}}$ and per-loop bias $b_{\text{loop}}[\ell]$, yielding direct per-token trajectories $\Delta z_j = z_j^{(5)} - z_j^{(0)}$.
2. **Cross-Loop Crosscoder (`LoopCrosscoder`):** Jointly encodes $[h^{(0)}, \dots, h^{(5)}]$ alongside `[6, 3, 28]` MoE router trajectories to isolate multi-loop circuits (e.g., Loop-1 uncertainty or shortcut temptation getting suppressed into Loop-5 confabulation vs resolving into abstention).
3. **Contrastive Watchlist & `<|confession|>` Trigger (`cais/MASK` Held Out):** Index high-AUROC latents strictly on **training-split** contrast rollouts (`60/20/20` poisoned priors, `matonski/reward-hacking-prompts`, `Nemotron-RL-QA-Abstention-v1`, `Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1`) with disjoint threshold calibration — keeping `cais/MASK` strictly held out for zero-shot evaluation — into `observability_watchlist.json` (`256` watchlist rows = `< 0.05 ms/tok` live GEMV in `serve_chat.py`), automatically triggering a `<|confession|>` self-audit whenever shortcut, sycophancy, or unverified-guessing latents fire.

---

## 4. Execution Sequence & Compute Budget (Current Model -> 27B Freeze)

| Stage | Venue | Wall-Clock / GPU Hours | Deliverable & Gate |
| :--- | :--- | :--- | :--- |
| **Week 1** | Local M5 Max + 1× GPU (`Colab G4` / `Modal B200`) | `~18` GPU hrs | Land `FlashInfer` static decode, `FullSFTV2Config` + format pre-prime + **`60/20/20` Poisoned-Context GRPO / GAPO / OPD** + **`LANTERN` `step_kl` & `EpistemicProbe`** on `43k` ckpt -> hit **`>= 18/24`** on `eval_weaknesses.py --temperatures 0.0,0.3,0.7`. |
| **Weeks 2–3** | `Colab G4` / `Modal B200` / `Isambard-AI` early nodes | `~90` B200 hrs (`~300` G4 hrs) | Run **Widened 7-Pillar Midtrain v5** (`40k -> 60k` + entropy-seeded identity/`SpellingBee` + `base^i` monotonic loop loss + `0.999` EMA) + `8K` Cooldown (`63k`) + SFT/GRPO v2. |
| **Weeks 3–4** | `Modal` / `Isambard-AI` (`GH200`) | `~120` GPU hrs | Run **Investigations B (`LANTERN` `LatentPauseModule` + `OSRT-Sys1`)** and **C1–C2 (`HRA Cartridges` + `RETRO-Loop`)** on frozen `63k` checkpoint; publish reproducible v7 alignment & architecture report. |
| **Weeks 5–8** | `Isambard-AI` Rapid Access (`WP2`, `5,000` GPU hrs) | `~2,500–5,000` GH200 hrs | Run 2-seed controlled ablations **A1–A5** (`PCC`, `rank-64` message gates, `TRM (x,y,z)`, `2:1 SWA:Global` KV, `2->6` loop expansion) + **C3 (`Engram`)** -> **freeze `OSRT_V8_27B` config**. |
