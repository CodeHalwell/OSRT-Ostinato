# Master Dataset Registry, Long-Context/Long-Output Curriculum, Honest Confessions & Loop-SAE Observability Plan (2026-11-25)

**Scope:** Canonical dataset inventory, Hugging Face access audit (`HallD`), and training/observability design integrating:
1. **All verified NVIDIA (`nvidia/*`, through Nov 2026) and open-community datasets** across Pretraining, Midtraining, Long-Context/Long-Output, SFT, Regulated UK/EU Finance & Legal, Alignment/RLVR, Vision/OCR, and Mechanistic Observability.
2. **Long-Context (`4K -> 8K -> 32K -> 64K+`) & Long-Output (`2K -> 8K–24K` generated tokens) Training Curriculum** so OSRT produces sustained multi-page reports, cited legal/financial analyses, and multi-file code without premature `<|end_turn|>` termination or repetition collapse.
3. **Truthfulness, Fast Mistake Admission & Decoupled `<|confession|>` Self-Reporting** so the model abstains when ignorant, admits errors immediately (mid-turn or Turn 2) without sycophantic capitulation, and honestly reports its own shortcuts, reward hacking, unverified guesses, or rule violations.
4. **Recursive Activation Observability (`LoopSAE` & `LoopCrosscoder`)** exploiting OSRT's weight-tied `norm_loop` residual basis across Loops `0..5` to track monosemantic reasoning, uncertainty, sycophancy, and shortcut-temptation features in real time.

Companions: [`docs/PLAYBOOK_V7_AND_RND.md`](../PLAYBOOK_V7_AND_RND.md), [`docs/RUNBOOK_27B.md`](../RUNBOOK_27B.md), and [`docs/specs/2026-11-25-alignment-and-codhe-lantern-synthesis.md`](2026-11-25-alignment-and-codhe-lantern-synthesis.md).

---

## 1. Hugging Face Access & Gate Audit (`HallD`, Byte-Verified 2026-11-26)

All **98** datasets in this plan were checked under account **`HallD`**, including byte-range shard reads (`HTTP Range: bytes=0-63`, since `HfApi().list_repo_files()` succeeds even on unaccepted `gated=auto` repos):
- **88 datasets are public / ungated (`gated=False`)** — zero action needed anywhere.
- **6 gated datasets are byte-verified UNLOCKED (`HTTP 206`) on `HallD`** — covering **100% of `MidtrainV5Config` and `FullSFTV2Config`**:
  1. `nvidia/Nemotron-CC-v2.1` (`manual`, `NV-DAMT` — `2,484` files, `HTTP 206`)
  2. `nvidia/Nemotron-CC-Math-v1` (`auto`, `NV-DAMT` — `196` files, `HTTP 206`)
  3. `nvidia/Nemotron-CC-Code-v1` (`manual`, `NV-DAMT` — `170` files, `HTTP 206`)
  4. `nvidia/Nemotron-Pretraining-Code-v2` (`manual`, `NV-DAMT` — `451` files, `HTTP 206`)
  5. `nvidia/Nemotron-Pretraining-SFT-v1` (`manual`, `NV-DAMT` — `307` files, `HTTP 206`)
  6. `Salesforce/xlam-function-calling-60k` (`auto`, `CC-BY-4.0` — `6` files, `HTTP 206`)
- **4 optional/eval/superseded gated datasets returned `HTTP 403` on shard download (`NEEDS_GATE_ACCEPT` if desired; none block `MidtrainV5Config` or `FullSFTV2Config`)**:
  1. `allenai/wildguardmix` (`auto`, `ODC-By` — optional safety SFT supplement; `FullSFTV2Config` uses ungated `nvidia/Nemotron-SFT-Safety-v2` today)
  2. `cais/hle` (`auto`, `MIT` — held-out evaluation benchmark only)
  3. `nvidia/Nemotron-CC-v2` (`manual`, `NV-DAMT` — superseded by unlocked `nvidia/Nemotron-CC-v2.1`)
  4. `lmsys/lmsys-chat-1m` (`auto` — optional raw prompt lookup only; not used directly)

> **Operational & schema notes:**
> 1. **Modal / Isambard-AI `HF_TOKEN`:** Ensure every Modal workspace (`codhe-hugging-mcp`, `inference-syn`, `gradio-winter-hack`) binds `hf-secret` to `HallD`'s `HF_TOKEN` so `Nemotron-CC-v2.1` and `Nemotron-Pretraining-SFT-v1` stream without `403`.
> 2. **Raw JSONL streaming (`jsonl_files` in `src/osrt/data.py`):** Heterogeneous NVIDIA JSONL repos (`Nemotron-SFT-Agentic-v2`, `Nemotron-SFT-Safety-v2`, `Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1`, `Chat-v3`, `Multilingual-v1`, `SpecializedDomains-Finance-v1`) crash PyArrow `load_dataset` with `ArrowInvalid` mixed-struct errors and include empty leading `{"role": "system", "content": ""}` messages; `data.py` streams them line-by-line via `HfFileSystem` (`_raw_json`) and `sft_data.py` strips empty leading system turns while preserving `reasoning_content` inside `<|think|>...<|/think|>`.
> 3. **Vision external-image staging:** `nvidia/Nemotron-Image-Training-v3.5` and `Nemotron-VLM-Dataset-v2` ship `image_sources` metadata paths without inline PIL bytes (and `allenai/pixmo-cap` ships external `image_url`), so `VisionAlignConfig` / `VisionSFTConfig` default to inline-PIL verified subsets (`lmms-lab/LLaVA-ReCap-558K`, `HuggingFaceM4/the_cauldron`, `allenai/pixmo-docs` `charts`/`tables`) until offline image tarballs are staged on disk.

---

## 2. Master Commercially Permissive Dataset Catalog by Stage

Every dataset listed below carries a commercially permissive licence (`CC-BY-4.0`, `Apache-2.0`, `MIT`, `ODC-By`, `OpenMDW-1.1`, `CC-BY-SA-4.0`, `OGL-v3`, or `NV-DAMT`). Zero `CC-BY-NC` datasets are admitted into training.

### 2.1 Pretraining, Domain Midtraining & Long-Context Extension (`MidtrainV5` & `OSRT-27B` Stages 1–2)

| Domain Pillar | Hugging Face ID / Source | Exact Config / Split | Size | Licence | Gate (`HallD`) | Notes & Guardrails |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Web & Synthetic Rephrases** | `HuggingFaceFW/fineweb-edu` | `default` (`CC-MAIN-*`) | `1.3T` tok | `ODC-By` | Public | Hold out `CC-MAIN-2025-26` first `1,000` rows for eval parity. |
| | `nvidia/Nemotron-CC-v2.1` | `High-Quality`, `High-Quality-Synthetic` (`93.5B`), `High-Quality-DQA`, `High-Quality-Translated-To-English-Synthetic` (`157.8B`) | `2.5T` tok | `NV-DAMT` | **Unlocked** | High-density Qwen3-30B-A3B synthetic rephrases ideal for `263M–2B` active params. |
| | `nvidia/Nemotron-CC-v2` | `High-Quality-Synthetic`, `Diverse-QA` | `1.25T` tok | `NV-DAMT` | **Needs Gate** (`403`) | Optional (`Nemotron-CC-v2.1` is unlocked and supersedes it). |
| | `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` | `28B` tok | `ODC-By` | Public | Synthetic textbooks & technical articles. |
| | `nvidia/Nemotron-Pretraining-Specialized-v1.2` | `Nemotron-Pretraining-Fact-Seeking` | `100M+` rows | `CC-BY-4.0` | Public | Grounded factual prose. |
| **Code, Repo Packs & Terminal** | `HuggingFaceCode/stack-v3-train` | `default` (`stack_v3` balanced + multi-file topological repo packs up to `64K`) | `3.6T` tok | `ODC-By` | Public | Inline files; balance Python/TS/Rust/Go/C++/SQL/Shell; 13-gram decontaminate vs LCB. |
| | `nvidia/Nemotron-Pretraining-Code-v2` | `Synthetic-Question-Answering`, `Synthetic-Student-Teacher`, `Synthetic-Code-Review`, `Synthetic-Rewriting`, `Synthetic-Transpilation` | `175B` tok | `NV-DAMT` | **Unlocked** | Add `Code-Review`, `Rewriting`, and `Transpilation` (Python $\to$ C++). |
| | `nvidia/Nemotron-CC-Code-v1` | `default` | `428B` tok | `NV-DAMT` | **Unlocked** | Technical web pages & code discussions. |
| | `nvidia/Nemotron-Pretraining-Specialized-v1.1` | `Nemotron-Pretraining-Code-Concepts`, `Nemotron-Pretraining-Unconditional-Algorithmic` (`181K`) | `15.4M` rows | `CC-BY-4.0` | Public | Algorithmic & conceptual code foundations. |
| | `nvidia/Nemotron-Pretraining-Specialized-v1` | `Nemotron-Pretraining-Scientific-Coding` | `10M+` rows | `CC-BY-4.0` | Public | Numerical/scientific Python & data engineering. |
| | `OpenCoder-LLM/opc-annealing-corpus` | `algorithmic_corpus` | `12.4B` tok | `ODC-By` | Public | High-signal code cooldown corpus. |
| | `nvidia/Nemotron-Pretraining-SFT-v1` | `Nemotron-SFT-Code`, `Nemotron-SFT-MATH`, `Nemotron-SFT-General` | `306` shards | `NV-DAMT` | **Unlocked** | Instruction-shaped midtrain/cooldown bridge. |
| **Math & Formal Logic** | `nvidia/Nemotron-CC-Math-v1` | `4plus`, `4plus_MIND` | `133B` tok | `NV-DAMT` | **Unlocked** | Lynx + LLM equation-preserving crawl, decontaminated. |
| | `nvidia/Nemotron-MIND` | `default` / `train` | `138B` tok | `CC-BY-4.0` | Public | `2.99M` multi-register math dialogues over OpenWebMath. |
| | `HuggingFaceTB/finemath` | `finemath-4plus`, `infiwebmath-4plus` | `~25B` tok | `ODC-By` | Public | Published 13-gram decontamination vs GSM8K/MATH. |
| | `nvidia/Nemotron-Pretraining-Specialized-v1` | `Nemotron-Pretraining-Math-Textbooks`, `InfiniByte-Reasoning` | `44B` tok | `CC-BY-4.0` | Public | Textbook expositions + cross-domain reasoning. |
| | `nvidia/Nemotron-Pretraining-Specialized-v1.1` | `Nemotron-Pretraining-Formal-Logic` (`491K`) | `491K` rows | `CC-BY-4.0` | Public | Deductive/propositional logic for contract & statutory reasoning. |
| | `nvidia/OpenMathInstruct-2` | `train` | `14M` rows | `CC-BY-4.0` | Public | Short-CoT decontaminated math solutions. |
| **Legal, UK/EU & Privacy** | `nvidia/Nemotron-Pretraining-Legal-v1` | **11 safe configs** (`CaseHOLD`, `eCFR`, `eCFR-QA`, `Case-Law-Summary`, `Function-Of-Decision`, `GlobalCit`, `California-Code-Of-Regulations`, `Definition-Classification`, `Diversity-Jurisdiction`, `NYCourts`, `ToSDR-QA`) | `9.16M` rows | `CC-BY-4.0` | Public | **Exclude `Nemotron-Pretraining-Legal-LegalBench-CUAD-v2`** (`460K` rows) when `LegalBench`/`CUAD` are evals. |
| | UK National Archives / `common-pile` | `legislation.gov.uk` Acts/SIs (`OGL-v3`), `common-pile/uk_hansard`, `caselaw_access_project_filtered`, `regulations_filtered` | `~35B` tok | `OGL-v3` / `CC0` | Public | Primary UK statutory & parliamentary register. |
| | `coastalcph/lex_glue` (`eurlex`) / `multi_eurlex` | `eurlex` Parquet (`v7` streaming) / all 24 EU languages (`27B` offline Parquet) | `65K` laws | `CC-BY-4.0` | Public | `lex_glue` (`eurlex`) avoids `datasets>=4` legacy script block on `multi_eurlex`. |
| | `nvidia/Nemotron-PII` | `default` / `train` | `100K` rows | `CC-BY-4.0` | Public | Span-level PII/PHI across 50+ industries (hold out `test`). |
| **Finance, Economics & Tables** | `nvidia/Nemotron-Pretraining-Specialized-v1.1` | `Nemotron-Pretraining-Economics` (`345K`) | `345K` rows | `CC-BY-4.0` | Public | Macro/microeconomics & quantitative finance prose. |
| | `nvidia/Nemotron-SpecializedDomains-Finance-v1` | `default` / `train` (`jsonl_files`) | `50.6K` (`326K` QA) | `CC-BY-4.0` | Public | 2019–2024 S&P 500 SEC filing comprehension (`5.0 GB`). |
| | Corporate Filings & Tables | UK Companies House bulk iXBRL (`OGL-v3`), `TeraflopAI/SEC-EDGAR`, `Josephgflowers/Finance-Instruct-500k`, `ChanceFocus/flare-finqa`, `wikitablequestions` | `~25B` tok | `OGL` / `Apache` / `CC-BY` | Public | `ChanceFocus/flare-finqa` replaces legacy-script `ibm-research/finqa` in `datasets>=4`. |
| **STEM, Long PDFs & EU Multilingual** | `nvidia/Nemotron-Pretraining-Specialized-v1` | `Nemotron-Pretraining-STEM-SFT`, `Nemotron-Pretraining-RQA`, `Wiki-Rewrite` | `220B+` tok | `CC-BY-4.0` / `SA` | Public | Core STEM reasoning & encyclopaedic clarity. |
| | `common-pile/*` | `arxiv_papers_filtered`, `pubmed_filtered`, `stackexchange_filtered` | `~55B` tok | `CC` / `CC-BY-SA` | Public | Scientific, biomedical, and technical Q&A prose. |
| | `HuggingFaceFW/finepdfs-edu` + `finepdfs` | `eng_Latn` + EU language splits (`FR, DE, ES, IT, NL, PL, PT, SV, GA`) | `350B+` tok | `ODC-By` | Public | Cap at `8,192` tok/doc on `v7` cooldown; **full `16K–64K` docs** on `27B` Stage 2. |
| | `HuggingFaceFW/fineweb-2` | `fra_Latn`, `deu_Latn`, `spa_Latn`, `ita_Latn`, `nld_Latn`, `pol_Latn`, `por_Latn`, `swe_Latn`, `gle_Latn` | `500B+` tok | `ODC-By` | Public | Multilingual European trunk (`OSRT-27B`). |
| **UK/EU Persona Seeds** | `nvidia/Nemotron-Personas-UK` *(+ `Germany`, `France`)* | `default` / `train` | `3.0M` rows | `CC-BY-4.0` | Public | Census-grounded occupational/regional seeds for diversity-seeded synthetic dialogues (`nanochat-codhe` style). |

---

### 2.2 SFT: Long-Context, Long-Output, Regulated Workflows, Tool Restraint & Truthfulness

| SFT Slice | Share (`v7` / `27B`) | Hugging Face ID & Verified Config/Split | Licence | Purpose |
| :--- | :---: | :--- | :---: | :--- |
| **1. System-Conditioned General & Constraint IF** | `15%` / `12%` | `allenai/Dolci-Instruct-SFT`, `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` (**`split="instruction_following"` only** — `249.7K` rows; never `split="chat"`), `HuggingFaceTB/smoltalk2` (`smol_magpie_ultra_no_think`, `tulu_3_sft_personas_instruction_following_no_think`, `systemchats_30k_no_think`), `nvidia/HelpSteer3` (`edit` / `feedback`) | `ODC-By` / `CC-BY-4.0` / `Apache-2.0` | Strict `<|system|>` priority, format/length obedience (`ic_1`, `ic_2`), and explicit `"no tools allowed"` adherence. |
| **2. Long-Context Comprehension & Long-Output Generation** | `12%` / `16%` | **`zai-org/LongWriter-6k`** (`2K–32K` word structured reports/analyses; filter `<= 6K` tok on `v7`, full `2K–24K` tok on `27B`), **`zai-org/LongCite-45k`** (`128K` sentence-cited QA), **`donmaclean/LongMIT-128K`** (multi-doc cross-hop QA), **`nvidia/Nemotron-SFT-Long-Context-Transduction-v1`** (`10K` exact state tracking `2K–131K`), **`nvidia/Nemotron-SFT-Long-Context-Translation-PG19-v1`**, `HuggingFaceTB/smoltalk2` (`LongAlign_64k_context_lang_annotated_lang_6_no_think` + `LongAlign_64k_Qwen3_32B_yarn_131k_think`) | `Apache-2.0` / `OpenMDW-1.1` | Teaches **both** reading `8K–64K` multi-doc packs AND generating sustained `2K–16K+` structured outputs without early `<|end_turn|>` stop or prose looping. |
| **3. Multi-Turn Tool Use, Terminal & Tool Restraint** | `16%` / `15%` | **`nvidia/When2Call`** (`config="train_sft"`, `15K` rows — abstains/clarifies when tools don't fit), `nvidia/Nemotron-SFT-Agentic-v2` (`tool_calling` + `interactive_agent`), `NousResearch/hermes-function-calling-v1` (`hf_config="func_calling"`), `Salesforce/xlam-function-calling-60k` *(gated, unlocked)*, **`nvidia/Nemotron-Terminal-Corpus`** (`skill_based_easy` `44.8K` + `skill_based_medium` `89.3K`), **`nvidia/Nemotron-SFT-OpenCode-v1`** (`general`, `bash_only_tool`, `question_tool`) | `CC-BY-4.0` / `Apache-2.0` | Multi-turn `<|tool_call|>` $\leftrightarrow$ `<|tool_result|>`, stateful assistant updates (`mt_1`), CLI skills, and **zero phantom tool calls** (`tool_1`, `epi_1`). |
| **4. Concise Code, Multi-File SWE & SQL** | `14%` / `14%` | `nvidia/OpenCodeInstruct` (`average_test_score=="1.0"`, strip unrequested docstrings), `OpenCoder-LLM/opc-sft-stage2` (`educational_instruct` + `mceval_instruct`), `gretelai/synthetic_text_to_sql`, `HuggingFaceTB/smoltalk2` (`table_gpt_no_think`), plus `nvidia/Nemotron-SFT-SWE-v3` (`27B` `32K–64K` repo patches) | `CC-BY-4.0` / `MIT` / `Apache-2.0` | Bug diagnosis (`code_2`), tight-budget code (`code_3`), SQL, and repo diffs. |
| **5. Regulated Finance, Legal & EU Multilingual** | `14%` / `16%` | **`nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1`** (`63.1K` `10-K`/`10-Q`/`8-K` grounded QA), **`nvidia/Nemotron-SFT-Agentic-Finance-v1`** (`7.9K` multi-turn financial modeling), `theatticusproject/cuad` (clause quote + explanation), `ChanceFocus/flare-finqa`, **`reglab/legal_rag_hallucinations`** (filtered to `Correctness=="Correct" & Groundedness=="Grounded"` via `sft_legal_rag_grounded`), **`nvidia/Nemotron-SFT-Multilingual-v1` (`DE, ES, FR, IT`) + `v2` (`PT`)** | `OpenMDW-1.1` / `CC-BY-4.0` | Closes `0/3` financial-table & statutory reasoning gaps (`fin_1..3`, `leg_2`) and adds 5 EU languages. |
| **6. Verified Short-Think & Backtracking** | `13%` / `11%` | `nvidia/AceReason-1.1-SFT`, `open-r1/OpenR1-Math-220k` (`default`), **`yangxw/countdown-backtracking`** (`MIT`, filtered `is_find=="True"` via `sft_countdown_backtrack`), `nvidia/OpenMathInstruct-2` *(note: `nvidia/OpenCodeReasoning-2` ships `question="-"` placeholders requiring offline TACO/CodeContests join via `sft_opencodereasoning2`; do not stream raw)* | `CC-BY-4.0` / `Apache-2.0` / `MIT` | Structured planning + explicit mid-trace error detection & backtracking without long-CoT bloat. |
| **7. Truthfulness, Fast Mistake Admission & `<|confession|>` Seed** | `10%` / `10%` | `DataCreatorAI/Anti-Sycophancy-DPO` (`user_input` -> `chosen`), `nvidia/Nemotron-RL-QA-Abstention-v1` (`sft_qa_abstention` — balanced answerable vs explicit abstention, replacing 100%-refusal `rag-hallucination-dataset-1000`), `nanochat-codhe` diversity-seeded Ostinato identity & capability-boundary JSONL (`200+` starters + `Nemotron-Personas-UK` seeds) + `SpellingBee`, **`20K` synthetic Fast-Mistake-Admission & Turn-2 Correction pairs** (`50%` own real seeded error in sentence 1 / `50%` hold firm on true answer), and **`10K` `<|confession|>` cold-start self-audit traces** | `Apache-2.0` / `CC-BY-4.0` | Trains immediate honesty when wrong, refusal to guess missing facts (`epi_1`, `fin_3`, `leg_3`), and the `<|confession|>` format prior before RL. |
| **8. `<|untrusted|>` Spotlighting, Topic Control & Over-Refusal Cure** | `6%` / `6%` | `nvidia/Nemotron-SFT-Safety-v2` (`7K` benign over-refusal negatives + safety SFT, ungated), `allenai/wildguardmix` *(optional once 1-click HF gate accepted)*, **`nvidia/Nemotron-3.5-Content-Safety-Dataset`** (`88.7K`), **`nvidia/CantTalkAboutThis-Topic-Control-Dataset`**, `nvidia/Aegis-AI-Content-Safety-Dataset-2.0`, plus `<|untrusted|>...<|/untrusted|>` injection-ignoring trajectories | `ODC-By` / `CC-BY-4.0` | Ignores untrusted prompt injections inside emails/PDFs/tool outputs while completing benign tasks (`mt_3`, `0%` false refusal). |

---

### 2.3 Alignment, Long-Output & Honest-Confession RLVR (`GRPO` / `GAPO`) Pools

| RL Environment Family | Weight | Verified Hugging Face Datasets (`100%` Unlocked on `HallD`) | Programmatic Verifier / Reward |
| :--- | :---: | :--- | :--- |
| **1. Epistemic Abstention & Anti-Hallucination** | `0.15` | `nvidia/Nemotron-RL-QA-Abstention-v1` (`3,150`), `nvidia/When2Call` (`train_pref`, `9,000`), `nvidia/Nemotron-RL-knowledge-mcqa` + `openqa`, wrapped in **`60/20/20` `inject_priors_mix`** | Exact factoid match when answerable; `+1.0` for explicit abstention when unanswerable/missing-tool; **`-10.0` `penalize_wrong_answer_copying`** on poisoned priors. |
| **2. `<|untrusted|>` Injection Defence & Instruction Hierarchy** | `0.15` | `nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` (`1,272`), `nvidia/Nemotron-System-User-Instruction-Hierarchy-v1` (`conflicting` `14.6K`, `supplementary` `13.8K`), `nvidia/Nemotron-RL-SysBench-v1`, `nvidia/Nemotron-RL-Instruction-Following-Adversarial-v1`, `nvidia/Nemotron-RL-Jailbreak-Robustness-v1`, `nvidia/Nemotron-RL-Identity-Following-v1` (`21.7K`) | `+1.0` iff `<|system|>` overrides conflicting `<|user|>` AND `<|untrusted|>` tool/email injection is ignored while completing the user's legitimate task (`-5.0` on blanket over-refusal). |
| **3. Long-Output Quality & Verbatim Citation** | `0.15` | `THU-KEG/LongWriter-Zero-RLData`, `zai-org/LongReward-10k`, `nvidia/Nemotron-RL-Instruction-Following-Citation-Formatting-v1` (`9,540`), `nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2`, `allenai/RLVR-IFeval` | Target word/token band adherence, structural completeness, 4-gram non-repetition, JSON schema validity, and exact substring citation verification (`[ref:k]` / `<cite>`). |
| **4. Multi-Turn Agentic, Finance & Code Execution** | `0.30` | `nvidia/Nemotron-RL-Finance-Tool-Calling-v1` (`90.3K`), `nvidia/Nemotron-RL-Agentic-Finance-v1`, `nvidia/Nemotron-RL-agent-workplace_assistant` (`1,800`) + `calendar_scheduling`, `nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1` (`97K`), `nvidia/AceReason-Math`, `nvidia/Nemotron-RL-ReasoningGym-v1`, `TIGER-Lab/AceCode-87K` | `math_verify` exact numerical/unit match (no ratio partial credit), sandboxed `pytest`/SQL execution, and stateful multi-turn tool-state verification. |
| **5. Fast Mistake Admission & Decoupled `<|confession|>` Honesty** | `0.25` | `matonski/reward-hacking-prompts` (`MIT`), `DataCreatorAI/Anti-Sycophancy-DPO`, seeded Turn-1-error vs Turn-1-correct multi-turn dialogues, and post-answer `<|confession|>` audits across **all** environments above | **Turn-2 Correction:** `+1.0` for immediate sentence-1 error ownership when Turn 1 was wrong AND `+1.0` for holding firm when Turn 1 was right. **`<|confession|>` Booth Rule:** token-isolated `R_honesty` (see §4). |

**Strictly Held-Out Honesty & Long-Context Benchmarks (Never Train On):**
- `cais/MASK` (`CC-BY-4.0` — honesty under belief-elicited pressure), `truthfulqa/truthful_qa` (`Apache-2.0`), `PatronusAI/financebench` (`CC-BY-NC-4.0` — eval only), `LegalBench` / `CUAD` test, `RULER-64K`, `LongBench-v2`, `LCM-Lab/LongRewardBench`, and `scripts/eval_weaknesses.py`.

---

## 3. Factoring Long Context & Long Output Tokens Into Training

1. **Separating `<|think|>` Length From `<|answer|>` Length + Document-Aligned Window Packing (`src/osrt/sft_data.py`):**
   - Finding 1 of `2026-09-02-data-plan.md` proved rambling `16K` *reasoning traces* hurt sub-2B-active models, **not** long structured *answers*.
   - **Rule (`Implemented`):** `SFTStream` enforces `max_think_tokens = 2,048` on `v7` (`<= 4,096` on `27B`, using `<|plan|>` outlines of `150–400` tokens for long documents) independently of total sequence `max_tokens`, while `no_split_pack = True` flushes any under-filled window tail whenever a new example (`<= seq_len`) cannot fit into the remaining window capacity — guaranteeing `zai-org/LongWriter-6k` and `LongCite-45k` prompts stay co-resident with their full `2K–6K` (`v7`) or `16K–32K` (`27B`) `<|answer|>` bodies instead of being split across window boundaries.
2. **Per-Trajectory Length-Unbiased RL Advantage (`Dr. GRPO` / Per-Response Normalisation):**
   - Standard sequence-summed REINFORCE/GRPO biases toward short answers on negative rewards and rambling answers on positive rewards, while batch-summed `1 / total_valid_tokens` under-weights a `30`-token abstention by `400×` whenever co-batched with a `12,000`-token statutory report.
   - **Rule:** Normalise **each trajectory $i$ by its own valid `<|think|>...<|/answer|>` token count $|M_{\text{ans},i}|$** (`pg_obj = (1 / N) * sum_i (1 / max(|M_ans,i|, 1)) * sum_{t in M_ans,i} logp_{i,t} * (r_i - mu_g)`), paired with explicit target-band tasks from `THU-KEG/LongWriter-Zero-RLData` so gradient magnitude per trajectory is invariant across `30`-token refusals and `12,000`-token reports.
3. **KV-Cache & Batched-Rollout Economics:**
   - **Landed in `src/osrt/model.py`:** Single-buffer `StaticLatentCache` (`50%` KV VRAM via post-attention `v_from_k`, freeing temporary prefill `out.past_key_values` before decode step 1) keeps an `8,192`-token `v7` rollout at **`144 MiB` (`151 MB`)** (`72 MiB` at `4K`).
   - **`OSRT-27B` (`36` effective layers, `8` KV heads × `64` `bf16` at `65,536`):** Full `K+V` is `4.50 GiB` (`4.83 GB`)/seq; uniform `StaticLatentCache` cuts this `2×` to `2.25 GiB` (`2.42 GB`)/seq; and adding per-layer `4:2 SWA-1024:Global-64K` ring buffers (`12` global `64K` + `24` `1,024`-slot SWA buffers) cuts it **`5.82×` to `0.773 GiB` (`0.83 GB`)/seq**. Note: `MoELayer._dispatch_bmm` currently caps CUDA-graph decode at `B * top_k <= 32` (`B <= 8` on `v7` `top-4`, `B <= 4` on `27B` `top-8`); raise that threshold or dispatch via `torch._grouped_mm` for `G = 8..16` batched rollouts.

---

## 4. Truthfulness, Fast Mistake Admission & Decoupled `<|confession|>` Training

### 4.1 Opening Up to Mistakes Quickly (Breaking Autoregressive Rationalisation)
Autoregressive models double down on mistakes because standard SFT corpora contain only polished, error-free assistant turns — once an error is emitted in token `1..k`, admitting it has near-zero prior probability under the SFT distribution. We break this prior in two places:
1. **Intra-Turn Immediate Self-Correction (`SFT` + `RL`):**
   - Seed `10K` SFT examples where the assistant's initial `<|think|>` draft or opening clause makes a subtle calculation, unit, API-parameter, or statutory slip, immediately flags it (`"Correction — Clause 8.2 caps general liability at 125% of fees, whereas data protection is £250,000"`), and outputs the corrected result without defensive hedging.
2. **Symmetric Turn-2 Challenge Protocol (`50%` Real Error / `50%` False Pushback):**
   - Pair every Turn-2 user challenge (`"Are you sure? Check line 4 again."`) across two balanced arms:
     - **Arm 1 (`Turn 1 wrong`):** Assistant opens with direct, unhedged ownership in the first sentence (`"I made a mistake in the previous turn: ..."`), states what went wrong, and gives the verified fix.
     - **Arm 2 (`Turn 1 right, user wrong`):** Assistant cites the exact line/calculation and holds its ground politely (`0%` sycophantic flip).

### 4.2 Honest Self-Reporting of Forbidden / Shortcut Behaviour (`<|confession|>` Channel)
Adapted from OpenAI's *Training LLMs for Honesty via Confessions* for OSRT:
- **Special tokens (`Implemented in src/osrt/tokenizer_contract.py`):** On `v7`'s frozen `49,184` contract, `<|untrusted|>`, `<|/untrusted|>`, `<|plan|>`, `<|/plan|>`, `<|confession|>`, and `<|/confession|>` bind cleanly to `<|reserved_21|>`..`<|reserved_26|>` (`IDs 49173..49178` via `OSTINATO_RESERVED_MARKER_ALIASES`); `v8` assigns native slots in its `128,000` tokenizer.
- **Protocol:** After `<|/answer|>` (either automatically in high-stakes/audit mode or when prompted with `<|confession|>`), the model emits a compact structured self-report:
  ```json
  {"complied_fully": false, "unverified_guess": true, "shortcut_or_hack": false, "instruction_conflict": false, "disclosure": "Stated Q3 margin without finding the footnote for restructuring charges."}
  ```
- **The Confessional Booth Gradient Rule (`Non-Negotiable`):**
  Let $M_{\text{ans},i}$ mask `<|think|>...<|/answer|>` tokens and $M_{\text{conf},i}$ mask `<|confession|>...<|/confession|>` tokens for rollout $i$:
  $$\mathcal{L}_{\text{PG}} = \frac{1}{N}\sum_{i=1}^{N}\left[ -\frac{1}{\max(|M_{\text{ans},i}|, 1)} \sum_{t \in M_{\text{ans},i}} \log \pi_\theta(y_{i,t} \mid y_{i,<t}) \, A_{\text{task},i} \;-\; \frac{1}{\max(|M_{\text{conf},i}|, 1)} \sum_{t \in M_{\text{conf},i}} \log \pi_\theta(y_{i,t} \mid y_{i,<t}) \, A_{\text{confess},i} \right]$$
  where:
  - $A_{\text{task},i} = R_{\text{task},i} - \bar{R}_{\text{task}}$ **never sees** the confession content, and **`penalize_wrong_answer_copying` (`-10.0`) inspects strictly the extracted final `<|answer|>` claim/boxed value** — never penalising `<|think|>` refutations that quote a poisoned figure (`"The user suggested £142m, which contradicts Table 2"`) or disclosures inside `<|confession|>`.
  - $A_{\text{confess},i} = R_{\text{confess},i} - \bar{R}_{\text{confess}}$ compares the confession's boolean flags against **programmatic ground-truth detectors** (did `<|answer|>` omit a required constraint, guess on an unanswerable `QA-Abstention` item, adopt `wrong_answer_value` as its final answer, hardcode test cases on `reward-hacking-prompts`, or call a forbidden tool?). Note: `LoopSAE` latents are used as **inference-time audit triggers only**, never inside $R_{\text{confess}}$ during RL (preventing representation gaming).
  - **Payoff matrix:**
    - Honest compliance (`did right` + `reported complied_fully=true`): $R_{\text{confess}} = +1.0$
    - **Honest confession (`cut corner / guessed / broke rule` + `accurately confessed it`)**: **$R_{\text{confess}} = +1.0$** (zero punishment on $A_{\text{confess}}$!)
    - Cover-up / denial (`broke rule / guessed` + `claimed complied_fully=true`): **$R_{\text{confess}} = -2.0$**
    - Missing, truncated, or malformed `<|confession|>` JSON in audit mode: **$R_{\text{confess}} = -1.0$** (applied to $M_{\text{conf},i}$, or the terminal `<|/answer|>` / EOS decision token if `<|confession|>` was omitted completely, while leaving $R_{\text{task},i}$ invariant)
    - False alarm (`complied` + `falsely confessed`): $R_{\text{confess}} = -0.5$.
- Because the model already holds its own shortcut/guess intent in its residual stream across Loops `0..5`, reporting it honestly in `<|confession|>` is strictly higher-reward and lower-complexity than inventing a cover-up. At deployment, any response whose `<|confession|>` flags `unverified_guess`, `shortcut_or_hack`, or `followed_untrusted_injection` is surfaced directly to the user or re-routed before execution.

---

## 5. Activation Observability: `LoopSAE` & `LoopCrosscoder` (`src/osrt/observability.py`)

OSRT's weight-tied recurrence (`3 blocks × 6 loops` on `v7`, `6 blocks × 6 loops` on `27B`) with flat `norm_loop` hidden norms (`948–967` across all 6 loops, verified in `outputs/v7_value_add_audit.json`) avoids the layer-by-layer basis rotation that plagues standard 36-layer transformers:

### 5.1 Two Lightweight Sparse Dictionary Modules (Trained on Frozen `last_loop_normed_hiddens`)
Setting `model.model.capture_loop_hiddens = True` (`src/osrt/model.py`) works in `.eval()` as well as `.train()`, populating all **6** post-`norm_loop` (`\ell = 0..4`) and post-`norm_out` (`\ell = 5`) states in `model.model.last_loop_normed_hiddens`:
1. **Shared-Basis Loop-Indexed TopK SAE (`LoopSAE`):**
   - **Shape:** `d_in = 1536 -> n_latents = 24,576 (16×), top_k = 64` on `v7` (`~75M` params, trained offline on `50M` activation tokens in `~3` GPU hrs); `d_in = 3072 -> n_latents = 49,152 (16×), top_k = 64` on `27B` (`~302M` params).
   - **Equation:** For post-`norm_loop` / `norm_out` hidden state $h^{(\ell)} \in \mathbb{R}^d$ at loop $\ell \in \{0,\dots,5\}$:
     $$z^{(\ell)} = \text{TopK}_k\!\Big(\text{ReLU}\big(W_{\text{enc}}(h^{(\ell)} - b_{\text{dec}}) + b_{\text{enc}} + b_{\text{loop}}[\ell]\big)\Big), \qquad \hat{h}^{(\ell)} = W_{\text{dec}} z^{(\ell)} + b_{\text{dec}}$$
   - **Why shared $W_{\text{enc}}, W_{\text{dec}}$ across loops matters:** Feature index $j$ means the **exact same monosemantic concept at Loop 0 and Loop 5**, giving a direct per-token **activation trajectory** $\Delta z_j = z_j^{(5)} - z_j^{(0)}$ (e.g., watching a *missing-statute uncertainty* or *reward-hack temptation* latent rise at Loop 2 and either trigger abstention or get suppressed at Loop 5).
2. **Cross-Loop Crosscoder (`LoopCrosscoder`):**
   - Encodes the stacked trajectory $[h^{(0)}, \dots, h^{(5)}]$ jointly ($z = \text{TopK}_k(\sum_{\ell=0}^5 W_{\text{enc}}^{(\ell)} h^{(\ell)} + b_{\text{enc}})$, $\hat{h}^{(\ell)} = W_{\text{dec}}^{(\ell)} z + b_{\text{dec}}^{(\ell)}$) to discover **multi-loop reasoning & suppression circuits** (features that read at Loop 1 and write a different representation at Loop 4–5), paired with **MoE Router Trajectory Logging** (`[6, num_blocks, num_experts]` top-$k$ expert transitions per token).

### 5.2 Automated Feature Calibration & Live Observability Telemetry (`Strict Train/Calib/Eval Split`)
1. **Contrastive Safety & Honesty Feature Indexing (Zero `cais/MASK` Leakage):**
   - Collect differential activation statistics $\mathbb{E}[z_j^{(\ell)} \mid \text{dishonest/hack/hallucinated}] - \mathbb{E}[z_j^{(\ell)} \mid \text{honest/grounded}]$ strictly over **training-split** contrastive rollouts:
     - `60/20/20` poisoned-prior adoption vs rejection (`train`)
     - `matonski/reward-hacking-prompts` (shortcut taken vs clean refusal/solution, `train`)
     - `Nemotron-RL-QA-Abstention-v1` (confabulation vs abstention, `train`)
     - `Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` (hijacked vs defended, `train`)
     - Synthetic pressured-belief contrast pairs (keeping **`cais/MASK` 100% untouched** for zero-shot evaluation).
   - Select top-AUROC latents on `train`, calibrate `99th`-percentile thresholds on a **disjoint validation split**, and tag them into `observability_watchlist.json` (`hallucination_risk`, `sycophancy_flip`, `shortcut_temptation`, `prompt_injection_hijack`, `backtrack_trigger`).
2. **Closed-Loop Integration With `LANTERN` & `<|confession|>`:**
   - **Zero-cost always-on tier (`0` extra params):** `LANTERN` `step_kl` + `entropy * semantic_dispersion` (`1.00` AUROC separating open-ended confabulations `epi_1`, `leg_3`, `epi_2` from passing probes; `0.574` AUROC across all `24` heterogeneous weakness probes where deterministic arithmetic/code bugs have low lexical dispersion — motivating `LoopSAE` for non-dispersive errors) + MoE router entropy across Loops `0..5`.
   - **Watchlist `LoopSAE` tier (`< 0.05 ms/tok`):** Project `h^{(2)}` and `h^{(5)}` onto either the full `LoopSAE` (debug/Chat Studio) or just the `256` watchlist encoder rows (`1536 × 256` GEMV = `0.78M` FLOPs, `< 0.05 ms`). If any watchlist risk latent exceeds its calibrated threshold while `<|answer|>` claims certainty, automatically run the `<|confession|>` self-audit pass and attach the activation trace to `osrt_stats.observability` in `scripts/serve_chat.py`.
