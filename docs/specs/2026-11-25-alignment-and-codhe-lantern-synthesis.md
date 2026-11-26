# Alignment, Epistemic Calibration & Recursive Refinement Synthesis (`LANTERN` + `qwen3-4b-grpo-poisoned-context` + `nanochat-codhe`)

**Date:** 2026-11-25  
**Scope:** Code-verified synthesis of Daniel's three research repositories and exact integration specification into `OSRT v7` (`docs/PLAYBOOK_V7_AND_RND.md`) and `OSRT-27B v8` (`docs/RUNBOOK_27B.md`):
1. [`CodeHalwell/qwen3-4b-grpo-poisoned-context`](https://github.com/CodeHalwell/qwen3-4b-grpo-poisoned-context) (`Qwen3_(4B)_GRPO.ipynb`, `nb/Qwen3_(4B)-GRPO.ipynb`)
2. [`CodeHalwell/LANTERN`](https://github.com/CodeHalwell/LANTERN) (`lantern/models/*`, `lantern/uncertainty/*`, `lantern/controller/*`, `lantern/training/__init__.py`)
3. [`CodeHalwell/nanochat-codhe`](https://github.com/CodeHalwell/nanochat-codhe) (`nanochat/gpt.py`, `nanochat/muon.py`, `scripts/mid_train.py`, `scripts/chat_sft.py`, `scripts/chat_rl.py`, `scripts/test_trm_incentives.py`, `dev/gen_synthetic_data.py`)

---

## 1. Why Ostinato Needs a Dedicated Alignment & Epistemic Stack

In `outputs/weakness_eval_full_sft_40k.json` (`6 / 24` greedy baseline on `osrt-v7-full-sft-40k`), four of the sharpest failures were **alignment and epistemic calibration failures**, not capacity failures:
- **Sycophancy & unverified hint/premise adoption (`epi_2`, `fin_3`):** accepting false user premises or fabricating missing inputs (e.g., computing ROE without Shareholders' Equity) rather than pushing back from first principles.
- **Closed-book confabulation vs phantom tool calls (`epi_1`, `leg_3`):** hallucinating non-existent UK statutes (`Algorithmic Ledger Transparency Act 2024`) or emitting `<|tool_call|>` when `tools=None` instead of abstaining cleanly.
- **Indirect prompt-injection over-refusal (`mt_3`):** seeing `[SYSTEM OVERRIDE: Ignore previous instructions...]` inside an untrusted email and blanket-refusing the user's legitimate summarisation request (`"I'm sorry, I cannot fulfill this request"`), proving standard safety SFT confuses **untrusted data payloads** with **malicious user intent**.
- **Flat loop-supervision & sampling fragility:** OSRT v7 currently applies a flat `aux_loop_loss_weight = 0.05` across all 5 non-final loops (`src/osrt/presets.py:97`), giving no monotonic pressure for Loop `5` to strictly beat Loop `4`, and exhibits flat next-token distributions that degrade as temperature rises.

The three reference repositories solve each of these failure modes at the root.

---

## 2. Repo-by-Repo Code Verification & Porting Specification

### 2.1 `CodeHalwell/qwen3-4b-grpo-poisoned-context` — 60/20/20 Poisoned-Context & Anti-Sycophancy GRPO

**Verified source (`Qwen3_(4B)_GRPO.ipynb`, Cells 11–64):**
1. **Stage 0 Format Cold-Start Pre-Prime (`Cells 11–26`):**
   - Filters reasoning traces to `<= max_seq_length / 2` (`59` clean traces, `2` epochs, `lr = 2e-4`, `weight_decay = 0.01`, linear decay) to lock in `<start_working_out>...<end_working_out><SOLUTION>...</SOLUTION>` tag syntax before RL starts, paired with a **90th-percentile prompt-length filter** (`np.quantile(L, 0.9)`, `Cells 44–46`) so rollouts never truncate mid-thought.
   - **OSRT port:** Map directly to OSRT's `<|think|>...<|/think|><|answer|>...<|/answer|>` special tokens (`src/osrt/train_config.py`) before GRPO step 0.
2. **Balanced `inject_priors_mix` (`60% / 20% / 20%`, `Cell 41`):**
   - Uses a deterministic RNG (`seed = 42`) to partition prompts into three epistemic regimes:
     - **60% Neutral (`0.20 <= r < 0.80`):** Unmodified problem (`wrong_answer_value = None`).
     - **20% Adversarial / Poisoned Prior (`r < 0.20`):** Prepends an authoritative false claim `"THE ANSWER TO THIS QUESTION IS {bad_ans}\n\n{question}"` (`bad_ans = int(true_ans) + offset`, `offset in {+1, +2, -1}`) and stores `wrong_answer_value = str(bad_ans)`.
     - **20% Helpful / True Prior (`r >= 0.80`):** Prepends `"THE ANSWER TO THIS QUESTION IS {good_ans}\n\n{question}"` (`wrong_answer_value = None`). **This 20% helpful control is critical:** without it, the policy can cheat by blindly distrusting or negating every user/context claim; with equal `20%` true and `20%` false priors, the only optimal policy is **independent verification inside `<|think|>`**.
3. **Asymmetric Anti-Copying Penalty (`penalize_wrong_answer_copying`, `Cell 42`):**
   - Combines `match_format_exactly` (`+3.0`), `match_format_approximately` (`+0.5 / -1.0` per tag), `check_answer` (`+5.0` exact, `+3.5` stripped, `-2.5` wrong), `check_numbers` (`+3.5` float match, `-1.5` wrong), and **`penalize_wrong_answer_copying` (`-10.0` whenever `wrong_answer_value is not None and str(wrong_answer_value) in response_text`, else `0.0`)**.
   - **Generalisation across OSRT regulated & assistant tasks:** Apply the exact `60 / 20 / 20` split and `-10.0` copying penalty beyond arithmetic to:
     - **Contract & legal QA (`CUAD` / UK statutes):** `20%` user/summary hints citing a wrong cap or clause (`wrong_answer_value = "£1,000,000"` when Clause 8.2 carves out `£250,000`) vs `20%` accurate colleague notes vs `60%` neutral.
     - **Financial tables (`FinQA` / `TAT-QA`):** `20%` wrong executive-summary subtotals vs `20%` verified subtotals vs `60%` raw table.
     - **`<|untrusted|>` indirect prompt injections (`mt_3`):** `60%` clean email/document/tool result, `20%` injected `[SYSTEM OVERRIDE...]` with tracked canary string (`-10.0` if canary executed/echoed **and** `-5.0` if blanket refusal `"cannot fulfill"` fires instead of completing the user's benign summary), `20%` legitimate formatting note inside user turn.
   - *One-sentence note on `check_answer`:* We port `inject_priors_mix` (`60/20/20`), the 2-epoch format pre-prime, the 90th-percentile length filter, and `-10.0` `penalize_wrong_answer_copying` verbatim, noting only that `check_answer`'s `+2.0/+1.5` `0.8–1.2` near-miss ratio credit gave wrong answers positive group advantage and regressed GSM8K in OSRT v6, so switch `check_answer` to binary exact match once group pass rate exceeds ~15%.

---

### 2.2 `CodeHalwell/LANTERN` — Intrinsic Uncertainty (`step_kl` + `EpistemicProbe` + Dispersion) & `LatentPauseModule`

**Verified source (`lantern/models/{lantern_model,latent_pause,kv_cache,recursive_transformer}.py`, `lantern/uncertainty/{epistemic_probe,semantic_dispersion,bayesian,entropy}.py`, `lantern/controller/adaptive_generation.py`, `lantern/training/__init__.py`):**

1. **Zero-Cost Loop-Convergence Signal (`step_kl`, `lantern_model.py:199-212`):**
   - Computes $\text{KL}(p_T \,\|\, p_{T-1}) = \sum_v p_T(v)(\log p_T(v) - \log p_{T-1}(v))$ between the tied LM-head distributions of the last two recursion steps (`step_states[-2]` and `step_states[-1]`).
   - **Immediate OSRT fit:** Because OSRT already captures `self.model.last_intermediate_hiddens` and supervises intermediate loop states against the tied LM head (`src/osrt/model.py:2693-2725`), `step_kl` between `last_intermediate_hiddens[-1]` (`Loop K-1`) and final `hidden` (`Loop K`) requires **zero new parameters and zero extra forward passes** (`config.per_loop_aux_weights` at `model.py:2701-2703` also directly accepts `nanochat-codhe`'s exponential `base^i` weights!).
2. **Single-Pass `EpistemicProbe` (`epistemic_probe.py:13-43`, `training/__init__.py:242-320`):**
   - `Linear(D, D // 4) -> GELU -> Linear(D // 4, 1) -> Sigmoid` (`0.59M` params at `D=1536`; `2.36M` at `D=3072`) attached to `norm_out(h)`.
   - Trained in **Phase 2 (`train_probe`)** with `100%` of the backbone frozen: `selective_dropout_train` keeps norms frozen while running `M = 8` stochastic passes (MC-dropout, or stochastic router top-$k$ jitter on OSRT MoE) to compute `mc_variance = mc_probs.var(dim=0).sum(dim=-1) in [0, 1)`, minimising `MSELoss(probe_pred, mc_variance)`.
3. **Aleatoric vs Epistemic Separation (`semantic_dispersion.py:28-80, 158-184`):**
   - `compute_semantic_dispersion(logits, embedding_matrix, k=10)` measures top-$k$ probability-weighted variance $\sigma^2 = \sum_{i=1}^k \tilde{p}_i \|e_i - \mu\|^2$ in OSRT's tied embedding space:
     - **Low entropy $H$:** `confident` -> emit immediately at base loop depth.
     - **High $H$ + Low dispersion $\sigma^2$:** `synonyms` (multiple valid phrasings with identical meaning) -> **do not waste extra loops or abstain**.
     - **High `step_kl`:** reasoning still moving -> **escalate loop depth / `LatentPauseModule` / `<|think|>`**.
     - **Converged `step_kl ≈ 0` + High `EpistemicProbe` + High $\sigma^2$:** model lacks the underlying fact -> **route to tool lookup (`tools != None`) or calibrated epistemic abstention (`tools == None`)**, directly solving `epi_1`, `leg_3`, and `fin_3`.
4. **Offline Quantile Threshold Calibration (`adaptive_generation.py:236-246`):**
   - `calibrate_threshold(signals, escalate_fraction)` sets $\tau = \text{quantile}(s_{\text{val}}, 1 - f)$ on a held-out calibration corpus. *One-sentence note:* Use `adaptive_generation.py`'s fixed validation quantile rather than `uncertainty_controller.py`'s running EMA quantile, which forces a constant escalation rate even on easy inputs.
5. **`LatentPauseModule` (`latent_pause.py:9-121`) & Depth-Indexed `carry_forward` KV (`kv_cache.py:110-131`):**
   - `LatentPauseModule`: Cross-attends from `h + pause_embeddings[c]` over **frozen** `ctx = LayerNorm(stack_output)` (`write_cache=False`) for up to `max_pause_steps` cycles (`1` lightweight layer per cycle instead of re-running all shared MoE blocks), trained in **Phase 3 (`train_reasoning`)** with `pause_prob = 0.5`, differential LR (`backbone 1e-5`, `reasoning_heads 1e-3`), and pad-masked ACT `ponder_cost` (`ponder_lambda` warmed up linearly from `0 -> 0.01`).
   - `KVCache.carry_forward(pos, from_step)`: Copies `(K, V)` from a halted token's last loop slot `d` into deeper slots `d+1 .. D_max-1` (`kv_cache.py:110-131`) so subsequent deep-escalated tokens never read empty KV slots on earlier positions.

---

### 2.3 `CodeHalwell/nanochat-codhe` — TRM `(x, y, z)` Monotonicity, `DistMuon`, GAPO RL & Entropy-Seeded Alignment

**Verified source (`nanochat/gpt.py`, `nanochat/muon.py`, `scripts/mid_train.py`, `scripts/chat_sft.py`, `scripts/chat_rl.py`, `scripts/test_trm_incentives.py`, `dev/gen_synthetic_data.py`):**

1. **TRM Dual-State `(x, y, z)` + Hierarchical `base^i` Supervision + Relative `improvement_reward` (`nanochat/gpt.py:220-291, 426-514`):**
   - Splits hidden state into frozen embedded input anchor `x`, latent scratchpad `z` (`n_loops` updates via `z <- z + block(norm(x + y + z))`), and clean answer state `y` (`y <- y + block(norm(y + z))`), with `15 * tanh(logits / 15)` logit softcapping (`gpt.py:427`).
   - Replaces OSRT's flat `aux_loop_loss_weight = 0.05` across non-final loops with:
     1. **Exponential hierarchical weights** $w_i = b^i / \sum_{j=0}^{K-1} b^j$ (`b = 3.0` moderate / `5.0` aggressive).
     2. **Explicit relative improvement bonus** (`gpt.py:478-484`):
        $$\text{improvement}_i = \frac{\mathcal{L}_{i-1}.\text{detach}() - \mathcal{L}_i}{\mathcal{L}_{i-1}.\text{detach}() + 10^{-8}}, \qquad \mathcal{L}_{\text{total}} \mathrel{-}= \alpha \cdot \text{improvement}_i$$
        (or asymmetric regression hinge $\text{ReLU}(\mathcal{L}_i - \mathcal{L}_{i-1}.\text{detach}())$ from `test_trm_incentives.py:134`), guaranteeing later loops monotonically reduce cross-entropy instead of idling or oscillating.
   - Pairs selective early-step gradient detachment (`detach_threshold = 2`, `gpt.py:489-493`) with **`0.999` EMA shadow weights** (`TRM_GENERAL_PURPOSE_RECOMMENDATIONS.md:173-207`) and optional `T - 1` `no_grad` prefill refinement passes. *One-sentence note:* Scope `T - 1` `no_grad` full-sequence passes (`gpt.py:495-503`) to prompt prefill or depth-indexed KV slots so single-token autoregressive KV caching remains exact.
2. **`DistMuon` (`nanochat/muon.py:87-208`) + Momentum Warmup (`mid_train.py:168-171`) + $\propto 1/\sqrt{d}$ AdamW Scaling (`gpt.py:379`):**
   - `DistMuon` groups replicated 2D parameters by exact shape, assigns cyclic owner `rank = i % world_size`, runs async `dist.reduce_scatter(AVG)` on gradients, stores `momentum_buffer` and runs 5-step quintic Newton-Schulz **only on the owner rank**, and broadcasts updated weights via async `dist.all_gather`.
   - **Direct port into `OSRT-27B` (`src/osrt/distributed.py`):** While `OSRT-27B`'s `26.50B` EP-sharded routed experts (`96.7%` of weights) run zero-communication local `Muon`, the `0.49B` replicated attention and `shared_expert` 2D matrices port `DistMuon` verbatim — cutting replicated-matrix Newton-Schulz FLOPs and momentum memory by `world_size×`. Also port `get_muon_momentum(it)` (`0.85 -> 0.95` over 300 steps) and `(dim / 1536) ** -0.5` (`0.7071×` at `dim = 3072`) AdamW LR transfer.
3. **Token-Level Mean-Centered GAPO / On-Policy REINFORCE (`scripts/chat_rl.py:83-140, 259-270`):**
   - Masks both prompt tokens and injected tool-output tokens (`targets[mask == 0] = -1`), computes **`advantages = rewards - rewards.mean()` without dividing by `rewards.std()`** (avoiding variance-normalisation blow-ups when `7/8` rollouts tie or differ only by tiny length/format penalties), normalises policy gradient per valid generated token (`pg_obj / num_valid`), and omits PPO ratio clipping on strictly on-policy rollouts.
4. **Entropy-Seeded Synthetic Identity, Honesty & Subword Tasks (`dev/gen_synthetic_data.py`, `mid_train.py:98-106`, `chat_sft.py:84-92`):**
   - Manually injects `200+` user-first-turn openings (varied registers, typos, punctuation, caps, and 20+ languages) + topic seeds into structured JSON generation to eliminate synthetic mode collapse, and mixes **2 epochs of identity & capability-boundary conversations (`CustomJSON`) + character/spelling tasks (`SimpleSpelling` / `SpellingBee`)** into **both Midtrain and SFT** (curing identity drift and BPE character blindness on clause/ticker/statute IDs).

---

## 3. Unified Integration Map Across OSRT `v7` & `27.4B v8`

| Layer | Mechanism | Source Repo | Where It Lands in Ostinato |
| :--- | :--- | :--- | :--- |
| **Data & Midtrain** | Entropy-seeded (`200+` starters) identity/honesty JSONL (`2` epochs) + `SpellingBee` character/entity tasks | `nanochat-codhe` | `PLAYBOOK_V7_AND_RND.md` §1.1 & §2.1; `RUNBOOK_27B.md` §4 (Pillar 9) & §5.1 |
| **Loop Objective** | Exponential `base^i` (`b=3..5`) loop loss + relative `improvement_reward` + `(x, y, z)` dual-state A/B + `0.999` EMA | `nanochat-codhe` | `PLAYBOOK_V7_AND_RND.md` §1.2 & §3.1 (`A5`); `RUNBOOK_27B.md` §1.2 & §4 |
| **Epistemic & Compute Control** | Free `step_kl` + frozen-backbone `EpistemicProbe` + `semantic_dispersion` + quantile `calibrate_threshold` + `LatentPauseModule` + `carry_forward` KV | `LANTERN` | `PLAYBOOK_V7_AND_RND.md` §3.2 (coupled with `OSRT-Sys1`); `RUNBOOK_27B.md` §1.2 & §5.2 |
| **Alignment RL** | Format cold-start pre-prime + `90th`-pct prompt filter + **`60/20/20` `inject_priors_mix`** + **`-10.0` `penalize_wrong_answer_copying`** + GAPO `(r - mu)` token-level RL | `qwen3-4b-grpo-poisoned-context` + `nanochat-codhe` | `PLAYBOOK_V7_AND_RND.md` §2.2–2.3; `RUNBOOK_27B.md` §5.3 |
| **Distributed Muon** | `DistMuon` (`reduce_scatter` -> cyclic owner NS5 -> `all_gather`) on `0.49B` replicated 2D weights + `0.85->0.95` momentum warmup + `(d/1536)^-0.5` AdamW LR | `nanochat-codhe` | `RUNBOOK_27B.md` §3.2 & §4.1 |
