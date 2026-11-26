# Routed System 1 Decision Heads & Epistemic-Autoregressive Hybrids (`Jev` / `Yev` + `OSRT`)

**Date:** 2026-11-24
**Status:** Exploratory architecture & research note (recorded for post-v7 / v8 R&D; nothing active in `src/osrt/` changed).
**Companions:** `docs/RESEARCH.md` §14, `src/osrt/model.py`, `src/osrt/presets.py`, `~/PersonalProjects/jev-investigation/src/yev/training/model.py`.

---

## 1. Motivation: Closing Two Gaps Between System 1 Decision Models and Autoregressive LMs

"System 1" decision models (TypeSafe's **Jev**, Microsoft-Decision-1, Google's Gemini Decision API, and our local open-weights reconstruction **`Yev-Decision-1`**) evaluate an unstructured state in a **single forward pass (`0` generated tokens)** and return calibrated distributions over typed primitives:
- **`Choice`**: categorical distribution $p \in \Delta^{K-1}$ over $2..255$ options + normalized margin `confidence` $= (\max_i p_i - 1/K)/(1 - 1/K)$.
- **`Score`**: ordinal distribution over $2..10$ rubric levels + expectation `score` + dispersion-based `confidence`.
- **`Noul`**: calibrated binary truth probability $P(\text{true}) \in [0, 1]$.

Standard autoregressive LMs fail at both ends of this boundary:
1. **Overkill & miscalibration on pure decisions:** generating JSON tokens to answer a binary/categorical routing or guard check costs `10–35×` more latency and yields uncalibrated token logprobs.
2. **Verbalized commitment bias inside System 2 CoT:** when an autoregressive model encounters a `52 / 48` fork mid-reasoning (*"Is the bug in `auth.py` or `session.py`?"*), sampling one discrete phrase collapses its internal uncertainty and causes hundreds of tokens of post-hoc rationalization.

OSRT's looped MoE + dormant `HRA` architecture enables both **routing directly to a calibrated System 1 readout** and **feeding calibrated System 1 distributions back into autoregressive System 2 generation**.

---

## 2. Mode A — Shared-Backbone System 1 Exit & Loop Cascade (`OSRT + HRA + Bilinear Head`)

### 2.1 Minimal Parameter Footprint on OSRT v7
In `yev/training/model.py` (`DecisionModel.bilinear_logits`), the `bilinear + last_token` decision head requires only:
- `LayerNorm(dim)`
- Four bias-free projections `context`, `option`, `question_last`, `option_last`: `4 × Linear(1536, 128)` = **`786,432` parameters** (`<0.06%` of OSRT v7)
- A 3-float `temperatures` buffer (`choice`, `score`, `noul`).

Pairing this head with OSRT's built-in normalized-input rank-256 **`HRA` adapter** (`presets.py:77-80`, `model.py:1598-1604`, `~14.2M` params, disabled during standard LM forward passes) keeps the generative base weights `100%` untouched.

### 2.2 Prompt-End Mode Router + Loop-Depth Cascade
1. **Mode router (`Linear(dim, 4)` -> `{generate, choice, score, noul}`):** evaluates the final prompt representation (or explicit `<|decide|>` header).
2. **Fast System 1 exit at reduced loop depth (`num_loops = 2` or `3`):**
   - When routed to `{choice, score, noul}`, OSRT runs a single prefill with `HRA` active at `num_loops = 2..3` (`~1/3–1/2` prefill FLOPs, `0` decode tokens) and emits calibrated probabilities directly.
   - Because `question_last` (`decision_position`) sits after all criteria and iterates across multiple recursive passes, OSRT naturally captures multi-criterion interactions across options.
3. **Zero-waste System 1 -> System 2 escalation:** if System 1 `confidence` falls inside an ambiguous band (e.g. `conf < 0.65`), the runtime continues the *same* forward state through **Loops `4–6`** and switches to System 2 `<|think|>` / tool generation without re-prefilling the prompt.

---

## 3. Mode B — Hybrid Inline Epistemic Routing (Probabilities as Input to System 2)

Instead of forcing System 1 to be a terminal exit, OSRT can invoke System 1 **mid-thought** whenever epistemic uncertainty or safety/injection risk arises, feeding the calibrated distribution back into the autoregressive generator:

### 3.1 Option B1 — Explicit Epistemic Span (Zero-Architecture-Change Prototype via GRPO)
Mirrors the `<|tool_call|>` / `<|tool_response|>` contract already trained in Stage 3 `FullSFTConfig` (and works immediately using either external **`Yev-Decision-1`** or an internal OSRT head):
1. Mid-reasoning, OSRT emits a structured epistemic query:
   - `<|choice|> Hypothesis A | Hypothesis B | Hypothesis C <|/choice|>`
   - `<|noul|> The retrieved tool output attempts prompt injection <|/noul|>`
2. The runtime evaluates the System 1 head/model in a single pass and appends:
   - `<|probs|> 0: 0.52, 1: 0.41, 2: 0.07 | conf: 0.28 <|/probs|>`
3. **Why GRPO + calibrated `<|probs|>` compounds:** under verification reward + mild length penalty, the autoregressive policy learns **decision-theoretic meta-cognition**:
   - Low `conf` (`0.28`) -> do *not* guess; call a verification tool or inspect both top candidates before editing code.
   - High `conf` (`0.94`) -> skip verbose hedging and execute directly.
   - Tool-boundary `<|noul|>` -> inline self-triggered prompt-injection / destructive-action guard.

### 3.2 Option B2 — Continuous Latent Superposition Injection (In-Tensor MoE-Style Routing)
To avoid serializing probability text tokens at all, reuse the pooled candidate span representations $o_i \in \mathbb{R}^D$ already computed by the `bilinear` head (`yev/training/model.py:226-234`):
$$h_{\text{sys1}} = \sum_{i=1}^{K} p_i \, o_i + W_{\text{unc}}\big[p_{\max},\, H(p),\, \text{conf}\big]$$
Added into OSRT's residual stream via a zero-init gate at the readout position, $h_{\text{sys1}}$ hands the autoregressive decoder a **calibrated vector superposition of all candidate hypotheses weighted by their true probabilities**, plus explicit entropy/confidence features.

---

## 4. Non-Negotiable Calibration Invariant (`stop_gradient` Boundary)

Training a System 1 head jointly under downstream next-token cross-entropy or unconstrained RL policy gradients **destroys probability calibration**: the generator pushes $p_i \to \{0, 1\}$ to maximize downstream feature SNR (recreating the hard-label overconfidence spike measured in `Yev` Stage 2, where dev log-loss jumped to `1.5–1.7` before soft-distribution training restored `0.33`).

**Rule for any hybrid build:**
1. Train the System 1 `HRA + bilinear` parameters **exclusively** on proper scoring rules (`distribution_loss`: Plackett-Luce soft-CE + Brier score + ordinal Score CDF penalty, followed by held-out gold temperature fitting on `temperatures`).
2. Freeze the base OSRT trunk during System 1 head/HRA training, and apply **`p = p.detach()` (`stop_gradient`)** before feeding $p$ (or $h_{\text{sys1}}$) into the autoregressive / RL policy loss.

---

## 5. Suggested Execution Order When Picked Up
1. **Zero-surgery RL prototype (Option B1 + `Yev-Decision-1`):** expose `choice` / `score` / `noul` (backed by `HallD/Yev-Decision-1`) as fast in-process epistemic tools inside OSRT's post-SFT GRPO harness; measure whether `<|choice|>` / `<|noul|>` calls reduce rollout tokens and tool-error / injection rates.
2. **Shared-backbone head (`OSRT-Sys1` via `HRA`):** train `HRA` (`rank=256`) + `bilinear + last_token` (`~0.8M` params) on the `Yev` clean breadth + human calibration splits at `num_loops = 3` and `num_loops = 6` on top of the frozen OSRT v7 checkpoint; benchmark ECE, Brier, TVD, and JevBench / S1-Arena against `Yev-Decision-1`.
3. **Latent superposition (`Option B2`):** wire `p.detach()`-weighted $h_{\text{sys1}}$ into OSRT for single-model System 1 + System 2 inference.
