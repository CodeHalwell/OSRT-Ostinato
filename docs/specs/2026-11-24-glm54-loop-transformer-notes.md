# GLM-5.4 Loop Transformer — Comparison & Candidate Follow-Ups for OSRT

**Date:** 2026-11-24
**Status:** Research & design note (candidates recorded for post-40k A/Bs and v8 / UK AIRR planning; nothing active in `src/osrt/` changed).
**Companions:** `docs/RESEARCH.md` §11, `docs/specs/2026-06-16-cross-loop-kv-reuse.md`, `src/osrt/model.py`, `src/osrt/presets.py`.

---

## 1. Source Summary

Z.ai's **GLM-5.4** technical blog (*"GLM-5.4: Toward Generalized Coding with Our First Loop Transformer"*, Nov 2026) adapts pretrained base models (`1B`, `4B`, `30B`, `750B`) into Loop Transformers by running 28 middle layers for `2` iterations during continued training (`+~10%` total compute).

No benchmark table was published for the `750B` flagship; the controlled evidence in the release is an **iso-parameter `30B` ablation** (evaluated after `200K` long-context SFT with thinking mode enabled):

| Benchmark | Unlooped 30B | Looped 30B (`2×` 28 layers, `+~10%` compute) | Absolute Gain | Avg Output Length |
| :--- | :---: | :---: | :---: | :---: |
| **AIME25** (Math) | 19.17% | **30.42%** | **+11.3%** | -2.0% |
| **GPQA-Diamond** (Science) | 47.58% | **56.26%** | **+8.7%** | **-11.7%** |
| **AA-LCR** (Long-Context) | 40.33% | **47.67%** | **+7.3%** | **-9.7%** |
| **MMLU-Pro** | 71.65% | **75.05%** | **+3.4%** | **-14.9%** |
| **IFBench** | 50.20% | **53.47%** | **+3.3%** | — |

Two empirical results matter directly for OSRT's thesis (and for UK AIRR / Innovate UK proposals):
1. **Scaling proof (`1B -> 4B -> 30B -> 750B`):** Recurrent weight-shared depth scales cleanly on top of sparse MoE + compressed/sparse attention.
2. **Implicit vs explicit reasoning (`-10%` to `-15%` CoT length):** Iterative loop passes absorb multi-hop reasoning steps that an unlooped model has to externalise into autoregressive CoT tokens (trading HBM-bound KV growth for L2-resident shared-weight compute).

---

## 2. Direct Mapping Against OSRT v7 (`src/osrt/`)

| Axis | GLM-5.4 | OSRT v7 (`OSRT_V7`) | Assessment |
| :--- | :--- | :--- | :--- |
| **Loop topology** | 28 middle layers × `2` passes (retrofitted post-pretrain) | `3` physical blocks × `6` passes = `18` effective layers from scratch (`presets.py:61-62`) | OSRT avoids dense-loop iso-FLOP lag by pairing `6×` loops with a loop-conditioned `28`-expert `top-4` router (`router_input = x + loop_emb`, `model.py:1000-1001`) + per-loop Quantile Balancing (`model.py:1049`). |
| **Residual stability across loops** | **Gated Progressive Updates**: per-token, per-iteration gates scaling candidate writes | Global inter-loop `RMSNorm` (`norm_loop`, `model.py:2313-2314`) + `SiTU-GLU` (`presets.py:85`) + scalar `softplus(moe_gate)` (`model.py:1565`); sub-blocks write at fixed weight `1.0` (`model.py:1888-1889`) | **Gap worth testing (§3.1):** OSRT lacks token-dependent per-loop step sizes. |
| **KV cache across loops** | **Hybrid KV Cache**: pass 2 reuses pass 1 distant KV + keeps independent local sliding window | `18` independent full-length MLA (`c_kv`, dim `512`) caches (`model.py:2121-2125, 2227-2235`) | **Gap worth testing before >8K context (§3.2):** `6×` loop KV multiplier is benign at `4K-8K` (`~144 MB` at `8K`) but dominates at `32K-128K`. |
| **Sparse attention indexing** | Pass 2 reuses pass 1 sparse-attention indices | Dense Flash/SDPA over compressed MLA latent | Not applicable unless block-sparse attention is introduced. |
| **Adaptive per-token loop count** | Listed as open future work | Intermediate loops `0..4` already trained with tied LM-head loss (`aux_loop_loss_weight=0.05`, `presets.py:97`) + `num_loops=K` (`model.py:2033-2050`) | **OSRT ahead:** intermediate loops are already standalone-predictive, enabling self-speculative loop drafting (`K=2` draft -> `K=6` verify). |

---

## 3. Four Actionable Follow-Ups Ranked by ROI

### 3.1 Per-Token, Per-Loop Gated Progressive Updates (Short Branch A/B on `osrt_step_40000.pt`)
In `RecursiveBlock.forward` (`src/osrt/model.py:1883-1890`), both sub-blocks currently write into `x` with unit weight on every loop:
```python
x = x + f_attn
x = x + self._moe(x, loop_idx, token_ids=token_ids)
```
Adding a lightweight per-(loop, sub-block) token gate $g_{\ell}(h) \in (0, 2)$ (e.g. `Linear(dim, 1)` or per-head gate on the pre-normed input `h`, `<60K` parameters across all `18` effective layers, initialised so $g_{\ell} = 1.0$ at step 0 for exact checkpoint compatibility) gives OSRT:
- **Continuous adaptive compute without graph breaks:** hard reasoning/code tokens take larger updates in early passes while easy tokens coast, inside a static `torch.compile(fullgraph=True)` and CUDA-graph decode shape.
- **Clean A/B slot:** test in a `1,000-3,000`-step midtrain/cooldown branch off `osrt_step_40000.pt` alongside or against Loop-DCA (Google Research DeepCrossAttention depth mixing across loop boundaries).

### 3.2 Hybrid Cross-Loop MLA KV Cache (Reconciling `2026-06-16-cross-loop-kv-reuse.md`)
Probe `P0` in `docs/specs/2026-06-16-cross-loop-kv-reuse.md` (§6) previously rejected **naive loop-0 full sharing** on two grounds:
1. `loop 0` is an encoding pass (`block 0` `rel-L2 ≈ 1.52`, anti-correlated with later loops), whereas adjacent-loop CKA contracts rapidly across later passes (`0.30, 0.17, 0.07, 0.05, 0.05`, converging by loops `4-5`).
2. Pure sharing overwrites local token-to-token refinement across passes.

GLM-5.4's **Hybrid KV Cache** directly addresses both failure modes:
- Retain full-sequence `c_kv` caches only through **Loops `0-1`** (`6` caches — preserving the distinct `loop 0 -> loop 1` transition `P0` measured).
- On **Loops `2-5`** (`12` effective layers, where `P0` showed CKA contraction `<= 0.07`), attend over **Loop `1`'s distant `c_kv[:, :t-W]` concatenated with each loop's own fresh local sliding-window `c_kv[:, t-W:t]`** (`W = 256` or `512`).
- **Payoff:** ~`2.5-3×` reduction in long-context (`32K-128K`) KV memory and decode attention HBM reads while preserving multi-loop local refinement. Re-run `P0`/`P1` with this hybrid `(loop-1 global + W=512 local)` variant before any long-context training phase.

### 3.3 Loop-Expansion Pretraining Curriculum (OSRT v8 / UK AIRR Compute Proposal)
GLM-5.4's `+11.3%` AIME25 / `+8.7%` GPQA-Diamond gain from just **`+10%` continued-training compute** suggests a strong v8 training-efficiency lever:
- Pretrain the bulk web/foundation token budget at **`2-3` loops** (`~2×` higher tokens/sec per GH200 GPU hour) with `loop_embeddings` sized for `6` loops.
- Unroll to **`6` loops** with identity-initialised progressive gates for the final `15-20%` math/code/reasoning midtrain + WSD cooldown.
- Framing for **UKRI AIRR (Gateway / Rapid Access)**: directly tests whether loop-expansion continued training matches full-depth `6`-loop from-scratch training at `~40-50%` lower pretraining FLOPs.

### 3.4 `<|think|>` Length Regularisation ("Marathon Thinking" Guardrail)
GLM-5.4 reports a specific post-training pathology on looped models: **over-long "marathon thinking" reflection loops** in `<|think|>` mode.
- Stage 3 (`FullSFTConfig`) trains no-think + tool calling (`14%`), so the current 40k evaluation checkpoint is unaffected.
- When `<|think|>` SFT or RL/GRPO (`docs/specs/2026-08-10-verification-reward-prereg.md`) is run on OSRT, include an explicit **token-budget / length penalty** and cap `<|think|>` span lengths in SFT curation from step 1.
