# Decoupling Factual Memory from Loop Compute: Vector-Embedded Knowledge & Conditional Memory Tables

**Date:** 2026-11-24
**Status:** Exploratory architecture & research note (recorded for post-v7 / v8 R&D; nothing active in `src/osrt/` changed).
**Companions:** `docs/RESEARCH.md` §12–13, `docs/specs/2026-11-24-inkling2-loop-transformer-notes.md`, `docs/specs/2026-08-11-v7-roadmap.md` §6.2–6.3.

---

## 1. Core Question

Can we take a vector-embedded database of web/domain knowledge and transfer or couple that knowledge directly into the weights (or forward pass) of a small Loop Transformer like OSRT (`~1.44B` total / `~278M` active), closing the closed-book factuality gap (`SimpleQA`) without scaling active FLOPs or GPU HBM?

---

## 2. Two Hard Constraints That Rule Out Naive Embedding-to-Weight Distillation

1. **The ~2–3.6 bits/parameter Shannon ceiling** (*Physics of Language Models 3.3*, Allen-Zhu & Li; Morris et al., 2025):
   - A neural network can store at most `~2–3.6 bits` of Kolmogorov-incompressible factual entropy per parameter, regardless of training objective (next-token CE, logit KD, or embedding alignment).
   - At `1.44B` total parameters, OSRT's entire weight tensor has a hard physical ceiling of **`~600 MB` of raw facts**. Even Thinking Machines' `26.4B` looped `Inkling 2 Mini` plateaus at `6.3–8.4%` on `SimpleQA Verified` across `1..5` loop passes (`docs/specs/2026-11-24-inkling2-loop-transformer-notes.md` §2). You cannot losslessly compress a multi-terabyte web index into `1.44B` static weights.
2. **Contrastive chunk embeddings discard exact entity entropy:**
   - Standard retrieval embeddings (`e.g. 1024-d` cosine vectors) are trained as routing addresses ("what topic is this chunk about?"), smoothing away exact numbers, dates, API signatures, and proper nouns (`Vec2Text` inversion degrades rapidly past `~32–64` tokens).
   - Distilling directly from standard chunk embeddings transfers semantic topic geometry, not exact factual recall.

---

## 3. Four Existing Paradigms & What Works

| Paradigm | Representative Work | Mechanism | Verdict for OSRT |
| :--- | :--- | :--- | :--- |
| **1. Latent-Embedding Pretraining** | Meta **Large Concept Models (LCM)** (2024) | Predict next sentence/chunk embedding in SONAR space instead of next token | Good high-level planning; loses exact token/code fidelity without token-level decoding. |
| **2. Dynamic Weight / KV Synthesis** | **Parametric RAG**, **Doc-to-LoRA**, Stanford **Cartridges** (2025) | Hypernetwork or fast offline distillation compiles a bounded corpus into a tiny on-the-fly LoRA or compressed KV "cartridge" (`~MBs`) swapped per task/repo | **Strong fit for bounded domains** (e.g. mounting a specific repo, codebase, or spec doc onto OSRT's frozen `HRA` rank-256 slots, `presets.py:77-80`); breaks via weight interference if thousands of domains are merged at once. |
| **3. Frozen Web Vector DB + Gated Cross-Attention** | DeepMind **RETRO** (`2T` tokens, `7.5B` model) | Keep the `2T`-token frozen vector DB on disk/NVMe; cross-attend to top-$K$ retrieved neighbor embeddings inside middle layers via zero-init gates | **Works at web scale:** `7.5B` RETRO matched `178B` Jurassic-1/GPT-3 (`25×` parameter leverage) because factual bits stay in cheap disk/RAM index rather than bottlenecking through `7.5B` weights. |
| **4. Zero-FLOP Sparse Vector Tables as Offloadable Weights** | Meta **Memory Layers at Scale** (`128B` PKM), ByteDance **UltraMem**, **DeepSeek Engram** (2026) | Attach a `10B–128B` Product-Key (`PKM`) or deterministic N-gram/hash embedding table (`O(1)` lookup, near-zero FLOPs) directly into the residual stream via a context-aware gate; offload table to host CPU DRAM | **Cleanest architectural fit alongside Loop + MoE:** decouples factual storage (host RAM) from active reasoning compute (GPU SRAM/HBM). |

---

## 4. Candidate R&D Directions to Pick Up Later on OSRT

Looping (`OSRT`, `Inkling 2`, `GLM-5.4`) decouples **serial reasoning FLOPs** from weight memory; conditional vector memory (`RETRO` / `Memory Layers` / `Engram` / `Cartridges`) decouples **factual bits** from active FLOPs. Three concrete ways to combine them on OSRT later:

### 4.1 Post-Training "Domain Cartridges" on OSRT's Built-In `HRA` Slots (Lowest Cost — Compatible with v7)
- OSRT v7 already reserves normalized-input rank-256 **Hyper-Residual Adapter (`HRA`)** hooks (`presets.py:77-80`, `model.py:1598-1604`) that are `use_hra=False` during pretraining/SFT.
- Following Stanford *Cartridges* / *Parametric RAG*, train a lightweight offline compressor (or hypernetwork over dense document embeddings) that maps a bounded corpus (a private codebase, API docs, or technical manual) into swap-in `HRA` weights or a tiny prefix `StaticKVCache` cartridge — zero RAG prompt bloat at decode time.

### 4.2 "RETRO-Loop": Gated Cross-Attention into a Local `mmap` Vector Index Across Recursive Passes (Medium Cost — Adapter Experiment on Frozen v7)
- Keep a frozen `mmap` vector/embedding index (e.g. Wikipedia + StackOverflow + docs, `~50–200 GB` on NVMe/host RAM) outside GPU HBM.
- On **Loop `0`** (encoding pass), use the pooled hidden state to asynchronously fetch top-$K$ (`K = 4–8`) vector entries over PCIe while **Loop `1`** runs on GPU (hiding retrieval latency behind loop compute!).
- Inject the retrieved vectors at **Loop `2`** via a zero-init rank-64 gated cross-attention / message gate (`(1 - tanh(W_f g)) * h + tanh(W_m g) * mem`, matching Inkling 2's zero-shock gate design), leaving **Loops `2–5`** (`12` effective layers) to reason over the retrieved facts internally.

### 4.3 Host-RAM `Engram` / Product-Key Memory Layer for OSRT v8 (Cleanest From-Scratch Scaling Axis)
- Add a deterministic N-gram hash (`DeepSeek Engram`) or Product-Key (`Meta Memory Layers`) lookup table (`8B–32B` fp8/int8 parameters pinned in host CPU DRAM, deterministic prefetch from `input_ids` before layer 0 so PCIe latency is `0 ms`) fused via a gated projection into Block 0 / Prelude.
- Frees the `3 × 6` looped MoE core from memorizing static entity associations so `100%` of GPU HBM and active FLOPs go to multi-step reasoning and code synthesis.
