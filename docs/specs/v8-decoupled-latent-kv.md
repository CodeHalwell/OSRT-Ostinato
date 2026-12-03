# OSRT v8 Design Note — Decoupled Latent `c_kv` & Cross-Loop Cache Sharing

*Status: Documented for v8 pretraining (not built on v7 weights).*

## 1. Why v7's `c_kv` Needs a Custom Kernel at Decode
In OSRT v7 (`num_blocks=3`, `recursive_loops=6`, `kv_heads=4`, `head_dim=64`, `kv_dim=256`):
- Each token writes one compressed latent `c_t = kv_down(h_t) ∈ ℝ^256` per effective layer (18 cache slots total, 50% of standard K+V VRAM).
- At attention time:
  - `K_t = apply_rope(RMSNorm_k(c_t), pos=t)`
  - `V_t = v_from_k(c_t)`
- Because `RMSNorm_k` is nonlinear and `apply_rope(·, t)` depends on position `t`, `c_t` **must be stored un-normed and un-rotated** so `v_from_k` can commute past the attention softmax (`attn_v = (Σ_t p_t c_t) W_vk^T + b_vk`).
- That forces v7's `StaticLatentCache` decode to re-apply `RMSNorm_k` and `RoPE` across historical positions `0..cursor` on every decode token (solved on v7 via the fused Triton single-latent Flash-Decoding kernel in `src/osrt/triton_latent_attn.py`).

## 2. v8 Architecture Upgrade — Decoupled `c_nope` + Shared `k_rope`
Adopt DeepSeek-V2/V3's decoupled RoPE split while preserving OSRT's single-projection `v_from_k` simplicity:

```
h_t (dim=1536)
 ├── kv_down_nope(h_t) ──► RMSNorm_c ──► c_nope_t  (cached ONCE, post-norm, NO RoPE; e.g. 192–256 dims)
 └── k_rope_proj(h_t)  ──► RMSNorm_r ──► RoPE(t)   ──► k_rope_t  (cached ONCE, post-RoPE, shared 1×64 across heads)
```

### Attention Math (Zero Historical Recomputation in Plain PyTorch / FlashAttention)
1. **Queries**: split per head into `[q_nope (head_dim_nope), q_rope (64)]` (with `q_rope = apply_rope(RMSNorm_qr(q_rope_raw), t)`).
2. **Scores**:
   - Absorb the linear key map `W_k_nope` directly into `q_nope` at `S=1` (`q_eff = q_nope @ W_k_nope^T`, `O(1)`):
   - `score_t = (q_eff · c_nope_t + q_rope · k_rope_t) / sqrt(d_nope + d_rope)`
   - Notice: **neither `c_nope_t` nor `k_rope_t` is EVER re-normed or re-rotated after prefill/write!**
   - Standard FlashAttention / FlashDecoding (with `head_dim_qk = d_c + 64`, `head_dim_v = d_c`) runs directly on the cached `[c_nope, k_rope]` buffer with zero custom RoPE kernel!
3. **Values**:
   - `bar_c = Σ_t p_t c_nope_t` (returned directly by FlashAttention over `c_nope`)
   - `attn_v = v_from_k(bar_c)` — still applied ONCE at `S=1` (`O(1)`)!

### Memory Footprint Comparison (per token, per effective layer, `bf16`)
| Design | Stored per token | Bytes/tok/layer (`bf16`) | Bytes/tok/layer (`fp8`) | Historical `norm+RoPE` at decode |
| --- | --- | ---: | ---: | --- |
| Standard GQA `K+V` (`4 × 64 × 2`) | `K` + `V` | `1,024 B` | `512 B` | None |
| **v7 Single-Latent `c_kv`** (`256`) | `c_kv` | `512 B` (`2.0×`) | `256 B` (`4.0×`) | Required (fused in Triton) |
| **v8 Decoupled `c_nope(192) + k_rope(64)`** | `c_nope` + shared `k_rope` | **`512 B` (`2.0×`)** | **`320 B` (`3.2×`, fp8 `c_nope` + bf16 `k_rope`)** | **None (native FlashAttention)** |

## 3. Cross-Loop Cache Sharing (`last_loop_kv=True`, `6×` Further Reduction)
`StaticLatentCache` already implements `last_loop_kv=True` (1 cache slot per physical block = `3` slots instead of `3 × 6 = 18`).
- **Why not enabled on v7**: v7 pretrained all 18 effective layers with independent per-loop `c_kv` caches, so sharing across loops zero-shot degrades quality.
- **v8 training protocol**:
  - **Option A (Full sharing — `6×` smaller)**: train from step 0 with `last_loop_kv=True` (during prefill/training, loops `0..4` attend to loop `5`'s detached or prior-loop latent; or tie KV cache to loop `0` and let loops `1..5` refine queries only — similar to YOCO / CLA).
  - **Option B (Hybrid 2-slot sharing — `3×` smaller, safer for `256K` RULER)**:
    - Loop `0` (full `256K` global attention) keeps its own `3` physical slots.
    - Loops `1..4` (8K sliding window) share `3` ring-buffer slots (`8K` cap = negligible memory!).
    - Loop `5` (final global attention) reuses Loop `0`'s global cache OR keeps its own `3` slots.
    - Result: at `256K` context, global cache drops from `18` layers → `3–6` layers (`3×–6×` reduction), giving **`6×–12×` total KV compression in `bf16`** (`12×–24×` with `fp8` `c_nope`) while preserving full global retrieval capacity on loop `0` and loop `5`.

## 4. Verification Plan Before Committing to v8 Trunk
1. Run a 2B-token matched ladder arm (`OSRT_V7` baseline vs `v8_decoupled_nope192_rope64` vs `v8_decoupled + hybrid_loop_kv`) comparing:
   - FineWeb validation loss & `32K` RULER `s_niah` / `vt`
   - `B=1` and `B=32` H100/B200 decode `tok/s` at `2K`, `32K`, and `256K`
2. Gate promotion on ≤ `+0.005` val loss delta and ≥ `1.0×` RULER retrieval parity.
