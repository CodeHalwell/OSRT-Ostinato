# OSRT Next-Generation Training & Post-Training Pipeline

Authoritative start-to-end blueprint for future OSRT generations (v7.1 → v8 / 27B), grounded in the OSRT-Ostinato v7 codebase, overnight v7 post-training / live-`pi` findings, and Daniel's TwoFour RedTeam 4B post-training lessons.

---

## 1. End-to-End Stage Order (Knowledge First, Tool Use Last)

Every stage below is ordered strictly from broadest parametric knowledge to sharpest interactive agent discipline. **Never run knowledge SFT or knowledge KD after tool SFT or RLVR**: both TwoFour RedTeam 4B (course SFT broke multi-step tool use twice: `12/12` then `20/24` held-out episodes failed the protocol) and OSRT v7 (`kd-chat-v2`, initialised from `long_rag_refresh`, lifted MMLU to `27.28%` vs `v4b_wiseft` `25.45%` while collapsing IFEval strict from `43.44%/55.04%` on `long_rag_refresh` down to `31.98%/43.76%`, vs `54.16%/65.35%` on `v4b_wiseft`) independently proved that post-hoc knowledge SFT/KD overwrites instruction and tool-protocol compliance.

| Stage | Purpose | Entrypoint / Config | Key Invariants | Promotion Gate |
| :--- | :--- | :--- | :--- | :--- |
| **0. Tokenizer & Contract** | Frozen vocab + single-token structural markers | `scripts/train_tokenizer.py`, `src/osrt/tokenizer_contract.py` | Validate `validate_tokenizer_contract`; bake `<|system|>`, `<|tool_call|>`, `<|tool_result|>`, `<|untrusted|>`, `<|end_turn|>` from step 0; split digits for arithmetic (v8) | Zero contract errors; `tok.chat_template == CHAT_TEMPLATE` |
| **1. Trunk Pretrain** | Base world knowledge + recursive depth health | `python -m osrt.train_main --config pretrain` | `>= 1.0x` Chinchilla physical tokens; hierarchical exponential `aux_loop_loss` + `loop_improvement_loss_weight` + `loop_dropout_prob` | Monotonic per-loop CE $\mathcal{L}_0 > \dots > \mathcal{L}_{K-1}$; WSD cooldown soup |
| **2. Midtrain + Cooldown** | Domain broadening (code, maths, legal, finance, tables) + native `8K` | `python -m osrt.train_main --config midtrain_v5` | Cap single-doc length (`<= 8,192`); WSD linear cooldown + uniform checkpoint soup (`scripts/soup.py`) | Held-out FineWeb-Edu + domain holdout drop; soup beats singles |
| **3. Long-Context Extension** | Native `32K -> 128K/256K` YaRN + middle-loop windowing | `python -m osrt.train_main --config long_ctx_32k` / `128k` / `256k` | Persist full `config` (including `rope_scaling` & `loop_sliding_window`) inside every checkpoint | `scripts/eval_long_context.py` RULER across `4K..64K+` |
| **4. Knowledge KD (Optional)** | Close parametric STEM/world-knowledge gaps **before** agent alignment | `scripts/train_kd_chat.py` | Strictly **before** general SFT / STaR / RLVR; exact-vocab teacher + frozen-base replay | MMLU / ARC / SciQ gain without FineWeb-Edu collapse |
| **5. Full General, Code & IF SFT** | Instruction following, chat, code, long output, epistemic abstention | `python -m osrt.train_main --config full_sft_v2` (or HRA probe `scripts/run_sft.py`) | Role-safe `encode_chat_messages`; `assistant_labels` stop-before masking; `no_split_pack=True` for long outputs | `lm_eval_trunk.py` (IFEval, HumanEval, GSM8K) + `eval_weaknesses.py` |
| **6. Harness Baseline Gate** | Measure raw agent protocol on real tool sandboxes | `scripts/eval_agent_harness.py` (40 tasks × 5 buckets) | Greedy `temperature=0.0`; `--strict-tool-names` OFF; provenance stamped | Record baseline per-bucket pass rates + protocol violations |
| **7. Scripted-Seed + STaR Agent SFT** | Build multi-step tool discipline, restraint, synthesis, and error recovery | `scripts/train_star_agent.py` (+ `scripts/curate_local_agent_traces.py --schema pi`) | Train-as-you-serve contract; **one record per assistant action**; split by family **before** upsampling; measure mix by **response tokens**; `20-30%` frozen-base replay + WiSE-FT soup | Strictly beats Stage 6 on held-out 40-task harness with `<= 1 pp` regression on IFEval / HumanEval |
| **8. Short Multi-Turn RLVR Polish** | Sharpen multi-step verification, maths, code, IF, and DOUBT anti-sycophancy | `scripts/train_grpo.py --gdpo --dynamic-sampling` | Stability floor `kl_coeff=0.008`, cosine `lr=5e-7 -> 5e-8`, `--run-id` isolation, `--max-kl` circuit-breaker, show tests in prompt, WiSE-FT soup (`scripts/soup.py`) | Paired bootstrap win (`scripts/eval_paired_bootstrap.py`) across harness + `lm-eval` + `eval_weaknesses.py` |
| **9. Final QAT-KD & Quant Export** | `Q4` / `NVFP4` / `Q2` deployment with recursive loop-trajectory alignment | `scripts/train_qat.py` -> `scripts/export_quant.py` | Calibrate **last** on final agent + general mix; `--run-id` & base-SHA guard; evaluate at matched complete deployed bytes | `scripts/eval_quant_bundles.py` + 40-task harness at `Q4` matches `bf16` within tolerance |

---

## 2. Contract 1: Train-as-You-Serve Multi-Turn Tool Format

Live `pi` testing on `osrt_soup_v4b_wiseft.pt` exposed a real train/serve contract split across `chat_format.py`, `rl_harness.py`, `curate_local_agent_traces.py`, `sft_data.py`, and `serving.py`. The unified contract is now explicit in `src/osrt/chat_format.py`:

### 2.1 Canonical Rendered Sequence
For multi-turn agent episodes (`render_agent_chat` / `encode_agent_chat` in `src/osrt/chat_format.py`):
```text
<|system|>{system_prompt}
Available tools:
[{"name": "read", ...}, {"name": "bash", ...}, {"name": "edit", ...}, {"name": "write", ...}]

When calling a tool, emit <|tool_call|>{"name": "<tool_name>", "arguments": {...}}<|/tool_call|>.<|user|>{user_prompt}<|assistant|><|think|>{reasoning}<|/think|><|tool_call|>{"name": "read", "arguments": {"path": "pyproject.toml"}}<|/tool_call|><|tool_result|>{tool_output}<|/tool_result|><|assistant|>{final_answer}<|end_turn|>
```

Key contract rules:
1. **No `<|end_turn|>` after tool-call turns (`omit_tool_call_end_turn=True`):** Both `src/osrt/serving.py` (`stop_on_tool_call=bool(tools)`) and `src/osrt/rl_harness.py` stop decoding immediately on `<|/tool_call|>` and inject `<|tool_result|>...<|/tool_result|><|assistant|>` directly. `render_agent_chat` / `encode_agent_chat` train the exact same boundary. Default `render_chat(...)` remains unchanged (`omit_tool_call_end_turn=False`) so `tok.chat_template == CHAT_TEMPLATE` stays byte-identical on the shipped v7 tokenizer.
2. **Role-safe marker whitelists (`encode_chat_messages` / `encode_agent_chat`):**
   - `<|system|>` uses `_SYSTEM_CONTENT_RE`: trusted instructions mentioning `<|tool_call|>`, `<|think|>`, `<|answer|>`, `<|untrusted|>`, `<|plan|>`, `<|confession|>` encode as single special token IDs — fixing a real SFT-vs-RLVR/serving mismatch where `encode_chat_messages` previously BPE-split `<|tool_call|>` into 7 subwords inside `<|system|>`.
   - `user` and `tool` bodies use `_USER_CONTENT_RE`: structural turn/EOS strings (`<|assistant|>`, `<|end_turn|>`, `<|tool_result|>`, `<|end_of_text|>`) inside workspace files or tool outputs stay ordinary text tokens and can never spoof turn boundaries or turn on SFT loss.
3. **`<|untrusted|>` policy:** `serving.py` and `tests/test_mlx_engine.py` render plain `<|tool_result|>{output}<|/tool_result|>` by default (`wrap_tool_untrusted=False`), whereas `rl_harness.py` wraps observations in `<|untrusted|>...<|/untrusted|>` (`wrap_tool_untrusted=True`). Pick ONE setting per generation across STaR SFT, RLVR, and serving (default `wrap_tool_untrusted=False` for `pi` parity on v7.1; promote `<|untrusted|>` to a first-class named token in v8 and enable it in all three simultaneously).
4. **Tool-result & boundary loss masking (`src/osrt/sft_data.py`):** `assistant_labels(..., stop_before_ids={TOOL_RESULT, USER, SYSTEM, EOS})` turns off `in_assistant` **before** labelling `<|tool_result|>` or EOS. Without this, omitting `<|end_turn|>` after `<|/tool_call|>` caused `SFTStream` to compute SFT cross-entropy loss on `<|tool_result|>` observations.
5. **Reasoning preserved on tool-call turns (`src/osrt/sft_data.py`):** `_as_messages` now preserves `reasoning_content` as `<|think|>...<|/think|>` even when an assistant tool-call turn has `content=None` or `content=""`.

---

## 3. Contract 2: Scripted Seeds + STaR Expert Iteration Before RLVR

Single-turn RLVR cannot build multi-step harness behaviour from a 0% pass rate (confirmed on both TwoFour RedTeam 4B and OSRT v7 live `pi`, where `osrt_soup_v4b_wiseft.pt` hallucinated `start_task` on `"Hello"`, looped `read` on Turn 2, spun indefinitely on `Tool not found`, and got distracted by 37.6K tail context).

`scripts/train_star_agent.py` implements the clean Stage 7 recipe:
1. **Scripted seeds for 0%-pass buckets (`ScriptedSeedBank`):** Seeds `restraint` (greetings including noisy system context, conceptual questions, ambiguous asks -> 0 tool calls), `single_read_synth` (single `read` -> immediate answer, 0 repeat reads), `multi_step_code` (`read -> edit/write -> bash pytest -> summary`), and `error_recovery` (`ENOENT`, failing test, invalid edit -> bounded recovery or clean report).
2. **Rejection-sampled STaR trajectories (`TrajectoryValidator`):** Filters candidate JSONL episodes (from `scripts/curate_local_agent_traces.py --schema pi` or passing `eval_agent_harness.py` episodes), rejecting unverified runs, undeclared tool names, malformed JSON args, consecutive identical repeat loops, and unclosed tool tails.
3. **One record per assistant action (`--record-mode per_action`, default):** Expands each verified $T$-turn trajectory into $T$ prefix->action rows so every turn keeps its reasoning trace in context and supervises strictly the single target assistant action (matching TwoFour's `Agent SFT needs one record per action`).
4. **Split strictly before upsampling (`StarDatasetBuilder` + `split_records_by_group`):** Splits trajectories by `family_id` / `conversation_id` into disjoint train/val sets **before** upsampling or per-action expansion, asserting `train_families.isdisjoint(val_families)` (prevents the 71.7% eval leakage observed in TwoFour when upsampling ran before splitting).
5. **Measure and balance by response tokens (`compute_encoded_mix_report`):** Logs `rows`, `total_tokens`, `response_tokens`, and their exact shares per bucket so short `restraint` replies are not drowned out by 10× longer multi-step traces.
6. **Frozen-base replay + WiSE-FT:** Keeps `20-30%` general/IF/code/abstention replay (`--replay-ratio 0.25`) by supervised response tokens, plus optional post-run WiSE-FT blending (`--wiseft-alpha 0.5`) to preserve base capabilities.

Example launch:
```bash
PYTHONPATH=src .venv/bin/python scripts/train_star_agent.py \
    --ckpt checkpoints/rlvr_v4b/osrt_soup_v4b_wiseft.pt \
    --trajectories-jsonl outputs/sft_packs/local_agent_traces_pi.jsonl \
    --replay-jsonl outputs/sft_packs/general_replay.jsonl \
    --out-dir checkpoints/star_agent_v1 \
    --run-id star-v1 --record-mode per_action \
    --steps 200 --lr 5e-6 --replay-ratio 0.25 --wiseft-alpha 0.6
```

---

## 4. Contract 3: Stable Multi-Turn RLVR (`scripts/train_grpo.py`)

Empirical OSRT v7 evidence:
- `rlvr-v4` collapsed at step `1,260` under Dual-Span GSPO + Clip-Higher with `kl_coeff=0.002` and un-decayed `lr=1.5e-6`.
- `rlvr-v4b` stabilised immediately with `kl_coeff=0.008` + cosine `lr=5e-7 -> 5e-8`, lifting IFEval to `56.6%` before WiSE-FT souping (`0.20 v3 + 0.30 v4_1000 + 0.50 v4b_final`) recovered HumanEval from `23.78% -> 28.05%` alongside IFEval `54.16%/65.35%`, GSM8K `18.57%/20.47%`, and RULER 64K `0.467`.

Recommended production RLVR defaults (refining the earlier TwoFour rule):
- **KL is a stability floor, LR controls drift:** Hold `kl_coeff` at `0.008` (never `<= 0.002` under GSPO + Clip-Higher, and never raise `kl_coeff` mid-run). Control policy drift with cosine LR (`--lr 5e-7 --min-lr-ratio 0.10`).
- **Always enable GDPO + dynamic sampling:** `--gdpo --dynamic-sampling` gates updates strictly on within-group correctness variance so 0%-pass or 100%-pass groups never get reinforced for formatting alone.
- **Show executable tests in the prompt:** Coding prompts must specify the exact contract/assertions so within-group variance is non-zero.
- **Run-ID isolation & circuit-breakers:** Always pass `--run-id <unique-id>` and `--max-kl 0.25 --max-kl-patience 5`. `train_grpo.py` now:
  - isolates checkpoint prefixes as `osrt_rlvr_<run-id>_step_N.pt` and saves `run_id`, `base_ckpt_sha256_head`, and `rlvr_args` inside every checkpoint;
  - refuses cross-run or cross-base resumes (preventing silent `ref_model` mismatch);
  - persists `wandb_run_id.txt` for continuous W&B tracking across resumes;
  - skips `opt.step()` on non-finite `grad_norm` rather than poisoning AdamW state;
  - aborts cleanly into `<prefix>_failed_step_N.pt` when KL breaches `--max-kl`.
- **Always finish with a WiSE-FT soup (`scripts/soup.py`):** Average the annealed RLVR checkpoints with the pre-RLVR anchor and select strictly on held-out task accuracy.

---

## 5. Contract 4: Provenance-Stamped Evals & Promotion Gates

Every evaluation script (`scripts/eval_weaknesses.py`, `scripts/lm_eval_trunk.py`, `scripts/eval_long_context.py`, `scripts/eval_agent_harness.py`) stamps a uniform `"provenance"` block via `src/osrt/eval_provenance.py`:

```python
collect_eval_provenance(
    ckpt_path, eval_name, eval_version, settings,
    *, repo_root=None, head_bytes=1_048_576, git_sha=None,
) -> {
    "eval_name": str,
    "eval_version": str,
    "timestamp_utc": "YYYY-MM-DDTHH:MM:SSZ",
    "git_sha": str,
    "git_dirty": bool | None,
    "ckpt_path": str | None,
    "ckpt_sha256_head": str | None,
    "ckpt_size_bytes": int | None,
    "settings": dict,
}
```

Promotion rules:
1. **Promote on held-out evals, never proxies:** Neither SFT holdout loss nor STaR keep-rate reliably tracks unseen multi-step pass rate.
2. **Paired bootstrap for checkpoint comparisons:** Run `scripts/eval_paired_bootstrap.py` over matched per-item outcomes (`n >= 40` for agent harness, full sets for IFEval / HumanEval / GSM8K).
3. **Re-score all compared checkpoints when `eval_version` changes:** Never compare numbers across different `eval_version` or `git_sha` evaluators.
4. **Keep interactive safety valves OFF during evals:** `--strict-tool-names` and `--max-repeat-tool-calls` in `serving.py` exist strictly for live interactive resilience and must remain `False`/`0` during evaluation so benchmarks measure raw weights.

---

## 6. Contract 5: Final QAT-KD & Quantised Export

Run `scripts/train_qat.py` **only after** the final post-RLVR WiSE-FT soup is promoted:
- Pass `--run-id <id>` so `osrt_qat_<mode>_<id>_step_*.pt` never collides with an earlier base's QAT checkpoints (resume validates `base_ckpt_sha256_head` against `--ckpt` so student and teacher can never diverge).
- Calibrate on the final agent + general SFT mix (`--local-jsonl`) rather than stale pre-RLVR data alone.
- Export via `scripts/export_quant.py`, verify via `scripts/eval_quant_bundles.py` and the 40-task harness, and compare quantised models strictly at **matched complete deployed bytes** (including tied embeddings, router weights, and KV cache).

---

## 7. Pipeline Audit Register (Verified Issues Found & Fixed)

| Component | Verified Bug / Gap | Fix Landed |
| :--- | :--- | :--- |
| `src/osrt/chat_format.py` | `<\|system\|>` encoded via `_USER_CONTENT_RE`, splitting `<\|tool_call\|>`, `<\|think\|>`, `<\|answer\|>` into BPE subwords in SFT while RLVR/serving encoded them as single special IDs; no shared `omit_tool_call_end_turn` helper | Added `_SYSTEM_CONTENT_RE`, opt-in `omit_tool_call_end_turn` & `wrap_tool_untrusted` kwargs, `normalise_openai_tools`, `wrap_untrusted`, `render_agent_chat`, and `encode_agent_chat` (default `render_chat` / `CHAT_TEMPLATE` unchanged) |
| `src/osrt/sft_data.py` | `assistant_labels` only stopped on `<\|end_turn\|>`, leaking SFT loss onto `<\|tool_result\|>` spans in `omit_tool_call_end_turn` trajectories and across unterminated EOS boundaries; `_as_messages` dropped `reasoning_content` on tool-call turns with empty/None `content` | Added `stop_before_ids` in `assistant_labels` (wired to `{TOOL_RESULT, USER, SYSTEM, EOS}` in `SFTStream`); preserved `reasoning_content` on tool-call turns; added `split_records_by_group` & `summarise_response_token_mix` |
| `src/osrt/rl_harness.py` | `collect_agentic_rollout` ignored `env.system_prompt` (wrong prompt in `--rollout-backend eager`); `collect_agentic_rollout` and `collect_agentic_rollouts_vllm` parsed `<\|tool_call\|>` even when `tools_schema` was empty; all 3 collectors used non-role-safe `encode_with_markers` on user prompts | Unified `_encode_env_prompt` via role-safe `encode_chat_messages`, respected `env.system_prompt` in all 3 collectors, and gated `parse_tool_calls` on `bool(env.tools_schema)` |
| `scripts/train_grpo.py` | No `--run-id` / `base_ckpt` resume check (silent `ref_model` mismatch); missing `torch.isfinite(gn)` guard before `opt.step()`; no `--max-kl` abort or `--min-lr-ratio`; fragmented W&B runs on resume; checkpoints lacked training args; `build_booth_token_masks` did not skip injected `<\|assistant\|>` after `<\|/tool_result\|>` | Added `--run-id` prefix isolation + `_validate_rlvr_resume`, `torch.isfinite(gn)` skip, `--min-lr-ratio`, `--max-kl` circuit-breaker, `persisted_wandb_run_id`, full config/args metadata, and optional `assistant_id` masking in `build_booth_token_masks` |
| `scripts/train_qat.py` | No `--run-id` or `base_ckpt` resume validation (old QAT student could resume against a new teacher); missing `torch.isfinite(gn)` guard before `opt.step()` | Added `--run-id` prefix isolation + `_validate_qat_resume`, saved `base_ckpt_sha256_head` & `qat_args`, and guarded `opt.step()` with `torch.isfinite(gn)` |
| `scripts/run_sft.py` | Rebuilt `OSRTConfig` from hardcoded 8K `OSRT_V7` defaults, silently dropping `rope_scaling` (YaRN) and `loop_sliding_window` on 32K/256K bases; required HF repo even for local checkpoints | Added `resolve_sft_model_config` reading saved `ckpt["config"]` first + `--base-ckpt` local option |
| `scripts/curate_local_agent_traces.py` | Supported only 6-tool Track R schema (no `pi` 4-tool schema); no conversation-level train/val split; no response-token accounting; token counting used non-role-safe `encode_with_markers` | Added `--schema {canonical,pi}`, `PI_TOOLS_SCHEMA` / `oldText`/`newText` mapping, role-safe encoding, `assistant_tokens` reporting, and `--val-out` / `--val-fraction` split via `split_records_by_group` |
| `scripts/eval_*.py`, `scripts/lm_eval_trunk.py` | Saved eval JSONs lacked uniform `git_sha`, `ckpt_sha256_head`, `eval_version`, and `settings` provenance | Added `src/osrt/eval_provenance.py` and wired `"provenance"` stamping into `eval_weaknesses.py`, `lm_eval_trunk.py`, and `eval_long_context.py` |
| `scripts/hf_ckpt_sync.py` *(documented; outside edit scope)* | `flush()` does not invoke `_prune()`, so standalone callers (`train_grpo.py`, `train_qat.py`) that skip `PushDaemon` retain old remote step checkpoints unless pruned separately | Use dedicated per-stage HF repos + `--keep-remote` and prune when transitioning stages |
