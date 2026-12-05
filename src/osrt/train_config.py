"""Training configurations for OSRT.

v7 STATUS — provisional.

This holds only PretrainConfig. The 31 v6 stage classes that used to live here
(PretrainExtend x3, LoopFix x2, MOPD, SystemSFT, Midtrain x6, SFT v1-v4 / Long /
Refresh / Math, GRPO x4) were removed: they encode v6 checkpoints, the v6
tokenizer and a superseded pipeline, and nothing in the tree imported them. They
remain in git history and in CodeHalwell/OSRT-605M-A269M.

PretrainConfig below IS the committed trunk recipe: the data plan's phase
tables (docs/specs/2026-09-02-data-plan.md), the WSD schedule (§7.1), and the
B200 batch economics (§13b). The §14.8 assumption — that the token requirement
tracks ACTIVE parameters — is still open at gate G3a; if it falls, total_steps
roughly quadruples and nothing else here changes.

Post-training configs are deliberately absent. v7's post-training is redesigned
around a verifier that does not exist yet (roadmap §7.6, §12); the v6 GRPO
reward is on record as having made the model measurably worse.


v5 architecture: Mixtral-style MoE (8 routed × top-2, 1 shared, no dense FFN),
Switch balance loss, orthogonal expert init, eval-time drop-free capacity.

Progressive curriculum:
  Phase 1 (Foundation):  seq_len 2048, FineWeb-Edu + CodeParrot
  Phase 2 (Knowledge):   seq_len 4096, FineWeb-Edu + CodeParrot + Wikipedia
  Phase 3 (Instruction): seq_len 8192, SmolTalk + Evol-Code + OpenHermes

Post-training:
  SFT:  Balanced math + code + STEM + general (native tag format)
  GRPO: Verifiable math rewards


# Optimizer × routing ablation (Foundation-matched cells)
# ──────────────────────────────────────────────────────────────────────

Ran A/B/C to 1200 steps in `--stage ablate`; stopped D at step 600
once its task loss remained tied with C but the raw router had already
collapsed. Headline numbers:

| Cell | Optimizer | Aux  | Best / seen task | prebias emin | bal  |
|------|-----------|-----:|-----------------:|-------------:|-----:|
| A    | Lion      | 0.10 |             ~7.0 |       ~0.002 | ~1.2 |
| B    | Lion      | 0.0  |             ~7.6 |        0.000 | ~3.9 |
| C    | Muon      | 0.10 |         **3.43** |    **0.105** | 1.02 |
| D    | Muon      | 0.0  |   4.66 @ step 600|       ~0.001 | ~2.3 |

Three load-bearing conclusions that drive the v5 defaults:

1. Muon is a ~4-nat task-loss win at this scale, regardless of routing
   scheme. C and D both hit task < 5.0 by step 450; A and B were still
   at ~7.2 there.
2. Gradient aux loss is necessary for router health regardless of
   optimizer — bias controller alone collapses the raw router under
   both Lion and Muon. The DeepSeek-V3 "auxiliary-loss-free" claim
   does not hold at 363M params on this curriculum.
3. C (Muon + aux) is the production recipe: best loss, best balance,
   best emin, best margin. D gets C's loss but with B-style collapse
   on the raw router, which would degrade once task complexity grows
   beyond what 2-3 active experts can fit (Phases 2/3).

Defaults below reflect this. To rerun the ablation, use --stage ablate.


# Optional A/B configurations
# ──────────────────────────────────────────────────────────────────────

DeepSeek-style aux-loss-free routing (research only; failed here)
-----------------------------------------------------------------
v5 ships with both a gradient-driven Switch balance aux loss
(coefficient `router_aux_loss_coeff`, default 0.10) and a
non-gradient per-loop bias controller (`router_balance_bias_*`).
DeepSeek-V3 reports that the bias controller alone is sufficient on
their 671B model, and that removing the gradient aux loss eliminates
the well-known specialisation-vs-balance tradeoff (the gradient term
forces uniformity even when token-context says it shouldn't).

The v5 ablation rejected that recipe at 363M params: both bias-only
cells collapsed the raw pre-bias router. Cell D proved why clean
metrics are not enough: Muon kept task loss near Cell C through step
600, but prebias emin fell to ~0.001 and the model was effectively
using only a small expert subset. Treat aux-loss-free runs as research
or failure-reproduction only unless the routing algorithm itself
changes.

To reproduce aux-loss-free routing on this codebase, override the model
config when constructing it:

    model_config = OSRTConfig(
        router_aux_loss_coeff=0.0,        # disable gradient aux
        router_balance_bias_enabled=True, # keep bias controller
        router_balance_bias_update_rate=0.10,
        ...,
    )

The clean four-metric Phase-1 health gate is not sufficient for this
experiment because the bias controller can hide collapse. Watch the
raw metrics instead:
`moe/prebias_marginal_entropy_mean`,
`moe/prebias_expert_min_mean`,
`moe/prebias_raw_max_prob_mean`, and
`moe/prebias_top_margin_mean`.
If `moe/prebias_expert_min_mean` falls near zero while task loss still
looks good, the recipe has failed even if clean balance appears healthy.

Sweep template (drop into app.py near the existing `sweep` stage)::

    sweep_configs = [
        {"name": "aux_only",  "aux": 0.10, "bias": True},   # current default
        {"name": "bias_only", "aux": 0.0,  "bias": True},   # DeepSeek-style
        {"name": "both_low",  "aux": 0.03, "bias": True},   # belt + braces
    ]
"""

from dataclasses import dataclass, field


class PretrainConfig:
    """Pre-training hyperparameters for v7.

    Budget and schedule are defined ONCE, here, and the phase table below is
    expressed as FRACTIONS of total_steps — so the two cannot disagree. (v6
    carried total_steps=3,500 beside a phase table hard-coded to 300,000
    steps; a default launch trained ~458M tokens, ended inside phase 1, and
    looked normal doing it.)

    The step counter persists across resumes, so a drip-funded run toward a
    FIXED total_steps is one continuous schedule. Change total_steps before the
    first chunk and never mid-run.
    """

    # ── Budget ─────────────────────────────────────────────────────────
    batch_size: int = 8
    grad_accum_steps: int = 8
    # Sized to ~1x Chinchilla on ACTIVE params (active x 20 ≈ 5.3B tokens; the
    # count comes from scripts/compute_budget.py) at the per-phase batch
    # economics below: 18,000 steps at 16x4x2048 / 6x11x4096 / 2x32x8192 =
    # 5.43B tokens. This is the §14.8 assumption made operational — G3a decides
    # whether the yardstick is active or total, and if it is total this number
    # must roughly quadruple. `total_tokens()` reports the implied budget;
    # check it, do not infer it.
    _total_steps: int = 18_000
    warmup_steps: int = 400  # ~2%; spins up Muon + the balance bias

    # ── Schedule ───────────────────────────────────────────────────────
    # "wsd" = warmup / stable / decay (roadmap item 0.2). The stable phase is
    # the point: a drip-funded run can stop and resume anywhere in it at zero
    # cost, and only the release branch pays the decay. "cosine" is retained
    # to reproduce v6 runs.
    lr_schedule: str = "wsd"
    # Final decay occupies the last wsd_decay_frac of the run. It is aligned
    # with the "anneal" data phase below on purpose: the LR decay and the
    # high-quality data both belong to the branch, not the trunk (§7.5.2).
    wsd_decay_frac: float = 0.15
    # DataLoader workers. 0 is correct on Colab: HF streaming + BPE inside
    # forked workers leaks semaphores, and on a session-capped runtime a dead
    # worker costs the session. Raise on a dedicated box.
    dataloader_num_workers: int = 0
    # Isolate EOS-delimited packed documents via block-sparse FlexAttention
    # masks and 0-based per-document RoPE position resets (used for 64K SFT).
    pack_doc_boundaries: bool = False
    # Weights to start from when the checkpoint dir is empty (midtrain /
    # continued pretraining from a finished run). Fresh optimizer, step 0.
    init_weights_path: str = ""
    eval_at_start: bool = False  # held-out eval before step 1 (midtrain: the soup)
    eval_on_resume: bool = False  # held-out eval once on resume before stepping

    # ── Loop-collapse floor (roadmap §17.3) ────────────────────────────
    # Per-effective-layer residual update ||Δx||/||x||. Two independent groups
    # name residual-norm growth under weight-tied recurrence as THE failure
    # mode, and one shows per-layer RMSNorm does not prevent it. A deep loop
    # whose update → 0 has collapsed to a no-op; a loop whose hidden norm runs
    # away is exploding. Both are checked on every logging step once warmup is
    # over (see `continuous_health_checks`) and fail the run when they hold for
    # `health_check_patience` consecutive checks. 0 disables. OSRT's own probe
    # measured a contracting iteration, so the defaults are loose — tighten
    # once a v7 baseline exists.
    min_loop_update_norm: float = 1e-3
    max_loop_hidden_norm_ratio: float = 50.0  # deepest / first-block hidden norm
    # ── Continuous health checks ───────────────────────────────────────
    # The router-sharpening gate at `early_stop_check_step` is one-shot by
    # design (the router is not expected to be sharp before it). Everything
    # else — loop collapse, residual explosion, and, after the gate, the full
    # router-health set — is re-evaluated on every logging step, on the
    # grad-accum-averaged telemetry. A failure must persist for
    # `health_check_patience` consecutive checks (3 x log_interval = 150 steps
    # by default) before the run stops, so a single noisy micro-batch average
    # cannot end a 45-hour run; the gate step itself keeps one-shot semantics.
    continuous_health_checks: bool = True
    health_check_patience: int = 3
    # A non-finite gradient norm discards the batch and retries the SAME step
    # on the next one (gradients zeroed, nothing written, schedule and budget
    # untouched). This many in a row fails the run instead, as does this many
    # over the whole run even with good batches in between (0 = no total cap).
    max_consecutive_nonfinite_steps: int = 5
    max_total_nonfinite_batches: int = 50
    peak_lr: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.3
    grad_clip: float = 1.0
    log_interval: int = 50
    eval_interval: int = 1_000
    eval_steps: int = 20  # number of batches per eval
    eval_suite_steps: int = 8  # batches per additional eval suite pillar
    # Held-out eval runs at a FIXED context and batch so the cached eval set is
    # the same set in every phase and eval/loss is comparable across the run
    # (keyed on the phase's seq_len it changed at every phase boundary).
    eval_seq_len: int = 2048
    eval_batch_size: int = 8
    eval_suites: dict[str, list[dict]] = {}  # noqa: RUF012
    # Frequent ckpts protect against budget-driven Modal kills: with a
    # capped credit pool, the function dies hard (no clean shutdown,
    # no rescue ckpt) when the wallet hits zero. 500-step intervals
    # bound progress loss to ~30 min on H100 at this throughput.
    ckpt_interval: int = 500
    # Write the final checkpoint at the end of a completed run. Real runs leave
    # this True; sanity/mem/compile checks set it False so they don't clobber
    # a real run's final checkpoint on the shared volume with throwaway weights.
    save_final_checkpoint: bool = True
    # Default optimizer is Muon hybrid (Muon for 2D matrix weights,
    # AdamW for embeddings/norms/scalars/router/loop_embeddings). The
    # 1200-step ablation (A/B/C to completion; D stopped at step 600)
    # showed Muon+aux delivers a
    # ~4-nat task-loss improvement over Lion+aux at step 1200 (cell C
    # task ~3.4 vs cell A task ~7.4) AND keeps the learned pre-bias
    # routed-expert population balanced (prebias emin > 0.10 vs cell A's
    # late-warmup collapse to emin < 0.01). Lion is still available
    # via optimizer_name="lion" for comparison runs. AdamW is the
    # fallback when optimizer_name is anything else.
    optimizer_name: str = "muon"
    # Muon LR (used only when optimizer_name == "muon"). Its meaning depends
    # on the step scaling in muon.py:
    #   * shape heuristic (update_rms=None): per-element step ≈ lr/sqrt(cols),
    #     so the v5/v6 value 0.02 gave ≈5.1e-4 per element at cols=1536 — the
    #     regime the 1200-step Cell C run and the v6 lineage were tuned in.
    #   * update-RMS rule (muon_update_rms below): per-element step = lr x rms
    #     for EVERY shape. Keeping lr=0.02 under this rule silently made the
    #     step 0.02 x 0.18 = 3.6e-3, seven times the tuned regime and ~18% of
    #     the 0.02 init std per step (measured 2026-09-29).
    # 3e-3 x 0.18 = 5.4e-4 reproduces the tuned per-element step under the
    # committed rule. Moonlight's literal recipe (Muon lr == AdamW lr) would
    # be 6e-4; treat that as the "colder" A/B, not the default. Both values
    # are stamped into checkpoints and drift-checked on resume, and the first
    # log line prints the implied per-element step next to the AdamW LR.
    muon_lr: float = 3e-3
    muon_min_lr: float = 3e-4
    muon_momentum: float = 0.95
    # Per-head Muon (Kimi K3 §2.5): orthogonalise each attention head's block
    # of q_proj / kv_down / v_from_k separately instead of the full matrix, so
    # no single head dominates the shared update. Adds no params and the update
    # magnitude is held constant, so it's a clean A/B toggle. Default ON per
    # the §14.1 committed shape (graduated; GLM-5's ablation credits it for
    # Muon+MLA ≥ GQA); the G3 ladder still A/Bs it off.
    per_head_muon: bool = True
    # DeepSeek-V4 Muon recipe (roadmap §14.1 item 1.3 — the one graduated line
    # that was still absent). Hybrid Newton-Schulz: 8 fast iterations for
    # convergence then 2 stabilising (2.0, -1.5, 0.5) passes, with the update
    # RMS rescaled to 0.18 rather than the shape-heuristic default. V4 runs
    # exactly this at 1.6T params (roadmap §12.2, verified against the report).
    muon_ns_steps: int = 8
    muon_ns_stable_steps: int = 2
    muon_update_rms: float = 0.18

    # Weights & Biases
    wandb_log: bool = True
    wandb_project: str = "osrt"
    # Suffix the optimizer in the W&B name so dashboard runs from
    # different optimizer configs don't visually pile up on top of the
    # historical Lion runs. Override per-run if you want a custom label.
    wandb_run_name: str = "osrt-v7-pretrain"
    wandb_run_id: str = ""

    # --- Success criteria for Phase 1 (Foundation) ---
    # v4's router was never alive. v5 uses a four-metric check that would
    # have correctly diagnosed v4's failure (batch-marginal entropy stayed
    # high while per-token entropy also stayed high). All four must hold by
    # step `early_stop_check_step` or training is considered failed.
    early_stop_check_step: int = 5_000
    # ── Router-health early stop, expressed RELATIVE to the expert count ──
    # These were absolutes tuned at E=8 (min_raw_max_prob=0.30 was "2.4x
    # uniform 1/8"; min_marginal_entropy=1.80 was "87% of ln 8"). At E=28 the
    # same absolutes are wrong in BOTH directions: 0.30 is 8.4x uniform and
    # would kill a healthy top-4 router, while a 0.55-nat entropy drop is only
    # 17% of ln 28 instead of 26% and would miss a collapse. Each is now a
    # fraction of its natural scale — ln(E), 1/E, 1/top_k — and resolved from
    # the model config at check time. The fractions reproduce the v6 absolutes
    # exactly at E=8, top_k=2.
    per_token_entropy_drop_frac: float = 0.265  # of ln(E); 0.55/ln 8
    raw_max_prob_frac_of_topk: float = 0.60  # of 1/top_k; 0.30 at top-2
    top_margin_frac_of_topk: float = 0.20  # of 1/top_k; 0.10 at top-2
    marginal_entropy_frac: float = 0.866  # of ln(E); 1.80/ln 8
    prebias_marginal_entropy_frac: float = 0.745  # of ln(E); 1.55/ln 8
    prebias_expert_fraction_of_uniform: float = 0.08  # of 1/E; 0.01 at E=8
    max_bias_saturation_fraction: float = 0.85

    # --- Router exploration ---
    # Sanity runs showed experts can die during the first 20 optimizer steps:
    # once an expert falls out of top-k it receives no task gradient. Add
    # noisy top-k exploration early. Anneal after LR warmup peaks so the
    # router does not face a rising task-loss gradient with no exploration,
    # but finish 1k steps before the 5k clean-router health gate.
    router_gumbel_tau_init: float = 0.5
    router_gumbel_tau_final: float = 0.0
    router_gumbel_anneal_steps: int = 4_000

    # Progressive seq_len curriculum. Tokens per step per phase at 18,000 steps
    # (boundaries 900 / 15,300 / 18,000 — derived, see _resolve_phases):
    #   foundation ( 5%): 16 x  4 x 2048 = 131,072 tok/step → 0.12B
    #   knowledge  (80%):  6 x 11 x 4096 = 270,336 tok/step → 3.89B
    #   anneal     (15%):  2 x 32 x 8192 = 524,288 tok/step → 1.42B
    # Total 5.43B; `total_tokens()` is the source of truth, not this comment.
    _phase_spec: dict = {  # noqa: RUF012
        # Data plan: docs/specs/2026-09-02-data-plan.md §1. Every HF id and
        # column layout below was verified on 2026-09-02 (metadata server or a
        # one-row Modal probe with hf-secret). Weights are written to sum to
        # 1.0 per phase and _resolve_phases enforces it. Nemotron-CC-v2 is
        # NOT here: its NV-DAMT gate is unaccepted on the hf-secret account.
        "foundation": {
            "frac": 0.05,  # broad, short-seq warm-in
            "seq_len": 2048,
            # B200 sweep 2026-09-02 (scripts/probe_b200_batch.py, roadmap §13b):
            # 32,768 tokens per micro-batch peaks at ~145 GB of 192 on the trunk
            # shape in EVERY phase; 65,536 OOMs. So micro-batch x seq = 32K
            # throughout and the accumulation holds tokens/step.
            "batch_size": 16,  # 16 x 2048 = 32K tokens/micro-batch
            "grad_accum_steps": 4,  # 131,072 tokens/step
            "datasets": [
                dict(
                    name="fineweb-edu", hf_id="HuggingFaceFW/fineweb-edu", weight=0.35
                ),
                dict(
                    name="stack-v3",
                    hf_id="HuggingFaceCode/stack-v3-train",
                    format="stack_v3",
                    weight=0.15,
                ),
                dict(
                    name="nemotron-cc-math-4plus",
                    hf_id="nvidia/Nemotron-CC-Math-v1",
                    hf_config="4plus",
                    weight=0.15,
                ),
                dict(
                    name="cosmopedia-v2",
                    hf_id="HuggingFaceTB/smollm-corpus",
                    hf_config="cosmopedia-v2",
                    weight=0.15,
                ),
                dict(
                    name="nemotron-code-syn-qa",
                    hf_id="nvidia/Nemotron-Pretraining-Code-v2",
                    hf_config="Synthetic-Question-Answering",
                    weight=0.1,
                ),
                dict(
                    name="stackexchange",
                    hf_id="common-pile/stackexchange_filtered",
                    weight=0.05,
                ),
                dict(
                    name="nemotron-rqa",
                    hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                    hf_config="Nemotron-Pretraining-RQA",
                    weight=0.05,
                ),
            ],
        },
        "knowledge": {
            # the trunk: stable LR. web 25 / code 27 / math 22 / STEM 22 / reasoning 4
            "frac": 0.80,
            "seq_len": 4096,
            # 24K tokens/micro-batch (~110 GB), NOT the sweep's 32K: the first trunk
            # launch OOMed at this phase switch — 145 GB steady + the previous
            # shape's cached blocks + Triton autotune cloning the (N, vocab) logits
            # for the fused-CE backward went over 192 GB. Headroom is the fix.
            "batch_size": 6,
            "grad_accum_steps": 11,  # 270,336 tokens/step
            "datasets": [
                dict(name="fineweb-edu", hf_id="HuggingFaceFW/fineweb-edu", weight=0.2),
                dict(
                    name="cosmopedia-v2",
                    hf_id="HuggingFaceTB/smollm-corpus",
                    hf_config="cosmopedia-v2",
                    weight=0.05,
                ),
                dict(
                    name="stack-v3",
                    hf_id="HuggingFaceCode/stack-v3-train",
                    format="stack_v3",
                    weight=0.15,
                ),
                dict(
                    name="nemotron-code-syn-qa",
                    hf_id="nvidia/Nemotron-Pretraining-Code-v2",
                    hf_config="Synthetic-Question-Answering",
                    weight=0.08,
                ),
                dict(
                    name="nemotron-cc-code",
                    hf_id="nvidia/Nemotron-CC-Code-v1",
                    weight=0.04,
                ),
                dict(
                    name="nemotron-cc-math-4plus",
                    hf_id="nvidia/Nemotron-CC-Math-v1",
                    hf_config="4plus",
                    weight=0.1,
                ),
                dict(
                    name="finemath-4plus",
                    hf_id="HuggingFaceTB/finemath",
                    hf_config="finemath-4plus",
                    weight=0.04,
                ),
                dict(
                    name="nemotron-math-textbooks",
                    hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                    hf_config="Nemotron-Pretraining-Math-Textbooks",
                    weight=0.05,
                ),
                dict(
                    name="infiwebmath-4plus",
                    hf_id="HuggingFaceTB/finemath",
                    hf_config="infiwebmath-4plus",
                    weight=0.03,
                ),
                dict(
                    name="nemotron-stem-sft",
                    hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                    hf_config="Nemotron-Pretraining-STEM-SFT",
                    weight=0.06,
                ),
                dict(
                    name="nemotron-rqa",
                    hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                    hf_config="Nemotron-Pretraining-RQA",
                    weight=0.05,
                ),
                dict(
                    name="stackexchange",
                    hf_id="common-pile/stackexchange_filtered",
                    weight=0.05,
                ),
                dict(
                    name="arxiv", hf_id="common-pile/arxiv_papers_filtered", weight=0.03
                ),
                dict(
                    name="code-docs",
                    hf_id="bigcode/starcoder2data-extras",
                    hf_config="documentation",
                    weight=0.03,
                ),
                dict(
                    name="nemotron-infinibyte",
                    hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                    hf_config="Nemotron-Pretraining-InfiniByte-Reasoning",
                    weight=0.04,
                ),
            ],
        },
        "anneal": {
            # the WSD decay IS the mid-train. instruction 35 / code 26 / math 23 /
            # STEM 11 / long docs 5. No long reasoning traces (data plan §0.1).
            "frac": 0.15,
            "seq_len": 8192,
            # 32K tokens/micro-batch (~145 GB steady on B200, roadmap §13b). The
            # trunk ran 2x32 through the in-process switch at 15,300; a fresh
            # process starting at 8192 has no cached blocks, so no switch transient.
            "batch_size": 4,
            "grad_accum_steps": 16,  # 524,288 tokens/step
            "datasets": [
                dict(
                    name="smoltalk2-magpie",
                    hf_id="HuggingFaceTB/smoltalk2",
                    hf_config="SFT",
                    split="smoltalk_smollm3_smol_magpie_ultra_no_think",
                    weight=0.07,
                ),
                dict(
                    name="smoltalk2-openhermes",
                    hf_id="HuggingFaceTB/smoltalk2",
                    hf_config="SFT",
                    split="OpenHermes_2.5_no_think",
                    weight=0.03,
                ),
                dict(
                    name="smoltalk2-personas-if",
                    hf_id="HuggingFaceTB/smoltalk2",
                    hf_config="SFT",
                    split="tulu_3_sft_personas_instruction_following_no_think",
                    weight=0.02,
                ),
                dict(
                    name="smoltalk2-xlam",
                    hf_id="HuggingFaceTB/smoltalk2",
                    hf_config="SFT",
                    split="xlam_traces_no_think",
                    weight=0.01,
                ),
                dict(
                    name="smoltalk2-systemchats",
                    hf_id="HuggingFaceTB/smoltalk2",
                    hf_config="SFT",
                    split="smoltalk_smollm3_systemchats_30k_no_think",
                    weight=0.01,
                ),
                dict(
                    name="smoltalk2-everyday",
                    hf_id="HuggingFaceTB/smoltalk2",
                    hf_config="SFT",
                    split="smoltalk_smollm3_everyday_conversations_no_think",
                    weight=0.01,
                ),
                dict(
                    name="dolci-instruct",
                    hf_id="allenai/Dolci-Instruct-SFT",
                    weight=0.15,
                ),
                dict(
                    name="nemotron-if-chat-off",
                    hf_id="nvidia/Nemotron-SFT-Instruction-Following-Chat-v2",
                    split="reasoning_off",
                    weight=0.05,
                ),
                dict(
                    name="opencodeinstruct",
                    hf_id="nvidia/OpenCodeInstruct",
                    format="io_pair",
                    filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]},
                    weight=0.1,
                ),
                dict(
                    name="opc-educational",
                    hf_id="OpenCoder-LLM/opc-sft-stage2",
                    hf_config="educational_instruct",
                    weight=0.03,
                ),
                dict(
                    name="opc-mceval",
                    hf_id="OpenCoder-LLM/opc-sft-stage2",
                    hf_config="mceval_instruct",
                    weight=0.03,
                ),
                dict(
                    name="opc-algorithmic",
                    hf_id="OpenCoder-LLM/opc-annealing-corpus",
                    hf_config="algorithmic_corpus",
                    weight=0.05,
                ),
                dict(
                    name="stack-v3-nonpython",
                    hf_id="HuggingFaceCode/stack-v3-train",
                    format="stack_v3_nonpython",
                    weight=0.05,
                ),
                dict(
                    name="openmathinstruct-2",
                    hf_id="nvidia/OpenMathInstruct-2",
                    format="openmath_instruct2",
                    weight=0.1,
                ),
                dict(
                    name="finemath-4plus",
                    hf_id="HuggingFaceTB/finemath",
                    hf_config="finemath-4plus",
                    weight=0.05,
                ),
                dict(
                    name="nemotron-cc-math-mind",
                    hf_id="nvidia/Nemotron-CC-Math-v1",
                    hf_config="4plus_MIND",
                    weight=0.05,
                ),
                dict(
                    name="infiwebmath-4plus",
                    hf_id="HuggingFaceTB/finemath",
                    hf_config="infiwebmath-4plus",
                    weight=0.03,
                ),
                dict(
                    name="nemotron-stem-sft",
                    hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                    hf_config="Nemotron-Pretraining-STEM-SFT",
                    weight=0.05,
                ),
                dict(
                    name="nemotron-science-mcq",
                    hf_id="nvidia/Nemotron-Science-v1",
                    split="MCQ",
                    max_tokens=2048,
                    weight=0.03,
                ),
                dict(
                    name="cosmopedia-openstax",
                    hf_id="HuggingFaceTB/cosmopedia",
                    hf_config="openstax",
                    weight=0.03,
                ),
                dict(
                    name="finepdfs-edu",
                    hf_id="HuggingFaceFW/finepdfs-edu",
                    hf_config="eng_Latn",
                    weight=0.05,
                ),
            ],
        },
    }

    # ── Derived. Phase boundaries come from total_steps; do not hand-edit. ──
    def __init__(self, **overrides) -> None:
        import copy

        # Instance-private copy: the spec is a class attribute, and resolving
        # boundaries in place on a shared dict would leak between configs.
        self.phases = copy.deepcopy(type(self)._phase_spec)
        self.eval_suites = copy.deepcopy(type(self).eval_suites)
        for k, v in overrides.items():
            if not hasattr(type(self), k) and k != "total_steps":
                raise TypeError(f"unknown PretrainConfig field {k!r}")
            setattr(self, k, v)
        self._resolve_phases()

    @property
    def total_steps(self) -> int:
        return self._total_steps

    @total_steps.setter
    def total_steps(self, value: int) -> None:
        """Changing the horizon re-derives every phase boundary, so a caller
        that sets cfg.total_steps = N after construction still gets a
        consistent table (the ladder and sanity stages do exactly this)."""
        self._total_steps = int(value)
        if hasattr(self, "phases"):
            self._resolve_phases()

    def _resolve_phases(self) -> None:
        """Turn phase fractions into absolute step boundaries.

        Fail closed on inconsistency: v6 shipped total_steps=3,500 beside a
        phase table ending at 300,000, and nothing complained.
        """
        fracs = [ph.get("frac") for ph in self.phases.values()]
        if any(f is None for f in fracs):
            raise ValueError("every phase needs a 'frac' (fraction of total_steps)")
        total = sum(fracs)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"phase fractions must sum to 1.0, got {total:.6f}")
        cursor = 0
        names = list(self.phases)
        for k, name in enumerate(names):
            ph = self.phases[name]
            end = (
                self.total_steps
                if k == len(names) - 1
                else cursor + round(ph["frac"] * self.total_steps)
            )
            ph["start"], ph["end"] = cursor, end
            cursor = end
            # Dataset weights are normalised by the loader, so a typo in one
            # weight silently re-scales every other source. Insist they sum
            # to 1 as written (data plan §1 tables are authored that way).
            ds = ph.get("datasets") or []
            for d in ds:
                if "hf_id" not in d or "weight" not in d:
                    raise ValueError(
                        f"phase {name!r}: dataset entry needs hf_id and weight: {d}"
                    )
            wsum = sum(d["weight"] for d in ds)
            if ds and abs(wsum - 1.0) > 1e-6:
                raise ValueError(
                    f"phase {name!r}: dataset weights sum to {wsum:.4f}, not 1.0"
                )

    def validate(self) -> None:
        """Cross-field checks, run once at train start rather than on every
        setter so callers may assign total_steps and warmup_steps in any
        order (the sanity and ladder stages set steps first)."""
        # NOTE: no "warmup must end inside phase 1" check. Warmup is an LR
        # concept and phases are a data/seq_len concept; they are orthogonal,
        # and tying them makes every short run (sanity at 30-200 steps, where
        # phase 1 is 2-10 steps) fail for no reason.
        if self.warmup_steps >= self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) >= total_steps "
                f"({self.total_steps})"
            )
        decay_start = int(self.total_steps * (1 - self.wsd_decay_frac))
        if self.lr_schedule == "wsd" and decay_start <= self.warmup_steps:
            raise ValueError(
                f"WSD decay would start at step {decay_start}, inside warmup "
                f"({self.warmup_steps}) — no stable phase exists"
            )
        self._validate_eval_suites()

    def _validate_eval_suites(self) -> None:
        if not self.eval_suites:
            return
        if self.eval_suite_steps < 1:
            raise ValueError(
                f"eval_suite_steps must be >= 1, got {self.eval_suite_steps}"
            )
        for suite_name, ds in self.eval_suites.items():
            if not ds:
                raise ValueError(f"eval suite {suite_name!r} has no datasets")
            for d in ds:
                if "hf_id" not in d or "weight" not in d:
                    raise ValueError(
                        f"eval suite {suite_name!r}: dataset entry needs "
                        f"hf_id and weight: {d}"
                    )
            wsum = sum(d["weight"] for d in ds)
            if abs(wsum - 1.0) > 1e-6:
                raise ValueError(
                    f"eval suite {suite_name!r}: dataset weights sum to "
                    f"{wsum:.4f}, not 1.0"
                )

    def scale_micro_batches(self, scale: float) -> None:
        """Re-shape every phase for a smaller (or larger) card at constant
        tokens/step: micro-batch x scale, accumulation adjusted to compensate.
        The defaults are sized for a 192 GB B200 (32K tokens per micro-batch,
        roadmap §13b); pass 0.5 for a 96 GB RTX PRO 6000, 0.25 for an 80 GB H100.
        Rounds micro-batch to >= 1 and keeps tokens/step within one micro-batch
        of the original."""
        if scale <= 0:
            raise ValueError(f"micro-batch scale must be > 0, got {scale}")
        if scale == 1.0:
            return
        for name, ph in self.phases.items():
            bs = ph.get("batch_size", self.batch_size)
            ga = ph.get("grad_accum_steps", self.grad_accum_steps)
            tokens_per_step = bs * ga
            new_bs = max(1, round(bs * scale))
            new_ga = max(1, round(tokens_per_step / new_bs))
            ph["batch_size"], ph["grad_accum_steps"] = new_bs, new_ga

    def total_tokens(self) -> int:
        """Implied token budget: sum over phases of steps x batch x accum x seq."""
        n = 0
        for ph in self.phases.values():
            bs = ph.get("batch_size", self.batch_size)
            ga = ph.get("grad_accum_steps", self.grad_accum_steps)
            n += (ph["end"] - ph["start"]) * bs * ga * ph["seq_len"]
        return n

    # Budget note: the schedule is aspirational — the user runs in chunks as
    # Modal credits allow. Checkpoints every 1K steps keep stop/resume cheap.
    # Any early stopping still leaves a usable model for SFT.


class V7SanityConfig(PretrainConfig):
    """The launch gate: a hard-capped run of the real committed shape.

    Exists as a class so it cannot be mistaken for a trunk recipe — nothing in
    it is tuned, it just has to build, fit, compile and step with loss falling.
    """

    _total_steps: int = 30
    warmup_steps: int = 5
    wsd_decay_frac: float = 0.3
    ckpt_interval: int = 10
    eval_interval: int = 10_000  # never, inside 30 steps
    save_final_checkpoint: bool = False
    wandb_log: bool = False


@dataclass
class SFTProbeConfig:
    """The bounded SFT probe (docs/specs/2026-10-03-sft-probe.md).

    HRA adapters on the FROZEN soup; adapters are the only trainable
    parameters (`inject_hra(freeze_pretrained=True)`, tests/test_hra_freeze.py).
    The question it answers: how much of the base's zero on HumanEval and
    6-8% on GSM8K is chat-format mismatch, and how much is the base. It is a
    probe, not the SFT run: no short-think slice, no tool calling, ~0.26B
    tokens.
    """

    # ── Base ─────────────────────────────────────────────────────────
    base_hf_repo: str = "HallD/OSRT-Ostinato-trunk"
    base_file: str = "trunk/osrt_soup_17000_17500_18000.pt"
    legacy_gates: bool = True        # the trunk's routing function (loader gate)
    hra_rank: int = 256
    hra_scale: float = 1.0

    # ── Budget ───────────────────────────────────────────────────────
    seq_len: int = 4096
    batch_size: int = 8
    grad_accum_steps: int = 8        # 262,144 tokens/step
    total_steps: int = 1_000         # ≈ 0.26B tokens
    warmup_steps: int = 50
    lr: float = 2e-4                 # adapters only (AdamW); cosine to lr_min
    lr_min: float = 2e-5
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0

    # ── Cadence ──────────────────────────────────────────────────────
    log_interval: int = 10
    eval_interval: int = 250
    eval_steps: int = 16
    ckpt_interval: int = 250
    wandb_project: str = "osrt"
    wandb_run_name: str = "osrt-v7-sft-probe"

    # ── Data (data plan §2.1, no-think backbone; shares renormalised) ───
    # Training streams skip the first `holdout_rows` rows of every source;
    # the held-out loss is measured on those rows.
    holdout_rows: int = 500
    datasets: list[dict] = field(default_factory=lambda: [
        # nemotron-if-chat-off (data plan 0.05) is NOT here: 399/400 of its
        # `reasoning_off` rows render empty through render_chat (preflight
        # 2026-10-03) — a layout the contract rejects. Shares renormalised.
        dict(name="dolci-instruct", hf_id="allenai/Dolci-Instruct-SFT",
             format="sft", weight=0.33, max_tokens=4096),
        dict(name="smoltalk2-magpie", hf_id="HuggingFaceTB/smoltalk2",
             hf_config="SFT", split="smoltalk_smollm3_smol_magpie_ultra_no_think",
             format="sft", weight=0.14, max_tokens=4096),
        dict(name="smoltalk2-personas-if", hf_id="HuggingFaceTB/smoltalk2",
             hf_config="SFT",
             split="tulu_3_sft_personas_instruction_following_no_think",
             format="sft", weight=0.10, max_tokens=4096),
        dict(name="opencodeinstruct", hf_id="nvidia/OpenCodeInstruct",
             format="sft", weight=0.22, max_tokens=4096,
             filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]}),
        dict(name="openmathinstruct-2", hf_id="nvidia/OpenMathInstruct-2",
             format="sft", weight=0.21, max_tokens=4096),
    ])

    def train_datasets(self) -> list[dict]:
        return [{**d, "skip": d.get("skip", 0) + self.holdout_rows}
                for d in self.datasets]

    def holdout_datasets(self) -> list[dict]:
        return [
            {**d, "take": self.holdout_rows}
            for d in self.datasets
        ]

    def tokens_per_step(self) -> int:
        return self.seq_len * self.batch_size * self.grad_accum_steps

    def __post_init__(self) -> None:
        total = sum(float(d["weight"]) for d in self.datasets)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"SFT probe dataset weights sum to {total}, not 1.0")


class MidtrainConfig(PretrainConfig):
    """Continued pretraining of the v7 base toward 2x Chinchilla on PHYSICAL
    parameters (38.7B tokens; the trunk did 5.43B): docs/PROGRESS.md §9e-f.

    One phase at seq 4096 on the knowledge pools re-weighted toward maths and
    reasoning with general web held at 0.30, full model, HRA off, Muon +
    AdamW. Warmup-stable-decay: a long flat phase that drip-funding can stop
    and resume anywhere, decay only at the end. Starts from the soup
    (`init_weights_path`, fresh optimizer) with an eval at step 0 so the
    first held-out point IS the soup (3.245 at 4096x6).

    History: 2026-10-03 attempt 1 (cosine, peak 2e-4) re-warmed the base
    (loss 1.79 -> 2.08 by step 250); attempt 2 (peak 1e-4, general 0.20) held
    fineweb at 3.51 vs 3.245 through step 1,000. Gate for this run: fineweb
    back under 3.245 by step 5,000 or the peak comes down.
    """

    # v2 (2026-11-02, peak 1e-4, warmup 2k, general 0.30): held-out 3.164 at
    # LR 2.5e-5, 3.232 at 5e-5, 3.366 at 7.5e-5 — the base degrades above
    # 5e-5 regardless of ramp speed, and a WSD plateau holds the peak for
    # 100k steps, so the peak IS the tolerated level. v3 starts from v2's
    # step-500 weights (3.164) with a fresh optimizer. v3 held 3.24-3.26 on
    # the plateau through step 4,500. v4 = v3's mix widened with six unused
    # Nemotron pools (fact-seeking QA, code concepts, MCQ, student-teacher
    # code, CC-v2.1 web + DQA), group totals unchanged; init from v3's
    # latest checkpoint with a fresh optimizer (recipe keys are strict).
    _total_steps: int = 123_000          # 123,000 x 270,336 ≈ 33.3B tokens
    warmup_steps: int = 1_000
    lr_schedule: str = "wsd"
    wsd_decay_frac: float = 0.15
    peak_lr: float = 5e-5
    min_lr: float = 5e-6
    muon_lr: float = 1.5e-3
    muon_min_lr: float = 1.5e-4
    router_gumbel_tau_init: float = 0.0
    router_gumbel_tau_final: float = 0.0
    router_gumbel_anneal_steps: int = 1
    eval_at_start: bool = True
    eval_interval: int = 500
    ckpt_interval: int = 500
    eval_seq_len: int = 4096
    eval_batch_size: int = 6
    # The step-5000 router-sharpening gate killed v3: the converged trunk
    # router sits at per-token entropy 2.73 (v3: 2.91) against a target of
    # 2.45, so the 0.265 drop fraction never fits this base. 0.05 (target
    # 3.17) still catches a router going uniform; the other checks stay.
    per_token_entropy_drop_frac: float = 0.05
    wandb_run_name: str = "osrt-v7-midtrain-v4"

    _phase_spec: dict = {  # noqa: RUF012
        "midtrain": {
            "frac": 1.0,
            "seq_len": 4096,
            "batch_size": 6,          # 6 x 4096 = 24K tokens/micro-batch
            "grad_accum_steps": 11,   # 270,336 tokens/step (trunk knowledge shape)
            "datasets": [
                # maths 0.30
                dict(name="nemotron-cc-math-4plus", hf_id="nvidia/Nemotron-CC-Math-v1",
                     hf_config="4plus", weight=0.07),
                dict(name="nemotron-cc-math-mind", hf_id="nvidia/Nemotron-CC-Math-v1",
                     hf_config="4plus_MIND", weight=0.04),
                dict(name="finemath-4plus", hf_id="HuggingFaceTB/finemath",
                     hf_config="finemath-4plus", weight=0.04),
                dict(name="infiwebmath-4plus", hf_id="HuggingFaceTB/finemath",
                     hf_config="infiwebmath-4plus", weight=0.02),
                dict(name="nemotron-math-textbooks",
                     hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                     hf_config="Nemotron-Pretraining-Math-Textbooks", weight=0.04),
                dict(name="openmathinstruct-2", hf_id="nvidia/OpenMathInstruct-2",
                     format="openmath_instruct2", weight=0.09),
                # reasoning / STEM 0.15
                dict(name="nemotron-stem-sft",
                     hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                     hf_config="Nemotron-Pretraining-STEM-SFT", weight=0.03),
                dict(name="nemotron-rqa",
                     hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                     hf_config="Nemotron-Pretraining-RQA", weight=0.03),
                dict(name="nemotron-mcq",
                     hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.2",
                     hf_config="Nemotron-Pretraining-Multiple-Choice", weight=0.03),
                dict(name="nemotron-infinibyte",
                     hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
                     hf_config="Nemotron-Pretraining-InfiniByte-Reasoning",
                     weight=0.03),
                dict(name="stackexchange", hf_id="common-pile/stackexchange_filtered",
                     weight=0.02),
                dict(name="nemotron-science-mcq", hf_id="nvidia/Nemotron-Science-v1",
                     split="MCQ", max_tokens=2048, weight=0.01),
                # code 0.25
                dict(name="stack-v3", hf_id="HuggingFaceCode/stack-v3-train",
                     format="stack_v3", weight=0.07),
                dict(name="nemotron-code-concepts",
                     hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.1",
                     hf_config="Nemotron-Pretraining-Code-Concepts", weight=0.04),
                dict(name="opencodeinstruct", hf_id="nvidia/OpenCodeInstruct",
                     format="io_pair", weight=0.06,
                     filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]}),
                dict(name="nemotron-code-syn-qa",
                     hf_id="nvidia/Nemotron-Pretraining-Code-v2",
                     hf_config="Synthetic-Question-Answering", weight=0.03),
                dict(name="nemotron-code-student-teacher",
                     hf_id="nvidia/Nemotron-Pretraining-Code-v2",
                     hf_config="Synthetic-Student-Teacher", weight=0.03),
                dict(name="opc-algorithmic", hf_id="OpenCoder-LLM/opc-annealing-corpus",
                     hf_config="algorithmic_corpus", weight=0.02),
                # general 0.30
                dict(name="fineweb-edu", hf_id="HuggingFaceFW/fineweb-edu",
                     weight=0.10),
                dict(name="nemotron-cc-hq", hf_id="nvidia/Nemotron-CC-v2.1",
                     hf_config="High-Quality", weight=0.05),
                dict(name="nemotron-cc-dqa", hf_id="nvidia/Nemotron-CC-v2.1",
                     hf_config="High-Quality-DQA", weight=0.02),
                dict(name="nemotron-fact-seeking",
                     hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.2",
                     hf_config="Nemotron-Pretraining-Fact-Seeking", weight=0.04),
                dict(name="cosmopedia-v2", hf_id="HuggingFaceTB/smollm-corpus",
                     hf_config="cosmopedia-v2", weight=0.04),
                dict(name="finepdfs-edu", hf_id="HuggingFaceFW/finepdfs-edu",
                     hf_config="eng_Latn", weight=0.05),
            ],
        },
    }


class FullSFTConfig(PretrainConfig):
    """Full-weight SFT on top of a cooled midtrain checkpoint (Muon + AdamW).

    Uses `osrt.sft_data.SFTStream` (assistant-only -100 labels, packed 4096-tok
    windows, Python tab->space normalisation) through `run_training`, so the
    full model — routed experts, shared expert, attention, embeddings — updates
    with Muon + AdamW from `init_weights_path` (fresh optimizer, cosine decay).
    Runs before the frozen-base HRA adapter probe on the resulting checkpoint.
    """

    assistant_only_loss: bool = True
    _total_steps: int = 2_000          # ≈ 0.54B tokens (~0.38B assistant)
    warmup_steps: int = 100
    lr_schedule: str = "cosine"
    peak_lr: float = 2e-5
    min_lr: float = 2e-6
    muon_lr: float = 6e-4
    muon_min_lr: float = 6e-5
    router_gumbel_tau_init: float = 0.0
    router_gumbel_tau_final: float = 0.0
    router_gumbel_anneal_steps: int = 1
    eval_at_start: bool = True
    eval_interval: int = 250
    ckpt_interval: int = 250
    log_interval: int = 25
    eval_seq_len: int = 4096
    eval_batch_size: int = 6
    sft_eval_steps: int = 16
    holdout_rows: int = 500
    per_token_entropy_drop_frac: float = 0.05
    early_stop_check_step: int = 5_000
    wandb_run_name: str = "osrt-v7-full-sft"

    _phase_spec: dict = {  # noqa: RUF012
        "sft": {
            "frac": 1.0,
            "seq_len": 4096,
            # 6 x 4096 x 11 = 270,336 tok/step (--micro-batch-scale 0.5 -> 3x4096x22)
            "batch_size": 6,
            "grad_accum_steps": 11,
            "datasets": [
                dict(name="dolci-instruct", hf_id="allenai/Dolci-Instruct-SFT",
                     format="sft", weight=0.25, max_tokens=4096, skip=500),
                dict(name="smoltalk2-magpie", hf_id="HuggingFaceTB/smoltalk2",
                     hf_config="SFT",
                     split="smoltalk_smollm3_smol_magpie_ultra_no_think",
                     format="sft", weight=0.14, max_tokens=4096, skip=500),
                dict(name="smoltalk2-personas-if", hf_id="HuggingFaceTB/smoltalk2",
                     hf_config="SFT",
                     split="tulu_3_sft_personas_instruction_following_no_think",
                     format="sft", weight=0.10, max_tokens=4096, skip=500),
                dict(name="opencodeinstruct", hf_id="nvidia/OpenCodeInstruct",
                     format="sft", weight=0.19, max_tokens=4096, skip=500,
                     filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]}),
                dict(name="openmathinstruct-2", hf_id="nvidia/OpenMathInstruct-2",
                     format="sft", weight=0.18, max_tokens=4096, skip=500),
                dict(name="xlam-function-calling",
                     hf_id="Salesforce/xlam-function-calling-60k",
                     format="sft", weight=0.08, max_tokens=4096, skip=500),
                dict(name="hermes-function-calling",
                     hf_id="NousResearch/hermes-function-calling-v1",
                     hf_config="func_calling",
                     format="sft", weight=0.06, max_tokens=4096, skip=500),
            ],
        },
    }

    def holdout_datasets(self) -> list[dict]:
        """First `holdout_rows` rows of each SFT source, disjoint from train."""
        return [
            {
                **{k: v for k, v in d.items() if k != "skip"},
                "take": int(d.get("skip", self.holdout_rows)),
            }
            for d in self.phases["sft"]["datasets"]
        ]


@dataclass
class VisionAlignConfig:
    """Stage 1 vision bolt-on: freeze SigLIP-2 + OSRT trunk, train projector only."""

    vision_model_name: str = "google/siglip2-so400m-patch14-384"
    pixel_shuffle_scale: int = 2
    freeze_vision_encoder: bool = True
    unfreeze_last_n_vision_blocks: int = 0
    freeze_lm: bool = True
    total_steps: int = 1_500
    warmup_steps: int = 100
    peak_lr: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.01
    seq_len: int = 2048
    batch_size: int = 4
    grad_accum_steps: int = 16
    ckpt_interval: int = 500
    log_interval: int = 25
    wandb_run_name: str = "osrt-v7-vision-align"
    datasets: tuple[dict, ...] = (
        dict(name="llava-recap", hf_id="lmms-lab/LLaVA-ReCap-558K", weight=0.60),
        dict(
            name="cauldron-ocrvqa",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="ocrvqa",
            weight=0.20,
        ),
        dict(
            name="cauldron-ai2d",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="ai2d",
            weight=0.20,
        ),
    )


@dataclass
class VisionSFTConfig:
    """Stage 2 multimodal SFT: projector + OSRT trunk on 50/50 vision + text/tool."""

    vision_model_name: str = "google/siglip2-so400m-patch14-384"
    pixel_shuffle_scale: int = 2
    freeze_vision_encoder: bool = True
    unfreeze_last_n_vision_blocks: int = 0
    freeze_lm: bool = False
    total_steps: int = 3_000
    warmup_steps: int = 150
    projector_lr: float = 5e-5
    lm_lr: float = 1e-5
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    seq_len: int = 4096
    batch_size: int = 4
    grad_accum_steps: int = 16
    ckpt_interval: int = 500
    log_interval: int = 25
    wandb_run_name: str = "osrt-v7-vision-sft"
    multimodal_datasets: tuple[dict, ...] = (
        dict(
            name="docmatix-images",
            hf_id="HuggingFaceM4/Docmatix",
            hf_config="images",
            weight=0.18,
        ),
        dict(
            name="cauldron-docvqa",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="docvqa",
            weight=0.12,
        ),
        dict(
            name="cauldron-chartqa",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="chartqa",
            weight=0.10,
        ),
        dict(
            name="cauldron-finqa",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="finqa",
            weight=0.10,
        ),
        dict(
            name="cauldron-tatqa",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="tat_qa",
            weight=0.08,
        ),
        dict(
            name="cauldron-infovqa",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="infographic_vqa",
            weight=0.06,
        ),
        dict(
            name="pixmo-docs-charts",
            hf_id="allenai/pixmo-docs",
            hf_config="charts",
            weight=0.08,
        ),
        dict(
            name="pixmo-docs-tables",
            hf_id="allenai/pixmo-docs",
            hf_config="tables",
            weight=0.08,
        ),
        dict(
            name="cauldron-rendered-text",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="rendered_text",
            weight=0.06,
        ),
        dict(
            name="cauldron-st-vqa",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="st_vqa",
            weight=0.05,
        ),
        dict(
            name="cauldron-plotqa",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="plotqa",
            weight=0.05,
        ),
        dict(
            name="cauldron-screen2words",
            hf_id="HuggingFaceM4/the_cauldron",
            hf_config="screen2words",
            weight=0.04,
        ),
    )
    text_replay_weight: float = 0.50


_MIDTRAIN_V5_DATASETS: list[dict] = [
    # 1. Math & Formal Logic (0.20)
    dict(name="nemotron-cc-math-4plus", hf_id="nvidia/Nemotron-CC-Math-v1",
         hf_config="4plus", weight=0.05),
    dict(name="nemotron-cc-math-mind", hf_id="nvidia/Nemotron-CC-Math-v1",
         hf_config="4plus_MIND", weight=0.03),
    dict(name="nemotron-mind", hf_id="nvidia/Nemotron-MIND", weight=0.02),
    dict(name="finemath-4plus", hf_id="HuggingFaceTB/finemath",
         hf_config="finemath-4plus", weight=0.03),
    dict(name="nemotron-math-textbooks",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
         hf_config="Nemotron-Pretraining-Math-Textbooks", weight=0.02),
    dict(name="nemotron-formal-logic",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.1",
         hf_config="Nemotron-Pretraining-Formal-Logic", weight=0.02),
    dict(name="openmathinstruct-2", hf_id="nvidia/OpenMathInstruct-2",
         format="openmath_instruct2", weight=0.03),
    # 2. Multi-Lang Code & SQL (0.20)
    dict(name="stack-v3", hf_id="HuggingFaceCode/stack-v3-train",
         format="stack_v3", weight=0.06),
    dict(name="opencodeinstruct", hf_id="nvidia/OpenCodeInstruct",
         format="io_pair", weight=0.04,
         filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]}),
    dict(name="nemotron-code-concepts",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.1",
         hf_config="Nemotron-Pretraining-Code-Concepts", weight=0.03),
    dict(name="nemotron-code-syn-qa",
         hf_id="nvidia/Nemotron-Pretraining-Code-v2",
         hf_config="Synthetic-Question-Answering", weight=0.02),
    dict(name="nemotron-code-review",
         hf_id="nvidia/Nemotron-Pretraining-Code-v2",
         hf_config="Synthetic-Code-Review", weight=0.02),
    dict(name="nemotron-scientific-coding",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
         hf_config="Nemotron-Pretraining-Scientific-Coding", weight=0.01),
    dict(name="synthetic-text-to-sql",
         hf_id="gretelai/synthetic_text_to_sql", weight=0.02),
    # 3. Legal, UK/EU & Privacy (0.14 — Parquet-native, excludes LegalBench-CUAD-v2)
    dict(name="nemotron-legal-casehold",
         hf_id="nvidia/Nemotron-Pretraining-Legal-v1",
         hf_config="Nemotron-Pretraining-Legal-CaseHOLD", weight=0.03),
    dict(name="nemotron-legal-ecfr",
         hf_id="nvidia/Nemotron-Pretraining-Legal-v1",
         hf_config="Nemotron-Pretraining-Legal-eCFR-QA", weight=0.02),
    dict(name="uk-hansard", hf_id="common-pile/uk_hansard", weight=0.03),
    dict(name="lexglue-eurlex", hf_id="coastalcph/lex_glue",
         hf_config="eurlex", weight=0.02),
    dict(name="regulations-filtered",
         hf_id="common-pile/regulations_filtered", weight=0.01),
    dict(name="caselaw-filtered",
         hf_id="common-pile/caselaw_access_project_filtered", weight=0.02),
    dict(name="nemotron-pii", hf_id="nvidia/Nemotron-PII",
         split="train", weight=0.01),
    # 4. Finance, Economics & Tables (0.14 — Parquet-native)
    dict(name="nemotron-finance-v1",
         hf_id="nvidia/Nemotron-SpecializedDomains-Finance-v1",
         jsonl_files="data/train.jsonl", weight=0.04),
    dict(name="nemotron-economics",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.1",
         hf_config="Nemotron-Pretraining-Economics", weight=0.03),
    dict(name="finance-instruct-500k",
         hf_id="Josephgflowers/Finance-Instruct-500k", weight=0.04),
    dict(name="flare-finqa", hf_id="ChanceFocus/flare-finqa",
         split="train", weight=0.03),
    # 5. STEM & Biomedical (0.12)
    dict(name="nemotron-stem-sft",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
         hf_config="Nemotron-Pretraining-STEM-SFT", weight=0.03),
    dict(name="nemotron-rqa",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
         hf_config="Nemotron-Pretraining-RQA", weight=0.03),
    dict(name="arxiv-filtered",
         hf_id="common-pile/arxiv_papers_filtered", weight=0.02),
    dict(name="pubmed-filtered",
         hf_id="common-pile/pubmed_filtered", weight=0.02),
    dict(name="stackexchange",
         hf_id="common-pile/stackexchange_filtered", weight=0.02),
    # 6. General Web & Synthetic Rephrases (0.12)
    dict(name="fineweb-edu", hf_id="HuggingFaceFW/fineweb-edu", weight=0.04),
    dict(name="nemotron-cc-hq-syn", hf_id="nvidia/Nemotron-CC-v2.1",
         hf_config="High-Quality-Synthetic", weight=0.04),
    dict(name="nemotron-cc-dqa", hf_id="nvidia/Nemotron-CC-v2.1",
         hf_config="High-Quality-DQA", weight=0.02),
    dict(name="nemotron-fact-seeking",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.2",
         hf_config="Nemotron-Pretraining-Fact-Seeking", weight=0.02),
    # 7. Long Structured PDFs (0.08)
    dict(name="finepdfs-edu", hf_id="HuggingFaceFW/finepdfs-edu",
         hf_config="eng_Latn", max_tokens=8192, weight=0.08),
]


class MidtrainV5Config(MidtrainConfig):
    """Widened 7-pillar midtrain: 20k-step 4K plateau + 3k-step 8K WSD cooldown.

    Phase 1 (`midtrain_v5`, steps 0..20,000) holds flat peak LR at seq_len=4096;
    Phase 2 (`cooldown_8k`, steps 20,000..23,000) aligns `wsd_decay_frac` with
    `seq_len=8192` at constant 270,336 tokens/step.
    """

    _total_steps: int = 23_000
    warmup_steps: int = 300
    wsd_decay_frac: float = 3_000 / 23_000
    dataloader_num_workers: int = 0
    wandb_run_name: str = "osrt-v7-midtrain-v5"

    _phase_spec: dict = {  # noqa: RUF012
        "midtrain_v5": {
            "frac": 20_000 / 23_000,
            "seq_len": 4096,
            "batch_size": 6,
            "grad_accum_steps": 11,
            "datasets": _MIDTRAIN_V5_DATASETS,
        },
        "cooldown_8k": {
            "frac": 3_000 / 23_000,
            "seq_len": 8192,
            "batch_size": 3,
            "grad_accum_steps": 11,
            "datasets": _MIDTRAIN_V5_DATASETS,
        },
    }


_KNOWLEDGE_MIDTRAIN_DATASETS: list[dict] = [
    # 1. Math & Logic (0.220)
    dict(name="nemotron-cc-math-4plus", hf_id="nvidia/Nemotron-CC-Math-v1",
         hf_config="4plus", weight=0.060),
    dict(name="nemotron-cc-math-mind", hf_id="nvidia/Nemotron-CC-Math-v1",
         hf_config="4plus_MIND", weight=0.030),
    dict(name="finemath-4plus", hf_id="HuggingFaceTB/finemath",
         hf_config="finemath-4plus", weight=0.040),
    dict(name="megamath-web-pro", hf_id="LLM360/MegaMath",
         data_files="megamath-web-pro/*.parquet", weight=0.030),
    dict(name="openmathinstruct-2", hf_id="nvidia/OpenMathInstruct-2",
         format="openmath_instruct2", weight=0.040),
    dict(name="numinamath-1.5", hf_id="AI-MO/NuminaMath-1.5",
         format="magicoder_oss",
         filter={"problem_is_valid": "Yes", "solution_is_valid": "Yes"},
         weight=0.020),
    # 2. Code: Python/PyTorch/ML, Rust, Go & Systems (0.260)
    dict(name="stack-v3", hf_id="HuggingFaceCode/stack-v3-train",
         format="stack_v3", weight=0.050),
    dict(name="stack-edu-python", hf_id="affjljoo3581/stack-edu",
         data_files="Python/*.parquet",
         filter={"license_type": "permissive", "download_success": True},
         weight=0.040),
    dict(name="stack-edu-rust", hf_id="affjljoo3581/stack-edu",
         data_files="Rust/*.parquet",
         filter={"license_type": "permissive", "download_success": True},
         weight=0.030),
    dict(name="stack-edu-go", hf_id="affjljoo3581/stack-edu",
         data_files="Go/*.parquet",
         filter={"license_type": "permissive", "download_success": True},
         weight=0.025),
    dict(name="starcoder2-ir-rust", hf_id="bigcode/starcoder2data-extras",
         hf_config="ir_rust", weight=0.010),
    dict(name="starcoder2-docs", hf_id="bigcode/starcoder2data-extras",
         hf_config="documentation", weight=0.015),
    dict(name="starcoder2-kaggle", hf_id="bigcode/starcoder2data-extras",
         hf_config="kaggle", weight=0.010),
    dict(name="nemotron-sci-coding",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
         hf_config="Nemotron-Pretraining-Scientific-Coding", weight=0.020),
    dict(name="opc-package-instruct", hf_id="OpenCoder-LLM/opc-sft-stage2",
         hf_config="package_instruct", weight=0.015),
    dict(name="opencodeinstruct", hf_id="nvidia/OpenCodeInstruct",
         format="io_pair", weight=0.020,
         filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]}),
    dict(name="nemotron-code-syn-qa",
         hf_id="nvidia/Nemotron-Pretraining-Code-v2",
         hf_config="Synthetic-Question-Answering", weight=0.010),
    dict(name="nemotron-code-review",
         hf_id="nvidia/Nemotron-Pretraining-Code-v2",
         hf_config="Synthetic-Code-Review", weight=0.010),
    dict(name="synthetic-text-to-sql",
         hf_id="gretelai/synthetic_text_to_sql", weight=0.005),
    # 3. Science & STEM (0.160)
    dict(name="pes2o-filtered", hf_id="common-pile/peS2o_filtered",
         weight=0.040),
    dict(name="arxiv-filtered", hf_id="common-pile/arxiv_papers_filtered",
         weight=0.025),
    dict(name="pubmed-filtered", hf_id="common-pile/pubmed_filtered",
         weight=0.025),
    dict(name="nemotron-stem-sft",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
         hf_config="Nemotron-Pretraining-STEM-SFT", weight=0.025),
    dict(name="nemotron-rqa",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
         hf_config="Nemotron-Pretraining-RQA", weight=0.020),
    dict(name="cosmopedia-openstax", hf_id="HuggingFaceTB/cosmopedia",
         hf_config="openstax", weight=0.015),
    dict(name="cosmopedia-stanford", hf_id="HuggingFaceTB/cosmopedia",
         hf_config="stanford", weight=0.010),
    # 4. General Knowledge & Reasoning (0.220)
    dict(name="fineweb-edu", hf_id="HuggingFaceFW/fineweb-edu",
         weight=0.060),
    dict(name="nemotron-cc-hq-syn", hf_id="nvidia/Nemotron-CC-v2.1",
         hf_config="High-Quality-Synthetic", weight=0.050),
    dict(name="nemotron-cc-dqa", hf_id="nvidia/Nemotron-CC-v2.1",
         hf_config="High-Quality-DQA", weight=0.020),
    dict(name="cosmopedia-v2", hf_id="HuggingFaceTB/smollm-corpus",
         hf_config="cosmopedia-v2", weight=0.030),
    dict(name="wikipedia-en", hf_id="wikimedia/wikipedia",
         hf_config="20231101.en", weight=0.030),
    dict(name="nemotron-fact-seeking",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.2",
         hf_config="Nemotron-Pretraining-Fact-Seeking", weight=0.015),
    dict(name="nemotron-mcq",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.2",
         hf_config="Nemotron-Pretraining-Multiple-Choice", weight=0.015),
    # 5. UK Regulated Industries (0.140)
    dict(name="uk-legislation", hf_id="santoshtyss/uk_legislation",
         weight=0.025),
    dict(name="uk-hansard", hf_id="common-pile/uk_hansard", weight=0.020),
    dict(name="govuk-policy-qa", hf_id="i-dot-ai/govuk-policy-qa-pairs",
         weight=0.015),
    dict(name="lexglue-eurlex", hf_id="coastalcph/lex_glue",
         hf_config="eurlex", weight=0.010),
    dict(name="lexglue-ledgar", hf_id="coastalcph/lex_glue",
         hf_config="ledgar", weight=0.010),
    dict(name="nemotron-finance-v1",
         hf_id="nvidia/Nemotron-SpecializedDomains-Finance-v1",
         jsonl_files="data/train.jsonl", weight=0.020),
    dict(name="finance-instruct-500k",
         hf_id="Josephgflowers/Finance-Instruct-500k", weight=0.015),
    dict(name="flare-finqa", hf_id="ChanceFocus/flare-finqa",
         split="train", weight=0.005),
    dict(name="nemotron-economics",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1.1",
         hf_config="Nemotron-Pretraining-Economics", weight=0.010),
    dict(name="nemotron-pii", hf_id="nvidia/Nemotron-PII",
         split="train", weight=0.010),
]


_KNOWLEDGE_EVAL_SUITES: dict[str, list[dict]] = {
    "math": [
        dict(
            name="automath-web",
            hf_id="math-ai/AutoMathText",
            hf_config="web-0.80-to-1.00",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.35,
        ),
        dict(
            name="megamath-qa",
            hf_id="LLM360/MegaMath",
            data_files="megamath-qa/llama-3.3/*.parquet",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.30,
        ),
        dict(
            name="nemotron-math-medium",
            hf_id="nvidia/Nemotron-Math-v2",
            split="medium",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.35,
        ),
    ],
    "code": [
        dict(
            name="codeparrot-python-valid",
            hf_id="codeparrot/codeparrot-clean-valid",
            filter={
                "license": [
                    "mit",
                    "apache-2.0",
                    "bsd-3-clause",
                    "bsd-2-clause",
                    "isc",
                ],
            },
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.25,
        ),
        dict(
            name="pytorch-code",
            hf_id="Monster-Code/Pytorch-Code-10K",
            format="stack_code",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.15,
        ),
        dict(
            name="stack-rust-test",
            hf_id="ammarnasr/the-stack-rust-clean",
            split="test",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.25,
        ),
        dict(
            name="stack-go-test",
            hf_id="lqdunxgx2005/golang-test-from-the-stack",
            split="test",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.25,
        ),
        dict(
            name="synthetic-sql-test",
            hf_id="gretelai/synthetic_text_to_sql",
            split="test",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.10,
        ),
    ],
    "science": [
        dict(
            name="libretexts-stem",
            hf_id="common-pile/libretexts_filtered",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.35,
        ),
        dict(
            name="arxiv-latex",
            hf_id="bigcode/starcoder2data-extras",
            hf_config="arxiv",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.30,
        ),
        dict(
            name="medical-textbooks",
            hf_id="MedRAG/textbooks",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.20,
        ),
        dict(
            name="open-access-books",
            hf_id="common-pile/doab_filtered",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.15,
        ),
    ],
    "uk_regulated": [
        dict(
            name="uk-legislation-val",
            hf_id="santoshtyss/uk_legislation",
            split="validation",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.25,
        ),
        dict(
            name="govuk-policy-val",
            hf_id="i-dot-ai/govuk-policy-qa-pairs",
            split="val",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.20,
        ),
        dict(
            name="lexglue-eurlex-val",
            hf_id="coastalcph/lex_glue",
            hf_config="eurlex",
            split="validation",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.15,
        ),
        dict(
            name="lexglue-ledgar-val",
            hf_id="coastalcph/lex_glue",
            hf_config="ledgar",
            split="validation",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.15,
        ),
        dict(
            name="flare-finqa-test",
            hf_id="ChanceFocus/flare-finqa",
            split="test",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.15,
        ),
        dict(
            name="nemotron-pii-test",
            hf_id="nvidia/Nemotron-PII",
            split="test",
            max_tokens=8192,
            shuffle_buffer_size=128,
            weight=0.10,
        ),
    ],
}


class KnowledgeMidtrainConfig(MidtrainV5Config):
    """Five-pillar, 43-stream commercial-clean knowledge extension midtrain.

    Single uninterrupted WSD plateau (`250,000` steps at `270,336` tok/step)
    stopped between Colab legs via `--stop-step`, with cooldown branches forked
    via `--cooldown-steps` without re-warming the optimiser.
    """

    _total_steps: int = 250_000
    warmup_steps: int = 1_000
    lr_schedule: str = "wsd"
    wsd_decay_frac: float = 0.12
    peak_lr: float = 4e-5
    min_lr: float = 4e-6
    muon_lr: float = 1.2e-3
    muon_min_lr: float = 1.2e-4
    weight_decay: float = 0.2
    eval_at_start: bool = True
    eval_interval: int = 500
    ckpt_interval: int = 500
    eval_suite_steps: int = 8
    eval_suites: dict[str, list[dict]] = _KNOWLEDGE_EVAL_SUITES  # noqa: RUF012
    dataloader_num_workers: int = 0
    wandb_run_name: str = "osrt-knowledge-midtrain"

    _phase_spec: dict = {  # noqa: RUF012
        "knowledge_midtrain": {
            "frac": 1.0,
            "seq_len": 4096,
            "batch_size": 6,
            "grad_accum_steps": 11,
            "datasets": _KNOWLEDGE_MIDTRAIN_DATASETS,
        },
    }


class FullSFTV2Config(FullSFTConfig):
    """Unified 64K packed SFT v2 with FlexAttention document-boundary isolation
    and per-document RoPE position resets (`pack_doc_boundaries=True`).

    Trains directly at `seq_len=65,536` (`4 x 1 x 65,536 = 262,144` tok/step on
    B200 192 GB; use `--micro-batch-scale 0.5` on 96 GB cards) so short chats
    pack cleanly with zero cross-dialogue bleed while full-length agentic traces
    (`Open-SWE-Traces`, `local-agent-traces` 36/36), `LongWriter`, `LongCite-45k`,
    and `nemotron-long-transduction` run intact up to 64K under the model's
    `256K` YaRN calibration from step 0.
    """

    _total_steps: int = 3_000
    warmup_steps: int = 150
    eval_seq_len: int = 8192
    eval_batch_size: int = 2
    sft_eval_seq_len: int = 65_536
    sft_eval_batch_size: int = 1
    sft_eval_steps: int = 4
    gradient_checkpointing: bool = True
    pack_doc_boundaries: bool = True
    max_position_embeddings: int = 262_144
    rope_theta: float = 10_000.0
    rope_scaling: dict | None = {  # noqa: RUF012
        "type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
    }
    attn_mscale: float = 1.0
    fused_cross_entropy_chunks: int = 64
    loop_sliding_window: int | None = 8192
    wandb_run_name: str = "osrt-v7-full-sft-v2-64k"

    _phase_spec: dict = {  # noqa: RUF012
        "sft": {
            "frac": 1.0,
            "seq_len": 65_536,
            "batch_size": 4,
            "grad_accum_steps": 1,
            "datasets": [
                # 1. System-Conditioned General, Multi-Turn IF & Length Control (0.165)
                dict(name="dolci-instruct", hf_id="allenai/Dolci-Instruct-SFT",
                     format="sft", weight=0.055, max_tokens=8192, skip=500),
                dict(name="nemotron-if-chat-v4-len",
                     hf_id="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4",
                     jsonl_files="data/instruction_following_for_response_length_control.jsonl",
                     format="sft", weight=0.04, max_tokens=8192, skip=200),
                dict(name="nemotron-if-chat-v4-mt",
                     hf_id="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4",
                     jsonl_files="data/multi_turn_instruction_following.jsonl",
                     format="sft", weight=0.04, max_tokens=8192, skip=200),
                dict(name="smoltalk2-personas-if", hf_id="HuggingFaceTB/smoltalk2",
                     hf_config="SFT",
                     split="tulu_3_sft_personas_instruction_following_no_think",
                     format="sft", weight=0.03, max_tokens=8192, skip=500),
                # 2. Long-Context & Co-Resident Long-Output Generation (0.150)
                dict(name="longwriter-6k", hf_id="zai-org/LongWriter-6k",
                     format="sft", weight=0.05, max_tokens=65_536,
                     no_split_pack=True, skip=200),
                dict(name="longcite-45k", hf_id="zai-org/LongCite-45k",
                     format="sft", weight=0.05, max_tokens=65_536,
                     no_split_pack=True, skip=200),
                dict(name="nemotron-long-transduction",
                     hf_id="nvidia/Nemotron-SFT-Long-Context-Transduction-v1",
                     format="sft", weight=0.05, max_tokens=65_536,
                     no_split_pack=True, skip=200),
                # 3. Multi-Turn Agentic, SWE Harness, Tool Use & Restraint (0.250)
                dict(name="when2call-sft", hf_id="nvidia/When2Call",
                     hf_config="train_sft",
                     format="sft", weight=0.02, max_tokens=4096, skip=200),
                dict(name="nemotron-agentic-v4-tools",
                     hf_id="nvidia/Nemotron-SFT-Agentic-v4",
                     jsonl_files="data/tool_calling.jsonl",
                     format="sft", weight=0.055, max_tokens=16_384, skip=500),
                dict(name="nemotron-agentic-v4-knowledge",
                     hf_id="nvidia/Nemotron-SFT-Agentic-v4",
                     jsonl_files="data/knowledge_agent.jsonl",
                     format="sft", weight=0.045, max_tokens=65_536,
                     no_split_pack=True, skip=200),
                dict(name="open-swe-traces",
                     hf_id="nvidia/Open-SWE-Traces",
                     data_files=[
                         "data/claudecode/qwen38_flash_next/swe-rebench-v2/thinking-low/*.parquet",
                         "data/opencode/qwen38_flash_next/swe-rebench-v2/thinking-low/*.parquet",
                     ],
                     format="sft", weight=0.055, max_tokens=65_536,
                     no_split_pack=True, max_think_tokens=2048, skip=200),
                dict(name="hermes-function-calling",
                     hf_id="NousResearch/hermes-function-calling-v1",
                     hf_config="func_calling",
                     format="sft", weight=0.015, max_tokens=8192, skip=500),
                dict(name="xlam-function-calling",
                     hf_id="Salesforce/xlam-function-calling-60k",
                     format="sft", weight=0.02, max_tokens=4096, skip=500),
                dict(name="nemotron-terminal-easy",
                     hf_id="nvidia/Nemotron-Terminal-Corpus",
                     hf_config="skill_based_easy",
                     format="sft", weight=0.035, max_tokens=16_384, skip=200),
                dict(name="local-agent-traces",
                     hf_id="HallD/osrt-local-agent-traces-v1",
                     jsonl_files="local_agent_traces.jsonl",
                     format="sft", weight=0.005, max_tokens=65_536,
                     no_split_pack=True, skip=2, max_epochs=4),
                # 4. Concise Code & SQL (0.140)
                dict(name="opencodeinstruct", hf_id="nvidia/OpenCodeInstruct",
                     format="sft", weight=0.08, max_tokens=4096, skip=500,
                     filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]}),
                dict(name="opc-educational", hf_id="OpenCoder-LLM/opc-sft-stage2",
                     hf_config="educational_instruct",
                     format="sft", weight=0.03, max_tokens=4096, skip=200),
                dict(name="synthetic-text-to-sql",
                     hf_id="gretelai/synthetic_text_to_sql",
                     format="sft", weight=0.03, max_tokens=4096, skip=200),
                # 5. Regulated Finance, Grounded Legal & EU Multilingual (0.104)
                dict(name="nemotron-finance-doc-grounded",
                     hf_id="nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
                     jsonl_files="final_result_sft_kept.jsonl",
                     format="sft", weight=0.043, max_tokens=16_384,
                     max_think_tokens=2048, skip=200),
                dict(name="nemotron-agentic-finance",
                     hf_id="nvidia/Nemotron-SFT-Agentic-Finance-v1",
                     format="sft", weight=0.02, max_tokens=16_384,
                     max_think_tokens=2048, skip=200),
                dict(name="legal-rag-grounded",
                     hf_id="reglab/legal_rag_hallucinations",
                     format="sft_legal_rag_grounded",
                     weight=0.001, max_tokens=8192, skip=100, max_epochs=4),
                dict(name="nemotron-multilingual-fr",
                     hf_id="nvidia/Nemotron-SFT-Multilingual-v1",
                     jsonl_files="data/super-v3_stem_fr_translated_postedit_final.jsonl",
                     format="sft", weight=0.02, max_tokens=8192,
                     max_think_tokens=3072, skip=200),
                dict(name="nemotron-multilingual-de",
                     hf_id="nvidia/Nemotron-SFT-Multilingual-v1",
                     jsonl_files="data/super-v3_math_de_translated_final.jsonl",
                     format="sft", weight=0.02, max_tokens=8192,
                     max_think_tokens=3072, skip=200),
                # 6. Verified Short-Think (`<=2048` tok) & Backtracking (0.130)
                dict(name="acereason-sft", hf_id="nvidia/AceReason-1.1-SFT",
                     format="sft", weight=0.03, max_tokens=4096,
                     max_think_tokens=2048, skip=500),
                dict(name="nemotron-sft-math-v4",
                     hf_id="nvidia/Nemotron-SFT-Math-v4",
                     format="sft", weight=0.04, max_tokens=8192,
                     max_think_tokens=2048, skip=500),
                dict(name="openmathinstruct-2", hf_id="nvidia/OpenMathInstruct-2",
                     format="sft", weight=0.04, max_tokens=4096, skip=500),
                dict(name="countdown-backtracking",
                     hf_id="yangxw/countdown-backtracking",
                     format="sft_countdown_backtrack",
                     weight=0.02, max_tokens=4096,
                     max_think_tokens=2048, skip=200),
                # 7. Grounded Truthfulness, Abstention & Anti-Sycophancy (0.011)
                dict(name="anti-sycophancy",
                     hf_id="DataCreatorAI/Anti-Sycophancy-DPO",
                     format="sft", weight=0.005, max_tokens=4096, skip=100,
                     max_epochs=4),
                dict(name="nemotron-qa-abstention",
                     hf_id="nvidia/Nemotron-RL-QA-Abstention-v1",
                     format="sft_qa_abstention",
                     weight=0.006, max_tokens=4096, skip=150, max_epochs=4),
                # 8. Safety & Benign Over-Refusal Cure (0.050)
                dict(name="nemotron-safety-v2",
                     hf_id="nvidia/Nemotron-SFT-Safety-v2",
                     jsonl_files="data/train.jsonl",
                     format="sft", weight=0.03, max_tokens=4096,
                     max_think_tokens=2048, skip=200),
                dict(name="smoltalk2-systemchats",
                     hf_id="HuggingFaceTB/smoltalk2",
                     hf_config="SFT",
                     split="smoltalk_smollm3_systemchats_30k_no_think",
                     format="sft", weight=0.02, max_tokens=4096, skip=200),
            ],
        },
    }


# ── Track LC: Progressive Base Context Ladder (32K -> 128K -> 256K) ────────
# 60% naturally long-document corpora + 40% midtrain_v5 anti-forgetting replay.
# Every source is live-verified with TokenStream / render_chat.
_LONG_CONTEXT_DATASETS: list[dict] = [
    # Long-document pillar (0.60)
    dict(name="finepdfs-edu-full", hf_id="HuggingFaceFW/finepdfs-edu",
         hf_config="eng_Latn", weight=0.18),
    dict(name="stack-v3-repos", hf_id="HuggingFaceCode/stack-v3-train",
         format="stack_v3", weight=0.14),
    dict(name="arxiv-full", hf_id="common-pile/arxiv_papers_filtered",
         weight=0.08),
    dict(name="uk-hansard-full", hf_id="common-pile/uk_hansard",
         weight=0.05),
    dict(name="caselaw-full", hf_id="common-pile/caselaw_access_project_filtered",
         weight=0.05),
    dict(name="regulations-full", hf_id="common-pile/regulations_filtered",
         weight=0.04),
    dict(name="nemotron-long-pg19",
         hf_id="nvidia/Nemotron-SFT-Long-Context-Translation-PG19-v1",
         jsonl_files="data/train.jsonl", weight=0.06),
    # Midtrain v5 anti-forgetting replay pillar (0.40)
    dict(name="fineweb-edu", hf_id="HuggingFaceFW/fineweb-edu", weight=0.08),
    dict(name="nemotron-cc-hq-syn", hf_id="nvidia/Nemotron-CC-v2.1",
         hf_config="High-Quality-Synthetic", weight=0.06),
    dict(name="nemotron-cc-math-4plus", hf_id="nvidia/Nemotron-CC-Math-v1",
         hf_config="4plus", weight=0.06),
    dict(name="nemotron-cc-math-mind", hf_id="nvidia/Nemotron-CC-Math-v1",
         hf_config="4plus_MIND", weight=0.03),
    dict(name="opencodeinstruct", hf_id="nvidia/OpenCodeInstruct",
         format="io_pair", weight=0.05,
         filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]}),
    dict(name="nemotron-stem-sft",
         hf_id="nvidia/Nemotron-Pretraining-Specialized-v1",
         hf_config="Nemotron-Pretraining-STEM-SFT", weight=0.03),
    dict(name="nemotron-finance-v1",
         hf_id="nvidia/Nemotron-SpecializedDomains-Finance-v1",
         jsonl_files="data/train.jsonl", weight=0.04),
    dict(name="nemotron-legal-casehold",
         hf_id="nvidia/Nemotron-Pretraining-Legal-v1",
         hf_config="Nemotron-Pretraining-Legal-CaseHOLD", weight=0.03),
    dict(name="pubmed-filtered", hf_id="common-pile/pubmed_filtered",
         weight=0.02),
]


class LongContext32KConfig(MidtrainConfig):
    """Track LC Stage 1: 8K -> 32K base context extension (ABF + YaRN).

    Constant 262,144 tokens/step (1 x 32,768 x 8), fits a single 96 GB GPU
    via chunked fused CE (16 chunks = 2,048 tok/chunk) + gradient checkpointing.
    """

    _total_steps: int = 1_000
    warmup_steps: int = 50
    lr_schedule: str = "wsd"
    wsd_decay_frac: float = 0.15
    peak_lr: float = 2e-5
    min_lr: float = 4e-6
    muon_lr: float = 6e-4
    muon_min_lr: float = 1.2e-4
    eval_at_start: bool = True
    eval_interval: int = 250
    ckpt_interval: int = 250
    log_interval: int = 25
    eval_seq_len: int = 8192
    eval_batch_size: int = 2
    dataloader_num_workers: int = 0
    gradient_checkpointing: bool = True
    max_position_embeddings: int = 32_768
    rope_theta: float = 10_000.0
    rope_scaling: dict | None = {  # noqa: RUF012
        "type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
    }
    attn_mscale: float = 1.0
    fused_cross_entropy_chunks: int = 16
    loop_sliding_window: int | None = None
    wandb_run_name: str = "osrt-v7-long-ctx-32k"

    _phase_spec: dict = {  # noqa: RUF012
        "long_ctx_32k": {
            "frac": 1.0,
            "seq_len": 32_768,
            "batch_size": 1,
            "grad_accum_steps": 8,
            "datasets": _LONG_CONTEXT_DATASETS,
        },
    }


class LongContext128KConfig(LongContext32KConfig):
    """Track LC Stage 2: 32K -> 128K base context extension (YaRN factor=16 + mscale)."""

    _total_steps: int = 1_000
    warmup_steps: int = 50
    ckpt_interval: int = 100
    lr_schedule: str = "wsd"
    wsd_decay_frac: float = 0.15
    peak_lr: float = 2e-5
    min_lr: float = 4e-6
    muon_lr: float = 6e-4
    muon_min_lr: float = 1.2e-4
    max_position_embeddings: int = 131_072
    rope_theta: float = 10_000.0
    rope_scaling: dict | None = {  # noqa: RUF012
        "type": "yarn",
        "factor": 16.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
    }
    fused_cross_entropy_chunks: int = 64
    loop_sliding_window: int | None = 8192
    wandb_run_name: str = "osrt-v7-long-ctx-128k"

    _phase_spec: dict = {  # noqa: RUF012
        "long_ctx_128k": {
            "frac": 1.0,
            "seq_len": 131_072,
            "batch_size": 1,
            "grad_accum_steps": 2,
            "datasets": _LONG_CONTEXT_DATASETS,
        },
    }


class LongContext256KConfig(LongContext128KConfig):
    """Track LC Stage 3: 128K -> 256K base extension + linear cooldown to 2e-6."""

    _total_steps: int = 500
    warmup_steps: int = 25
    lr_schedule: str = "wsd"
    wsd_decay_frac: float = 0.40
    peak_lr: float = 1.5e-5
    min_lr: float = 2e-6
    muon_lr: float = 4.5e-4
    muon_min_lr: float = 6e-5
    max_position_embeddings: int = 262_144
    rope_theta: float = 10_000.0
    rope_scaling: dict | None = {  # noqa: RUF012
        "type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
    }
    fused_cross_entropy_chunks: int = 64
    loop_sliding_window: int | None = 8192
    wandb_run_name: str = "osrt-v7-long-ctx-256k"

    _phase_spec: dict = {  # noqa: RUF012
        "long_ctx_256k": {
            "frac": 1.0,
            "seq_len": 262_144,
            "batch_size": 1,
            "grad_accum_steps": 1,
            "datasets": _LONG_CONTEXT_DATASETS,
        },
    }


class FullSFTLongConfig(FullSFTV2Config):
    """Track A Stage 2: 64K packed SFT uncapping long-output and agentic datasets."""

    _total_steps: int = 1_000
    warmup_steps: int = 50
    peak_lr: float = 1e-5
    min_lr: float = 1e-6
    muon_lr: float = 3e-4
    muon_min_lr: float = 3e-5
    eval_seq_len: int = 8192
    eval_batch_size: int = 2
    gradient_checkpointing: bool = True
    max_position_embeddings: int = 262_144
    rope_theta: float = 10_000.0
    rope_scaling: dict | None = {  # noqa: RUF012
        "type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
    }
    fused_cross_entropy_chunks: int = 32
    loop_sliding_window: int | None = 8192
    wandb_run_name: str = "osrt-v7-full-sft-long-64k"

    _phase_spec: dict = {  # noqa: RUF012
        "sft": {
            "frac": 1.0,
            "seq_len": 65_536,
            "batch_size": 1,
            "grad_accum_steps": 4,
            "datasets": [
                {
                    **d,
                    "max_tokens": (
                        65_536
                        if d["name"] in {
                            "longwriter-6k",
                            "longcite-45k",
                            "nemotron-long-transduction",
                            "nemotron-long-pg19",
                            "nemotron-agentic-v4-knowledge",
                            "open-swe-traces",
                            "local-agent-traces",
                        }
                        else d.get("max_tokens", 8192)
                    ),
                }
                for d in FullSFTV2Config._phase_spec["sft"]["datasets"]
            ],
        },
    }


class LongRAGRefreshConfig(FullSFTV2Config):
    """Targeted 300-step 128K Long-RAG + Tool-Restraint SFT refresh.

    Addresses the two post-`full_sft_v2` gaps identified by the eval matrix:
      1. `64K–128K` RULER drop caused by 90%+ short packed docs during 64K SFT:
         52% genuine `16K–128K` grounded multi-doc RAG / citation / long-output
         SFT (`LongBlocks`, `LongCite-45k`, `LongAlign-10k`, `PG19-Trans`,
         `LongWriter-6k`) packed intact at `seq_len=131,072` (`bs=1, ga=2`,
         `262,144` tok/step) under the model's `256K` YaRN calibration.
      2. Compulsive tool calling & over-refusal: 20% tool restraint + accurate
         multi-tool selection (`sft_unused_tools` direct answers with unused
         `Available tools:`, fixed `When2Call`, `Nemotron-SFT-Agentic-v4` tools,
         `Nemotron-RL-QA-Abstention-v1`, `Anti-Sycophancy-DPO`), plus 28%
         concise no-think IF/code/math/SWE anti-forgetting replay.
    """

    _total_steps: int = 300
    warmup_steps: int = 25
    lr_schedule: str = "cosine"
    peak_lr: float = 8e-6
    min_lr: float = 1e-6
    muon_lr: float = 2.4e-4
    muon_min_lr: float = 3e-5
    eval_at_start: bool = True
    eval_interval: int = 150
    ckpt_interval: int = 150
    log_interval: int = 10
    eval_seq_len: int = 8192
    eval_batch_size: int = 2
    sft_eval_seq_len: int = 65_536
    sft_eval_batch_size: int = 1
    sft_eval_steps: int = 4
    gradient_checkpointing: bool = True
    pack_doc_boundaries: bool = True
    max_position_embeddings: int = 262_144
    rope_theta: float = 10_000.0
    rope_scaling: dict | None = {  # noqa: RUF012
        "type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
    }
    attn_mscale: float = 1.0
    fused_cross_entropy_chunks: int = 64
    loop_sliding_window: int | None = 8192
    wandb_run_name: str = "osrt-v7-long-rag-refresh-128k"

    _phase_spec: dict = {  # noqa: RUF012
        "sft": {
            "frac": 1.0,
            "seq_len": 131_072,
            "batch_size": 1,
            "grad_accum_steps": 2,
            "datasets": [
                # 1. Genuine 16K–128K Long-RAG, Citation, Alignment & Long Output (0.52)
                dict(
                    name="longblocks-128k",
                    hf_id="utter-project/LongBlocks",
                    format="sft_longblocks",
                    weight=0.18,
                    min_tokens=16_384,
                    max_tokens=131_072,
                    no_split_pack=True,
                    shuffle_buffer_size=128,
                    skip=200,
                ),
                dict(
                    name="longcite-45k-128k",
                    hf_id="zai-org/LongCite-45k",
                    jsonl_files="long.jsonl",
                    format="sft",
                    weight=0.14,
                    min_tokens=16_384,
                    max_tokens=131_072,
                    no_split_pack=True,
                    shuffle_buffer_size=128,
                    skip=200,
                ),
                dict(
                    name="longalign-10k-128k",
                    hf_id="zai-org/LongAlign-10k",
                    jsonl_files="long.jsonl",
                    format="sft",
                    weight=0.08,
                    min_tokens=16_384,
                    max_tokens=131_072,
                    no_split_pack=True,
                    shuffle_buffer_size=128,
                    skip=200,
                ),
                dict(
                    name="nemotron-long-pg19-128k",
                    hf_id="nvidia/Nemotron-SFT-Long-Context-Translation-PG19-v1",
                    jsonl_files="data/train.jsonl",
                    format="sft",
                    weight=0.06,
                    min_tokens=32_768,
                    max_tokens=131_072,
                    no_split_pack=True,
                    shuffle_buffer_size=128,
                    skip=200,
                ),
                dict(
                    name="longwriter-6k",
                    hf_id="zai-org/LongWriter-6k",
                    format="sft",
                    weight=0.06,
                    max_tokens=32_768,
                    no_split_pack=True,
                    shuffle_buffer_size=256,
                    skip=200,
                ),
                # 2. Tool Restraint, Multi-Tool Selection & Epistemic Abstention (0.20)
                dict(
                    name="dolci-unused-tools",
                    hf_id="allenai/Dolci-Instruct-SFT",
                    format="sft_unused_tools",
                    weight=0.06,
                    max_tokens=8192,
                    skip=500,
                ),
                dict(
                    name="when2call-sft",
                    hf_id="nvidia/When2Call",
                    hf_config="train_sft",
                    format="sft",
                    weight=0.04,
                    max_tokens=4096,
                    skip=200,
                ),
                dict(
                    name="nemotron-agentic-v4-tools",
                    hf_id="nvidia/Nemotron-SFT-Agentic-v4",
                    jsonl_files="data/tool_calling.jsonl",
                    format="sft",
                    weight=0.06,
                    max_tokens=16_384,
                    skip=500,
                ),
                dict(
                    name="nemotron-qa-abstention",
                    hf_id="nvidia/Nemotron-RL-QA-Abstention-v1",
                    format="sft_qa_abstention",
                    weight=0.025,
                    max_tokens=4096,
                    skip=150,
                    max_epochs=4,
                ),
                dict(
                    name="anti-sycophancy",
                    hf_id="DataCreatorAI/Anti-Sycophancy-DPO",
                    format="sft",
                    weight=0.015,
                    max_tokens=4096,
                    skip=100,
                    max_epochs=4,
                ),
                # 3. Concise No-Think IF, Code, Math & Agentic Replay (0.28)
                dict(
                    name="dolci-instruct",
                    hf_id="allenai/Dolci-Instruct-SFT",
                    format="sft",
                    weight=0.06,
                    max_tokens=8192,
                    skip=500,
                ),
                dict(
                    name="nemotron-if-chat-v4-len",
                    hf_id="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4",
                    jsonl_files="data/instruction_following_for_response_length_control.jsonl",
                    format="sft",
                    weight=0.04,
                    max_tokens=8192,
                    skip=200,
                ),
                dict(
                    name="nemotron-if-chat-v4-mt",
                    hf_id="nvidia/Nemotron-SFT-Instruction-Following-Chat-v4",
                    jsonl_files="data/multi_turn_instruction_following.jsonl",
                    format="sft",
                    weight=0.04,
                    max_tokens=8192,
                    skip=200,
                ),
                dict(
                    name="opencodeinstruct",
                    hf_id="nvidia/OpenCodeInstruct",
                    format="sft",
                    weight=0.06,
                    max_tokens=4096,
                    skip=500,
                    filter={"average_test_score": ["1.0", "1", "1.00", 1.0, 1]},
                ),
                dict(
                    name="openmathinstruct-2",
                    hf_id="nvidia/OpenMathInstruct-2",
                    format="sft",
                    weight=0.05,
                    max_tokens=4096,
                    skip=500,
                ),
                dict(
                    name="open-swe-traces",
                    hf_id="nvidia/Open-SWE-Traces",
                    data_files=[
                        "data/claudecode/qwen38_flash_next/swe-rebench-v2/thinking-low/*.parquet",
                        "data/opencode/qwen38_flash_next/swe-rebench-v2/thinking-low/*.parquet",
                    ],
                    format="sft",
                    weight=0.03,
                    max_tokens=131_072,
                    no_split_pack=True,
                    max_think_tokens=2048,
                    skip=200,
                ),
            ],
        },
    }
