"""Configuration for OSRT — sparse MoE + depth recurrence, no dense FFN.

Physical blocks × recursive loops = effective layers (3 × 6 = 18 in v7).
MoE only: 1 shared expert (always on) + routed experts, top-k. Switch-style
balance loss (minimises at uniform without enforcing it) plus a per-expert
balance-bias controller (Quantile Balancing in v7). Annealed Gumbel top-k
noise in early training; orthogonal per-expert initialisation.

The DEFAULTS below are the v5/v6 shape kept for reproduction of those runs.
The committed v7 shape lives in `osrt.presets.OSRT_V7` — build models from
there. Parameter counts are deliberately not stated anywhere in this file;
`scripts/compute_budget.py` is the only trusted source (CLAUDE.md).
"""

import warnings

from transformers import PretrainedConfig


class OSRTConfig(PretrainedConfig):
    """HuggingFace-compatible config for OSRT.

    Design lessons from v4:
      - Dense FFN made MoE optional → removed
      - Importance loss minimises at uniform → replaced with Switch balance
      - Tight capacity cap hid router decisions → factor 2.0, near-zero overflow
      - Soft warmup + blend didn't prevent collapse → no all-expert soft path
      - Small experts (1024 hidden) × many (11) couldn't specialise → 2048 × 8
      - Top-2 is fine — v4's real issues were the above, not top-k itself
        (Mixtral uses top-2 of 8 successfully with Switch balance + no dense FFN)
    """

    model_type = "osrt"

    def __init__(
        self,
        # Core dimensions (unchanged from v4)
        dim: int = 1536,
        heads: int = 24,
        head_dim: int = 64,
        # GQA: query heads share num_kv_heads K/V heads (groups of
        # heads // num_kv_heads). None → num_kv_heads = heads (no grouping).
        # The K/V are derived from a single compressed latent (MLA-style):
        # we cache only that latent and recompute K and V from it, so the
        # cache is ~half a full K+V cache regardless of the GQA ratio.
        num_kv_heads: int | None = None,
        vocab_size: int = 32768,
        real_vocab_size: int = 32768,

        # Recursive structure (unchanged from v4)
        num_blocks: int = 3,
        recursive_loops: int = 6,
        # Per-effective-layer HRA adapters — OSRT's mechanism for letting
        # weight-tied blocks behave differently at different loops. MoEUT
        # solves the same problem with layer GROUPING and no adapters
        # (roadmap §17.2); use_hra=False is the ablation arm that asks whether
        # the adapters add anything over the grouping the 3 blocks already are.
        use_hra: bool = True,
        adapter_rank: int = 16,
        adapter_alpha: float = 16.0,


        # SwiGLU stability clamp applied inside every expert (shared + routed).
        # None disables it (bit-identical to the un-clamped path).
        swiglu_clamp: float | None = None,

        # SiTU-GLU (Kimi K3 §2.3.2): a smooth-capped GLU that bounds both the
        # gate's linear factor and the up branch so |expert output| <=
        # situ_beta_gate * situ_beta_up. It is a differentiable alternative to
        # the hard swiglu_clamp above (keeps nonzero gradients away from the
        # cap). When True it REPLACES SwiGLU + swiglu_clamp in every expert.
        # Adds NO parameters, so a checkpoint loads identically under either
        # setting — a pure activation swap, which makes it a clean A/B toggle.
        situ_glu: bool = False,
        situ_beta_gate: float = 4.0,
        situ_beta_up: float = 25.0,

        # Attention sink (docs/ARCHITECTURE.md §6.6). When True, each RecursiveBlock
        # carries a per-head learnable sink logit that is added to the softmax
        # DENOMINATOR only (the sink has a zero "value", so it never contributes
        # to the output). This lets a query's attention weights sum to < 1 —
        # the head can attend to "nothing" when no key is relevant. False keeps
        # the exact F.scaled_dot_product_attention path (bit-identical to before).
        attention_sink: bool = False,

        # --- MoE (v5 architecture) ---
        # No dense FFN. Shared expert replaces it at larger hidden size.
        # 8 routed experts × hidden 2048, top-2 (Mixtral-style).
        num_routed_experts: int = 8,
        top_k_experts: int = 2,
        expert_hidden: int = 2048,          # routed experts
        shared_expert_hidden: int = 4096,   # shared expert (replaces dense FFN)
        # B4: grouped-GEMM MoE dispatch. False → the per-expert .nonzero()
        # loop (correct, but the data-dependent .nonzero() is the ONLY
        # torch.compile graph break in the model). True → sort pairs by expert
        # + one grouped GEMM (torch._grouped_mm on CUDA, loop-of-matmuls
        # reference on CPU), dropless. Off by default; turn on for compiled
        # GPU training to get a fullgraph compile.
        moe_grouped_gemm: bool = False,

        # --- Routing (Switch-style + explicit load controller) ---
        # Balance loss: num_experts * sum(f_i * p_i) where
        #   f_i = fraction of tokens routed to expert i (hard assignment)
        #   p_i = mean softmax prob for expert i
        # Minimised at uniform for BOTH f and p. Unlike importance loss,
        # this penalises imbalance without forcing the router to produce
        # uniform probabilities — the router can develop sharp preferences
        # as long as tokens are roughly evenly distributed across experts.
        #
        # v5 sanity runs showed the original Switch default (0.01) let the
        # 8-expert router collapse to roughly two active experts. 0.03 moved
        # it to roughly three active experts without hurting task loss, but
        # the 1200-step sanity (W&B run 08o88sq0) showed partial collapse
        # resurfacing once LR reached ~25% of peak: drop rate 0.6%→12%,
        # clean marginal entropy 1.97→1.46, one expert to ~1.5% of tokens.
        # Bumped to 0.10 after sanity showed 0.03 was too weak. The
        # clean-path variant still collapsed, so this aux now acts on raw
        # pre-bias router logits while the explicit bias controller below
        # handles deployed clean-routing load.
        router_aux_loss_coeff: float = 0.10,

        # --- Router Z-loss (numerical safety + early router health) ---
        # Penalty on the router's pre-softmax log-partition:
        #   L_z = mean_token (logsumexp(router_logits))^2
        # Two effects: (1) keeps logit magnitudes bounded so bf16/fp8
        # softmax exponentials don't overflow, and (2) keeps early
        # softmax distributions flatter, so cold experts retain a
        # non-zero gradient through the LR warmup. The standard ST-MoE
        # value is ~1e-3; small enough not to compete with task loss but
        # large enough to keep raw logit magnitudes O(1).
        router_z_loss_coeff: float = 1e-3,

        # --- Sequence-wise balance loss (DeepSeek-V3 §5.2) ---
        # Per-sequence Switch-style loss penalising imbalance INSIDE a
        # single sequence. Useful at long context where one document can
        # dominate one micro-batch even when the global batch is
        # balanced. Default 0.0 — opt in once the global aux is stable.
        # When non-zero, a small value (1e-3 to 1e-2) is enough; the
        # global aux loss does the heavy lifting.
        router_seq_balance_loss_coeff: float = 0.0,

        # --- Per-loop auxiliary LM-head loss (architecture fix) ---
        # When > 0, an aux CE loss is computed on the hidden state at
        # the END of each recursive loop except the last one, by
        # applying norm_out + (weight-tied) LM head and comparing to
        # the same next-token labels. Each per-loop loss is added to
        # the main loss with this weight. Forces gradient signal into
        # intermediate loops that would otherwise collapse to "minor
        # refinement" mode (see probe_recursion findings 2026-06-05).
        # Total aux contribution scales with (n_loops - 1) × weight;
        # at 6 loops and weight 0.1 the aux block is +0.5× main loss
        # which is large enough to drive learning without overpowering
        # the primary objective. Set to 0 to disable.
        aux_loop_loss_weight: float = 0.0,

        # --- Per-loop aux weights (optional override) ---
        # If set (length must equal recursive_loops - 1), overrides
        # the uniform aux_loop_loss_weight with per-loop scaling. E.g.
        # [0.20, 0.15, 0.10, 0.05, 0.05] applies more gradient pressure
        # to earlier loops (which start with less prediction-relevant
        # info and need more help to become useful). When None, all
        # intermediate loops are weighted uniformly by aux_loop_loss_weight.
        per_loop_aux_weights: list[float] | None = None,
        # Relative monotonic loop-improvement reward (ported from nanochat-codhe):
        # subtracts loop_improvement_loss_weight * ((L_{i-1}.detach() - L_i) /
        # (L_{i-1}.detach() + 1e-8)) across consecutive loops so late loops
        # actively improve rather than stalling. 0.0 = OFF (bit-identical).
        loop_improvement_loss_weight: float = 0.0,

        # --- Multi-Token Prediction heads (docs/ARCHITECTURE.md §9.3, §11.4) ---
        # TRAINING-TIME auxiliary objective. In addition to the main +1
        # next-token prediction, mtp_heads extra heads predict tokens at
        # further future offsets (+2, +3, ...) from the FINAL hidden state.
        # This densifies the training signal and improves the representation;
        # it does NOT change inference/generation (the heads are never used at
        # decode and are droppable at deployment — see OSRTForCausalLM).
        #   mtp_heads      — number of extra future-token heads beyond +1.
        #                    0 = OFF (default; bit-identical to the no-MTP path).
        #   mtp_loss_weight — §11.4 beta. The summed per-head CE is scaled by
        #                    this before being added to the training loss.
        # Head k = 1..mtp_heads predicts the token at offset +(1+k).
        mtp_heads: int = 0,
        mtp_loss_weight: float = 0.3,

        # --- Memory: fused (chunked) linear-cross-entropy for aux/MTP heads ---
        # The per-loop aux heads and MTP heads each project the hidden state to
        # the full vocab and upcast to fp32 for CE. At the training batch/seq
        # those (B, S, vocab) fp32 logit tensors dominate activation memory
        # (1 main + up to 5 aux + 2 MTP = up to 8 of them). When
        # fused_cross_entropy_chunks > 0 the aux/MTP head losses route through
        # osrt.fused_ce.fused_linear_cross_entropy, which materialises only
        # ~1/n_chunks of the (N, vocab) logits at a time (gradient-checkpointed)
        # — same loss + gradients (tests/test_fused_ce.py), much lower peak
        # memory. 0 = OFF (bit-identical to the plain F.linear+CE path).
        fused_cross_entropy_chunks: int = 0,
        # Convenience aliases for long-context configs (Track LC): setting
        # `use_fused_ce=True` activates chunked linear-CE with `fused_ce_chunks`
        # chunks when `fused_cross_entropy_chunks` was left at 0.
        use_fused_ce: bool = False,
        fused_ce_chunks: int = 64,
        # With fused_cross_entropy_chunks > 0, also route the MAIN +1 head's
        # training loss through the chunked kernel. The unchunked path holds
        # the full (tokens, vocab) logits in bf16 PLUS an fp32 copy PLUS the
        # log-softmax saved for backward: ~16 GB per 32K-token micro-batch at
        # the v7 vocab, the single largest activation and the reason the
        # knowledge phase was cut from 32K to 24K tokens per micro-batch.
        # When it applies (training AND labels given) the forward returns
        # `logits=None`; pass `return_logits=True` to forward() to get them
        # anyway. Eval/generate are unaffected (never fused).
        fused_main_head: bool = True,

        # NOTE: gradient (activation) checkpointing is deliberately NOT a field
        # here. `gradient_checkpointing` is an HF-managed name on PretrainedConfig
        # /PreTrainedModel — setting config.gradient_checkpointing=True makes
        # post_init call HF's gradient_checkpointing_enable(), which our custom
        # model doesn't implement (it raises on newer transformers, silently
        # no-ops on others). Instead the trainer flips a private runtime gate
        # (OSRTModel._osrt_grad_ckpt) — see run_training. Making the HF mechanism
        # work is tracked under "HF tier-1 compliance".

        # --- Loop dropout (stochastic depth for recursive loops) ---
        # With probability loop_dropout_prob during training, truncate
        # the recursive loop chain to a random length in
        # [loop_dropout_min_loops, recursive_loops]. The main task loss
        # then flows from a shorter chain's output, forcing earlier
        # loops to be standalone-useful for prediction. Complements
        # the aux-loss fix — aux pushes intermediate loops to predict,
        # dropout makes those predictions actually drive the model
        # output some fraction of the time. Set prob=0 to disable.
        loop_dropout_prob: float = 0.0,
        loop_dropout_min_loops: int = 3,

        # --- Balance-bias controller (DeepSeek-style) ---
        # Per-expert additive bias applied to router logits as part of the
        # routing mechanism in both train and eval. Bias is per recursive loop
        # because capacity/drop is enforced per MoE call; aggregating all loops
        # into one block-level bias lets loop-specific imbalances cancel. The
        # bias is updated once per optimizer step from observed clean top-k load:
        #   bias -= update_rate * (current_fraction - uniform_fraction)
        # Over-used experts get pushed down; under-used experts get lifted.
        #
        # This is intentionally non-gradient control: the three 1200-step v5
        # sanity runs showed Switch aux loss, even on the clean path, can
        # delay but not prevent task-gradient concentration onto a favorite
        # subset once LR ramps. The bias directly counter-rotates that load
        # imbalance. Since it is persistent and applied at eval, clean router
        # health means "router logits + loop-specific balance bias, no Gumbel".
        # Balance-bias controller. "heuristic" is the v6 +/-gamma nudge tuned
        # at E=8; "quantile" is Kimi K3's Quantile Balancing, which sets each
        # expert's bias directly from the router-score quantile matching its
        # target load — deterministic and free of update_rate/ema_rate/max.
        # v7 REQUIRES quantile (roadmap §14.6): at E=28 one dead expert is
        # 3.6% of block capacity, where the heuristic's tuning was done at 8.
        # G3a dense control ONLY. Permits top_k == num_routed_experts so a
        # "MoE" with every expert always active — i.e. a dense FFN of matched
        # active compute — can be built as the ladder's control arm. Never set
        # this on a real model: the sparsity guard below exists for a reason.
        dense_control: bool = False,
        router_balance_mode: str = "heuristic",
        # Quantile-Balancing histogram resolution. Sets threshold precision:
        # the score range is bracketed in this many bins, so 2048 resolves a
        # threshold to ~0.8% of the range. Numerical, not a tuning knob.
        router_qb_histogram_bins: int = 2048,
        router_balance_bias_enabled: bool = True,
        router_balance_bias_update_rate: float = 0.10,
        router_balance_bias_ema_rate: float = 0.05,
        router_balance_bias_max: float = 1.5,

        # --- Router affinity transform (docs/ARCHITECTURE.md §7.4, §16.3) ---
        # How per-expert router logits become routing affinities:
        #   "softmax"       — Mixtral/v5 behavior: softmax over logits gives
        #                     gating weights and the balance-bias is added to
        #                     the logits BEFORE softmax. (default; bit-identical
        #                     to the historical path).
        #   "sqrt_softplus" — DeepSeek-V4 affinity = sqrt(softplus(logits)),
        #                     always non-negative. The balance-bias is added to
        #                     the AFFINITY (not the logits); top-k selection and
        #                     the renormalised gating weights both operate on
        #                     that balanced affinity. Telemetry/balance-loss use
        #                     an affinity-normalised probability view.
        router_affinity: str = "softmax",

        # --- Where the balance bias acts (DeepSeek-V3 §2.1.2) ---
        # False (default): the bias (and training-time Gumbel noise) steer
        #   TOP-K SELECTION only; the gating weight multiplied into each chosen
        #   expert's output is taken from the ORIGINAL pre-bias affinity /
        #   softmax and renormalised. This is the aux-loss-free recipe as
        #   published and what docs/ARCHITECTURE.md §7 describes: the router
        #   keeps full control of the gate it receives gradient through, and
        #   a controller bias that is re-solved every step (Quantile
        #   Balancing) cannot make the expert outputs jump by a non-learned
        #   factor between steps.
        # True: the v6 behaviour — gates come from the bias-adjusted (and
        #   Gumbel-noised) selection distribution. Kept for reproducing v6.
        router_bias_in_gates: bool = False,

        # Training-time noisy top-k. The training loop anneals this buffer;
        # default stays 0.0 so unit tests and standalone/eval forwards are
        # deterministic unless the trainer explicitly enables exploration.
        router_gumbel_tau_init: float = 0.0,

        # --- Speculative decoding draft loop count (docs/ARCHITECTURE.md §12.3) ---
        # When generate(speculative=True) is used, the cheap DRAFT pass runs
        # this many recursive loops (the aux per-loop LM head makes a low-loop
        # output predictive), and the full recursive_loops pass VERIFIES the
        # drafted tokens in one forward. Default 3 follows the §12.3 "loop-3
        # draft" recipe. Must satisfy 1 <= spec_draft_loops <= recursive_loops;
        # this is purely an inference-time knob — it does not affect training
        # or the default (non-speculative) generation path.
        spec_draft_loops: int = 3,

        # --- Hash routing for early blocks (docs/ARCHITECTURE.md §7.5) ---
        # Physical blocks with block_idx < hash_routing_blocks use deterministic
        # HASH routing instead of the learned router: top-1 selection with
        #   expert_id = (token_id + loop_idx) % num_routed_experts
        # (loop-indexed hash, hard switch — a block either fully hash-routes or
        # fully learned-routes). Stabilises early training before the learned
        # router has warmed up. Default 0 = off (every block uses the learned
        # router); the standard path is unchanged.
        hash_routing_blocks: int = 0,

        # Capacity factor: expert_capacity = capacity_factor * N / num_experts
        # 2.0 is loose enough that router preferences actually drive routing.
        # Dropped tokens (exceeded capacity) skip the MoE path and get
        # only the shared expert + residual. Switch uses 1.25; we loosen
        # to 2.0 because v4 showed tight caps hide router decisions.
        router_capacity_factor: float = 2.0,

        # Orthogonal expert initialisation:
        # Initialise each routed expert's projection weights with mutually
        # orthogonal feature subspaces so experts start in different
        # directions of the hidden space. Uses QR decomposition of random
        # matrices with a per-expert seed offset.
        expert_orthogonal_init: bool = True,

        # Loop embedding init std (kept from v4 — was correct)
        loop_embedding_init_std: float = 0.1,

        # --- Sequence length & long-context scaling (Track LC) ---
        max_position_embeddings: int = 8192,
        rope_theta: float = 10000.0,
        rope_scaling: dict | None = None,
        # Extra attention logit temperature multiplier applied to RoPE cos/sin
        # (1.0 = no-op; YaRN also computes its own 0.1*ln(scale)+1 factor).
        attn_mscale: float = 1.0,
        # Optional hybrid sliding-window attention for middle refinement loops
        # (loops 1..recursive_loops-2). Loops 0 and recursive_loops-1 always
        # run full causal attention for global retrieval. None = full causal.
        loop_sliding_window: int | None = None,
        # Optional edge KV-memory mode: reuse one latent slot per physical
        # block across recursive loops during StaticLatentCache decode (6x KV
        # reduction at recursive_loops=6). False = per-effective-layer cache.
        last_loop_kv: bool = False,

        # --- Training defaults ---
        initializer_range: float = 0.02,

        # --- Token IDs (must match tokenizer special tokens) ---
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        unk_token_id: int = 3,
        fim_prefix_id: int = 4,
        fim_middle_id: int = 5,
        fim_suffix_id: int = 6,
        think_open_id: int = 7,
        think_close_id: int = 8,
        answer_open_id: int = 9,
        answer_close_id: int = 10,
        user_token_id: int = 11,
        assistant_token_id: int = 12,
        system_token_id: int = 13,

        **kwargs,
    ):
        self.dim = dim
        self.heads = heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else heads
        self.real_vocab_size = real_vocab_size

        self.num_blocks = num_blocks
        self.recursive_loops = recursive_loops
        self.use_hra = use_hra
        self.adapter_rank = adapter_rank
        self.adapter_alpha = adapter_alpha
        self.swiglu_clamp = swiglu_clamp
        self.situ_glu = situ_glu
        self.situ_beta_gate = situ_beta_gate
        self.situ_beta_up = situ_beta_up
        self.attention_sink = attention_sink

        self.num_routed_experts = num_routed_experts
        self.top_k_experts = top_k_experts
        self.moe_grouped_gemm = moe_grouped_gemm
        self.expert_hidden = expert_hidden
        self.shared_expert_hidden = shared_expert_hidden

        self.router_aux_loss_coeff = router_aux_loss_coeff
        self.router_z_loss_coeff = router_z_loss_coeff
        self.router_seq_balance_loss_coeff = router_seq_balance_loss_coeff
        self.aux_loop_loss_weight = aux_loop_loss_weight
        self.per_loop_aux_weights = per_loop_aux_weights
        self.loop_improvement_loss_weight = loop_improvement_loss_weight
        self.mtp_heads = mtp_heads
        self.mtp_loss_weight = mtp_loss_weight
        self.use_fused_ce = bool(use_fused_ce)
        self.fused_ce_chunks = int(fused_ce_chunks)
        self.fused_cross_entropy_chunks = (
            self.fused_ce_chunks
            if self.use_fused_ce and fused_cross_entropy_chunks == 0
            else fused_cross_entropy_chunks
        )
        self.fused_main_head = fused_main_head
        self.router_bias_in_gates = router_bias_in_gates
        self.loop_dropout_prob = loop_dropout_prob
        self.loop_dropout_min_loops = loop_dropout_min_loops
        self.dense_control = dense_control
        self.router_balance_mode = router_balance_mode
        self.router_qb_histogram_bins = router_qb_histogram_bins
        self.router_balance_bias_enabled = router_balance_bias_enabled
        self.router_balance_bias_update_rate = router_balance_bias_update_rate
        self.router_balance_bias_ema_rate = router_balance_bias_ema_rate
        self.router_balance_bias_max = router_balance_bias_max
        self.router_affinity = router_affinity
        self.router_gumbel_tau_init = router_gumbel_tau_init
        # spec_draft_loops is an inference-only knob (§12.3). The default (3)
        # can exceed recursive_loops for very small models; clamp rather than
        # reject so reduced-loop configs stay constructible, and validate only
        # the lower bound below. The speculative path further clamps the draft
        # to the verifier loop count at call time.
        self.spec_draft_loops = min(spec_draft_loops, recursive_loops)
        self.hash_routing_blocks = hash_routing_blocks
        self.router_capacity_factor = router_capacity_factor
        self.expert_orthogonal_init = expert_orthogonal_init
        self.loop_embedding_init_std = loop_embedding_init_std

        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attn_mscale = float(attn_mscale)
        self.loop_sliding_window = loop_sliding_window
        self.last_loop_kv = bool(last_loop_kv)

        self.initializer_range = initializer_range

        # Special token IDs
        self.unk_token_id = unk_token_id
        self.fim_prefix_id = fim_prefix_id
        self.fim_middle_id = fim_middle_id
        self.fim_suffix_id = fim_suffix_id
        self.think_open_id = think_open_id
        self.think_close_id = think_close_id
        self.answer_open_id = answer_open_id
        self.answer_close_id = answer_close_id
        self.user_token_id = user_token_id
        self.assistant_token_id = assistant_token_id
        self.system_token_id = system_token_id

        # Standard HF / vLLM aliases (derived from OSRT fields so vLLM's
        # ModelConfig sizes KV cache for all num_blocks * recursive_loops
        # effective layers automatically). Pop any stale copies from kwargs
        # when deserialising an exported config.json.
        for _alias in (
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "num_hidden_layers",
            "intermediate_size",
        ):
            kwargs.pop(_alias, None)
        self.hidden_size = dim
        self.num_attention_heads = heads
        self.num_key_value_heads = self.num_kv_heads
        self.num_hidden_layers = num_blocks * recursive_loops
        self.intermediate_size = shared_expert_hidden
        tie_word_embeddings = kwargs.pop("tie_word_embeddings", True)

        super().__init__(
            vocab_size=vocab_size,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self._validate()

    def _validate(self) -> None:
        if self.dim % self.heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by heads ({self.heads})"
            )
        # head_dim is an explicit config (not dim // heads), so verify
        # the three are mutually consistent. Without this, shape errors
        # only surface at the first forward pass inside attention.
        if self.heads * self.head_dim != self.dim:
            raise ValueError(
                f"heads ({self.heads}) * head_dim ({self.head_dim}) = "
                f"{self.heads * self.head_dim} must equal dim ({self.dim})"
            )
        # GQA: query heads must split evenly into KV-head groups.
        if self.heads % self.num_kv_heads != 0:
            raise ValueError(
                f"heads ({self.heads}) must be divisible by num_kv_heads "
                f"({self.num_kv_heads}) for grouped-query attention"
            )
        # RoPE rotates pairs of dimensions, so head_dim must be even.
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even for RoPE "
                f"(apply_rope splits the last dim into two halves)"
            )
        if self.top_k_experts > self.num_routed_experts:
            raise ValueError(
                f"top_k_experts ({self.top_k_experts}) must be <= "
                f"num_routed_experts ({self.num_routed_experts})"
            )
        if self.top_k_experts < 1:
            raise ValueError(
                f"top_k_experts must be >= 1, got {self.top_k_experts}"
            )
        if (not self.dense_control
                and self.top_k_experts > self.num_routed_experts // 2):
            raise ValueError(
                f"top_k_experts ({self.top_k_experts}) > "
                f"num_routed_experts/2 ({self.num_routed_experts // 2}) "
                f"defeats the sparsity benefit of MoE. "
                f"Reduce top-k or increase expert count."
            )
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks}")
        if self.recursive_loops < 1:
            raise ValueError(
                f"recursive_loops must be >= 1, got {self.recursive_loops}"
            )
        if self.router_capacity_factor <= 1.0:
            raise ValueError(
                f"router_capacity_factor must be > 1.0, got "
                f"{self.router_capacity_factor}. Below 1.0 guarantees "
                f"dropped tokens even with perfect balance."
            )
        if self.router_aux_loss_coeff < 0:
            raise ValueError(
                f"router_aux_loss_coeff must be >= 0, got "
                f"{self.router_aux_loss_coeff}"
            )
        if self.router_z_loss_coeff < 0:
            raise ValueError(
                f"router_z_loss_coeff must be >= 0, got "
                f"{self.router_z_loss_coeff}"
            )
        if self.router_seq_balance_loss_coeff < 0:
            raise ValueError(
                f"router_seq_balance_loss_coeff must be >= 0, got "
                f"{self.router_seq_balance_loss_coeff}"
            )
        if self.router_qb_histogram_bins < 16:
            raise ValueError(
                f"router_qb_histogram_bins must be >= 16, got "
                f"{self.router_qb_histogram_bins}"
            )
        if self.router_balance_mode not in ("heuristic", "quantile"):
            raise ValueError(
                f"router_balance_mode must be 'heuristic' or 'quantile', "
                f"got {self.router_balance_mode!r}"
            )
        if self.router_balance_bias_update_rate < 0:
            raise ValueError(
                f"router_balance_bias_update_rate must be >= 0, got "
                f"{self.router_balance_bias_update_rate}"
            )
        if not 0 <= self.router_balance_bias_ema_rate <= 1:
            raise ValueError(
                f"router_balance_bias_ema_rate must be in [0, 1], got "
                f"{self.router_balance_bias_ema_rate}"
            )
        if self.router_balance_bias_max < 0:
            raise ValueError(
                f"router_balance_bias_max must be >= 0, got "
                f"{self.router_balance_bias_max}"
            )
        if self.router_gumbel_tau_init < 0:
            raise ValueError(
                f"router_gumbel_tau_init must be >= 0, got "
                f"{self.router_gumbel_tau_init}"
            )
        if self.router_affinity not in ("softmax", "sqrt_softplus"):
            raise ValueError(
                f"router_affinity must be 'softmax' or 'sqrt_softplus', got "
                f"{self.router_affinity!r}"
            )
        if self.mtp_heads < 0:
            raise ValueError(
                f"mtp_heads must be >= 0, got {self.mtp_heads}"
            )
        if self.mtp_loss_weight < 0:
            raise ValueError(
                f"mtp_loss_weight must be >= 0, got {self.mtp_loss_weight}"
            )
        if self.fused_cross_entropy_chunks < 0:
            raise ValueError(
                "fused_cross_entropy_chunks must be >= 0 (0 = off), got "
                f"{self.fused_cross_entropy_chunks}"
            )
        if self.fused_ce_chunks < 1:
            raise ValueError(
                f"fused_ce_chunks must be >= 1, got {self.fused_ce_chunks}"
            )
        if self.rope_theta <= 0:
            raise ValueError(f"rope_theta must be > 0, got {self.rope_theta}")
        if self.attn_mscale <= 0:
            raise ValueError(f"attn_mscale must be > 0, got {self.attn_mscale}")
        if self.loop_sliding_window is not None and self.loop_sliding_window < 1:
            raise ValueError(
                f"loop_sliding_window must be >= 1 or None, got "
                f"{self.loop_sliding_window}"
            )
        if self.rope_scaling is not None:
            if not isinstance(self.rope_scaling, dict):
                raise ValueError(
                    f"rope_scaling must be a dict or None, got "
                    f"{type(self.rope_scaling).__name__}"
                )
            stype = str(
                self.rope_scaling.get("type")
                or self.rope_scaling.get("rope_type")
                or ""
            ).lower()
            if stype and stype not in ("default", "ntk", "yarn", "linear"):
                raise ValueError(
                    f"rope_scaling['type'] must be 'default', 'ntk', 'yarn', "
                    f"or 'linear', got {stype!r}"
                )
            if float(self.rope_scaling.get("factor", 1.0)) <= 0:
                raise ValueError(
                    f"rope_scaling['factor'] must be > 0, got "
                    f"{self.rope_scaling.get('factor')!r}"
                )
        if self.spec_draft_loops < 1:
            raise ValueError(
                f"spec_draft_loops must be >= 1, got {self.spec_draft_loops}"
            )
        if not 0 <= self.hash_routing_blocks <= self.num_blocks:
            raise ValueError(
                f"hash_routing_blocks must be in [0, num_blocks="
                f"{self.num_blocks}], got {self.hash_routing_blocks}"
            )
        # Vocabulary: the embedding may be padded past the real vocab (tensor
        # cores), never the other way round, and every structural id must be
        # a real token. bos/eos/pad live on PretrainedConfig after super().
        if self.real_vocab_size > self.vocab_size:
            raise ValueError(
                f"real_vocab_size ({self.real_vocab_size}) must be <= "
                f"vocab_size ({self.vocab_size})"
            )
        for name in ("bos_token_id", "eos_token_id", "pad_token_id",
                     "unk_token_id", "think_open_id", "think_close_id",
                     "answer_open_id", "answer_close_id", "user_token_id",
                     "assistant_token_id", "system_token_id",
                     "fim_prefix_id", "fim_middle_id", "fim_suffix_id"):
            tid = getattr(self, name, None)
            if tid is not None and not 0 <= tid < self.real_vocab_size:
                raise ValueError(
                    f"{name}={tid} is outside the real vocabulary "
                    f"[0, {self.real_vocab_size}); the config's token ids "
                    "must come from the tokenizer actually in use "
                    "(osrt.presets.OSRT_V7 carries the v7 ids)"
                )
        if (
            self.per_loop_aux_weights is not None
            and len(self.per_loop_aux_weights) != self.recursive_loops - 1
        ):
            raise ValueError(
                f"per_loop_aux_weights must have recursive_loops - 1 = "
                f"{self.recursive_loops - 1} entries, got "
                f"{len(self.per_loop_aux_weights)}"
            )
        if (
            self.loop_dropout_prob > 0
            and self.loop_dropout_min_loops >= self.recursive_loops
        ):
            raise ValueError(
                f"loop_dropout_min_loops ({self.loop_dropout_min_loops}) must "
                f"be < recursive_loops ({self.recursive_loops}) for loop "
                "dropout to do anything"
            )
        # Roadmap §14.6: the ±γ heuristic controller was tuned at 8 experts;
        # at v7's granularity Quantile Balancing is required, not optional.
        if (
            self.router_balance_bias_enabled
            and self.router_balance_mode != "quantile"
            and self.num_routed_experts > 8
        ):
            warnings.warn(
                f"router_balance_mode={self.router_balance_mode!r} with "
                f"{self.num_routed_experts} routed experts: the heuristic "
                "controller was tuned at E=8; roadmap §14.6 requires "
                "'quantile' above that.",
                stacklevel=2,
            )
