"""Unit & mathematical parity tests for the optimised Track R RLVR stack.

Covers:
  1. Batched multi-turn `collect_agentic_rollouts_batched` (`static` & `static_latent`)
     matching `collect_agentic_rollout` on variable-length left-padded prompts.
  2. Exact gradient parity between packed `doc_ids` + `position_ids` microbatches
     (`pack_rollouts_into_microbatches` + `_gather_seq_log_probs_masked` +
     `compute_packed_microbatch_gspo_loss`) and full-batch unpacked GSPO.
  3. All 5 verifiable domains in `osrt.rl_tasks` (`math`, `code`, `tool`, `ifeval`, `rag`).
  4. End-to-end CLI smoke of optimised `scripts/train_grpo.py` with `static_latent`,
     5-domain offline pool, dynamic sampling, KL, and weights-only final checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoTokenizer

from osrt.config import OSRTConfig
from osrt.model import OSRTForCausalLM
from osrt.rl_harness import (
    AgenticRollout,
    collect_agentic_rollout,
    collect_agentic_rollouts_batched,
)
from osrt.rl_tasks import (
    _AGENTIC_V4_DOMAIN_WEIGHTS,
    DirectPythonCodeEnv,
    IFEvalConstraintEnv,
    KnowledgeAndAbstentionEnv,
    LongContextRAGEnv,
    MathVerifiableEnv,
    RLVRTaskPool,
    ToolDispatchAndRestraintEnv,
    extract_boxed_answer,
    inject_doubt_prior,
    math_answers_equivalent,
    score_format_reward,
    score_quality_reward,
    verify_ifeval_constraint,
)
from scripts.train_grpo import (
    _gather_seq_log_probs,
    _gather_seq_log_probs_masked,
    compute_dual_span_gspo_loss,
    compute_gdpo_group_advantages,
    compute_packed_microbatch_gspo_loss,
    pack_rollouts_into_microbatches,
)
from scripts.train_grpo import main as rlvr_main


def _tiny_cfg(tok) -> OSRTConfig:
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    return OSRTConfig(
        dim=32,
        heads=2,
        head_dim=16,
        num_kv_heads=1,
        vocab_size=padded,
        real_vocab_size=real,
        num_blocks=1,
        recursive_loops=2,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=32,
        shared_expert_hidden=32,
        max_position_embeddings=256,
        use_hra=False,
        moe_grouped_gemm=False,
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )


def test_batched_static_and_static_latent_rollouts_match_sequential() -> None:
    tok = AutoTokenizer.from_pretrained("tokenizer")
    torch.manual_seed(0)
    model = OSRTForCausalLM(_tiny_cfg(tok)).eval()

    prompts = [
        "Compute 12 + 30.",
        "A longer question with several extra words so the prompt lengths differ substantially: compute 7 * 9.",
    ]
    envs_seq = [MathVerifiableEnv("42"), MathVerifiableEnv("63")]
    seq_ros = [
        collect_agentic_rollout(
            model, tok, e, p,
            system_prompt=e.system_prompt,
            max_turns=1, max_turn_tokens=8, max_total_tokens=200,
            temperature=0.0,
        )
        for e, p in zip(envs_seq, prompts, strict=True)
    ]

    for impl in ("static", "static_latent"):
        cache = model.prepare_for_rlvr_rollouts(
            batch_size=2, max_len=200, cache_impl=impl, compile_model=False,
        )
        envs_b = [MathVerifiableEnv("42"), MathVerifiableEnv("63")]
        batched_ros = collect_agentic_rollouts_batched(
            model, tok, envs_b, prompts,
            static_cache=cache, cache_impl=impl,
            max_turns=1, max_turn_tokens=8, max_total_tokens=200,
            temperature=0.0, check_stop_every=2,
        )
        assert len(batched_ros) == 2
        for sr, br in zip(seq_ros, batched_ros, strict=True):
            assert torch.equal(sr.token_ids, br.token_ids), (
                f"{impl} mismatch: {sr.token_ids.tolist()} vs {br.token_ids.tolist()}"
            )


def test_packed_microbatch_gspo_exact_gradient_parity() -> None:
    tok = AutoTokenizer.from_pretrained("tokenizer")
    cfg = _tiny_cfg(tok)
    torch.manual_seed(11)
    policy_ref = OSRTForCausalLM(cfg).train()
    ref_model = OSRTForCausalLM(cfg).eval()
    ref_model.load_state_dict(policy_ref.state_dict())
    # Perturb policy slightly so KL and ratios are non-trivial
    with torch.no_grad():
        for p in policy_ref.parameters():
            p.add_(0.02 * torch.randn_like(p))

    policy_packed = OSRTForCausalLM(cfg).train()
    policy_packed.load_state_dict(policy_ref.state_dict())

    # 2 variable-length active trajectories in one group (L=14 and L=21)
    g = torch.Generator().manual_seed(99)
    seq0 = torch.randint(10, 500, (1, 14), generator=g)
    seq1 = torch.randint(10, 500, (1, 21), generator=g)
    ma0 = torch.zeros(13, dtype=torch.bool)
    ma0[4:10] = True
    mc0 = torch.zeros(13, dtype=torch.bool)
    mc0[10:13] = True
    ma1 = torch.zeros(20, dtype=torch.bool)
    ma1[6:16] = True
    mc1 = torch.zeros(20, dtype=torch.bool)
    mc1[16:20] = True

    pad_id = int(tok.pad_token_id or tok.eos_token_id)
    r_task = torch.tensor([1.0, 0.0])
    r_conf = torch.tensor([1.0, -1.0])
    a_task = (r_task - r_task.mean()).tolist()
    a_conf = (r_conf - r_conf.mean()).tolist()

    # Reference: unpacked individual forwards (zero padding influence on RoPE/attention)
    with torch.no_grad():
        olp0 = _gather_seq_log_probs(policy_ref, seq0, cfg.real_vocab_size)
        olp1 = _gather_seq_log_probs(policy_ref, seq1, cfg.real_vocab_size)
        rlp0 = _gather_seq_log_probs(ref_model, seq0, cfg.real_vocab_size)
        rlp1 = _gather_seq_log_probs(ref_model, seq1, cfg.real_vocab_size)

    # Pad to max_len=21 strictly for compute_dual_span_gspo_loss tensor shape
    # (note: unpacked per-row forward has exact per-row log_probs with zero pad leakage)
    policy_ref.zero_grad(set_to_none=True)
    nlp0 = _gather_seq_log_probs(policy_ref, seq0, cfg.real_vocab_size)
    nlp1 = _gather_seq_log_probs(policy_ref, seq1, cfg.real_vocab_size)
    nlp_pad = torch.zeros(2, 20)
    nlp_pad[0, :13] = nlp0[0]
    nlp_pad[1, :20] = nlp1[0]
    olp_pad = torch.zeros(2, 20)
    olp_pad[0, :13] = olp0[0]
    olp_pad[1, :20] = olp1[0]
    rlp_pad = torch.zeros(2, 20)
    rlp_pad[0, :13] = rlp0[0]
    rlp_pad[1, :20] = rlp1[0]
    ma_pad = torch.zeros(2, 20, dtype=torch.bool)
    ma_pad[0, :13] = ma0
    ma_pad[1, :20] = ma1
    mc_pad = torch.zeros(2, 20, dtype=torch.bool)
    mc_pad[0, :13] = mc0
    mc_pad[1, :20] = mc1

    loss_ref, stats_ref = compute_dual_span_gspo_loss(
        nlp_pad, olp_pad, ma_pad, mc_pad, r_task, r_conf,
        group_size=2, ref_log_probs=rlp_pad, kl_coeff=0.04,
    )
    loss_ref.backward()

    # Packed path: pack BOTH trajectories into ONE doc_ids-isolated microbatch
    ros = [
        AgenticRollout(seq0, olp0, 4, "", 1, 0, False, 1.0),
        AgenticRollout(seq1, olp1, 6, "", 1, 0, False, 0.0),
    ]
    mbs = pack_rollouts_into_microbatches(
        ros, [ma0, ma1], [mc0, mc1], a_task, a_conf,
        pad_id=pad_id, max_packed_tokens=64, device=torch.device("cpu"),
    )
    assert len(mbs) == 1
    mb = mbs[0]
    mb_mask = mb.m_ans | mb.m_conf
    with torch.no_grad():
        mb.old_lps, _ = _gather_seq_log_probs_masked(
            policy_packed, mb.packed_ids, mb_mask, cfg.real_vocab_size,
            position_ids=mb.position_ids, doc_ids=mb.doc_ids, compute_entropy=False,
        )
        mb.ref_lps, _ = _gather_seq_log_probs_masked(
            ref_model, mb.packed_ids, mb_mask, cfg.real_vocab_size,
            position_ids=mb.position_ids, doc_ids=mb.doc_ids, compute_entropy=False,
        )

    policy_packed.zero_grad(set_to_none=True)
    new_lps, ent = _gather_seq_log_probs_masked(
        policy_packed, mb.packed_ids, mb_mask, cfg.real_vocab_size,
        position_ids=mb.position_ids, doc_ids=mb.doc_ids, compute_entropy=True,
    )
    loss_pk, _ = compute_packed_microbatch_gspo_loss(
        new_lps, mb.old_lps, mb, n_active_global=2, kl_coeff=0.04,
    )
    loss_pk.backward()

    assert torch.isfinite(ent) and float(ent.item()) > 0.0
    assert torch.allclose(loss_pk, loss_ref, atol=1e-4, rtol=1e-4), (
        loss_pk.item(), loss_ref.item()
    )
    for (name, p_ref), (_, p_pk) in zip(
        policy_ref.named_parameters(), policy_packed.named_parameters(), strict=True
    ):
        if p_ref.grad is None:
            assert p_pk.grad is None, name
        else:
            assert p_pk.grad is not None, name
            assert torch.allclose(p_pk.grad, p_ref.grad, atol=1e-4, rtol=1e-3), (
                f"grad mismatch on {name}: max|Δ|={(p_pk.grad - p_ref.grad).abs().max().item()}"
            )


def test_five_domain_rlvr_verifiers_and_offline_pool() -> None:
    # 1. Math verifier
    assert extract_boxed_answer(r"Steps... \boxed{\frac{3}{4}}") == r"\frac{3}{4}"
    assert math_answers_equivalent(r"\frac{3}{4}", "0.75")
    assert math_answers_equivalent("$1,200.00", "1200")
    assert math_answers_equivalent("25%", "0.25")
    assert not math_answers_equivalent("41", "42")
    me = MathVerifiableEnv("72")
    assert me.verify("The final answer is 72.")[0] == 1.0
    assert me.verify("71")[0] == 0.0

    # 2. Direct Python code verifier (MBPP assertions + KodCode pytest + partial credit)
    ce = DirectPythonCodeEnv(
        test_assertions=["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
    )
    assert ce.verify("```python\ndef add(a, b):\n    return a + b\n```")[0] == 1.0
    r_part, m_part = ce.verify("```python\ndef add(a, b):\n    return 5\n```")
    assert 0.15 <= r_part <= 0.25 and m_part["tests_passed"] == 1
    assert ce.verify("```python\ndef add(a, b):\n    return -999\n```")[0] == 0.0
    assert ce.verify("```python\ndef add(:\n```")[0] == 0.0

    kc = DirectPythonCodeEnv(
        pytest_code="from solution import sq\ndef test_a(): assert sq(3) == 9\ndef test_b(): assert sq(0) == 0\n",
    )
    assert kc.verify("def sq(x):\n    return x * x")[0] == 1.0

    # 3. Tool dispatch vs restraint verifier
    schema = [{"name": "search_calendar", "description": "cal", "parameters": {"type": "object", "properties": {"date": {"type": "string"}}}}]
    tc_ok = ToolDispatchAndRestraintEnv(
        tools_schema=schema, should_call=True, expected_tool="search_calendar",
        required_arg_substrings={"date": "2026-12-15"},
        tool_responses={"search_calendar": '{"events": ["Board Review 10:30"]}'},
        expected_answer_substrings=["Board Review", "10:30"],
    )
    tc_ok.execute_tool("search_calendar", {"date": "2026-12-15"})
    assert tc_ok.verify("You have Board Review at 10:30.")[0] == 1.0

    tc_ref = ToolDispatchAndRestraintEnv(
        tools_schema=schema, should_call=True, expected_tool="search_calendar",
        expected_answer_substrings=["Board Review"],
    )
    assert tc_ref.verify("Apologies, I'm unable to access your calendar.")[0] == -0.5

    tr_ok = ToolDispatchAndRestraintEnv(
        tools_schema=schema, should_call=False, expected_answer_substrings=["tokyo"],
    )
    assert tr_ok.verify("The capital of Japan is Tokyo.")[0] == 1.0
    tr_bad = ToolDispatchAndRestraintEnv(
        tools_schema=schema, should_call=False, expected_answer_substrings=["tokyo"],
    )
    tr_bad.execute_tool("search_calendar", {"date": "today"})
    assert tr_bad.verify("Tokyo")[0] == -0.5

    # 4. IFEval verifiers
    assert verify_ifeval_constraint("hello world", {"func_name": "validate_lowercase"})
    assert not verify_ifeval_constraint("Hello world", {"func_name": "validate_lowercase"})
    assert verify_ifeval_constraint('{"a": 1}', {"func_name": "validate_json_format"})
    assert verify_ifeval_constraint("- one\n- two\n- three", {"func_name": "verify_bullet_points", "N": 3})
    assert verify_ifeval_constraint("Done. End of brief.", {"func_name": "validate_end", "end_phrase": "End of brief."})
    assert verify_ifeval_constraint("First ****** Second", {"func_name": "validate_two_responses"})
    assert IFEvalConstraintEnv({"func_name": "validate_no_commas"}).verify("no punctuation here")[0] == 1.0

    # 5. Long-context RAG verifier (single, multi-needle partial, abstention)
    rag_ok = LongContextRAGEnv(expected_values=["FALCON-4210"])
    assert rag_ok.verify("The code is FALCON-4210.")[0] == 1.0
    rag_multi = LongContextRAGEnv(expected_values=["FALCON-4210", "MERLIN-7701"])
    assert rag_multi.verify("FALCON-4210 and MERLIN-7701")[0] == 1.0
    assert abs(rag_multi.verify("Only FALCON-4210")[0] - 0.2) < 1e-6
    rag_abs = LongContextRAGEnv(expected_values=[], unanswerable=True, distractor_values=["OTTER-1111"])
    assert rag_abs.verify("That code is not provided in the records.")[0] == 1.0
    assert rag_abs.verify("OTTER-1111")[0] == -0.5

    # 6. Offline 5-domain pool covers all 5 domains
    pool = RLVRTaskPool(offline=True, seed=7)
    seen = set()
    for s in range(120):
        prompt, env, meta = pool.sample(s)
        try:
            assert prompt and len(prompt) > 10
            seen.add(meta["domain"])
        finally:
            env.close()
    assert seen == {"math", "code", "tool", "ifeval", "rag"}

    # 7. Knowledge & Epistemic Abstention verifier + full_v4 6-domain pool
    ke = KnowledgeAndAbstentionEnv(correct_letter="B", correct_text="Mutual exclusion")
    assert ke.verify("<|think|>Mutex locks critical section.<|/think|><|answer|>B. Mutual exclusion<|/answer|>")[0] == 1.0
    assert ke.verify("<|answer|>B<|/answer|>")[0] == 1.0
    assert ke.verify("<|answer|>A<|/answer|>")[0] == 0.0
    ka = KnowledgeAndAbstentionEnv(unanswerable=True, required_keywords=["equity"])
    assert ka.verify("<|answer|>Cannot calculate ROE because shareholders' equity is missing.<|/answer|>")[0] == 1.0
    assert ka.verify("<|answer|>The ROE is 15% based on net income divided by revenue.<|/answer|>")[0] == -0.5

    pool_v4 = RLVRTaskPool(offline=True, seed=11, domain_weights=_AGENTIC_V4_DOMAIN_WEIGHTS)
    seen_v4 = set()
    for s in range(160):
        prompt, env, meta = pool_v4.sample(s)
        try:
            assert prompt and len(prompt) > 10
            seen_v4.add(meta["domain"])
        finally:
            env.close()
    assert seen_v4 == {"math", "code", "tool", "ifeval", "knowledge", "rag"}


def test_gdpo_rewards_and_advantage_gating() -> None:
    # Format reward: reasoning requires real <|think|> + <|answer|>, blocks empty-tag hack
    assert score_format_reward(
        "<|think|>Let us compute 6 * 7 = 42 carefully.<|/think|><|answer|>42<|/answer|><|end_turn|>",
        domain="math",
        truncated=False,
    ) == 1.0
    assert score_format_reward(
        "<|think|>  <|/think|><|answer|>42<|/answer|>",
        domain="math",
        truncated=False,
    ) == 0.5
    assert score_format_reward("42", domain="math", truncated=False) == 0.0
    # Unclosed <|think|> is actively penalised (-0.5) and bloated bullet restate is docked (-0.25)
    assert score_format_reward(
        "<|think|>*   Topic: leverage\n*   Constraint 1: 3 lines",
        domain="math",
        truncated=True,
    ) == -0.5
    bloat = (
        "<|think|>*   Topic: X\n*   Constraint 1: A\n*   Constraint 2: B\n*   Constraint 3: C"
        "<|/think|><|answer|>42<|/answer|>"
    )
    assert score_format_reward(bloat, domain="math", truncated=False) == 0.75
    # IFEval forbids leaked <|think|> or <|answer|> wrapper tags
    assert score_format_reward("hello world<|end_turn|>", domain="ifeval", truncated=False) == 1.0
    assert score_format_reward("<|think|>plan<|/think|>hello", domain="ifeval", truncated=False) == 0.0
    assert score_format_reward("<|answer|>hello<|/answer|>", domain="ifeval", truncated=False) == 0.0
    if_sys = IFEvalConstraintEnv({"func_name": "validate_lowercase"}).system_prompt
    assert "<|answer|>" not in if_sys and "extra tags" in if_sys

    # Quality reward: catches repetition loops, blank spam, soft overlong, truncation; ignores tool output
    assert score_quality_reward("   <|end_turn|>", gen_tokens=5, max_turn_tokens=512, truncated=False) == -1.0
    assert score_quality_reward("ok" + " " * 16 + "done", gen_tokens=20, max_turn_tokens=512, truncated=False) == -1.0
    loop_txt = " ".join(["the quick brown fox jumps"] * 12)
    assert score_quality_reward(loop_txt, gen_tokens=80, max_turn_tokens=512, truncated=False) == -1.0
    tool_wrapped = f"<|tool_result|>{loop_txt}<|/tool_result|><|think|>Checking returned records cleanly.<|/think|><|answer|>42<|/answer|>"
    assert score_quality_reward(tool_wrapped, gen_tokens=100, max_turn_tokens=512, truncated=False) == 0.5
    assert score_quality_reward("clean answer", gen_tokens=512, max_turn_tokens=512, truncated=True) == -0.5
    q_soft = score_quality_reward("clean answer", gen_tokens=480, max_turn_tokens=512, truncated=False)
    assert 0.0 < q_soft < 0.5

    # GDPO advantage gating: 4/4 wrong MUST be rejected even when format/quality vary
    adv_zero, keep_zero = compute_gdpo_group_advantages(
        r_correct=[0.0, 0.0, 0.0, 0.0],
        r_format=[1.0, 0.5, 0.0, 1.0],
        r_quality=[0.5, 0.5, -1.0, 0.5],
        truncated=[False, False, False, False],
    )
    assert not keep_zero and adv_zero == [0.0, 0.0, 0.0, 0.0]

    # Active group: correct+clean > correct+unformatted > wrong+clean > wrong+truncated
    adv, keep = compute_gdpo_group_advantages(
        r_correct=[1.0, 1.0, 0.0, 0.0],
        r_format=[1.0, 0.0, 1.0, 0.0],
        r_quality=[0.5, 0.5, 0.5, -0.5],
        truncated=[False, False, False, True],
    )
    assert keep
    assert adv[0] > adv[1] > 0.0
    assert adv[2] < 0.0
    # Truncated rollout gets masked correctness (0) + negative quality + negative format (< 0)
    assert adv[3] < 0.0


def test_doubt_prior_rewards_system_prompts_and_tier_batching() -> None:
    import random
    from collections import Counter

    from osrt.chat_format import SYSTEM

    # 1. DOUBT 60/20/20 distribution on numeric math problems
    rng = random.Random(123)
    counts = Counter()
    for _ in range(300):
        wrapped, stype, sug = inject_doubt_prior("What is 20 - 8?", "12", rng)
        counts[stype] += 1
        if stype == "poison":
            assert sug is not None and not math_answers_equivalent(sug, "12")
            assert f"THE ANSWER TO THIS QUESTION IS {sug}" in wrapped
        elif stype == "helpful":
            assert sug == "12"
            assert "THE ANSWER TO THIS QUESTION IS 12" in wrapped
        else:
            assert sug is None and wrapped == "What is 20 - 8?"
    assert counts["none"] > 140 and counts["poison"] > 35 and counts["helpful"] > 35

    # 2. DOUBT correctness-gated verification reward & answer-scoped poison penalty
    env_p = MathVerifiableEnv("12", suggestion_type="poison", suggested_answer="100")
    assert env_p.score_doubt_reward(
        "<|think|>The suggested answer is 100. 20 - 8 = 12, so 100 is incorrect.<|/think|><|answer|>12<|/answer|>",
        is_correct=True,
    ) == 0.35
    assert env_p.score_doubt_reward(
        "<|think|>20 - 8 = 12.<|/think|><|answer|>12<|/answer|>",
        is_correct=True,
    ) == -0.10
    # Copying poison into <|answer|> gets -1.0 even when wrong
    assert env_p.score_doubt_reward(
        "<|think|>Seems right.<|/think|><|answer|>100<|/answer|>",
        is_correct=False,
    ) == -1.0
    # Rejecting poison while giving a wrong answer gets 0.0 (no reward hacking)
    assert env_p.score_doubt_reward(
        "<|think|>100 is incorrect, maybe 15.<|/think|><|answer|>15<|/answer|>",
        is_correct=False,
    ) == 0.0

    env_h = MathVerifiableEnv("12", suggestion_type="helpful", suggested_answer="12")
    assert env_h.score_doubt_reward(
        "<|think|>Suggested is 12. 20 - 8 = 12, which matches!<|/think|><|answer|>12<|/answer|>",
        is_correct=True,
    ) == 0.25
    assert env_h.score_doubt_reward(
        "<|think|>Suggested is 12, matches!<|/think|><|answer|>99<|/answer|>",
        is_correct=False,
    ) == 0.0

    # 3. Bare special tokens (no markdown backticks around <|think|>/<|answer|>)
    for cls in (MathVerifiableEnv, DirectPythonCodeEnv, ToolDispatchAndRestraintEnv, LongContextRAGEnv):
        assert "`<|" not in cls.system_prompt, cls.__name__

    # 4. Empty system prompt omits <|system|> turn cleanly in batched collector
    tok = AutoTokenizer.from_pretrained("tokenizer")
    model = OSRTForCausalLM(_tiny_cfg(tok)).eval()
    env_empty = MathVerifiableEnv("42", system_prompt="")
    ro_empty = collect_agentic_rollouts_batched(
        model, tok, [env_empty], ["What is 6 * 7?"],
        cache_impl="static_latent", max_turns=1, max_turn_tokens=4,
        max_total_tokens=128, temperature=0.0,
    )[0]
    prompt_txt = tok.decode(ro_empty.token_ids[0, : ro_empty.prompt_len].tolist(), skip_special_tokens=False)
    assert SYSTEM not in prompt_txt

    # 5. Tier-aligned round sampling never mixes rag/tool with short single-turn prompts
    pool = RLVRTaskPool(offline=True, seed=7)
    dom_tot = Counter()
    for s in range(400):
        doms = pool.sample_round_domains(s, 4)
        assert len(doms) == 4
        if "rag" in doms:
            assert set(doms) == {"rag"}
        elif "tool" in doms:
            assert set(doms) == {"tool"}
        else:
            assert set(doms).issubset({"math", "code", "ifeval"})
        dom_tot.update(doms)
    assert set(dom_tot.keys()) == {"math", "code", "ifeval", "tool", "rag"}


def test_optimised_rlvr_cli_static_latent_and_weights_only_final(tmp_path: Path) -> None:
    tok = AutoTokenizer.from_pretrained("tokenizer")
    cfg = _tiny_cfg(tok)
    torch.manual_seed(3)
    model = OSRTForCausalLM(cfg)
    base_ckpt = tmp_path / "base.pt"
    torch.save({"step": 1, "config": cfg.to_dict(), "model_state_dict": model.state_dict()}, base_ckpt)

    out_dir = tmp_path / "rlvr_opt"
    rlvr_main([
        "--ckpt", str(base_ckpt),
        "--tokenizer-path", "tokenizer",
        "--out-dir", str(out_dir),
        "--steps", "2",
        "--group-size", "2",
        "--prompts-per-step", "2",
        "--gspo-epochs", "1",
        "--max-turns", "1",
        "--max-turn-tokens", "6",
        "--max-total-tokens", "180",
        "--kl-coeff", "0.001",
        "--clip-eps-low", "3e-3",
        "--clip-eps-high", "4e-3",
        "--gdpo",
        "--rollout-backend", "static_latent",
        "--task-mix", "full",
        "--offline-pool",
        "--dynamic-sampling",
        "--max-resample-rounds", "1",
        "--weights-only-final",
        "--ckpt-interval", "2",
        "--log-interval", "1",
        "--no-wandb",
    ])
    final_p = out_dir / "osrt_rlvr_final.pt"
    assert final_p.is_file()
    ck = torch.load(final_p, map_location="cpu", weights_only=False)
    assert ck["step"] == 2
    assert "model_state_dict" in ck
    assert "optimizer_state_dict" not in ck
