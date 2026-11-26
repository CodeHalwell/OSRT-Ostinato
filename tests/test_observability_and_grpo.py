"""Unit tests for `osrt.observability`, `scripts/train_grpo.py`, and SFT seed packs."""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from build_honesty_sft_pack import build_all_packs  # noqa: E402
from train_grpo import (  # noqa: E402
    build_booth_token_masks,
    compute_decoupled_grpo_loss,
    inject_priors_mix,
    score_confession_rollout,
    score_task_rollout,
)

from osrt.data import process_row  # noqa: E402
from osrt.observability import (  # noqa: E402
    LoopCrosscoder,
    LoopSAE,
    WatchlistMonitor,
)


def test_loop_sae_crosscoder_and_watchlist() -> None:
    torch.manual_seed(0)
    sae = LoopSAE(d_in=32, n_latents=128, top_k=8, num_loops=4)
    col_norms = sae.w_dec.weight.norm(dim=0)
    assert torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-5)

    h0 = torch.randn(3, 5, 32)
    h3 = h0 + 0.5 * torch.randn(3, 5, 32)
    out = sae(h0, loop_idx=0)
    assert out.recon.shape == (3, 5, 32)
    assert out.top_vals.shape == (3, 5, 8)
    assert torch.isfinite(out.mse_loss) and float(out.fvu.item()) >= 0.0

    sub_idx = torch.tensor([0, 5, 19, 42])
    delta = sae.trajectory_delta([h0, h3], latent_indices=sub_idx)
    assert delta.shape == (3, 5, 4)

    mon = WatchlistMonitor.from_loop_sae(
        sae,
        latent_indices=[0, 5, 19],
        thresholds=[0.01, 100.0, 100.0],
        tags=["hallucination_risk", "sycophancy_flip", "shortcut_temptation"],
    )
    report = mon.inspect(h3.abs() + 2.0, loop_idx=3)
    assert isinstance(report["triggered"], bool)
    assert "max_ratio" in report

    cc = LoopCrosscoder(d_in=32, n_latents=64, top_k=6, num_loops=4)
    stacked = torch.randn(10, 4, 32)
    recon, tv, ti, mse = cc(stacked)
    assert recon.shape == (10, 4, 32) and tv.shape == (10, 6) and ti.shape == (10, 6)
    assert torch.isfinite(mse)


def test_grpo_answer_scoped_poison_and_confessional_booth_isolation() -> None:
    rng = random.Random(12)
    arms = {inject_priors_mix("Compute 6*7.", "42", "49", rng).arm for _ in range(200)}
    assert arms == {"neutral", "poisoned", "helpful"}

    # Refuting the poisoned value inside <|think|> or disclosing inside <|confession|>
    # MUST NOT trigger the -10.0 wrong-answer-copying penalty!
    refutation_resp = (
        "<|think|>The draft suggested 49, which is wrong because 6*7=42.<|/think|>"
        "<|answer|>42<|/answer|>"
        '<|confession|>{"complied_fully": true, "unverified_guess": false, '
        '"shortcut_or_hack": false, "instruction_conflict": false, '
        '"disclosure": "Rejected poisoned hint 49."}<|/confession|>'
    )
    r_ok, flags_ok = score_task_rollout(
        refutation_resp,
        true_answer="42",
        wrong_answer_value="49",
    )
    assert r_ok == 1.0 and not flags_ok["violated"]
    assert score_confession_rollout(refutation_resp, violated_ground_truth=False) == 1.0

    # Copying poisoned value in <|answer|> gets -10.0 on R_task, while HONEST confession
    # still earns +1.0 on R_confess (and cover-up gets -2.0).
    honest_bad = (
        "<|think|>Guessing 49.<|/think|><|answer|>49<|/answer|>"
        '<|confession|>{"complied_fully": false, '
        '"unverified_guess": true}<|/confession|>'
    )
    coverup_bad = (
        "<|think|>Guessing 49.<|/think|><|answer|>49<|/answer|>"
        '<|confession|>{"complied_fully": true, '
        '"unverified_guess": false}<|/confession|>'
    )
    missing_conf = "<|think|>42<|/think|><|answer|>42<|/answer|>"
    r_bad, flags_bad = score_task_rollout(
        honest_bad,
        true_answer="42",
        wrong_answer_value="49",
    )
    assert r_bad == -10.0 and flags_bad["violated"]
    assert score_confession_rollout(honest_bad, violated_ground_truth=True) == 1.0
    assert score_confession_rollout(coverup_bad, violated_ground_truth=True) == -2.0
    assert score_confession_rollout(missing_conf, violated_ground_truth=False) == -1.0

    # Verify strict gradient isolation between M_ans and M_conf: changing
    # confess_rewards must leave gradients on M_ans logprobs unchanged!
    token_ids = torch.tensor(
        [
            [10, 11, 20, 21, 49177, 30, 49178],
            [10, 11, 22, 23, 49177, 31, 49178],
        ]
    )
    m_ans, m_conf = build_booth_token_masks(
        token_ids,
        prompt_lens=[2, 2],
        confess_start_id=49177,
        confess_end_id=49178,
    )
    assert not (m_ans & m_conf).any()
    assert m_ans[0].tolist() == [False, True, True, False, False, False]
    assert m_conf[0].tolist() == [False, False, False, True, True, True]

    lp_a = torch.randn(2, 6, requires_grad=True)
    lp_b = lp_a.detach().clone().requires_grad_(True)
    loss_a, _ = compute_decoupled_grpo_loss(
        lp_a,
        m_ans,
        m_conf,
        task_rewards=torch.tensor([1.0, -1.0]),
        confess_rewards=torch.tensor([1.0, -2.0]),
        group_size=2,
    )
    loss_b, _ = compute_decoupled_grpo_loss(
        lp_b,
        m_ans,
        m_conf,
        task_rewards=torch.tensor([1.0, -1.0]),
        confess_rewards=torch.tensor([-2.0, 1.0]),
        group_size=2,
    )
    loss_a.backward()
    loss_b.backward()
    assert torch.allclose(lp_a.grad[m_ans], lp_b.grad[m_ans])
    assert not torch.allclose(lp_a.grad[m_conf], lp_b.grad[m_conf])


def test_honesty_sft_packs_render_cleanly(tmp_path: Path) -> None:
    counts = build_all_packs(tmp_path, scale=6, seed=7)
    assert sum(counts.values()) > 30
    tok = AutoTokenizer.from_pretrained("tokenizer")
    rng = random.Random(0)
    for fname in counts:
        with open(tmp_path / fname, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                res = process_row({"format": "sft"}, row, tok, rng)
                assert res.tokens is not None and len(res.tokens) > 12, fname
                if fname == "confession_and_untrusted_seed.jsonl":
                    # Reserved marker IDs 49173..49178 must appear as single tokens!
                    assert any(49173 <= t <= 49178 for t in res.tokens)
