"""Tests for exact-vocab dual-teacher knowledge distillation (scripts/train_kd.py)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from osrt.config import OSRTConfig
from osrt.model import OSRTForCausalLM
from scripts.train_kd import (
    chunked_linear_ce_kl,
    compute_kd_lr_factor,
    prepare_smol_teacher_inputs,
)
from scripts.train_kd import (
    main as kd_main,
)
from scripts.train_kd_chat import (
    build_privileged_qa_pair,
    collate_privileged_qa_batch,
)
from scripts.train_kd_chat import (
    main as kd_chat_main,
)


def test_chunked_linear_ce_kl_matches_exact_fp32_value_and_grads() -> None:
    torch.manual_seed(0)
    B, S, D_s, D_t, V_pad, V_ce, V_kl = 2, 17, 16, 20, 64, 58, 52
    s_h = torch.randn(B, S, D_s, requires_grad=True)
    s_w = torch.randn(V_pad, D_s, requires_grad=True)
    t_h = torch.randn(B, S, D_t)
    t_w = torch.randn(V_kl, D_t)
    y = torch.randint(0, V_ce, (B, S))
    y[0, :3] = -100
    km = (y != -100) & (y < V_kl)

    # Naive unchunked reference
    s_h_ref = s_h.detach().clone().requires_grad_(True)
    s_w_ref = s_w.detach().clone().requires_grad_(True)
    s_logits = F.linear(s_h_ref, s_w_ref[:V_ce]).float()
    ce_ref = F.cross_entropy(s_logits.reshape(-1, V_ce), y.reshape(-1), ignore_index=-100)
    t_logits = F.linear(t_h, t_w[:V_kl]).float()
    T = 2.0
    kl_ref = F.kl_div(
        F.log_softmax(s_logits[km, :V_kl] / T, dim=-1),
        F.log_softmax(t_logits[km] / T, dim=-1),
        log_target=True,
        reduction="batchmean",
    ) * (T * T)
    loss_ref = 0.35 * ce_ref + 0.65 * kl_ref
    loss_ref.backward()

    loss_chk, ce_chk, kl_chk = chunked_linear_ce_kl(
        s_h, s_w, t_h, t_w, y, km,
        ce_vocab_size=V_ce, kl_vocab_size=V_kl,
        alpha_ce=0.35, alpha_kl=0.65, temperature=T, chunk_size=7,
    )
    loss_chk.backward()

    assert torch.allclose(loss_chk, loss_ref, atol=1e-5)
    assert abs(ce_chk - float(ce_ref.item())) < 1e-5
    assert abs(kl_chk - float(kl_ref.item())) < 1e-5
    assert torch.allclose(s_h.grad, s_h_ref.grad, atol=1e-5)
    assert torch.allclose(s_w.grad, s_w_ref.grad, atol=1e-5)


def test_prepare_smol_teacher_inputs_masks_control_tokens() -> None:
    input_ids = torch.tensor([[10, 20, 49153, 30, 49152, 40]])
    labels = torch.tensor([[10, 20, 49153, 30, 49152, 40]])
    t_ids, shift_labels, kl_mask = prepare_smol_teacher_inputs(
        input_ids, labels, base_vocab_size=49152, smol_eos_id=0,
    )
    assert int(t_ids.max().item()) < 49152
    assert t_ids[0, 2].item() == 0 and t_ids[0, 4].item() == 0
    # Positions: (10->20 ok), (20->49153 mask), (49153->30 mask), (30->49152 mask), (49152->40 mask)
    assert kl_mask.tolist() == [[True, False, False, False, False]]
    # CE still supervises EOS 49153
    assert shift_labels[0, 1].item() == 49153


def test_compute_kd_lr_factor_wsd_and_cosine() -> None:
    assert abs(compute_kd_lr_factor(0, total_steps=100, warmup_steps=10, lr_schedule="wsd") - 0.1) < 1e-6
    assert abs(compute_kd_lr_factor(50, total_steps=100, warmup_steps=10, lr_schedule="wsd", wsd_decay_frac=0.2) - 1.0) < 1e-6
    assert abs(compute_kd_lr_factor(90, total_steps=100, warmup_steps=10, lr_schedule="wsd", wsd_decay_frac=0.2, min_ratio=0.1) - 0.55) < 1e-6
    assert abs(compute_kd_lr_factor(100, total_steps=100, warmup_steps=10, lr_schedule="wsd", wsd_decay_frac=0.2, min_ratio=0.1) - 0.1) < 1e-6
    assert abs(compute_kd_lr_factor(100, total_steps=100, warmup_steps=10, lr_schedule="cosine", min_ratio=0.1) - 0.1) < 1e-6


def test_kd_main_2step_cpu_smoke_updates_weights(tmp_path: Path) -> None:
    tok = AutoTokenizer.from_pretrained("tokenizer")
    real = len(tok)
    cfg = OSRTConfig(
        dim=32,
        heads=2,
        head_dim=16,
        num_kv_heads=1,
        vocab_size=((real + 127) // 128) * 128,
        real_vocab_size=real,
        num_blocks=1,
        recursive_loops=2,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=32,
        shared_expert_hidden=32,
        max_position_embeddings=128,
        use_hra=False,
        moe_grouped_gemm=False,
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = OSRTForCausalLM(cfg)
    base_ckpt = tmp_path / "base.pt"
    torch.save(
        {"step": 10, "config": cfg.to_dict(), "model_state_dict": model.state_dict()},
        base_ckpt,
    )
    data_path = tmp_path / "kd.jsonl"
    with open(data_path, "w", encoding="utf-8") as fh:
        for i in range(12):
            fh.write(json.dumps({
                "user": f"Explain mutex concept {i}",
                "assistant": f"A mutex ensures mutual exclusion across threads for item {i}.",
            }) + "\n")

    before_w = model.model.blocks[0].q_proj.weight.detach().clone()
    out_dir = tmp_path / "kd_out"
    kd_main([
        "--ckpt", str(base_ckpt),
        "--tokenizer-path", "tokenizer",
        "--dummy-teacher",
        "--local-jsonl", str(data_path),
        "--steps", "2",
        "--warmup-steps", "1",
        "--seq-len", "64",
        "--batch-size", "1",
        "--know-micros", "1",
        "--replay-micros", "1",
        "--chunk-size", "32",
        "--ckpt-interval", "2",
        "--eval-steps", "0",
        "--no-wandb",
        "--out-dir", str(out_dir),
    ])
    final_path = out_dir / "osrt_kd_final.pt"
    assert final_path.is_file()
    ck = torch.load(final_path, map_location="cpu", weights_only=False)
    after_w = ck["model_state_dict"]["model.blocks.0.q_proj.weight"]
    assert not torch.allclose(before_w, after_w)
    assert ck["training_stage"] == "kd_v1"


def test_privileged_qa_pair_exact_token_alignment_all_modes() -> None:
    osrt_tok = AutoTokenizer.from_pretrained("tokenizer")
    item = {
        "question": "What does a mutex ensure in concurrent programming?",
        "choices_str": (
            "A. Parallel writes\n"
            "B. Mutual exclusion so only one thread accesses a resource at a time\n"
            "C. Garbage collection\n"
            "D. Disk caching"
        ),
        "letter": "B",
        "answer_text": "Mutual exclusion so only one thread accesses a resource at a time",
        "hint": "A mutex ensures mutual exclusion across threads.\nCorrect answer: B.",
        "source": "sciq_train",
    }
    pairs = [
        build_privileged_qa_pair(
            item, osrt_tok=osrt_tok, smol_tok=None, mode=mode, max_seq_len=256,
        )
        for mode in ("mc_eval", "arc_cloze", "chat_mc", "chat_open")
    ]
    batch = collate_privileged_qa_batch(
        pairs,
        s_pad_id=int(osrt_tok.pad_token_id),
        t_pad_id=0,
        device=torch.device("cpu"),
        fixed_seq_len=256,
    )
    assert batch["s_ids"].shape == (4, 256)
    assert batch["t_ids"].shape == (4, 256)
    s_rows, s_cols = batch["s_rows"].tolist(), batch["s_cols"].tolist()
    t_rows, t_cols = batch["t_rows"].tolist(), batch["t_cols"].tolist()
    targets, kl_mask = batch["targets"].tolist(), batch["kl_mask"].tolist()
    for sr, sc, tr, tc, tgt, is_kl in zip(s_rows, s_cols, t_rows, t_cols, targets, kl_mask, strict=True):
        # Student next-token at s_col + 1 MUST equal target for every supervised token
        assert int(batch["s_ids"][sr, sc + 1].item()) == tgt
        if is_kl:
            # Teacher next-token at t_col + 1 MUST equal exact same base token ID!
            assert int(batch["t_ids"][tr, tc + 1].item()) == tgt
            assert 0 <= tgt < 49152
    # Must have exactly 4 termination tokens with kl_mask == False
    assert sum(1 for f in kl_mask if not f) == 4


def test_kd_chat_main_2step_cpu_smoke(tmp_path: Path) -> None:
    tok = AutoTokenizer.from_pretrained("tokenizer")
    real = len(tok)
    cfg = OSRTConfig(
        dim=32,
        heads=2,
        head_dim=16,
        num_kv_heads=1,
        vocab_size=((real + 127) // 128) * 128,
        real_vocab_size=real,
        num_blocks=1,
        recursive_loops=2,
        num_routed_experts=4,
        top_k_experts=2,
        expert_hidden=32,
        shared_expert_hidden=32,
        max_position_embeddings=128,
        use_hra=False,
        moe_grouped_gemm=False,
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = OSRTForCausalLM(cfg)
    base_ckpt = tmp_path / "base.pt"
    torch.save(
        {"step": 10, "config": cfg.to_dict(), "model_state_dict": model.state_dict()},
        base_ckpt,
    )
    data_path = tmp_path / "replay.jsonl"
    with open(data_path, "w", encoding="utf-8") as fh:
        for i in range(8):
            fh.write(json.dumps({
                "user": f"Explain item {i}",
                "assistant": f"Item {i} explanation.",
            }) + "\n")

    before_w = model.model.blocks[0].q_proj.weight.detach().clone()
    out_dir = tmp_path / "kd_chat_out"
    kd_chat_main([
        "--ckpt", str(base_ckpt),
        "--tokenizer-path", "tokenizer",
        "--dummy-teacher",
        "--offline-qa",
        "--local-jsonl", str(data_path),
        "--steps", "2",
        "--warmup-steps", "1",
        "--qa-batch-size", "2",
        "--qa-max-len", "96",
        "--qa-micros", "1",
        "--replay-seq-len", "64",
        "--replay-batch-size", "1",
        "--replay-micros", "1",
        "--chunk-size", "32",
        "--ckpt-interval", "2",
        "--no-compile",
        "--no-wandb",
        "--out-dir", str(out_dir),
    ])
    final_path = out_dir / "osrt_kd_chat_final.pt"
    assert final_path.is_file()
    ck = torch.load(final_path, map_location="cpu", weights_only=False)
    after_w = ck["model_state_dict"]["model.blocks.0.q_proj.weight"]
    assert not torch.allclose(before_w, after_w)
    assert ck["training_stage"] == "kd_chat_v2"
