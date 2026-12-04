"""Tests for STaR trainer hardening and Modal STaR/harness-eval wiring."""

from __future__ import annotations

import ast
import inspect
import json
import os
import py_compile
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoTokenizer

import app as modal_app
from osrt.config import OSRTConfig
from osrt.model import OSRTForCausalLM
from osrt.sft_data import IGNORE_INDEX
from scripts.eval_agent_harness import build_arg_parser as build_eval_harness_parser
from scripts.train_star_agent import (
    PI_AGENT_TOOLS,
    PI_SYSTEM_PROMPT,
    ScriptedSeedBank,
    StarDatasetBuilder,
    StarExampleEncoder,
    parse_wiseft_alphas,
)
from scripts.train_star_agent import (
    _parse_args as parse_train_star_args,
)
from scripts.train_star_agent import (
    main as star_main,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("tokenizer")


def _tiny_cfg(tok, **overrides: Any) -> OSRTConfig:
    real = len(tok)
    padded = ((real + 127) // 128) * 128
    base: dict[str, Any] = dict(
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
        max_position_embeddings=512,
        use_hra=False,
        moe_grouped_gemm=False,
        router_bias_in_gates=True,
        mtp_loss_weight=0.0,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    base.update(overrides)
    return OSRTConfig(**base)


def _noisy_record(cid: str, repeat_blocks: int, reply: str) -> dict[str, Any]:
    filler = (
        "Archived runbook section: gateway routing table, quarterly invoice notes, "
        "Advent of Code grid traversal notes, and deprecated service inventory.\n"
    ) * repeat_blocks
    return {
        "conversation_id": cid,
        "family_id": cid,
        "bucket": "noisy_context",
        "verified": True,
        "tools": PI_AGENT_TOOLS,
        "messages": [
            {"role": "system", "content": f"{PI_SYSTEM_PROMPT}\n\n{filler}"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": reply},
        ],
    }


def test_length_overflow_never_truncates_and_tracks_dropped_for_length(tok) -> None:
    bank = ScriptedSeedBank()
    short_agents = bank.build_agent_seeds()
    replays = bank.build_replay_seeds()
    noisy_medium = _noisy_record("noisy_med", repeat_blocks=25, reply="Hello! Ready to help with your workspace.")

    for mode in ("per_action", "full_trajectory"):
        tight_enc = StarExampleEncoder(tok, max_seq_len=384, record_mode=mode)
        tight_split = StarDatasetBuilder(tight_enc, val_fraction=0.2, seed=42).build(
            [*short_agents, noisy_medium], replays,
        )
        assert tight_enc.dropped_for_length >= 1
        assert tight_split.rejection_counts["dropped_for_length"] == tight_enc.dropped_for_length
        # No overflowing example may slip through truncated.
        for ex in (*tight_split.train_examples, *tight_split.val_examples):
            assert len(ex.input_ids) <= 384
            assert ex.response_tokens > 0
            assert ex.conversation_id != "noisy_med"

        wide_enc = StarExampleEncoder(tok, max_seq_len=8192, record_mode=mode)
        wide_split = StarDatasetBuilder(wide_enc, val_fraction=0.2, seed=42).build(
            [*short_agents, noisy_medium], replays,
        )
        assert wide_enc.dropped_for_length == 0
        assert "dropped_for_length" not in wide_split.rejection_counts
        kept_noisy = [
            ex for ex in (*wide_split.train_examples, *wide_split.val_examples)
            if ex.conversation_id == "noisy_med"
        ]
        assert kept_noisy
        sup_text = tok.decode(
            [t for t, y in zip(kept_noisy[0].input_ids, kept_noisy[0].labels, strict=True) if y != IGNORE_INDEX]
        )
        assert "Ready to help with your workspace." in sup_text

    # Default max_seq_len=8192 accommodates ~5K-6K noisy-context prompts with 0 target loss.
    default_enc = StarExampleEncoder(tok)
    assert default_enc.max_seq_len == 8192
    noisy_6k = _noisy_record("noisy_6k", repeat_blocks=220, reply="Hi! What file should we inspect?")
    encoded = default_enc.encode_record(noisy_6k)
    assert len(encoded) == 1
    assert 4096 < len(encoded[0].input_ids) <= 8192
    assert default_enc.dropped_for_length == 0
    sup_6k = tok.decode(
        [t for t, y in zip(encoded[0].input_ids, encoded[0].labels, strict=True) if y != IGNORE_INDEX]
    )
    assert "What file should we inspect?" in sup_6k


def test_parse_wiseft_alphas_validation_and_dedup() -> None:
    assert parse_wiseft_alphas("0.5, 0.7") == [0.5, 0.7]
    assert parse_wiseft_alphas("", 0.5) == [0.5]
    assert parse_wiseft_alphas("0.5,0.7", 0.5) == [0.5, 0.7]
    assert parse_wiseft_alphas("") == []
    with pytest.raises(ValueError, match="strictly in"):
        parse_wiseft_alphas("0.5,1.0")
    with pytest.raises(ValueError, match="strictly in"):
        parse_wiseft_alphas("-0.2")


def test_train_star_agent_wiseft_alphas_bf16_logging_and_round2_reload(
    tmp_path: Path, tok, capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _tiny_cfg(tok, max_position_embeddings=1024)
    torch.manual_seed(11)
    model = OSRTForCausalLM(cfg)
    base_ckpt = tmp_path / "base.pt"
    torch.save({"step": 10, "config": cfg.to_dict(), "model_state_dict": model.state_dict()}, base_ckpt)
    before_w = model.model.blocks[0].q_proj.weight.detach().clone()

    out_r1 = tmp_path / "r1"
    summary_r1 = star_main([
        "--ckpt", str(base_ckpt),
        "--tokenizer-path", "tokenizer",
        "--out-dir", str(out_r1),
        "--run-id", "star-v1-r1",
        "--steps", "2",
        "--warmup-steps", "1",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-seq-len", "512",
        "--eval-interval", "2",
        "--log-interval", "1",
        "--replay-ratio", "0.25",
        "--wiseft-alphas", "0.5,0.7",
        "--save-bf16",
    ])
    captured = capsys.readouterr().out
    assert "step 1/2 | train_loss " in captured
    assert "step 2/2 | train_loss " in captured
    assert "| val_loss " in captured and "| lr " in captured and "| elapsed " in captured

    final_p = out_r1 / "osrt_star_star-v1-r1_final.pt"
    w50_p = out_r1 / "osrt_star_star-v1-r1_wiseft_0.50.pt"
    w70_p = out_r1 / "osrt_star_star-v1-r1_wiseft_0.70.pt"
    assert final_p.is_file() and w50_p.is_file() and w70_p.is_file()
    assert summary_r1["saved_dtype"] == "bfloat16"
    assert summary_r1["wiseft_ckpts"] == {"0.50": str(w50_p), "0.70": str(w70_p)}

    ck_final = torch.load(final_p, map_location="cpu", weights_only=False)
    ck_w50 = torch.load(w50_p, map_location="cpu", weights_only=False)
    ck_w70 = torch.load(w70_p, map_location="cpu", weights_only=False)
    for ck in (ck_final, ck_w50, ck_w70):
        assert ck["saved_dtype"] == "bfloat16"
        float_tensors = [v for v in ck["model_state_dict"].values() if v.is_floating_point()]
        assert float_tensors and all(t.dtype == torch.bfloat16 for t in float_tensors)

    after_w = ck_final["model_state_dict"]["model.blocks.0.q_proj.weight"].float()
    w50_w = ck_w50["model_state_dict"]["model.blocks.0.q_proj.weight"].float()
    w70_w = ck_w70["model_state_dict"]["model.blocks.0.q_proj.weight"].float()
    assert not torch.allclose(before_w, after_w, atol=1e-4)
    assert torch.allclose(w50_w, 0.5 * before_w + 0.5 * after_w, atol=2e-2, rtol=2e-2)
    assert torch.allclose(w70_w, 0.3 * before_w + 0.7 * after_w, atol=2e-2, rtol=2e-2)

    # Round 2 reloads a bf16 WiSE-FT checkpoint cleanly and exercises optional --hf-repo upload.
    hf_uploads: list[tuple[str, str]] = []

    class _FakeUploadApi:
        def create_repo(self, repo_id: str, private: bool = True, exist_ok: bool = True) -> None:
            del repo_id, private, exist_ok

        def upload_file(
            self,
            *,
            path_or_fileobj: str,
            path_in_repo: str,
            repo_id: str,
            repo_type: str = "model",
            commit_message: str = "",
        ) -> None:
            del repo_type, commit_message
            assert Path(path_or_fileobj).is_file()
            hf_uploads.append((repo_id, path_in_repo))

    fake_hf_mod = types.ModuleType("huggingface_hub")
    fake_hf_mod.HfApi = _FakeUploadApi  # type: ignore[attr-defined]
    prev_hf = sys.modules.get("huggingface_hub")
    sys.modules["huggingface_hub"] = fake_hf_mod
    try:
        out_r2 = tmp_path / "r2"
        summary_r2 = star_main([
            "--ckpt", str(w70_p),
            "--tokenizer-path", "tokenizer",
            "--out-dir", str(out_r2),
            "--run-id", "star-v1-r2",
            "--steps", "1",
            "--warmup-steps", "1",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-seq-len", "512",
            "--eval-interval", "1",
            "--wiseft-alphas", "0.5",
            "--save-bf16",
            "--hf-repo", "HallD/test-star",
        ])
    finally:
        if prev_hf is None:
            sys.modules.pop("huggingface_hub", None)
        else:
            sys.modules["huggingface_hub"] = prev_hf
    assert Path(summary_r2["final_ckpt"]).is_file()
    assert Path(summary_r2["wiseft_ckpts"]["0.50"]).is_file()
    assert {p for _, p in hf_uploads} == {
        "osrt_star_star-v1-r2_final.pt",
        "osrt_star_star-v1-r2_wiseft_0.50.pt",
        "osrt_star_star-v1-r2_summary.json",
    }


def test_app_py_compiles_parses_and_exposes_star_signatures() -> None:
    app_path = REPO_ROOT / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    top_defs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {"run_eval_agent_harness", "run_star_agent", "main"} <= top_defs

    eval_sig = inspect.signature(modal_app.run_eval_agent_harness.get_raw_f())
    assert list(eval_sig.parameters) == [
        "init_hf_repo",
        "init_hf_file",
        "hf_repo",
        "out_name",
        "max_turns",
        "max_tokens",
        "compile_cuda",
    ]
    assert eval_sig.parameters["out_name"].default == "evals/agent_harness_eval.json"
    assert eval_sig.parameters["max_turns"].default == 6
    assert eval_sig.parameters["max_tokens"].default == 512
    assert eval_sig.parameters["compile_cuda"].default is True

    star_sig = inspect.signature(modal_app.run_star_agent.get_raw_f())
    expected_defaults = {
        "hf_repo": "HallD/OSRT-Ostinato-star-v1",
        "rounds": 2,
        "steps_r1": 200,
        "steps_r2": 150,
        "lr_r1": 5e-6,
        "lr_r2": 3e-6,
        "batch_size": 2,
        "grad_accum": 4,
        "max_seq_len": 8192,
        "replay_ratio": 0.25,
        "samples_per_task": 4,
        "rollout_tasks": 80,
        "rollout_temp": 0.6,
        "wiseft_alphas": "0.5,0.7",
        "extra_traces_hf_repo": "",
        "extra_traces_hf_file": "",
    }
    for name, default_val in expected_defaults.items():
        assert star_sig.parameters[name].default == default_val

    main_params = inspect.signature(modal_app.main.info.raw_f).parameters
    for flag in (
        "eval_agent_harness",
        "eval_harness_out_name",
        "eval_harness_max_turns",
        "eval_harness_max_tokens",
        "eval_harness_compile_cuda",
        "star_run",
        "star_rounds",
        "star_steps_r1",
        "star_steps_r2",
        "star_lr_r1",
        "star_lr_r2",
        "star_batch_size",
        "star_grad_accum",
        "star_max_seq_len",
        "star_replay_ratio",
        "star_rollout_tasks",
        "star_samples_per_task",
        "star_rollout_temp",
        "star_wiseft_alphas",
        "star_extra_traces_repo",
        "star_extra_traces_file",
    ):
        assert flag in main_params


def test_app_cli_builders_match_script_argparsers() -> None:
    harness_cmd = modal_app._build_eval_harness_cmd(
        "/tmp/ckpt.pt", "/tmp/out.json", max_turns=6, max_tokens=512, max_len=16384, compile_cuda=True,
    )
    h_args = build_eval_harness_parser().parse_args(harness_cmd[2:])
    assert h_args.ckpt == "/tmp/ckpt.pt"
    assert h_args.backend == "cuda"
    assert h_args.max_len == 16384
    assert h_args.compile_cuda is True
    assert h_args.out == "/tmp/out.json"

    train_cmd = modal_app._build_train_star_cmd(
        ckpt_path="/tmp/base.pt",
        out_dir="/tmp/out",
        run_id="star-v1-r1",
        trajectories_jsonls=["/tmp/scripted.jsonl", "/tmp/self_r1.jsonl"],
        replay_jsonl="/tmp/replay.jsonl",
        steps=200,
        lr=5e-6,
        batch_size=2,
        grad_accum=4,
        max_seq_len=8192,
        replay_ratio=0.25,
        wiseft_alphas="0.5,0.7",
        seed=43,
        save_bf16=True,
        no_scripted_seeds=True,
    )
    t_args = parse_train_star_args(train_cmd[2:])
    assert t_args.ckpt == "/tmp/base.pt"
    assert t_args.run_id == "star-v1-r1"
    assert t_args.trajectories_jsonl == ["/tmp/scripted.jsonl", "/tmp/self_r1.jsonl"]
    assert t_args.replay_jsonl == ["/tmp/replay.jsonl"]
    assert t_args.max_seq_len == 8192
    assert t_args.wiseft_alphas == "0.5,0.7"
    assert t_args.save_bf16 is True
    assert t_args.no_scripted_seeds is True

    scripted_cmd = modal_app._build_collect_rollouts_cmd(
        mode="scripted",
        out_trajectories="/tmp/scripted.jsonl",
        out_replay="/tmp/replay.jsonl",
        out_stats="/tmp/scripted_stats.json",
        seed=42,
    )
    assert "--ckpt" not in scripted_cmd
    assert "--mode" in scripted_cmd and "scripted" in scripted_cmd
    assert "--out-trajectories" in scripted_cmd and "--out-replay" in scripted_cmd and "--out-stats" in scripted_cmd

    self_cmd = modal_app._build_collect_rollouts_cmd(
        mode="self_star",
        ckpt_path="/tmp/best.pt",
        num_tasks=80,
        samples_per_task=4,
        temperature=0.6,
        seed=100,
        out_trajectories="/tmp/r1.jsonl",
        out_stats="/tmp/r1_stats.json",
    )
    for required_flag in (
        "--mode",
        "--ckpt",
        "--tokenizer",
        "--backend",
        "--max-len",
        "--num-tasks",
        "--samples-per-task",
        "--temperature",
        "--max-turns",
        "--max-tokens",
        "--seed",
        "--out-trajectories",
        "--out-stats",
        "--compile-cuda",
    ):
        assert required_flag in self_cmd

    # If collect_star_rollouts.py is present (post-merge), verify against its real ArgumentParser too.
    collector_script = REPO_ROOT / "scripts" / "collect_star_rollouts.py"
    if collector_script.is_file():
        import importlib

        mod = importlib.import_module("scripts.collect_star_rollouts")
        parser_fn = getattr(mod, "build_arg_parser", None) or getattr(mod, "_parse_args", None)
        if parser_fn is not None and parser_fn.__name__ == "build_arg_parser":
            parser = parser_fn()
            assert parser.parse_args(scripted_cmd[2:]).mode == "scripted"
            parsed_self = parser.parse_args(self_cmd[2:])
            assert parsed_self.mode == "self_star" and parsed_self.num_tasks == 80


def test_select_best_star_candidate_prefers_harness_violations_and_weakness_guard() -> None:
    def _cand(name: str, h_rate: float, viols: int, w_rate: float) -> dict[str, Any]:
        return {
            "label": name,
            "hf_filename": f"{name}.pt",
            "ckpt_path": f"/tmp/{name}.pt",
            "harness": {
                "overall_pass_rate": h_rate,
                "passed_tasks": int(round(h_rate * 40)),
                "total_tasks": 40,
                "total_violations": viols,
            },
            "weaknesses": {"pass_rate": w_rate, "total_passed": int(round(w_rate * 24)), "total_probes": 24},
        }

    # Guard prevents selecting a raw final checkpoint that collapses weaknesses >10pp below baseline.
    cands = [
        _cand("final", h_rate=0.85, viols=0, w_rate=0.50),
        _cand("wiseft_0.70", h_rate=0.80, viols=0, w_rate=0.83),
        _cand("wiseft_0.50", h_rate=0.80, viols=2, w_rate=0.87),
    ]
    winner = modal_app._select_best_star_candidate(cands, baseline_weak_rate=0.83)
    assert winner["label"] == "wiseft_0.70"


def _handle_fake_subprocess(
    cmd: list[str],
    scores: dict[str, tuple[float, int, float]],
) -> None:
    script = Path(cmd[1]).name
    if script == "eval_agent_harness.py":
        ckpt_name = Path(cmd[cmd.index("--ckpt") + 1]).name
        out_p = Path(cmd[cmd.index("--out") + 1])
        rate, viols, _ = scores.get(ckpt_name, (0.60, 1, 0.80))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({
                "summary": {
                    "total_tasks": 40,
                    "passed_tasks": int(round(rate * 40)),
                    "overall_pass_rate": rate,
                    "by_bucket": {"restraint": {"total": 8, "passed": 7, "pass_rate": 0.875}},
                    "protocol_violations": {"unknown_tool_calls": viols, "repeat_identical_calls": 0},
                },
                "provenance": {"eval_name": "agent_harness_eval", "eval_version": "1.0.0"},
            }),
            encoding="utf-8",
        )
        return
    if script == "eval_weaknesses.py":
        ckpt_name = Path(cmd[cmd.index("--ckpt") + 1]).name
        out_p = Path(cmd[cmd.index("--out") + 1])
        _, _, w_rate = scores.get(ckpt_name, (0.60, 1, 0.80))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({
                "total_passed": int(round(w_rate * 24)),
                "total_probes": 24,
                "pass_rate": w_rate,
                "categories": {"code_verification": {"passed": 3, "total": 3}},
            }),
            encoding="utf-8",
        )
        return
    if script == "collect_star_rollouts.py":
        out_traj = Path(cmd[cmd.index("--out-trajectories") + 1])
        out_stats = Path(cmd[cmd.index("--out-stats") + 1])
        out_traj.parent.mkdir(parents=True, exist_ok=True)
        out_traj.write_text('{"conversation_id": "t1", "messages": []}\n', encoding="utf-8")
        out_stats.write_text(json.dumps({"kept": 12, "keep_rate": 0.5}), encoding="utf-8")
        if "--out-replay" in cmd:
            out_rep = Path(cmd[cmd.index("--out-replay") + 1])
            out_rep.write_text('{"conversation_id": "r1", "messages": []}\n', encoding="utf-8")
        return
    if script == "train_star_agent.py":
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        run_id = cmd[cmd.index("--run-id") + 1]
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"osrt_star_{run_id}"
        final_f = out_dir / f"{prefix}_final.pt"
        w50_f = out_dir / f"{prefix}_wiseft_0.50.pt"
        w70_f = out_dir / f"{prefix}_wiseft_0.70.pt"
        for f in (final_f, w50_f, w70_f):
            f.write_bytes(b"bf16-ckpt")
        (out_dir / f"{prefix}_summary.json").write_text(
            json.dumps({
                "final_ckpt": str(final_f),
                "wiseft_ckpts": {"0.50": str(w50_f), "0.70": str(w70_f)},
                "train_loss": 0.42,
                "val_loss_start": 0.90,
                "val_loss_end": 0.55,
                "train_examples": 120,
                "val_examples": 24,
                "dropped_for_length": 0,
            }),
            encoding="utf-8",
        )


def test_mocked_eval_harness_and_two_round_star_flywheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploads: list[tuple[str, str]] = []
    created_repos: list[str] = []
    commands: list[list[str]] = []
    vol_commits = 0
    vol_reloads = 0

    def _redirect(p: str) -> str:
        return str(tmp_path / p.lstrip("/")) if p.startswith(("/vol/", "/tmp/")) else p

    class _FakeVol:
        def reload(self) -> None:
            nonlocal vol_reloads
            vol_reloads += 1

        def commit(self) -> None:
            nonlocal vol_commits
            vol_commits += 1

    class _FakeHfApi:
        def create_repo(self, repo_id: str, private: bool = True, exist_ok: bool = True) -> None:
            del private, exist_ok
            created_repos.append(repo_id)

        def upload_file(
            self,
            *,
            path_or_fileobj: str,
            path_in_repo: str,
            repo_id: str,
            repo_type: str = "model",
            commit_message: str = "",
        ) -> None:
            del repo_type, commit_message
            assert Path(_redirect(str(path_or_fileobj))).is_file()
            uploads.append((repo_id, path_in_repo))

    def _fake_download(repo_id: str, filename: str, local_dir: str = "") -> str:
        del repo_id
        dst = tmp_path / (Path(local_dir).name or "dl") / Path(filename).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"fake-ckpt")
        return str(dst)

    scores = {
        "base.pt": (0.50, 4, 0.83),
        "osrt_star_star-v1-r1_final.pt": (0.72, 2, 0.80),
        "osrt_star_star-v1-r1_wiseft_0.70.pt": (0.78, 0, 0.83),
        "osrt_star_star-v1-r1_wiseft_0.50.pt": (0.70, 1, 0.83),
        "osrt_star_star-v1-r2_final.pt": (0.85, 1, 0.80),
        "osrt_star_star-v1-r2_wiseft_0.70.pt": (0.88, 0, 0.83),
        "osrt_star_star-v1-r2_wiseft_0.50.pt": (0.82, 0, 0.83),
    }

    def _fake_run(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> None:
        del check
        assert env is not None and env.get("HF_HUB_DISABLE_XET") == "1"
        fixed = [_redirect(tok) if tok.startswith(("/vol/", "/tmp/")) else tok for tok in cmd]
        commands.append(fixed)
        _handle_fake_subprocess(fixed, scores)

    fake_hf_mod = types.ModuleType("huggingface_hub")
    fake_hf_mod.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    fake_hf_mod.hf_hub_download = _fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_mod)
    monkeypatch.setattr(modal_app, "vol", _FakeVol())
    monkeypatch.setattr("subprocess.run", _fake_run)

    real_makedirs = os.makedirs
    monkeypatch.setattr(
        os,
        "makedirs",
        lambda name, mode=0o777, exist_ok=False: real_makedirs(_redirect(str(name)), mode=mode, exist_ok=exist_ok),
    )
    orig_open = open
    monkeypatch.setattr(
        "builtins.open",
        lambda file, *a, **kw: orig_open(_redirect(str(file)), *a, **kw)
        if isinstance(file, str) and file.startswith(("/vol/", "/tmp/"))
        else orig_open(file, *a, **kw),
    )
    orig_isfile = os.path.isfile
    monkeypatch.setattr(os.path, "isfile", lambda p: orig_isfile(_redirect(str(p))))
    orig_getsize = os.path.getsize
    monkeypatch.setattr(os.path, "getsize", lambda p: orig_getsize(_redirect(str(p))))

    # 1. Test run_eval_agent_harness
    eval_res = modal_app.run_eval_agent_harness.get_raw_f()(
        "HallD/base-repo", "base.pt", out_name="evals/custom_harness.json",
    )
    assert eval_res["overall_pass_rate"] == 0.50
    assert eval_res["total_violations"] == 4
    assert ("HallD/base-repo", "evals/custom_harness.json") in uploads

    # 2. Test 2-round run_star_agent
    star_res = modal_app.run_star_agent.get_raw_f()(
        "HallD/base-repo",
        "base.pt",
        hf_repo="HallD/OSRT-Ostinato-star-v1",
        rounds=2,
        steps_r1=200,
        steps_r2=150,
    )
    assert star_res["winning_checkpoint"] == "r2_wiseft_0.70.pt"
    assert star_res["comparison"]["baseline"]["overall_pass_rate"] == 0.50
    assert star_res["comparison"]["r1"]["overall_pass_rate"] == 0.78
    assert star_res["comparison"]["r2"]["overall_pass_rate"] == 0.88
    assert vol_reloads >= 2 and vol_commits >= 3
    assert "HallD/OSRT-Ostinato-star-v1" in created_repos

    # Verify R2 self_star rollout used the winning R1 candidate (r1_wiseft_0.70.pt) and disjoint seed 200.
    self_cmds = [c for c in commands if Path(c[1]).name == "collect_star_rollouts.py" and "self_star" in c]
    assert len(self_cmds) == 2
    assert Path(self_cmds[0][self_cmds[0].index("--ckpt") + 1]).name == "base.pt"
    assert self_cmds[0][self_cmds[0].index("--seed") + 1] == "100"
    assert Path(self_cmds[1][self_cmds[1].index("--ckpt") + 1]).name == "osrt_star_star-v1-r1_wiseft_0.70.pt"
    assert self_cmds[1][self_cmds[1].index("--seed") + 1] == "200"

    # Verify R2 training accumulated scripted + r1 + r2 trajectories.
    train_cmds = [c for c in commands if Path(c[1]).name == "train_star_agent.py"]
    assert len(train_cmds) == 2
    r1_trajs = [train_cmds[0][i + 1] for i, a in enumerate(train_cmds[0]) if a == "--trajectories-jsonl"]
    r2_trajs = [train_cmds[1][i + 1] for i, a in enumerate(train_cmds[1]) if a == "--trajectories-jsonl"]
    assert len(r1_trajs) == 2 and len(r2_trajs) == 3

    uploaded_paths = {p for repo, p in uploads if repo == "HallD/OSRT-Ostinato-star-v1"}
    for expected in (
        "evals/baseline_agent_harness.json",
        "evals/baseline_weaknesses.json",
        "r1_final.pt",
        "r1_wiseft_0.50.pt",
        "r1_wiseft_0.70.pt",
        "r2_final.pt",
        "r2_wiseft_0.50.pt",
        "r2_wiseft_0.70.pt",
        "evals/star_flywheel_summary.json",
    ):
        assert expected in uploaded_paths
