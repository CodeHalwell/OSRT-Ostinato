"""Tests for KnowledgeMidtrainConfig, train_main registration, and Colab notebook."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osrt.data import FORMAT_FN_PRETRAIN
from osrt.train import _training_recipe_metadata, assert_no_resume_drift
from osrt.train_config import KnowledgeMidtrainConfig, MidtrainV5Config
from osrt.train_main import (
    CONFIGS,
    PRETRAIN_V5_FAMILY,
    V5_LINEAGE,
    _parse_args,
    apply_micro_batch_size,
    apply_runtime_overrides,
)

ROOT = Path(__file__).resolve().parent.parent

PILLAR_STREAMS = {
    "math": {
        "nemotron-cc-math-4plus",
        "nemotron-cc-math-mind",
        "finemath-4plus",
        "megamath-web-pro",
        "openmathinstruct-2",
        "numinamath-1.5",
    },
    "code": {
        "stack-v3",
        "stack-edu-python",
        "stack-edu-rust",
        "stack-edu-go",
        "starcoder2-ir-rust",
        "starcoder2-docs",
        "starcoder2-kaggle",
        "nemotron-sci-coding",
        "opc-package-instruct",
        "opencodeinstruct",
        "nemotron-code-syn-qa",
        "nemotron-code-review",
        "synthetic-text-to-sql",
    },
    "science": {
        "pes2o-filtered",
        "arxiv-filtered",
        "pubmed-filtered",
        "nemotron-stem-sft",
        "nemotron-rqa",
        "cosmopedia-openstax",
        "cosmopedia-stanford",
    },
    "general": {
        "fineweb-edu",
        "nemotron-cc-hq-syn",
        "nemotron-cc-dqa",
        "cosmopedia-v2",
        "wikipedia-en",
        "nemotron-fact-seeking",
        "nemotron-mcq",
    },
    "uk_regulated": {
        "uk-legislation",
        "uk-hansard",
        "govuk-policy-qa",
        "lexglue-eurlex",
        "lexglue-ledgar",
        "nemotron-finance-v1",
        "finance-instruct-500k",
        "flare-finqa",
        "nemotron-economics",
        "nemotron-pii",
    },
}

EXPECTED_PILLAR_WEIGHTS = {
    "math": 0.220,
    "code": 0.260,
    "science": 0.160,
    "general": 0.220,
    "uk_regulated": 0.140,
}


def test_knowledge_midtrain_config_hyperparams_and_inheritance() -> None:
    cfg = KnowledgeMidtrainConfig()
    assert isinstance(cfg, MidtrainV5Config)
    cfg.validate()

    assert cfg.total_steps == 250_000
    assert cfg.warmup_steps == 1_000
    assert cfg.lr_schedule == "wsd"
    assert cfg.wsd_decay_frac == 0.12
    assert cfg.peak_lr == 4e-5
    assert cfg.min_lr == 4e-6
    assert cfg.muon_lr == 1.2e-3
    assert cfg.muon_min_lr == 1.2e-4
    assert cfg.weight_decay == 0.2
    assert cfg.eval_at_start is True
    assert cfg.eval_interval == 500
    assert cfg.ckpt_interval == 500
    assert cfg.dataloader_num_workers == 0
    assert cfg.router_gumbel_tau_init == 0.0
    assert cfg.per_token_entropy_drop_frac == 0.05
    assert cfg.eval_seq_len == 4096
    assert cfg.eval_batch_size == 6
    assert cfg.wandb_run_name == "osrt-knowledge-midtrain"

    assert list(cfg.phases) == ["knowledge_midtrain"]
    ph = cfg.phases["knowledge_midtrain"]
    assert (ph["start"], ph["end"]) == (0, 250_000)
    assert (ph["seq_len"], ph["batch_size"], ph["grad_accum_steps"]) == (4096, 6, 11)
    assert cfg.total_tokens() == 250_000 * 6 * 11 * 4096

    cfg.scale_micro_batches(0.5)
    ph_scaled = cfg.phases["knowledge_midtrain"]
    assert (ph_scaled["batch_size"], ph_scaled["grad_accum_steps"]) == (3, 22)
    scaled_tokens = (
        ph_scaled["batch_size"]
        * ph_scaled["grad_accum_steps"]
        * ph_scaled["seq_len"]
    )
    assert scaled_tokens == 270_336


def test_knowledge_midtrain_five_pillars_weights_and_rust_go() -> None:
    cfg = KnowledgeMidtrainConfig()
    datasets = cfg.phases["knowledge_midtrain"]["datasets"]
    assert len(datasets) == 43

    names = [d["name"] for d in datasets]
    assert len(names) == len(set(names))

    total_weight = sum(d["weight"] for d in datasets)
    assert abs(total_weight - 1.0) < 1e-9

    by_name = {d["name"]: d for d in datasets}
    covered = set().union(*PILLAR_STREAMS.values())
    assert set(by_name) == covered

    for pillar, stream_names in PILLAR_STREAMS.items():
        pillar_weight = sum(by_name[n]["weight"] for n in stream_names)
        assert abs(pillar_weight - EXPECTED_PILLAR_WEIGHTS[pillar]) < 1e-9, pillar

    for d in datasets:
        fmt = d.get("format")
        assert fmt is None or fmt in FORMAT_FN_PRETRAIN, d["name"]

    assert by_name["stack-edu-rust"]["weight"] == 0.030
    assert by_name["starcoder2-ir-rust"]["weight"] == 0.010
    assert by_name["stack-edu-go"]["weight"] == 0.025


def test_knowledge_midtrain_train_main_registration_and_cli() -> None:
    assert CONFIGS["knowledge_midtrain"] is KnowledgeMidtrainConfig
    assert "knowledge_midtrain" in V5_LINEAGE
    assert "knowledge_midtrain" in PRETRAIN_V5_FAMILY

    args = _parse_args([
        "--config", "knowledge_midtrain",
        "--tokenizer-path", "./tokenizer",
        "--ckpt-dir", "./checkpoints/knowledge_midtrain",
        "--hf-repo", "HallD/OSRT-Ostinato-knowledge",
        "--init-hf-repo", "HallD/OSRT-Ostinato-midtrain-v5",
        "--init-hf-file", "osrt_final.pt",
        "--micro-batch-scale", "0.5",
        "--stop-step", "18500",
    ])
    assert args.config == "knowledge_midtrain"
    assert args.micro_batch_scale == 0.5
    assert args.stop_step == 18500
    assert args.init_hf_repo == "HallD/OSRT-Ostinato-midtrain-v5"
    assert args.init_hf_file == "osrt_final.pt"


def test_knowledge_midtrain_colab_notebook_structure() -> None:
    nb_path = ROOT / "notebooks" / "knowledge_midtrain_colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6

    all_code = "\n".join("".join(c["source"]) for c in code_cells)
    active_lines = [
        ln for ln in all_code.splitlines() if not ln.lstrip().startswith("#")
    ]
    active_code = "\n".join(active_lines)
    gpu_probe = "nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv"
    assert gpu_probe in active_code
    assert '"datasets>=4.6.1,<5.0"' in active_code
    assert '"pyarrow<24"' in active_code
    assert '"huggingface_hub>=0.35,<2.0"' in active_code
    assert "--no-deps -e ." in active_code
    assert "--upgrade" not in active_code
    assert "nohup" not in active_code
    assert "TOKENIZERS_PARALLELISM" in active_code
    assert "PYTORCH_CUDA_ALLOC_CONF" in active_code
    assert "validate_tokenizer_contract" in active_code
    assert "KnowledgeMidtrainConfig" in active_code
    assert "--config knowledge_midtrain" in active_code
    assert "HallD/OSRT-Ostinato-knowledge" in active_code
    assert "HallD/OSRT-Ostinato-knowledge-cooldown" in active_code
    assert "--stop-step" in active_code
    assert "--cooldown-steps" in active_code


@pytest.mark.parametrize("ckpt_flag", ["--grad-ckpt", "--gradient-checkpointing"])
def test_rtx3090_grad_ckpt_and_exact_micro_batch_size_one(ckpt_flag: str) -> None:
    args = _parse_args([
        "--config", "knowledge_midtrain",
        "--micro-batch-size", "1",
        ckpt_flag,
        "--stop-step", "18500",
    ])
    assert args.grad_ckpt is True
    assert args.micro_batch_size == 1
    assert args.micro_batch_scale is None

    cfg = CONFIGS[args.config]()
    apply_runtime_overrides(cfg, args)
    ph = cfg.phases["knowledge_midtrain"]
    assert ph["batch_size"] == 1
    assert ph["grad_accum_steps"] == 66
    assert ph["seq_len"] == 4096
    assert ph["batch_size"] * ph["grad_accum_steps"] * ph["seq_len"] == 270_336
    assert cfg.total_tokens() == 250_000 * 270_336
    assert cfg.gradient_checkpointing is True
    assert cfg.eval_batch_size == 1
    assert cfg.eval_steps == 120


@pytest.mark.parametrize(("micro_bs", "expected_ga", "expected_eval_bs"), [
    (2, 33, 2),
    (3, 22, 3),
    (6, 11, 6),
])
def test_micro_batch_size_divisors_preserve_tokens_and_eval_budget(
    micro_bs: int, expected_ga: int, expected_eval_bs: int,
) -> None:
    cfg = KnowledgeMidtrainConfig()
    orig_eval_seqs = cfg.eval_batch_size * cfg.eval_steps
    apply_micro_batch_size(cfg, micro_bs)
    ph = cfg.phases["knowledge_midtrain"]
    assert ph["batch_size"] == micro_bs
    assert ph["grad_accum_steps"] == expected_ga
    assert ph["batch_size"] * ph["grad_accum_steps"] * ph["seq_len"] == 270_336
    assert cfg.eval_batch_size == expected_eval_bs
    assert cfg.eval_batch_size * cfg.eval_steps == orig_eval_seqs


@pytest.mark.parametrize("bad_micro_bs", [0, -1, 4, 5, 7, 12])
def test_micro_batch_size_rejects_invalid_or_non_divisible(bad_micro_bs: int) -> None:
    cfg = KnowledgeMidtrainConfig()
    orig_phase = dict(cfg.phases["knowledge_midtrain"])
    with pytest.raises(ValueError):
        apply_micro_batch_size(cfg, bad_micro_bs)
    assert cfg.phases["knowledge_midtrain"] == orig_phase


def test_micro_batch_size_and_scale_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        _parse_args([
            "--config", "knowledge_midtrain",
            "--micro-batch-size", "1",
            "--micro-batch-scale", "0.5",
        ])
    args = _parse_args(["--config", "knowledge_midtrain", "--micro-batch-size", "1"])
    args.micro_batch_scale = 0.5
    with pytest.raises(ValueError, match="only one"):
        apply_runtime_overrides(KnowledgeMidtrainConfig(), args)


def test_rtx3090_and_colab_g4_resume_handoff_is_drift_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OSRT_ALLOW_RECIPE_DRIFT", raising=False)
    tok_dir = str(ROOT / "tokenizer")

    cfg_3090 = KnowledgeMidtrainConfig()
    apply_runtime_overrides(
        cfg_3090,
        _parse_args([
            "--config", "knowledge_midtrain",
            "--micro-batch-size", "1",
            "--grad-ckpt",
        ]),
    )
    cfg_g4 = KnowledgeMidtrainConfig()
    apply_runtime_overrides(
        cfg_g4,
        _parse_args([
            "--config", "knowledge_midtrain",
            "--micro-batch-scale", "0.5",
        ]),
    )

    ckpt_3090 = {"training_recipe": _training_recipe_metadata(cfg_3090, tok_dir)}
    ckpt_g4 = {"training_recipe": _training_recipe_metadata(cfg_g4, tok_dir)}
    assert_no_resume_drift(ckpt_3090, train_cfg=cfg_g4, tokenizer_name=tok_dir)
    assert_no_resume_drift(ckpt_g4, train_cfg=cfg_3090, tokenizer_name=tok_dir)

    drifted = KnowledgeMidtrainConfig()
    apply_micro_batch_size(drifted, 1)
    drifted.phases["knowledge_midtrain"]["grad_accum_steps"] = 65
    with pytest.raises(RuntimeError, match="phase_plan"):
        assert_no_resume_drift(ckpt_3090, train_cfg=drifted, tokenizer_name=tok_dir)
