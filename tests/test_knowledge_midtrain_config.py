"""Tests for KnowledgeMidtrainConfig, train_main registration, and Colab notebook."""

from __future__ import annotations

import json
from pathlib import Path

from osrt.data import FORMAT_FN_PRETRAIN
from osrt.train_config import KnowledgeMidtrainConfig, MidtrainV5Config
from osrt.train_main import (
    CONFIGS,
    PRETRAIN_V5_FAMILY,
    V5_LINEAGE,
    _parse_args,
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
