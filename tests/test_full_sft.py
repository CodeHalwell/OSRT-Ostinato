"""Full-weight SFT config, loader dispatch, and train_main CLI wiring."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from osrt import train as train_mod  # noqa: E402
from osrt import train_main  # noqa: E402
from osrt.train_config import FullSFTConfig, MidtrainConfig  # noqa: E402


def test_full_sft_config_validates_and_separates_holdout():
    cfg = FullSFTConfig()
    cfg.validate()
    assert cfg.assistant_only_loss is True
    assert cfg.lr_schedule == "cosine"
    assert cfg.optimizer_name == "muon"
    train_ds = cfg.phases["sft"]["datasets"]
    hold_ds = cfg.holdout_datasets()
    assert len(train_ds) == len(hold_ds) == 7
    assert all(d["format"] == "sft" for d in train_ds)
    assert all(d.get("skip") == 500 for d in train_ds)
    assert all("skip" not in d and d.get("take") == 500 for d in hold_ds)
    assert abs(sum(d["weight"] for d in train_ds) - 1.0) < 1e-6


def test_make_train_loader_dispatches_to_sft_loader(monkeypatch):
    calls: list[tuple[str, dict]] = []

    def fake_sft_loader(datasets, seq_len, tok, batch_size, seed, resume_state=None):
        calls.append(("sft", {"seed": seed, "resume_state": resume_state}))
        return "SFT_LOADER"

    def fake_pretrain_loader(datasets, seq_len, tok, batch_size, step_num, **kw):
        calls.append(("pretrain", {"step_num": step_num, **kw}))
        return "PRETRAIN_LOADER"

    import osrt.sft_data as sft_data
    monkeypatch.setattr(sft_data, "make_sft_loader", fake_sft_loader)
    monkeypatch.setattr(train_mod, "make_loader", fake_pretrain_loader)

    sft_cfg = FullSFTConfig()
    assert train_mod._make_train_loader(
        sft_cfg.phases["sft"]["datasets"], 4096, "./tokenizer", 3, 42, sft_cfg,
        num_workers=0, resume_state={"a": 1},
    ) == "SFT_LOADER"
    assert calls[-1] == ("sft", {"seed": 42, "resume_state": {"a": 1}})

    mid_cfg = MidtrainConfig()
    assert train_mod._make_train_loader(
        mid_cfg.phases["midtrain"]["datasets"], 4096, "./tokenizer", 3, 7, mid_cfg,
        num_workers=0,
    ) == "PRETRAIN_LOADER"
    assert calls[-1] == ("pretrain", {"step_num": 7, "num_workers": 0})


def test_train_main_parses_full_sft_and_init_flags():
    assert "full_sft" in train_main.CONFIGS
    args = train_main._parse_args([
        "--config", "full_sft",
        "--init-hf-repo", "HallD/OSRT-Ostinato-midtrain-v4-cooldown-48000",
        "--init-hf-file", "osrt_step_51000.pt",
        "--micro-batch-scale", "0.5",
        "--total-steps", "1500",
    ])
    assert args.config == "full_sft"
    assert args.init_hf_repo == "HallD/OSRT-Ostinato-midtrain-v4-cooldown-48000"
    assert args.init_hf_file == "osrt_step_51000.pt"
    assert args.total_steps == 1500


def test_midtrain_recipe_metadata_is_strict_and_unchanged():
    cfg = MidtrainConfig()
    meta = train_mod._training_recipe_metadata(cfg)
    assert meta["total_steps"] == 123_000
    assert meta["peak_lr"] == 5e-5
    assert meta["muon_lr"] == 1.5e-3
    assert "assistant_only_loss" not in meta
