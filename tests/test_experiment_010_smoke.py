"""Smoke test for Experiment 010 MoE routing runner."""

import pytest
from pathlib import Path
from mosaic.counterfactual.experiment_010_moe import Experiment010MoERunner, Experiment010Config


def test_experiment_010_smoke_pipeline(tmp_path):
    config = Experiment010Config(
        evaluations_path=Path("data/processed/experiments/009a_dragon_dry_run/specialist_evaluations.jsonl"),
        sampled_positions_path=Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl"),
        cache_dir=Path("data/cache/specialists"),
        output_dir=tmp_path,
        seed=42,
        max_positions=30,  # Small subset for quick smoke test
        quality_threshold=25.0,
    )
    runner = Experiment010MoERunner(config)
    summary = runner.run()

    assert summary["sample_size"] == 30
    assert "splits" in summary
    assert "test_results_mosaic" in summary
    assert "test_results_sf_top1" in summary
    assert "verdict" in summary
    assert summary["verdict"]["decision"] in ("GO", "CONDITIONAL GO", "NO-GO")

    # Verify generated artifacts
    assert (tmp_path / "experiment_010_summary.json").exists()
    assert (tmp_path / "experiment_010_report.md").exists()
    assert (tmp_path / "predictions.jsonl").exists()
    assert (tmp_path / "train_games.json").exists()
    assert (tmp_path / "test_games.json").exists()
