"""End-to-end smoke test for MOSAIC Experiment 011."""

from pathlib import Path
import pytest

from mosaic.counterfactual.experiment_011_distillation import (
    Experiment011Config,
    Experiment011Runner,
)


def test_experiment_011_smoke(tmp_path):
    """Executes a rapid 2-epoch smoke test across 15 positions."""
    evals_path = Path("data/processed/experiments/009a_dragon_dry_run/specialist_evaluations.jsonl")
    sampled_path = Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl")

    config = Experiment011Config(
        evaluations_path=evals_path,
        sampled_positions_path=sampled_path,
        output_dir=tmp_path / "exp_011_smoke",
        epochs=2,
        batch_size=8,
        learning_rate=1e-3,
        seed=42,
        max_positions=15,
        device="cpu",
    )

    runner = Experiment011Runner(config)
    results = runner.run()

    # Verification of emitted outputs
    assert results is not None
    assert "verdict" in results
    assert results["verdict"]["decision"] in ("GO", "CONDITIONAL GO", "NO-GO")

    out_dir = tmp_path / "exp_011_smoke"
    assert (out_dir / "experiment_011_summary.json").exists()
    assert (out_dir / "experiment_011_report.md").exists()
    assert (out_dir / "predictions.jsonl").exists()
    assert (out_dir / "train_games.json").exists()
    assert (out_dir / "val_games.json").exists()
    assert (out_dir / "test_games.json").exists()

    # Checkpoint verification
    checkpoints_dir = out_dir / "checkpoints"
    assert (checkpoints_dir / "dense_primary.pt").exists()
    assert (checkpoints_dir / "dense_multiteacher.pt").exists()
    assert (checkpoints_dir / "moe_sparse.pt").exists()
    assert (checkpoints_dir / "moe_soft.pt").exists()
