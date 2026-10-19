"""Smoke and validation tests for Experiment 009-A Dragon dry run."""

from pathlib import Path
import pytest

from mosaic.counterfactual.experiment_009a_dragon import (
    DragonDryRunConfig,
    DragonDryRunRunner,
    sample_representative_positions,
)
from mosaic.engines.dragon import DragonEngine

CURATED_DATASET = Path("data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl")


def test_dragon_engine_smoke() -> None:
    """Validate Dragon 3.3 engine initialization and UCI analysis."""
    engine = DragonEngine({"depth": 8, "multipv": 3})
    assert engine.is_available()
    assert "Dragon 3.3" in engine.get_engine_version()

    res = engine.analyze_position("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    assert res.candidate_move is not None
    assert len(res.top_moves) >= 2
    assert res.evaluation.type in ["cp", "mate"]
    engine.close()


def test_sampling_smoke(tmp_path: Path) -> None:
    """Validate stratified deterministic sampling from Exp 008 dataset."""
    if not CURATED_DATASET.exists():
        pytest.skip("Curated dataset from Exp 008 not found")

    cfg = DragonDryRunConfig(sample_size=20, seed=42, output_dir=tmp_path)
    sampled = sample_representative_positions(CURATED_DATASET, cfg)

    assert len(sampled) == 20
    sources = {s["source_type"] for s in sampled}
    assert len(sources) >= 2, "Sample should contain multiple sources"

    # Verify deterministic reproducibility
    sampled_2 = sample_representative_positions(CURATED_DATASET, cfg)
    assert [s["position_id"] for s in sampled] == [s["position_id"] for s in sampled_2]


def test_dragon_dry_run_pipeline_mini_smoke(tmp_path: Path) -> None:
    """Validate complete end-to-end dry run pipeline on a mini sample."""
    if not CURATED_DATASET.exists():
        pytest.skip("Curated dataset from Exp 008 not found")

    cfg = DragonDryRunConfig(
        sample_size=4,
        seed=42,
        stockfish_depth=8,
        dragon_depth=8,
        lc0_nodes=15,
        multipv=3,
        output_dir=tmp_path,
    )

    runner = DragonDryRunRunner(config=cfg)
    try:
        metrics = runner.run_dry_run(dataset_path=CURATED_DATASET)
        assert metrics["sample_size"] == 4
        assert "verdict" in metrics
        assert metrics["verdict"]["decision"] in [
            "KEEP DRAGON",
            "EXCLUDE DRAGON",
            "KEEP AS SPECIALIZED/CONDITIONAL SPECIALIST",
        ]
        assert (tmp_path / "sampled_positions.jsonl").exists()
        assert (tmp_path / "specialist_evaluations.jsonl").exists()
        assert (tmp_path / "dragon_dry_run_summary.json").exists()
        assert (tmp_path / "dragon_dry_run_report.md").exists()
    finally:
        runner.close()
