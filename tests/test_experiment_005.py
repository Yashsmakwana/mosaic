"""Tests for MOSAIC Experiment 005: Engagement Policy Selector."""

import json
from pathlib import Path
import pytest

from mosaic.counterfactual.splitting import (
    deterministic_game_split,
    partition_records,
    save_game_splits,
)


def test_game_level_splitting_disjoint(tmp_path: Path):
    games = [f"game_{i:03d}" for i in range(100)]
    train_g, val_g, test_g = deterministic_game_split(
        games, seed=42, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2
    )
    assert len(train_g) == 60
    assert len(val_g) == 20
    assert len(test_g) == 20

    # Strict disjointness
    assert set(train_g).isdisjoint(set(val_g))
    assert set(train_g).isdisjoint(set(test_g))
    assert set(val_g).isdisjoint(set(test_g))
    assert set(train_g) | set(val_g) | set(test_g) == set(games)

    # Determinism
    t2, v2, te2 = deterministic_game_split(
        games, seed=42, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2
    )
    assert train_g == t2
    assert val_g == v2
    assert test_g == te2

    # Partition records test
    records = [
        {"id": 1, "game_id": train_g[0]},
        {"id": 2, "game_id": val_g[0]},
        {"id": 3, "game_id": test_g[0]},
    ]
    r_tr, r_val, r_test = partition_records(
        records, set(train_g), set(val_g), set(test_g)
    )
    assert len(r_tr) == 1 and r_tr[0]["id"] == 1
    assert len(r_val) == 1 and r_val[0]["id"] == 2
    assert len(r_test) == 1 and r_test[0]["id"] == 3

    # Save splits test
    save_game_splits(tmp_path, train_g, val_g, test_g)
    assert (tmp_path / "train_games.json").exists()
    assert (tmp_path / "validation_games.json").exists()
    assert (tmp_path / "test_games.json").exists()


def test_anti_leakage_enforcement():
    from mosaic.counterfactual.policy_features import (
        extract_candidate_features,
        FORBIDDEN_LEAKAGE_FIELDS,
    )

    sample_candidate = {
        "candidate_id": "cand_01",
        "position_id": "pos_01",
        "game_id": "game_01",
        "candidate_move": "e2e4",
        "stockfish_cpl": 0.0,
        "sf_defensive_narrowness": 0.45,
        "sf_eval_spread": 40.0,
        "maia_top1_prob": 0.65,
        "maia_entropy": 1.45,
        "maia_top_cpl": 12.0,
        "eval_disagreement_cp": 12.0,
        "sf_maia_top1_match": False,
        "sf_maia_topk_overlap": 0.67,
        "maia_is_sound": True,
        # Leakage fields that should NOT be in feature vector:
        "actual_opponent_reply": "c7c5",
        "human_defensive_gap": 150.0,
        "is_observed_human_move": True,
    }
    feats = extract_candidate_features(sample_candidate)
    for forbidden in FORBIDDEN_LEAKAGE_FIELDS:
        assert forbidden not in feats
    assert "stockfish_cpl" in feats
    assert "sf_defensive_narrowness" in feats
    assert "estimated_human_defensive_gap" in feats
    assert feats["estimated_human_defensive_gap"] == 12.0


def test_baseline_selectors_behavior():
    from mosaic.counterfactual.selectors import (
        BaselineA_StockfishTop1,
        BaselineB_LowestCPLAlternative,
        BaselineC_MaxDefensiveNarrowness,
        BaselineD_MaxEstimatedGap,
        BaselineE_BehavioralDivergence,
        BaselineF_HeuristicMosaic,
    )

    candidates = [
        {
            "candidate_id": "c1",
            "candidate_move": "e2e4",
            "stockfish_cpl": 0.0,
            "sf_defensive_narrowness": 0.2,
            "maia_top_cpl": 0.0,
            "sf_maia_top1_match": True,
            "sf_maia_topk_overlap": 1.0,
            "maia_entropy": 1.0,
        },
        {
            "candidate_id": "c2",
            "candidate_move": "d2d4",
            "stockfish_cpl": 12.0,
            "sf_defensive_narrowness": 0.8,
            "maia_top_cpl": 35.0,
            "sf_maia_top1_match": False,
            "sf_maia_topk_overlap": 0.33,
            "maia_entropy": 2.2,
        },
        {
            "candidate_id": "c3",
            "candidate_move": "g1f3",
            "stockfish_cpl": 18.0,
            "sf_defensive_narrowness": 0.5,
            "maia_top_cpl": 10.0,
            "sf_maia_top1_match": False,
            "sf_maia_topk_overlap": 0.67,
            "maia_entropy": 1.8,
        },
    ]
    sel_a = BaselineA_StockfishTop1()
    sel_b = BaselineB_LowestCPLAlternative()
    sel_c = BaselineC_MaxDefensiveNarrowness()
    sel_d = BaselineD_MaxEstimatedGap()
    sel_e = BaselineE_BehavioralDivergence()
    sel_f = BaselineF_HeuristicMosaic()

    assert sel_a.select(candidates, quality_threshold=25.0)["candidate_id"] == "c1"
    assert sel_b.select(candidates, quality_threshold=25.0)["candidate_id"] == "c2"
    assert sel_c.select(candidates, quality_threshold=25.0)["candidate_id"] == "c2"
    assert sel_d.select(candidates, quality_threshold=25.0)["candidate_id"] == "c2"
    assert sel_e.select(candidates, quality_threshold=25.0)["candidate_id"] == "c2"
    assert sel_f.select(candidates, quality_threshold=25.0) is not None


def test_learned_ranker_reproducibility(tmp_path: Path):
    from mosaic.counterfactual.learned_ranker import (
        LightweightRanker,
        train_ranker,
        LearnedMosaicSelector,
        save_ranker,
        load_ranker,
    )

    train_cands = [
        {
            "candidate_id": "c1",
            "stockfish_cpl": 0.0,
            "sf_defensive_narrowness": 0.2,
            "maia_top_cpl": 0.0,
            "eval_disagreement_cp": 0.0,
            "sf_maia_top1_match": True,
            "sf_maia_topk_overlap": 1.0,
            "maia_entropy": 1.0,
            "sf_eval_spread": 20.0,
            "maia_top1_prob": 0.7,
            "maia_is_sound": True,
            "human_defensive_gap": 0.0,
            "is_observed_human_move": True,
        },
        {
            "candidate_id": "c2",
            "stockfish_cpl": 15.0,
            "sf_defensive_narrowness": 0.9,
            "maia_top_cpl": 40.0,
            "eval_disagreement_cp": 40.0,
            "sf_maia_top1_match": False,
            "sf_maia_topk_overlap": 0.33,
            "maia_entropy": 2.5,
            "sf_eval_spread": 100.0,
            "maia_top1_prob": 0.4,
            "maia_is_sound": False,
            "human_defensive_gap": 250.0,
            "is_observed_human_move": True,
        },
    ] * 20
    val_cands = train_cands[:10]

    model, metrics = train_ranker(train_cands, val_cands, epochs=15, seed=42)
    assert metrics["final_train_loss"] < metrics["initial_train_loss"]

    # Save and reload test
    model_dir = tmp_path / "model"
    save_ranker(model, metrics, model_dir)
    assert (model_dir / "weights.pt").exists()
    assert (model_dir / "config.json").exists()
    assert (model_dir / "metrics.json").exists()

    reloaded_selector = load_ranker(model_dir)
    chosen = reloaded_selector.select(train_cands[:2], quality_threshold=25.0)
    assert chosen is not None


def test_evaluation_metrics_and_hypotheses():
    from mosaic.counterfactual.evaluation_005 import (
        evaluate_selector,
        test_hypotheses_005,
    )
    from mosaic.counterfactual.selectors import (
        BaselineA_StockfishTop1,
        BaselineC_MaxDefensiveNarrowness,
        BaselineF_HeuristicMosaic,
    )

    positions_cands = {
        "pos_1": [
            {
                "candidate_id": "c1",
                "position_id": "pos_1",
                "stockfish_cpl": 0.0,
                "sf_defensive_narrowness": 0.1,
                "estimated_human_defensive_gap": 0.0,
                "human_defensive_gap": 50.0,
                "is_observed_human_move": True,
            },
            {
                "candidate_id": "c2",
                "position_id": "pos_1",
                "stockfish_cpl": 10.0,
                "sf_defensive_narrowness": 0.8,
                "estimated_human_defensive_gap": 40.0,
                "human_defensive_gap": 200.0,
                "is_observed_human_move": False,
            },
        ]
    }
    sel = BaselineA_StockfishTop1()
    results = evaluate_selector(sel, positions_cands, quality_threshold=25.0)
    assert "mean_cpl" in results["objective_quality"]
    assert "mean_human_defensive_gap" in results["practical_human_response"]
    assert results["total_positions"] == 1

    # Hypothesis testing
    sel_c = BaselineC_MaxDefensiveNarrowness()
    sel_f = BaselineF_HeuristicMosaic()
    evals = {
        "Baseline A: Stockfish #1": results,
        "Baseline C: Max Defensive Narrowness": evaluate_selector(sel_c, positions_cands),
        "Baseline F: Heuristic MOSAIC": evaluate_selector(sel_f, positions_cands),
    }
    hyps = test_hypotheses_005(evals, {"by_rating_tier": {"tier_1": {}, "tier_2": {}}})
    assert "H1_gated_challenge_vs_stockfish" in hyps
    assert "H2_combined_vs_narrowness_alone" in hyps
    assert "H3_learned_vs_heuristic_ranker" in hyps
    assert "H4_rating_tier_tradeoffs" in hyps
    assert "H5_soundness_and_defensive_pressure" in hyps


def test_experiment_005_smoke_run(tmp_path: Path):
    import subprocess
    import sys

    out_dir = tmp_path / "out_smoke"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/experiments/run_005_engagement_policy_selector.py",
            "--smoke",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "EXPERIMENT 005 COMPLETED SUCCESSFULLY" in res.stdout






