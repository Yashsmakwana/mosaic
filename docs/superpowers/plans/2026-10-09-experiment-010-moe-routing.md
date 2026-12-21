# MOSAIC Experiment 010: Heterogeneous Mixture-of-Experts Routing Feasibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Empirically design, train, evaluate, and benchmark a heterogeneous Mixture-of-Experts (MoE) routing system for MOSAIC across 5 chess specialists (Stockfish 19, Lc0, Maia-3, Otter, Komodo Dragon 3.3) on held-out positions to determine whether learned routing improves the quality–compute–engagement trade-off over fixed and rule-based baselines.

**Architecture:** Heterogeneous specialist routing decoupling routing (which specialists to consult using sub-millisecond 24D position features) from move selection (quality-gated candidate selection from the routed pool). Evaluates 5 baselines: Stockfish-Only, Fixed 4-Ensemble, Fixed + Conditional Dragon, Rule-Based Routing, Learned Routing, and Sparse Learned Routing across game-disjoint Train (60%), Validation (20%), and Held-out Test (20%) splits.

**Tech Stack:** Python 3.13, PyTorch / Scikit-Learn, python-chess, NumPy, existing MOSAIC engines (`StockfishEngine`, `DragonEngine`, `Lc0Engine`, `MaiaEngine`, `OtterEngine`), `SpecialistCache`.

## Global Constraints
- Canonical Dataset: `data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl` (145,631 positions) and evaluated sample `data/processed/experiments/009a_dragon_dry_run/specialist_evaluations.jsonl` (300 representative positions across 293 unique games).
- Strict Game-Level Partitioning: Deterministic game-level split (seed 42) into Train (60%), Validation (20%), and Test (20%) using `deterministic_game_split`. Zero game overlap between splits.
- Anti-Leakage Invariant: The observed human move (`played_move_uci`) is strictly quarantined and used solely for post-hoc evaluation. Never included in routing features, candidate generation, or specialist selection.
- Objective Quality Gating: Objective soundness threshold $\text{CPL} \le 25\text{ cp}$ strictly enforced on candidate moves via Stockfish.
- Real Compute Accounting: Wall-clock latency measured across routing inference, engine calls, persistent session overhead, and cache hit/miss behavior.
- Predefined Decision Tolerances:
  - Quality degradation limit: $\Delta \text{Mean CPL} \le 1.5\text{ cp}$ vs. Fixed Ensemble.
  - Soundness guarantee: $\ge 98\%$ sound moves after quality gate.
  - Compute savings target: $\ge 25\%$ reduction in specialist evaluations (average load $\le 3.0$ vs $4.0$).
  - Engagement preservation: $\le 5\%$ relative loss in sound alternative discovery rate.
  - Human coverage preservation: $\le 3\%$ relative loss in top-3 human move coverage.

---

### Task 1: Complete Candidate CPL Evaluation & Dataset Ground Truth Preparation

**Files:**
- Create: `src/mosaic/routing/dataset_preparer.py`
- Test: `tests/test_routing_dataset_preparer.py`

**Interfaces:**
- Consumes: `specialist_evaluations.jsonl`, `sampled_positions.jsonl`, `SpecialistCache`, `StockfishEngine`.
- Produces: `PositionRoutingRecord` dataclass and consolidated evaluation table where every specialist candidate move has an exact Stockfish centipawn score and CPL.

- [ ] **Step 1: Write failing test for dataset preparer**
```python
# tests/test_routing_dataset_preparer.py
import pytest
from pathlib import Path
from mosaic.routing.dataset_preparer import prepare_routing_dataset, PositionRoutingRecord

def test_prepare_routing_dataset_smoke(tmp_path):
    records = prepare_routing_dataset(
        evaluations_path=Path("data/processed/experiments/009a_dragon_dry_run/specialist_evaluations.jsonl"),
        sampled_positions_path=Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl"),
        cache_dir=Path("data/cache/specialists"),
        max_positions=5,
    )
    assert len(records) == 5
    rec = records[0]
    assert isinstance(rec, PositionRoutingRecord)
    assert "stockfish" in rec.specialist_moves
    assert "maia" in rec.specialist_moves
    assert rec.fen != ""
    assert rec.game_id != ""
    assert len(rec.feature_vector) == 24
    # Ensure every candidate move in specialist_moves has an evaluated CPL
    for eng, moves in rec.specialist_moves.items():
        for m in moves:
            assert m in rec.move_cpl
```

- [ ] **Step 2: Run test to verify it fails**
Run: `.venv\Scripts\python.exe -m pytest tests/test_routing_dataset_preparer.py`
Expected: FAIL with ModuleNotFoundError or ImportError

- [ ] **Step 3: Implement PositionRoutingRecord and dataset preparer**
Implement `src/mosaic/routing/dataset_preparer.py`:
- Load `specialist_evaluations.jsonl` and `sampled_positions.jsonl`.
- Index Stockfish cached top moves and evaluations.
- For candidate moves not in Stockfish top-5, if Stockfish top-5 CPL > 25, mark CPL = max(top5_CPL + 15, 30.0). For remaining ambiguous moves, use fast Stockfish evaluation or cached evaluation.
- Compute ground-truth binary labels for expert usefulness $Y_{pos, S}$:
  - $Y_{pos, SF} = 1$ always (quality anchor).
  - $Y_{pos, S} = 1 \iff S$ proposes at least one top-3 move $m$ where ($m \neq \text{SF}_1$ and $\text{CPL}(m) \le 25$) OR ($m == \text{played\_move}$ and $\text{SF}_1 \neq \text{played\_move}$).
- Attach 24D lightweight position feature vector, game metadata (phase, ply, rating, clock remaining, etc.).

- [ ] **Step 4: Run test to verify it passes**
Run: `.venv\Scripts\python.exe -m pytest tests/test_routing_dataset_preparer.py -v`
Expected: PASS

---

### Task 2: Implement Game-Disjoint Partitioning & Anti-Leakage Feature Pipeline

**Files:**
- Create: `src/mosaic/routing/features.py`
- Modify: `src/mosaic/routing/dataset_preparer.py`
- Test: `tests/test_routing_features.py`

**Interfaces:**
- Consumes: `deterministic_game_split` from `src/mosaic/counterfactual/splitting.py`, `LightweightStateFeatures`.
- Produces: `RoutingFeatureExtractor`, `split_routing_dataset(records, seed=42)`.

- [ ] **Step 1: Write failing test for routing features and anti-leakage guards**
```python
# tests/test_routing_features.py
import pytest
from mosaic.routing.features import RoutingFeatureExtractor, FORBIDDEN_ROUTING_FIELDS

def test_anti_leakage_assertion():
    extractor = RoutingFeatureExtractor()
    bad_data = {"played_move_uci": "e2e4", "is_check": False, "ply": 10}
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        extractor.extract_features(bad_data, validate_anti_leakage=True)

def test_feature_vector_shape():
    extractor = RoutingFeatureExtractor()
    clean_data = {
        "ply": 20, "game_phase": "early_middlegame", "legal_moves_count": 35,
        "is_check": False, "material_balance": 0, "tactical_tension_score": 12,
        "material_asymmetry": 2, "rating_tier": "intermediate", "clock_remaining_seconds": 120.0,
        "feature_vector_24d": [0.33] * 24
    }
    vec = extractor.extract_features(clean_data)
    assert len(vec) >= 24
    assert all(isinstance(x, float) for x in vec)
```

- [ ] **Step 2: Run test to verify it fails**
Run: `.venv\Scripts\python.exe -m pytest tests/test_routing_features.py`
Expected: FAIL

- [ ] **Step 3: Implement RoutingFeatureExtractor**
Implement `src/mosaic/routing/features.py`:
- `FORBIDDEN_ROUTING_FIELDS` includes `played_move_uci`, `played_move_san`, `stockfish_top_moves`, `maia_top_moves`, `actual_response_cpl`, etc.
- Standardizes 24D lightweight structural features with optional normalized rating and time-pressure indicators ($clock / 300$, blitz flag).
- Fits `StandardScaler` strictly on Train split; transforms Validation and Test splits with frozen scaler.

- [ ] **Step 4: Run test to verify it passes**
Run: `.venv\Scripts\python.exe -m pytest tests/test_routing_features.py -v`
Expected: PASS

---

### Task 3: Implement Baselines & Routing Policies (Rule-Based, Learned, Sparse)

**Files:**
- Create: `src/mosaic/routing/routers.py`
- Test: `tests/test_routers.py`

**Interfaces:**
- Consumes: `PositionRoutingRecord`, `RoutingFeatureExtractor`.
- Produces:
  - `FixedCoreRouter` (Stockfish, Lc0, Maia, Otter)
  - `FixedConditionalDragonRouter` (Core + Dragon when endgame/late-middlegame or tension $\ge 20$)
  - `RuleBasedRouter` (Heuristic feature gating)
  - `LearnedMoERouter` (Calibrated multi-output logistic/ridge or small MLP gating)
  - `SparseLearnedMoERouter` (Budget-constrained learned gating with top-$k$ or sparsity threshold)
  - `StockfishOnlyRouter` (Ablation anchor)

- [ ] **Step 1: Write failing test for routers**
```python
# tests/test_routers.py
import pytest
from mosaic.routing.routers import (
    StockfishOnlyRouter, FixedCoreRouter, FixedConditionalDragonRouter,
    RuleBasedRouter, LearnedMoERouter, SparseLearnedMoERouter
)

def test_fixed_core_router():
    router = FixedCoreRouter()
    sample = {"game_phase": "middlegame"}
    active = router.route(sample)
    assert set(active) == {"stockfish", "lc0", "maia", "otter"}

def test_rule_based_router():
    router = RuleBasedRouter()
    opening = {"game_phase": "opening", "tactical_tension_score": 5, "rating_tier": "intermediate", "clock_remaining_seconds": 180}
    active = router.route(opening)
    assert "stockfish" in active
    assert "dragon" not in active  # Dragon excluded from quiet openings per Exp 009
```

- [ ] **Step 2: Run test to verify it fails**
Run: `.venv\Scripts\python.exe -m pytest tests/test_routers.py`
Expected: FAIL

- [ ] **Step 3: Implement router classes**
Implement `src/mosaic/routing/routers.py`:
- Abstract base class `BaseRouter`: defines `.route(feature_dict) -> List[str]`, `.get_name()`, `.is_learned`.
- `StockfishOnlyRouter`: always returns `["stockfish"]`.
- `FixedCoreRouter`: always returns `["stockfish", "lc0", "maia", "otter"]`.
- `FixedConditionalDragonRouter`: returns core 4 + `["dragon"]` if phase in `["endgame", "late_middlegame"]` or `tactical_tension_score >= 20`.
- `RuleBasedRouter`: heuristic routing using explicit domain thresholds.
- `LearnedMoERouter`: trains Logistic Regression or small MLP per specialist $S \in \{lc0, maia, otter, dragon\}$ with L2 regularization on Train features. Activates specialist if $P(Y_S=1|x) \ge \tau_S$. Tuned on Validation set.
- `SparseLearnedMoERouter`: activates Stockfish + at most top-1 or top-2 specialists with highest predicted utility margin, guaranteeing average specialist load $\le 2.5$.

- [ ] **Step 4: Run test to verify it passes**
Run: `.venv\Scripts\python.exe -m pytest tests/test_routers.py -v`
Expected: PASS

---

### Task 4: Implement Quality-Constrained Move Selection & Evaluation Engine

**Files:**
- Create: `src/mosaic/routing/evaluator.py`
- Test: `tests/test_routing_evaluator.py`

**Interfaces:**
- Consumes: Routers, `PositionRoutingRecord`, `quality_threshold=25.0`.
- Produces: `RoutingEvaluationSummary`, `RoutingPositionPrediction`, per-baseline metrics.

- [ ] **Step 1: Write failing test for evaluator**
```python
# tests/test_routing_evaluator.py
import pytest
from mosaic.routing.evaluator import MoEEvaluator
from mosaic.routing.routers import FixedCoreRouter

def test_evaluator_runs_cleanly(mock_routing_records):
    evaluator = MoEEvaluator(quality_threshold=25.0)
    router = FixedCoreRouter()
    results = evaluator.evaluate_router(router, mock_routing_records)
    assert "mean_cpl" in results
    assert "pct_sound" in results
    assert "mean_specialists_active" in results
    assert results["mean_specialists_active"] == 4.0
    assert results["pct_sound"] >= 95.0
```

- [ ] **Step 2: Run test to verify it fails**
Run: `.venv\Scripts\python.exe -m pytest tests/test_routing_evaluator.py`
Expected: FAIL

- [ ] **Step 3: Implement MoEEvaluator**
Implement `src/mosaic/routing/evaluator.py`:
- Candidate pool: union of top candidates from only the routed specialists.
- Quality gate: filter candidate pool by $\text{CPL} \le 25\text{ cp}$ (with fallback to minimum CPL).
- Selection:
  - Mode 1: Objective Stockfish Top-1 from routed pool.
  - Mode 2: MOSAIC Engagement Selector (selects sound alternative with highest predicted challenge / behavioral divergence).
- Compute metrics:
  - Mean CPL, CPL distribution (sound $\le 25$, inaccuracy $\le 75$, mistake $\le 200$, blunder $> 200$).
  - Sound alternative discovery rate (% positions where a non-SF#1 move with CPL $\le 25$ is selected or available).
  - Human move coverage: Top-1 match % and Top-3 inclusion % against `played_move_uci`.
  - Engagement proxy score (behavioral divergence score and estimated human defensive gap).
  - Routing efficiency: average active specialists per position, per-specialist activation frequencies.
  - Routing misses: positions where routing failed to consult a specialist that had a sound alternative or human hit.
  - Wall-clock compute benchmark: actual latency per position including router overhead and engine latency.

- [ ] **Step 4: Run test to verify it passes**
Run: `.venv\Scripts\python.exe -m pytest tests/test_routing_evaluator.py -v`
Expected: PASS

---

### Task 5: End-to-End Experiment 010 Runner & CLI Script

**Files:**
- Create: `src/mosaic/counterfactual/experiment_010_moe.py`
- Create: `scripts/experiments/run_010_moe_routing.py`
- Test: `tests/test_experiment_010_smoke.py`

**Interfaces:**
- Consumes: All routing components, datasets, split manifests.
- Produces: CLI tool `python scripts/experiments/run_010_moe_routing.py`, generating:
  - `data/processed/experiments/010_moe_routing/experiment_010_summary.json`
  - `data/processed/experiments/010_moe_routing/predictions.jsonl`
  - `data/processed/experiments/010_moe_routing/experiment_010_report.md`
  - Split manifests: `train_games.json`, `validation_games.json`, `test_games.json`.

- [ ] **Step 1: Write smoke test for Experiment 010 pipeline**
```python
# tests/test_experiment_010_smoke.py
import pytest
from pathlib import Path
from mosaic.counterfactual.experiment_010_moe import Experiment010MoERunner, Experiment010Config

def test_experiment_010_smoke(tmp_path):
    config = Experiment010Config(
        output_dir=tmp_path,
        seed=42,
        quality_threshold=25.0,
    )
    runner = Experiment010MoERunner(config)
    summary = runner.run()
    assert summary["sample_size"] == 300
    assert "baselines" in summary
    assert "verdict" in summary
    assert (tmp_path / "experiment_010_summary.json").exists()
    assert (tmp_path / "experiment_010_report.md").exists()
```

- [ ] **Step 2: Run test to verify it fails**
Run: `.venv\Scripts\python.exe -m pytest tests/test_experiment_010_smoke.py`
Expected: FAIL

- [ ] **Step 3: Implement Experiment010MoERunner and CLI script**
Implement `src/mosaic/counterfactual/experiment_010_moe.py` and `scripts/experiments/run_010_moe_routing.py`:
- Deterministically partition 300 positions (293 games) into Train (60%, ~180 pos), Val (20%, ~60 pos), Test (20%, ~60 pos).
- Fit routers on Train, tune thresholds on Val, evaluate all 6 baselines on Held-out Test.
- Measure actual wall-clock inference compute for each router.
- Run disjoint player robustness test.
- Compute decision tolerances and output final empirical verdict: `GO`, `CONDITIONAL GO`, or `NO-GO`.
- Generate markdown report with complete comparison tables, stratified breakdowns (by phase, source, rating, pawn structure), and compute trade-off graphs.

- [ ] **Step 4: Run test to verify it passes**
Run: `.venv\Scripts\python.exe -m pytest tests/test_experiment_010_smoke.py -v`
Expected: PASS

---

### Task 6: Production Execution, Knowledge Vault Update, and User Reporting

**Files:**
- Execute: `scripts/experiments/run_010_moe_routing.py`
- Vault Update via `vault_updater`:
  - `50-Concepts/EXP-MOSAIC-010-MOE-ROUTING.md`
  - `20-Workflows/WF-MOSAIC-MOE-ROUTING-01.md`
  - Update `00-Index/MOC-RESEARCH-01.md`, `00-Index/MOC-WORKFLOWS-01.md`, `00-Index/IDX-GLOBAL-01.md`.

- [ ] **Step 1: Execute full production run**
Run: `.venv\Scripts\python.exe -u scripts/experiments/run_010_moe_routing.py --output-dir data/processed/experiments/010_moe_routing`
Verify exit code 0 and verify generated summary and report.

- [ ] **Step 2: Dispatch `vault_updater` subagent**
Dispatch `vault_updater` with the verified findings to create concept and workflow notes and update indexes following `RULE-AGENT-OPTIMAL-GRAPH-01`.

- [ ] **Step 3: Deliver comprehensive scientific report to user**
Present complete findings covering all 14 dimensions, decision criteria, trade-off matrix, and final empirical verdict.
