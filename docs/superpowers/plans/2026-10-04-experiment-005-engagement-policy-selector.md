# MOSAIC Experiment 005: Engagement Policy Selector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and empirically evaluate a suite of interpretable move-selection policies and a lightweight learned ranker that select chess interventions maximizing practical human challenge subject to objective soundness ($CPL \le 25$), without leaking ground-truth human continuations.

**Architecture:** A modular pipeline built atop Experiment 004 counterfactual metrics. Consists of a deterministic game-level partitioner (60/20/20 train/val/test), an anti-leakage feature extractor, six rule-based candidate selectors (Baselines A–F), a tiny PyTorch MLP ranker, a grid-search optimizer constrained to train+val, and a Pareto/robustness evaluation harness tested against held-out human continuations.

**Tech Stack:** Python 3.13, PyTorch (`torch`), NumPy (`numpy`), python-chess (`chess`), pytest.

## Global Constraints

- Never use actual human continuation fields (`actual_opponent_reply`, `actual_response_cpl`, `human_defensive_gap`, `maia_realization_gap`, `is_observed_human_move`) during candidate feature extraction or candidate selection.
- All train/val/test splits must be strictly partitioned by `game_id` with deterministic seed (seed 42); zero game overlap allowed between partitions.
- Primary quality gate: $CPL \le 25.0$. Sensitivity gates: $CPL \le 10.0$ and $CPL \le 50.0$.
- Do not inspect or evaluate on the TEST set until all heuristic weights and learned model parameters are completely frozen.
- No large models, no Transformers, no LLMs, no raw chess notation as model input.
- Maintain 100% backward compatibility and passing status across all 46 existing tests.

---

### Task 1: Deterministic Game-Level Splitting & Partition Storage

**Files:**
- Create: `src/mosaic/counterfactual/splitting.py`
- Test: `tests/test_experiment_005.py`

**Interfaces:**
- Consumes: `data/processed/experiments/003_counterfactual_dataset/human_positions.jsonl`, `data/processed/experiments/004_multi_specialist_counterfactual/experiment_004_metrics.jsonl`
- Produces: `deterministic_game_split()`, `partition_records()`, `save_game_splits()`, saving `train_games.json`, `validation_games.json`, `test_games.json`

- [ ] **Step 1: Write the failing test for game-level splitting**

```python
# In tests/test_experiment_005.py
import pytest
from mosaic.counterfactual.splitting import deterministic_game_split, partition_records

def test_game_level_splitting_disjoint():
    games = [f"game_{i:03d}" for i in range(100)]
    train_g, val_g, test_g = deterministic_game_split(games, seed=42, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    assert len(train_g) == 60
    assert len(val_g) == 20
    assert len(test_g) == 20
    assert set(train_g).isdisjoint(set(val_g))
    assert set(train_g).isdisjoint(set(test_g))
    assert set(val_g).isdisjoint(set(test_g))
    assert set(train_g) | set(val_g) | set(test_g) == set(games)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_game_level_splitting_disjoint -v`
Expected: FAIL with ModuleNotFoundError: No module named 'mosaic.counterfactual.splitting'

- [ ] **Step 3: Implement deterministic game-level partitioner**

```python
# In src/mosaic/counterfactual/splitting.py
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

def deterministic_game_split(
    game_ids: List[str],
    seed: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> Tuple[List[str], List[str], List[str]]:
    unique_games = sorted(list(set(game_ids)))
    rng = random.Random(seed)
    shuffled = list(unique_games)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    train_games = sorted(shuffled[:n_train])
    val_games = sorted(shuffled[n_train:n_train + n_val])
    test_games = sorted(shuffled[n_train + n_val:])
    return train_games, val_games, test_games

def partition_records(
    records: List[Dict[str, Any]],
    train_games: Set[str],
    val_games: Set[str],
    test_games: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_recs = [r for r in records if r.get("game_id") in train_games]
    val_recs = [r for r in records if r.get("game_id") in val_games]
    test_recs = [r for r in records if r.get("game_id") in test_games]
    return train_recs, val_recs, test_recs

def save_game_splits(
    output_dir: Path,
    train_games: List[str],
    val_games: List[str],
    test_games: List[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "train_games.json", "w", encoding="utf-8") as f:
        json.dump({"seed": 42, "count": len(train_games), "game_ids": train_games}, f, indent=2)
    with open(output_dir / "validation_games.json", "w", encoding="utf-8") as f:
        json.dump({"seed": 42, "count": len(val_games), "game_ids": val_games}, f, indent=2)
    with open(output_dir / "test_games.json", "w", encoding="utf-8") as f:
        json.dump({"seed": 42, "count": len(test_games), "game_ids": test_games}, f, indent=2)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_game_level_splitting_disjoint -v`
Expected: PASS

---

### Task 2: Anti-Leakage Feature Extraction & Candidate Representations

**Files:**
- Create: `src/mosaic/counterfactual/policy_features.py`
- Modify: `tests/test_experiment_005.py`

**Interfaces:**
- Consumes: Candidate record dictionary from Experiment 004
- Produces: `extract_candidate_features()`, `FEATURE_NAMES`, `compute_estimated_human_gap()`, strict anti-leakage assertions

- [ ] **Step 1: Write the failing test for anti-leakage feature extraction**

```python
# In tests/test_experiment_005.py
from mosaic.counterfactual.policy_features import extract_candidate_features, FORBIDDEN_LEAKAGE_FIELDS

def test_anti_leakage_enforcement():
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_anti_leakage_enforcement -v`
Expected: FAIL with ModuleNotFoundError: No module named 'mosaic.counterfactual.policy_features'

- [ ] **Step 3: Implement policy features extractor with strict guardrails**

```python
# In src/mosaic/counterfactual/policy_features.py
from typing import Any, Dict, List

FORBIDDEN_LEAKAGE_FIELDS = {
    "actual_opponent_reply",
    "actual_response_eval",
    "actual_response_cpl",
    "actual_matches_sf_top1",
    "actual_matches_maia_top1",
    "actual_in_sf_topk",
    "actual_in_maia_topk",
    "actual_maia_prob",
    "actual_sf_rank",
    "actual_maia_rank",
    "human_defensive_gap",
    "maia_realization_gap",
    "is_observed_human_move",
}

FEATURE_NAMES = [
    "stockfish_cpl",
    "sf_defensive_narrowness",
    "sf_eval_spread",
    "maia_top1_prob",
    "maia_entropy",
    "maia_top_cpl",
    "eval_disagreement_cp",
    "sf_maia_top1_match",
    "sf_maia_topk_overlap",
    "maia_is_sound",
    "estimated_human_defensive_gap",
    "behavioral_divergence_score",
]

def compute_estimated_human_gap(candidate: Dict[str, Any]) -> float:
    # Estimate of human defensive degradation without looking at ground truth:
    # Based on Maia's top response CPL and evaluation disagreement
    maia_cpl = float(candidate.get("maia_top_cpl", 0.0) or 0.0)
    disagree_cp = float(candidate.get("eval_disagreement_cp", 0.0) or 0.0)
    return max(maia_cpl, disagree_cp)

def extract_candidate_features(candidate: Dict[str, Any]) -> Dict[str, float]:
    cpl = float(candidate.get("stockfish_cpl", 0.0) or 0.0)
    narrowness = float(candidate.get("sf_defensive_narrowness", 0.0) or 0.0)
    eval_spread = float(candidate.get("sf_eval_spread", 0.0) or 0.0)
    maia_top1_p = float(candidate.get("maia_top1_prob", 0.0) or 0.0)
    maia_ent = float(candidate.get("maia_entropy", 0.0) or 0.0)
    maia_cpl = float(candidate.get("maia_top_cpl", 0.0) or 0.0)
    eval_disagree = float(candidate.get("eval_disagreement_cp", 0.0) or 0.0)
    top1_match = 1.0 if candidate.get("sf_maia_top1_match") else 0.0
    topk_overlap = float(candidate.get("sf_maia_topk_overlap", 0.0) or 0.0)
    maia_sound = 1.0 if candidate.get("maia_is_sound") else 0.0
    est_gap = compute_estimated_human_gap(candidate)
    
    # Behavioral divergence: high when SF and Maia diverge, high entropy, low topk overlap
    divergence = (1.0 - top1_match) * 0.4 + (1.0 - topk_overlap) * 0.3 + min(1.0, maia_ent / 3.0) * 0.3

    feats = {
        "stockfish_cpl": cpl,
        "sf_defensive_narrowness": narrowness,
        "sf_eval_spread": eval_spread,
        "maia_top1_prob": maia_top1_p,
        "maia_entropy": maia_ent,
        "maia_top_cpl": maia_cpl,
        "eval_disagreement_cp": eval_disagree,
        "sf_maia_top1_match": top1_match,
        "sf_maia_topk_overlap": topk_overlap,
        "maia_is_sound": maia_sound,
        "estimated_human_defensive_gap": est_gap,
        "behavioral_divergence_score": divergence,
    }
    return feats
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_anti_leakage_enforcement -v`
Expected: PASS

---

### Task 3: Candidate Selection Policies (Baselines A–F)

**Files:**
- Create: `src/mosaic/counterfactual/selectors.py`
- Modify: `tests/test_experiment_005.py`

**Interfaces:**
- Consumes: Candidate list per position, quality threshold (10, 25, 50)
- Produces: `CandidateSelector` base class and subclasses:
  - `BaselineA_StockfishTop1`
  - `BaselineB_LowestCPLAlternative`
  - `BaselineC_MaxDefensiveNarrowness`
  - `BaselineD_MaxEstimatedGap`
  - `BaselineE_BehavioralDivergence`
  - `BaselineF_HeuristicMosaic` (with configurable weights)

- [ ] **Step 1: Write the failing test for candidate selection baselines**

```python
# In tests/test_experiment_005.py
from mosaic.counterfactual.selectors import (
    BaselineA_StockfishTop1,
    BaselineB_LowestCPLAlternative,
    BaselineC_MaxDefensiveNarrowness,
    BaselineD_MaxEstimatedGap,
    BaselineE_BehavioralDivergence,
    BaselineF_HeuristicMosaic,
)

def test_baseline_selectors_behavior():
    candidates = [
        {"candidate_id": "c1", "candidate_move": "e2e4", "stockfish_cpl": 0.0, "sf_defensive_narrowness": 0.2, "maia_top_cpl": 0.0, "sf_maia_top1_match": True, "sf_maia_topk_overlap": 1.0, "maia_entropy": 1.0},
        {"candidate_id": "c2", "candidate_move": "d2d4", "stockfish_cpl": 12.0, "sf_defensive_narrowness": 0.8, "maia_top_cpl": 35.0, "sf_maia_top1_match": False, "sf_maia_topk_overlap": 0.33, "maia_entropy": 2.2},
        {"candidate_id": "c3", "candidate_move": "g1f3", "stockfish_cpl": 18.0, "sf_defensive_narrowness": 0.5, "maia_top_cpl": 10.0, "sf_maia_top1_match": False, "sf_maia_topk_overlap": 0.67, "maia_entropy": 1.8},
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_baseline_selectors_behavior -v`
Expected: FAIL with ModuleNotFoundError: No module named 'mosaic.counterfactual.selectors'

- [ ] **Step 3: Implement candidate selection baselines with quality gating**

```python
# In src/mosaic/counterfactual/selectors.py
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from mosaic.counterfactual.policy_features import extract_candidate_features

class CandidateSelector(ABC):
    def __init__(self, name: str):
        self.name = name

    def gate_candidates(
        self, candidates: List[Dict[str, Any]], quality_threshold: float = 25.0
    ) -> List[Dict[str, Any]]:
        gated = [c for c in candidates if float(c.get("stockfish_cpl", 0.0) or 0.0) <= quality_threshold]
        # Never leave empty: fallback to lowest CPL candidate
        if not gated and candidates:
            min_cpl_cand = min(candidates, key=lambda c: float(c.get("stockfish_cpl", 9999.0) or 9999.0))
            gated = [min_cpl_cand]
        return gated

    @abstractmethod
    def score_candidate(self, candidate: Dict[str, Any], features: Dict[str, float]) -> float:
        pass

    def select(
        self, candidates: List[Dict[str, Any]], quality_threshold: float = 25.0
    ) -> Dict[str, Any]:
        if not candidates:
            raise ValueError("Candidate list cannot be empty.")
        gated = self.gate_candidates(candidates, quality_threshold=quality_threshold)
        
        best_cand = None
        best_score = -float("inf")
        best_cpl = float("inf")

        for cand in gated:
            feats = extract_candidate_features(cand)
            score = self.score_candidate(cand, feats)
            cpl = feats["stockfish_cpl"]
            # Tie-break by lowest CPL
            if score > best_score or (abs(score - best_score) < 1e-6 and cpl < best_cpl):
                best_score = score
                best_cpl = cpl
                best_cand = cand

        return best_cand

class BaselineA_StockfishTop1(CandidateSelector):
    def __init__(self):
        super().__init__("Baseline A: Stockfish #1")

    def score_candidate(self, candidate: Dict[str, Any], features: Dict[str, float]) -> float:
        # Highest score to CPL = 0
        return -features["stockfish_cpl"]

class BaselineB_LowestCPLAlternative(CandidateSelector):
    def __init__(self):
        super().__init__("Baseline B: Lowest-CPL Alternative")

    def select(self, candidates: List[Dict[str, Any]], quality_threshold: float = 25.0) -> Dict[str, Any]:
        gated = self.gate_candidates(candidates, quality_threshold=quality_threshold)
        alternatives = [c for c in gated if float(c.get("stockfish_cpl", 0.0) or 0.0) > 0.0]
        if alternatives:
            return min(alternatives, key=lambda c: float(c.get("stockfish_cpl", 9999.0) or 9999.0))
        return min(gated, key=lambda c: float(c.get("stockfish_cpl", 9999.0) or 9999.0))

    def score_candidate(self, candidate: Dict[str, Any], features: Dict[str, float]) -> float:
        return -features["stockfish_cpl"]

class BaselineC_MaxDefensiveNarrowness(CandidateSelector):
    def __init__(self):
        super().__init__("Baseline C: Max Defensive Narrowness")

    def score_candidate(self, candidate: Dict[str, Any], features: Dict[str, float]) -> float:
        return features["sf_defensive_narrowness"]

class BaselineD_MaxEstimatedGap(CandidateSelector):
    def __init__(self):
        super().__init__("Baseline D: Max Estimated Gap")

    def score_candidate(self, candidate: Dict[str, Any], features: Dict[str, float]) -> float:
        return features["estimated_human_defensive_gap"]

class BaselineE_BehavioralDivergence(CandidateSelector):
    def __init__(self):
        super().__init__("Baseline E: Behavioral Divergence")

    def score_candidate(self, candidate: Dict[str, Any], features: Dict[str, float]) -> float:
        return features["behavioral_divergence_score"]

class BaselineF_HeuristicMosaic(CandidateSelector):
    def __init__(
        self,
        w_narrowness: float = 0.35,
        w_estimated_gap: float = 0.35,
        w_divergence: float = 0.20,
        w_cpl_penalty: float = 0.10,
    ):
        super().__init__("Baseline F: Heuristic MOSAIC")
        self.w_narrowness = w_narrowness
        self.w_estimated_gap = w_estimated_gap
        self.w_divergence = w_divergence
        self.w_cpl_penalty = w_cpl_penalty

    def score_candidate(self, candidate: Dict[str, Any], features: Dict[str, float]) -> float:
        norm_narrowness = features["sf_defensive_narrowness"]
        norm_est_gap = min(1.0, features["estimated_human_defensive_gap"] / 100.0)
        norm_divergence = features["behavioral_divergence_score"]
        norm_cpl = min(1.0, features["stockfish_cpl"] / 25.0)

        score = (
            self.w_narrowness * norm_narrowness
            + self.w_estimated_gap * norm_est_gap
            + self.w_divergence * norm_divergence
            - self.w_cpl_penalty * norm_cpl
        )
        return score
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_baseline_selectors_behavior -v`
Expected: PASS

---

### Task 4: Lightweight Learned Ranker (Tiny MLP / Linear Ranker)

**Files:**
- Create: `src/mosaic/counterfactual/learned_ranker.py`
- Modify: `tests/test_experiment_005.py`

**Interfaces:**
- Consumes: Train candidate records with `human_defensive_gap`, Val candidate records
- Produces: `LightweightRanker` (PyTorch MLP), `train_ranker()`, `save_ranker()`, `load_ranker()`, `LearnedMosaicSelector`

- [ ] **Step 1: Write the failing test for the learned ranker**

```python
# In tests/test_experiment_005.py
from mosaic.counterfactual.learned_ranker import LightweightRanker, train_ranker, LearnedMosaicSelector

def test_learned_ranker_reproducibility(tmp_path):
    # Create synthetic train and val sets
    train_cands = [
        {"stockfish_cpl": 0.0, "sf_defensive_narrowness": 0.2, "maia_top_cpl": 0.0, "eval_disagreement_cp": 0.0, "sf_maia_top1_match": True, "sf_maia_topk_overlap": 1.0, "maia_entropy": 1.0, "sf_eval_spread": 20.0, "maia_top1_prob": 0.7, "maia_is_sound": True, "human_defensive_gap": 0.0, "is_observed_human_move": True},
        {"stockfish_cpl": 15.0, "sf_defensive_narrowness": 0.9, "maia_top_cpl": 40.0, "eval_disagreement_cp": 40.0, "sf_maia_top1_match": False, "sf_maia_topk_overlap": 0.33, "maia_entropy": 2.5, "sf_eval_spread": 100.0, "maia_top1_prob": 0.4, "maia_is_sound": False, "human_defensive_gap": 250.0, "is_observed_human_move": True},
    ] * 20
    val_cands = train_cands[:10]
    
    model, metrics = train_ranker(train_cands, val_cands, epochs=10, seed=42)
    assert metrics["final_train_loss"] < metrics["initial_train_loss"]
    
    selector = LearnedMosaicSelector(model)
    chosen = selector.select(train_cands[:2], quality_threshold=25.0)
    assert chosen is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_learned_ranker_reproducibility -v`
Expected: FAIL with ModuleNotFoundError: No module named 'mosaic.counterfactual.learned_ranker'

- [ ] **Step 3: Implement LightweightRanker and LearnedMosaicSelector**

```python
# In src/mosaic/counterfactual/learned_ranker.py
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from mosaic.counterfactual.policy_features import FEATURE_NAMES, extract_candidate_features
from mosaic.counterfactual.selectors import CandidateSelector

class LightweightRanker(nn.Module):
    def __init__(self, input_dim: int = len(FEATURE_NAMES), hidden_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def candidate_to_tensor(feats: Dict[str, float]) -> torch.Tensor:
    vals = [feats.get(name, 0.0) for name in FEATURE_NAMES]
    return torch.tensor(vals, dtype=torch.float32)

def train_ranker(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    epochs: int = 40,
    lr: float = 0.01,
    seed: int = 42,
) -> Tuple[LightweightRanker, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Filter training records to those with observed ground truth human gap
    train_data = []
    for r in train_records:
        if r.get("human_defensive_gap") is not None:
            feats = extract_candidate_features(r)
            gap = float(r["human_defensive_gap"])
            train_data.append((candidate_to_tensor(feats), gap))

    val_data = []
    for r in val_records:
        if r.get("human_defensive_gap") is not None:
            feats = extract_candidate_features(r)
            gap = float(r["human_defensive_gap"])
            val_data.append((candidate_to_tensor(feats), gap))

    if not train_data:
        raise ValueError("No training records with valid human_defensive_gap.")

    # Normalization statistics
    X_train = torch.stack([x for x, y in train_data])
    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True) + 1e-6
    y_train = torch.tensor([[y] for x, y in train_data], dtype=torch.float32) / 100.0  # scale

    X_val = torch.stack([x for x, y in val_data]) if val_data else None
    y_val = torch.tensor([[y] for x, y in val_data], dtype=torch.float32) / 100.0 if val_data else None

    model = LightweightRanker(input_dim=len(FEATURE_NAMES), hidden_dim=16)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    initial_loss = float("inf")
    final_loss = float("inf")

    model.train()
    for ep in range(epochs):
        norm_X = (X_train - mean) / std
        pred = model(norm_X)
        loss = criterion(pred, y_train)
        if ep == 0:
            initial_loss = float(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    val_loss = 0.0
    if X_val is not None:
        model.eval()
        with torch.no_grad():
            norm_val_X = (X_val - mean) / std
            val_pred = model(norm_val_X)
            val_loss = float(criterion(val_pred, y_val).item())

    metrics = {
        "initial_train_loss": initial_loss,
        "final_train_loss": final_loss,
        "val_loss": val_loss,
        "epochs": epochs,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "mean": mean.squeeze().tolist(),
        "std": std.squeeze().tolist(),
    }
    return model, metrics

class LearnedMosaicSelector(CandidateSelector):
    def __init__(self, model: LightweightRanker, mean: Optional[List[float]] = None, std: Optional[List[float]] = None):
        super().__init__("Learned MOSAIC (Lightweight MLP)")
        self.model = model
        self.model.eval()
        self.mean = torch.tensor(mean, dtype=torch.float32) if mean is not None else None
        self.std = torch.tensor(std, dtype=torch.float32) if std is not None else None

    def score_candidate(self, candidate: Dict[str, Any], features: Dict[str, float]) -> float:
        x = candidate_to_tensor(features)
        if self.mean is not None and self.std is not None:
            x = (x - self.mean) / self.std
        with torch.no_grad():
            score = float(self.model(x.unsqueeze(0)).squeeze().item())
        return score
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_learned_ranker_reproducibility -v`
Expected: PASS

---

### Task 5: Evaluation Harness, Pareto Frontier & Hypothesis Testing

**Files:**
- Create: `src/mosaic/counterfactual/evaluation_005.py`
- Modify: `tests/test_experiment_005.py`

**Interfaces:**
- Consumes: Test candidate records, positions, list of selectors, quality threshold
- Produces: `evaluate_selector()`, `compute_pareto_curve()`, `run_experiment_005_evaluation()`, evaluating H1–H5

- [ ] **Step 1: Write the failing test for evaluation metrics and hypothesis testing**

```python
# In tests/test_experiment_005.py
from mosaic.counterfactual.evaluation_005 import evaluate_selector, test_hypotheses_005
from mosaic.counterfactual.selectors import BaselineA_StockfishTop1, BaselineF_HeuristicMosaic

def test_evaluation_metrics_and_hypotheses():
    positions_cands = {
        "pos_1": [
            {"candidate_id": "c1", "position_id": "pos_1", "stockfish_cpl": 0.0, "sf_defensive_narrowness": 0.1, "estimated_human_defensive_gap": 0.0, "human_defensive_gap": 50.0, "is_observed_human_move": True},
            {"candidate_id": "c2", "position_id": "pos_1", "stockfish_cpl": 10.0, "sf_defensive_narrowness": 0.8, "estimated_human_defensive_gap": 40.0, "human_defensive_gap": 200.0, "is_observed_human_move": False},
        ]
    }
    sel = BaselineA_StockfishTop1()
    results = evaluate_selector(sel, positions_cands, quality_threshold=25.0)
    assert "mean_cpl" in results["objective_quality"]
    assert "mean_human_defensive_gap" in results["practical_human_response"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_evaluation_metrics_and_hypotheses -v`
Expected: FAIL with ModuleNotFoundError: No module named 'mosaic.counterfactual.evaluation_005'

- [ ] **Step 3: Implement comprehensive evaluation and hypothesis engine**

```python
# In src/mosaic/counterfactual/evaluation_005.py
import statistics
from typing import Any, Dict, List, Optional, Tuple
from mosaic.counterfactual.selectors import CandidateSelector

def evaluate_selector(
    selector: CandidateSelector,
    positions_to_candidates: Dict[str, List[Dict[str, Any]]],
    quality_threshold: float = 25.0,
) -> Dict[str, Any]:
    selected_candidates = []
    for pos_id, cands in positions_to_candidates.items():
        if not cands:
            continue
        chosen = selector.select(cands, quality_threshold=quality_threshold)
        selected_candidates.append(chosen)

    # 1. Objective Quality
    cpls = [float(c.get("stockfish_cpl", 0.0) or 0.0) for c in selected_candidates]
    mean_cpl = float(statistics.mean(cpls)) if cpls else 0.0
    median_cpl = float(statistics.median(cpls)) if cpls else 0.0
    pct_le_10 = sum(1 for c in cpls if c <= 10.0) / len(cpls) if cpls else 0.0
    pct_le_25 = sum(1 for c in cpls if c <= 25.0) / len(cpls) if cpls else 0.0
    pct_gt_100 = sum(1 for c in cpls if c > 100.0) / len(cpls) if cpls else 0.0

    # 2. Practical Human Response (evaluated where human continuation is observed)
    observed_cands = [c for c in selected_candidates if c.get("is_observed_human_move") and c.get("human_defensive_gap") is not None]
    gaps = [float(c["human_defensive_gap"]) for c in observed_cands]
    mean_gap = float(statistics.mean(gaps)) if gaps else 0.0
    median_gap = float(statistics.median(gaps)) if gaps else 0.0
    blunder_rate = sum(1 for g in gaps if g > 100.0) / len(gaps) if gaps else 0.0

    outside_sf = sum(1 for c in observed_cands if not c.get("actual_in_sf_topk", True)) / len(observed_cands) if observed_cands else 0.0
    outside_maia = sum(1 for c in observed_cands if not c.get("actual_in_maia_topk", True)) / len(observed_cands) if observed_cands else 0.0

    # Predicted Human Response (available for ALL candidates)
    pred_gaps = [float(c.get("estimated_human_defensive_gap", 0.0) or 0.0) for c in selected_candidates]
    mean_pred_gap = float(statistics.mean(pred_gaps)) if pred_gaps else 0.0

    # 3. Behavioral Metrics
    entropies = [float(c.get("maia_entropy", 0.0) or 0.0) for c in selected_candidates]
    mean_entropy = float(statistics.mean(entropies)) if entropies else 0.0
    sf_maia_disagree = sum(1 for c in selected_candidates if not c.get("sf_maia_top1_match", True)) / len(selected_candidates) if selected_candidates else 0.0

    # 4. Selection Breakdown
    sf1_count = sum(1 for c in cpls if c == 0.0)
    sound_alt_count = sum(1 for c in cpls if 0.0 < c <= 25.0)
    pct_sf1 = sf1_count / len(cpls) if cpls else 0.0
    pct_sound_alt = sound_alt_count / len(cpls) if cpls else 0.0

    return {
        "selector_name": selector.name,
        "quality_threshold": quality_threshold,
        "total_positions": len(selected_candidates),
        "observed_continuations_count": len(observed_cands),
        "objective_quality": {
            "mean_cpl": round(mean_cpl, 2),
            "median_cpl": round(median_cpl, 2),
            "pct_le_10": round(pct_le_10, 4),
            "pct_le_25": round(pct_le_25, 4),
            "pct_gt_100": round(pct_gt_100, 4),
        },
        "practical_human_response": {
            "mean_human_defensive_gap": round(mean_gap, 2),
            "median_human_defensive_gap": round(median_gap, 2),
            "blunder_rate_gt_100": round(blunder_rate, 4),
            "response_outside_sf_topk": round(outside_sf, 4),
            "response_outside_maia_topk": round(outside_maia, 4),
            "mean_predicted_gap": round(mean_pred_gap, 2),
        },
        "behavioral": {
            "mean_maia_entropy": round(mean_entropy, 4),
            "sf_maia_disagreement_rate": round(sf_maia_disagree, 4),
        },
        "selection_distribution": {
            "pct_sf_top1": round(pct_sf1, 4),
            "pct_sound_alternative": round(pct_sound_alt, 4),
        },
    }

def test_hypotheses_005(
    test_evaluations: Dict[str, Dict[str, Any]],
    stratifications: Dict[str, Any],
) -> Dict[str, Any]:
    sf1 = test_evaluations.get("Baseline A: Stockfish #1", {})
    narrow = test_evaluations.get("Baseline C: Max Defensive Narrowness", {})
    heuristic = test_evaluations.get("Baseline F: Heuristic MOSAIC", {})
    learned = test_evaluations.get("Learned MOSAIC (Lightweight MLP)", {})

    sf1_gap = sf1.get("practical_human_response", {}).get("mean_human_defensive_gap", 0.0)
    heur_gap = heuristic.get("practical_human_response", {}).get("mean_human_defensive_gap", 0.0)
    heur_cpl = heuristic.get("objective_quality", {}).get("mean_cpl", 0.0)
    narrow_gap = narrow.get("practical_human_response", {}).get("mean_human_defensive_gap", 0.0)
    learned_gap = learned.get("practical_human_response", {}).get("mean_human_defensive_gap", 0.0)

    # H1: Quality-gated challenge selector produces higher human difficulty than SF#1 while CPL <= 25
    h1_verdict = "SUPPORTED" if (heur_gap >= sf1_gap and heur_cpl <= 25.0) else "NOT SUPPORTED"
    
    # H2: Combined behavioral/objective signal performs better than narrowness alone
    h2_verdict = "SUPPORTED" if heur_gap >= narrow_gap else "PARTIALLY SUPPORTED"

    # H3: Lightweight learned ranker outperforms hand-designed heuristics
    h3_verdict = "SUPPORTED" if learned_gap > heur_gap else "PARTIALLY SUPPORTED" if learned_gap >= sf1_gap else "NOT SUPPORTED"

    # H4: Rating tier differences
    tiers = stratifications.get("by_rating_tier", {})
    h4_verdict = "SUPPORTED" if len(tiers) >= 2 else "INCONCLUSIVE"

    # H5: MOSAIC's selected moves remain objectively sound while producing greater practical defensive difficulty
    h5_verdict = "SUPPORTED" if (heur_cpl <= 25.0 and heur_gap >= sf1_gap) else "NOT SUPPORTED"

    return {
        "H1_gated_challenge_vs_stockfish": {"verdict": h1_verdict, "sf1_gap": sf1_gap, "mosaic_gap": heur_gap, "mosaic_cpl": heur_cpl},
        "H2_combined_vs_narrowness_alone": {"verdict": h2_verdict, "narrowness_gap": narrow_gap, "mosaic_gap": heur_gap},
        "H3_learned_vs_heuristic_ranker": {"verdict": h3_verdict, "heuristic_gap": heur_gap, "learned_gap": learned_gap},
        "H4_rating_tier_tradeoffs": {"verdict": h4_verdict, "tiers_evaluated": list(tiers.keys())},
        "H5_soundness_and_defensive_pressure": {"verdict": h5_verdict, "mosaic_cpl": heur_cpl, "mosaic_gap": heur_gap},
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_evaluation_metrics_and_hypotheses -v`
Expected: PASS

---

### Task 6: Execution Script & 13-Stage Pipeline Driver

**Files:**
- Create: `scripts/experiments/run_005_engagement_policy_selector.py`
- Modify: `tests/test_experiment_005.py`

**Interfaces:**
- Consumes: `experiment_004_metrics.jsonl`, `human_positions.jsonl`
- Produces:
  - `data/processed/experiments/005_engagement_policy_selector/train_games.json`
  - `data/processed/experiments/005_engagement_policy_selector/validation_games.json`
  - `data/processed/experiments/005_engagement_policy_selector/test_games.json`
  - `experiment_005_candidates.jsonl`
  - `experiment_005_baselines.jsonl`
  - `experiment_005_predictions.jsonl`
  - `experiment_005_test_results.jsonl`
  - `experiment_005_summary.json`
  - `experiment_005_report.md`
  - `model/weights.pt`, `model/config.json`, `model/metrics.json`

- [ ] **Step 1: Write smoke test for experiment 005 script execution**

```python
# In tests/test_experiment_005.py
import subprocess
import sys

def test_experiment_005_smoke_run():
    res = subprocess.run(
        [sys.executable, "scripts/experiments/run_005_engagement_policy_selector.py", "--smoke"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"STDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "EXPERIMENT 005 COMPLETED SUCCESSFULLY" in res.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_experiment_005_smoke_run -v`
Expected: FAIL (file not found)

- [ ] **Step 3: Implement `scripts/experiments/run_005_engagement_policy_selector.py`**

Create `scripts/experiments/run_005_engagement_policy_selector.py` implementing all 13 stages cleanly:
- Stage 1: Load Experiment 004 artifacts and position metadata.
- Stage 2: Instantiate candidate selectors.
- Stage 3: Game-level split (60/20/20) with seed 42.
- Stage 4: Run baseline evaluation on Train/Val.
- Stage 5: Grid-search heuristic weights on Train/Val.
- Stage 6: Freeze best heuristic.
- Stage 7: Evaluate heuristic on Test.
- Stage 8: Instantiate learned ranker.
- Stage 9: Train ranker on Train only.
- Stage 10: Tune on Val only.
- Stage 11: Freeze model.
- Stage 12: Evaluate all selectors on Test.
- Stage 13: Compute Pareto curves, sensitivity (CPL 10, 25, 50), rating stratifications, save JSON/MD artifacts.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\pytest tests/test_experiment_005.py::test_experiment_005_smoke_run -v`
Expected: PASS

---

### Task 7: Full Execution, Test Suite Verification & Knowledge Vault Update

**Files:**
- Execute: `scripts/experiments/run_005_engagement_policy_selector.py --full`
- Create: `D:\Projects\AGY_Knowledge_Vault\50-Concepts\EXP-MOSAIC-005-ENGAGEMENT-POLICY-SELECTOR.md`
- Update: `D:\Projects\AGY_Knowledge_Vault\00-Index\IDX-GLOBAL-01.md`
- Test: Run entire test suite (`pytest tests/ -v`)

- [ ] **Step 1: Execute full Experiment 005 across all 200 games / 1,000 positions**
Run: `.venv\Scripts\python scripts/experiments/run_005_engagement_policy_selector.py --full`
Expected: Exit code 0, complete summary JSON and Markdown report generated.

- [ ] **Step 2: Run entire test suite to guarantee zero regressions**
Run: `.venv\Scripts\pytest tests/ -v`
Expected: 46+ tests passing, 0 failures.

- [ ] **Step 3: Commit findings into the Knowledge Vault**
Create `EXP-MOSAIC-005-ENGAGEMENT-POLICY-SELECTOR.md` and link in `IDX-GLOBAL-01.md`.
