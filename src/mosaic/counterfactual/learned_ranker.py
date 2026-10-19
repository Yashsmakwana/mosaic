"""Lightweight learned ranker for MOSAIC Experiment 005.

Implements a compact PyTorch Multi-Layer Perceptron (MLP) that maps
non-leaking candidate features to a predicted practical human challenge score.
"""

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
    """Tiny 2-layer MLP ranker (no large transformers, no LLM, no raw notation)."""

    def __init__(self, input_dim: int = len(FEATURE_NAMES), hidden_dim: int = 16):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def candidate_to_tensor(feats: Dict[str, float]) -> torch.Tensor:
    """Convert candidate feature dictionary to 1D float tensor."""
    vals = [float(feats.get(name, 0.0)) for name in FEATURE_NAMES]
    return torch.tensor(vals, dtype=torch.float32)


def train_ranker(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    epochs: int = 40,
    lr: float = 0.01,
    seed: int = 42,
) -> Tuple[LightweightRanker, Dict[str, Any]]:
    """Train the lightweight ranker on training set records with observed human outcomes.

    Anti-leakage invariant: Ground-truth human outcomes ('human_defensive_gap') are
    strictly used as target y, never as input features x.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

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

    X_train = torch.stack([x for x, y in train_data])
    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True) + 1e-6
    # Target scaled by 100.0 for stable gradient descent
    y_train = torch.tensor([[y / 100.0] for x, y in train_data], dtype=torch.float32)

    X_val = torch.stack([x for x, y in val_data]) if val_data else None
    y_val = (
        torch.tensor([[y / 100.0] for x, y in val_data], dtype=torch.float32)
        if val_data
        else None
    )

    model = LightweightRanker(input_dim=len(FEATURE_NAMES), hidden_dim=16)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    initial_loss = 0.0
    final_loss = 0.0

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
    if X_val is not None and y_val is not None:
        model.eval()
        with torch.no_grad():
            norm_val_X = (X_val - mean) / std
            val_pred = model(norm_val_X)
            val_loss = float(criterion(val_pred, y_val).item())

    metrics = {
        "initial_train_loss": round(initial_loss, 4),
        "final_train_loss": round(final_loss, 4),
        "val_loss": round(val_loss, 4),
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "mean": mean.squeeze().tolist(),
        "std": std.squeeze().tolist(),
        "feature_names": FEATURE_NAMES,
    }

    return model, metrics


def save_ranker(
    model: LightweightRanker, metrics: Dict[str, Any], output_dir: Path
) -> None:
    """Serialize model weights, config, and metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "weights.pt")

    config = {
        "input_dim": model.input_dim,
        "hidden_dim": model.hidden_dim,
        "feature_names": FEATURE_NAMES,
        "mean": metrics["mean"],
        "std": metrics["std"],
    }
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def load_ranker(model_dir: Path) -> "LearnedMosaicSelector":
    """Deserialize model and wrap in LearnedMosaicSelector."""
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    model = LightweightRanker(
        input_dim=config["input_dim"], hidden_dim=config["hidden_dim"]
    )
    model.load_state_dict(
        torch.load(model_dir / "weights.pt", map_location=torch.device("cpu"), weights_only=True)
    )
    model.eval()

    return LearnedMosaicSelector(model, mean=config["mean"], std=config["std"])


class LearnedMosaicSelector(CandidateSelector):
    """Candidate move selector powered by frozen LightweightRanker MLP."""

    def __init__(
        self,
        model: LightweightRanker,
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None,
    ):
        super().__init__("Learned MOSAIC (Lightweight MLP)")
        self.model = model
        self.model.eval()
        self.mean = torch.tensor(mean, dtype=torch.float32) if mean is not None else None
        self.std = torch.tensor(std, dtype=torch.float32) if std is not None else None

    def score_candidate(
        self, candidate: Dict[str, Any], features: Dict[str, float]
    ) -> float:
        x = candidate_to_tensor(features)
        if self.mean is not None and self.std is not None:
            x = (x - self.mean) / self.std
        with torch.no_grad():
            score = float(self.model(x.unsqueeze(0)).squeeze().item())
        return score
