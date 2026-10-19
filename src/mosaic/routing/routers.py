"""Router implementations for MOSAIC MoE: Fixed, Rule-Based, Learned, and Sparse."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from mosaic.routing.dataset_preparer import PositionRoutingRecord
from mosaic.routing.features import RoutingFeatureExtractor, FEATURE_DIM
from mosaic.utils.logging import get_logger

logger = get_logger("routing.routers")

SPECIALIST_LIST: List[str] = ["lc0", "maia", "otter", "dragon"]


class BaseRouter(ABC):
    """Abstract base class for specialist routers."""

    def __init__(self, name: str, is_learned: bool = False):
        self.name = name
        self.is_learned = is_learned

    @abstractmethod
    def route(self, record: PositionRoutingRecord) -> List[str]:
        """Returns the list of specialist identifiers to activate for the given position."""
        pass


class StockfishOnlyRouter(BaseRouter):
    """Ablation Baseline: Consults Stockfish exclusively (single-specialist minimax anchor)."""

    def __init__(self):
        super().__init__("Stockfish Only", is_learned=False)

    def route(self, record: PositionRoutingRecord) -> List[str]:
        return ["stockfish"]


class FixedCoreRouter(BaseRouter):
    """Baseline A: Fixed ensemble of the 4 core specialists (SF, Lc0, Maia, Otter)."""

    def __init__(self):
        super().__init__("Fixed 4-Ensemble", is_learned=False)

    def route(self, record: PositionRoutingRecord) -> List[str]:
        return ["stockfish", "lc0", "maia", "otter"]


class FixedConditionalDragonRouter(BaseRouter):
    """Baseline B: Fixed 4-ensemble + Komodo Dragon 3.3 conditioned on Exp 009 findings."""

    def __init__(self):
        super().__init__("Fixed Ensemble + Conditional Dragon", is_learned=False)

    def route(self, record: PositionRoutingRecord) -> List[str]:
        active = ["stockfish", "lc0", "maia", "otter"]
        meta = record.raw_metadata or {}
        tension = float(meta.get("tactical_tension_score", 0))

        # Include Dragon in late middlegame/endgame or high tactical tension per Exp 009
        if record.game_phase in ("endgame", "late_middlegame") or tension >= 20.0:
            active.append("dragon")

        return active


class RuleBasedRouter(BaseRouter):
    """Baseline C: Domain-heuristic routing using explicit position structural features."""

    def __init__(self):
        super().__init__("Rule-Based Routing", is_learned=False)

    def route(self, record: PositionRoutingRecord) -> List[str]:
        active = ["stockfish"]
        meta = record.raw_metadata or {}
        tension = float(meta.get("tactical_tension_score", 0))
        legal_moves = float(meta.get("legal_moves_count", 30))
        material_asymmetry = float(meta.get("material_asymmetry", 0))
        is_check = bool(meta.get("is_check", False))

        # 1. Maia-3: Consult when human behavioral prior is most informative
        if record.source_type == "human_standard" or record.game_phase != "endgame":
            active.append("maia")

        # 2. Otter: Consult under time pressure or fast time controls
        clock = record.clock_remaining_seconds
        if (
            record.speed_tier in ("blitz", "bullet")
            or (clock is not None and clock <= 90.0)
            or tension >= 15.0
        ):
            active.append("otter")

        # 3. Lc0: Consult in complex positional/strategic middlegames
        if (
            record.game_phase in ("early_middlegame", "late_middlegame")
            and legal_moves >= 25
            and not is_check
        ):
            active.append("lc0")

        # 4. Dragon: Consult in endgames or high tactical tension with material asymmetry
        if record.game_phase == "endgame" or (tension >= 20.0 and material_asymmetry >= 3):
            active.append("dragon")

        return active


class SpecialistGatingNetwork(nn.Module):
    """Interpretable single-layer logistic gating network per specialist."""

    def __init__(self, input_dim: int = FEATURE_DIM):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def predict_prob(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.linear(x))


class LearnedMoERouter(BaseRouter):
    """Baseline D: Supervised Mixture-of-Experts router trained on position features."""

    def __init__(
        self,
        feature_extractor: RoutingFeatureExtractor,
        thresholds: Optional[Dict[str, float]] = None,
        name: str = "Learned MoE Router",
        epochs: int = 50,
        lr: float = 0.05,
        weight_decay: float = 1e-3,
    ):
        super().__init__(name, is_learned=True)
        self.feature_extractor = feature_extractor
        self.thresholds = thresholds or {s: 0.50 for s in SPECIALIST_LIST}
        self.models: Dict[str, SpecialistGatingNetwork] = {}
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.is_trained: bool = False

    def fit(self, train_records: List[PositionRoutingRecord], seed: int = 42) -> "LearnedMoERouter":
        """Fits calibrated logistic gating networks for each non-anchor specialist."""
        torch.manual_seed(seed)
        np.random.seed(seed)

        X_raw = np.array([self.feature_extractor.extract_from_record(r) for r in train_records], dtype=np.float32)
        X = self.feature_extractor.fit_transform(X_raw)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        input_dim = X.shape[1]

        for s in SPECIALIST_LIST:
            y = np.array([r.expert_usefulness.get(s, 0.0) for r in train_records], dtype=np.float32)
            y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

            model = SpecialistGatingNetwork(input_dim=input_dim)
            optimizer = optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            criterion = nn.BCEWithLogitsLoss()

            model.train()
            for _ in range(self.epochs):
                optimizer.zero_grad()
                logits = model(X_tensor)
                loss = criterion(logits, y_tensor)
                loss.backward()
                optimizer.step()

            model.eval()
            self.models[s] = model

        self.is_trained = True
        return self

    def tune_thresholds_on_validation(
        self, val_records: List[PositionRoutingRecord]
    ) -> Dict[str, float]:
        """Tunes decision thresholds on validation records to maximize balanced F1 score."""
        if not self.is_trained:
            raise RuntimeError("Router must be fitted before tuning thresholds.")

        X_raw = np.array([self.feature_extractor.extract_from_record(r) for r in val_records], dtype=np.float32)
        X = self.feature_extractor.transform(X_raw)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        best_thresholds: Dict[str, float] = {}

        for s in SPECIALIST_LIST:
            model = self.models.get(s)
            y_val = np.array([r.expert_usefulness.get(s, 0.0) for r in val_records], dtype=int)

            if model is None or len(np.unique(y_val)) < 2:
                best_thresholds[s] = 0.50
                continue

            with torch.no_grad():
                probs = model.predict_prob(X_tensor).squeeze(1).numpy()

            best_f1 = -1.0
            best_t = 0.50

            for t in np.linspace(0.25, 0.75, 21):
                preds = (probs >= t).astype(int)
                tp = np.sum((preds == 1) & (y_val == 1))
                fp = np.sum((preds == 1) & (y_val == 0))
                fn = np.sum((preds == 0) & (y_val == 1))

                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

                if f1 > best_f1:
                    best_f1 = f1
                    best_t = float(t)

            best_thresholds[s] = round(best_t, 2)

        self.thresholds = best_thresholds
        logger.info(f"Tuned validation thresholds for {self.name}: {self.thresholds}")
        return self.thresholds

    def predict_specialist_probabilities(
        self, record: PositionRoutingRecord
    ) -> Dict[str, float]:
        """Returns predicted marginal utility probabilities for non-anchor specialists."""
        vec = np.array([self.feature_extractor.extract_from_record(record)], dtype=np.float32)
        X = self.feature_extractor.transform(vec)
        X_tensor = torch.tensor(X, dtype=torch.float32)
        probs: Dict[str, float] = {}

        for s in SPECIALIST_LIST:
            model = self.models.get(s)
            if model is None:
                probs[s] = 0.50
            else:
                with torch.no_grad():
                    prob_val = float(model.predict_prob(X_tensor)[0, 0].item())
                    probs[s] = prob_val
        return probs

    def route(self, record: PositionRoutingRecord) -> List[str]:
        active = ["stockfish"]
        if not self.is_trained:
            return ["stockfish", "lc0", "maia", "otter"]

        probs = self.predict_specialist_probabilities(record)
        for s in SPECIALIST_LIST:
            t = self.thresholds.get(s, 0.50)
            if probs.get(s, 0.0) >= t:
                active.append(s)

        return active


class SparseLearnedMoERouter(LearnedMoERouter):
    """Baseline E: Budget-constrained Sparse Learned MoE Router."""

    def __init__(
        self,
        feature_extractor: RoutingFeatureExtractor,
        max_non_anchor_specialists: int = 2,
        min_probability_threshold: float = 0.35,
        name: str = "Sparse Learned MoE Router",
        epochs: int = 50,
        lr: float = 0.05,
    ):
        super().__init__(feature_extractor, name=name, epochs=epochs, lr=lr)
        self.max_non_anchor = max_non_anchor_specialists
        self.min_prob = min_probability_threshold

    def route(self, record: PositionRoutingRecord) -> List[str]:
        active = ["stockfish"]
        if not self.is_trained:
            return ["stockfish", "maia"]

        probs = self.predict_specialist_probabilities(record)

        # Sort candidate specialists by descending predicted utility probability
        sorted_candidates = sorted(
            [(s, p) for s, p in probs.items() if p >= self.min_prob],
            key=lambda x: x[1],
            reverse=True,
        )

        for s, _ in sorted_candidates[: self.max_non_anchor]:
            active.append(s)

        return active
