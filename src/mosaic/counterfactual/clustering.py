"""Unsupervised latent feature clustering for parent positions, candidate moves, and transitions.

Discovers recurring structural and strategic patterns from measurable numerical features
without arbitrary predefined labels.
"""

from dataclasses import asdict, dataclass
import math
import random
from typing import Any, Dict, List, Optional, Tuple


def standard_scale(matrix: List[List[float]]) -> Tuple[List[List[float]], List[float], List[float]]:
    """Standardize feature matrix to 0 mean and unit variance."""
    if not matrix or not matrix[0]:
        return matrix, [], []
    n_samples = len(matrix)
    n_features = len(matrix[0])

    means = [sum(matrix[i][j] for i in range(n_samples)) / n_samples for j in range(n_features)]
    variances = [
        sum((matrix[i][j] - means[j]) ** 2 for i in range(n_samples)) / max(1, n_samples - 1)
        for j in range(n_features)
    ]
    stds = [math.sqrt(v) if v > 1e-8 else 1.0 for v in variances]

    scaled = [
        [(matrix[i][j] - means[j]) / stds[j] for j in range(n_features)]
        for i in range(n_samples)
    ]
    return scaled, means, stds


def euclidean_distance(v1: List[float], v2: List[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))


def simple_kmeans(
    data: List[List[float]], k: int = 4, max_iters: int = 50, seed: int = 42
) -> Tuple[List[int], List[List[float]]]:
    """Deterministic K-means clustering without external ML dependencies."""
    if not data or k <= 1 or len(data) < k:
        return [0] * len(data), [data[0]] if data else []

    random.seed(seed)
    n_samples = len(data)
    n_features = len(data[0])

    # K-means++ initialization
    centroids = [data[random.randint(0, n_samples - 1)]]
    for _ in range(1, k):
        dists = []
        for point in data:
            min_d = min(euclidean_distance(point, c) ** 2 for c in centroids)
            dists.append(min_d)
        total_d = sum(dists)
        if total_d == 0:
            centroids.append(data[random.randint(0, n_samples - 1)])
            continue
        probs = [d / total_d for d in dists]
        r = random.random()
        cumulative = 0.0
        chosen_idx = 0
        for idx, p in enumerate(probs):
            cumulative += p
            if cumulative >= r:
                chosen_idx = idx
                break
        centroids.append(data[chosen_idx])

    labels = [0] * n_samples

    for _ in range(max_iters):
        # Assignment step
        changed = False
        new_labels = []
        for point in data:
            best_cluster = 0
            best_dist = float("inf")
            for c_idx, c in enumerate(centroids):
                d = euclidean_distance(point, c)
                if d < best_dist:
                    best_dist = d
                    best_cluster = c_idx
            new_labels.append(best_cluster)

        if new_labels == labels:
            break
        labels = new_labels

        # Update step
        new_centroids = []
        for c_idx in range(k):
            cluster_points = [data[i] for i in range(n_samples) if labels[i] == c_idx]
            if cluster_points:
                c_mean = [
                    sum(pt[j] for pt in cluster_points) / len(cluster_points)
                    for j in range(n_features)
                ]
                new_centroids.append(c_mean)
            else:
                new_centroids.append(centroids[c_idx])
        centroids = new_centroids

    return labels, centroids


class LatentClusterer:
    """Discovers recurring strategic clusters across positions, candidates, and transitions."""

    def __init__(self, n_clusters: int = 4, seed: int = 42) -> None:
        self.n_clusters = n_clusters
        self.seed = seed

    def cluster_positions(
        self, positions: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Cluster parent positions based on spatial, material, and structural features."""
        feature_names = [
            "legal_move_count",
            "material_balance",
            "white_attacked_squares",
            "black_attacked_squares",
            "has_queens",
        ]

        matrix = []
        for pos in positions:
            bf = pos.get("board_features", {})
            row = [
                float(bf.get("legal_move_count", 30)),
                float(bf.get("material_balance", 0)),
                float(bf.get("white_attacked_squares", 30)),
                float(bf.get("black_attacked_squares", 30)),
                1.0 if bf.get("has_queens", True) else 0.0,
            ]
            matrix.append(row)

        scaled_matrix, means, stds = standard_scale(matrix)
        labels, centroids = simple_kmeans(scaled_matrix, k=self.n_clusters, seed=self.seed)

        clustered_records = []
        cluster_summaries: Dict[int, Dict[str, Any]] = {i: {"count": 0, "feature_means": {}} for i in range(self.n_clusters)}

        for pos, label, row in zip(positions, labels, matrix):
            clustered_records.append({
                "position_id": pos["position_id"],
                "cluster_id": label,
                "features": {name: val for name, val in zip(feature_names, row)},
            })
            cluster_summaries[label]["count"] += 1

        for c_idx in range(self.n_clusters):
            pts = [matrix[i] for i in range(len(matrix)) if labels[i] == c_idx]
            if pts:
                cluster_summaries[c_idx]["feature_means"] = {
                    name: round(sum(pt[j] for pt in pts) / len(pts), 2)
                    for j, name in enumerate(feature_names)
                }

        # Hypothesize descriptive archetypes based on discovered centroids
        for c_idx, summ in cluster_summaries.items():
            f_means = summ["feature_means"]
            q = f_means.get("has_queens", 1.0)
            mob = f_means.get("legal_move_count", 30)
            if q == 0.0:
                archetype = "Queenless Endgame / Technical Simplification"
            elif mob > 38.0:
                archetype = "Tactically Open / Dynamic Branching"
            elif mob < 28.0:
                archetype = "Closed / Structural Pawn Lock"
            else:
                archetype = "Standard Middlegame Tension"
            summ["hypothesized_archetype"] = archetype

        return clustered_records, cluster_summaries
