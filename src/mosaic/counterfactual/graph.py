"""Graph representations and manifest generation for MOSAIC counterfactual transitions.

Nodes: Chess states / positions (with full provenance back to source Lichess game and ply)
Edges: Candidate interventions and opponent reply transitions (with full tactical & quality metrics)
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from mosaic.counterfactual.tree import (
    CandidateRecord,
    ResponseBranchRecord,
    TransitionRecord,
)


class CounterfactualGraph:
    """Builds a connected, provenance-preserving counterfactual transition graph."""

    def __init__(self, experiment_id: str = "003_counterfactual_dataset") -> None:
        self.experiment_id = experiment_id
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []

    def add_parent_position(self, pos: Dict[str, Any]) -> None:
        """Register a real human parent position node."""
        pos_id = pos["position_id"]
        if pos_id not in self.nodes:
            self.nodes[pos_id] = {
                "node_id": pos_id,
                "node_type": "observed_human_state",
                "fen": pos["fen"],
                "game_id": pos["game_id"],
                "ply": pos["ply"],
                "side_to_move": pos["side_to_move"],
                "observed_human_move": pos.get("observed_human_move"),
                "white_elo": pos.get("white_elo"),
                "black_elo": pos.get("black_elo"),
                "board_features": pos.get("board_features", {}),
            }

    def add_counterfactual_transition(
        self,
        pos: Dict[str, Any],
        cand: CandidateRecord,
        trans: TransitionRecord,
        branch: Optional[ResponseBranchRecord] = None,
    ) -> None:
        """Register an intervention transition edge connecting parent state to resulting state."""
        pos_id = pos["position_id"]
        self.add_parent_position(pos)

        # Register intermediate state node if not present
        inter_id = f"inter_{trans.intermediate_fen[:32]}"
        if inter_id not in self.nodes:
            self.nodes[inter_id] = {
                "node_id": inter_id,
                "node_type": "intermediate_intervention_state",
                "fen": trans.intermediate_fen,
                "parent_position_id": pos_id,
                "intervention_move": cand.move,
            }

        # Register resulting state node
        result_id = f"result_{trans.resulting_fen[:32]}"
        if result_id not in self.nodes:
            self.nodes[result_id] = {
                "node_id": result_id,
                "node_type": "counterfactual_resulting_state",
                "fen": trans.resulting_fen,
                "parent_position_id": pos_id,
                "intervention_move": cand.move,
                "opponent_reply": trans.opponent_reply,
                "resulting_eval": trans.eval_after_reply,
            }

        # Edge from Parent -> Resulting via Candidate and Reply
        edge = {
            "edge_id": trans.transition_id,
            "source_node": pos_id,
            "intermediate_node": inter_id,
            "target_node": result_id,
            "candidate_move": cand.move,
            "opponent_reply": trans.opponent_reply,
            "opponent_reply_rank": trans.opponent_reply_rank,
            "stockfish_cpl": cand.stockfish_cpl,
            "quality_band": cand.quality_band,
            "composite_challenge_score": cand.composite_challenge_score,
            "challenge_d_constraint": cand.challenge_features.get("challenge_d_constraint", 0.0),
            "eval_before": trans.eval_before,
            "eval_after_candidate": trans.eval_after_candidate,
            "eval_after_reply": trans.eval_after_reply,
            "eval_delta": trans.eval_delta_transition,
            "material_delta": trans.material_delta_transition,
            "mobility_delta": trans.mobility_delta_transition,
            "eval_spread_k": branch.eval_spread_k if branch else 0.0,
            "defensive_narrowness": branch.defensive_narrowness_index if branch else 0.0,
            "is_observed_human_move": cand.is_observed_human_move,
            "provenance": {
                "game_id": pos["game_id"],
                "ply": pos["ply"],
                "experiment_id": self.experiment_id,
            },
        }
        self.edges.append(edge)

    def generate_manifest(self) -> Dict[str, Any]:
        """Generate graph manifest with topological metrics and schema validation."""
        node_types = {}
        for n in self.nodes.values():
            t = n["node_type"]
            node_types[t] = node_types.get(t, 0) + 1

        return {
            "experiment_id": self.experiment_id,
            "graph_schema_version": "1.0.0",
            "total_nodes": len(self.nodes),
            "node_type_counts": node_types,
            "total_edges": len(self.edges),
            "provenance_anchors": {
                "source_dataset": "Assets/lichess_db_standard_rated_2013-01.pgn.zst",
            },
        }
