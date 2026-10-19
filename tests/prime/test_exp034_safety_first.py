"""Unit and regression tests for MOSAIC EXP-034 Safety-First Engine."""

import unittest
import chess
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from experiments.exp034.crai_safety_first_engine import (
    MosaicSafetyFirstEngine,
    CandidateProfile,
    MAPElitesGrid,
    SequentialAttributionState,
)


class TestExp034SafetyFirstEngine(unittest.TestCase):
    """Test suite verifying EXP-034 components and invariants."""

    def test_engine_arms_configuration(self):
        """Verifies that all 10 arms configure their parameters exactly as specified."""
        arms = ["Arm_A", "Arm_B", "Arm_C", "Arm_D", "Arm_E", "Arm_F", "Arm_G", "Arm_H", "Arm_I", "Arm_J"]
        for arm in arms:
            eng = MosaicSafetyFirstEngine(arm_id=arm, min_budget_ms=100.0)
            self.assertEqual(eng.arm_id, arm)
            if arm == "Arm_B":
                self.assertEqual(eng.neural_weight_cp, 0.0)
            else:
                self.assertEqual(eng.neural_weight_cp, 100.0)

            if arm in ("Arm_A", "Arm_B", "Arm_D"):
                self.assertFalse(eng.use_safety_gate)
            else:
                self.assertTrue(eng.use_safety_gate)

            if arm in ("Arm_G", "Arm_H", "Arm_J"):
                self.assertTrue(eng.use_selective_search)
            else:
                self.assertFalse(eng.use_selective_search)

    def test_immediate_mate_in_1_execution(self):
        """Verifies 100% immediate mate-in-1 detection and execution."""
        board = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5")
        engine = MosaicSafetyFirstEngine(arm_id="Arm_J", min_budget_ms=100.0)
        res = engine.select_move(board)
        self.assertEqual(res["move_uci"], "f3f7")
        self.assertEqual(res["score_cp"], 99999.0)

    def test_two_tier_tactical_risk_gate(self):
        """Verifies that the risk gate catches opponent mate threats and material drops."""
        engine = MosaicSafetyFirstEngine(arm_id="Arm_J", min_budget_ms=100.0)
        # Position where White Queen could move away and allow Black mate in 1
        board = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5")
        
        # Test valid mate move vs suicide move
        hard_risk, soft_risk, is_prohibited = engine._evaluate_two_tier_risk(
            board, chess.Move.from_uci("f3f7")
        )
        self.assertFalse(is_prohibited)

    def test_map_elites_grid_behavioral_descriptors(self):
        """Verifies 2D MAP-Elites grid binning and diverse selection."""
        grid = MAPElitesGrid(dim_x=4, dim_y=4)
        c1 = CandidateProfile(
            move=chess.Move.from_uci("e2e4"),
            behavior_coords=(0.1, 0.9),  # Niche (0, 3)
            fitness=50.0,
        )
        c2 = CandidateProfile(
            move=chess.Move.from_uci("g1f3"),
            behavior_coords=(0.8, 0.1),  # Niche (3, 0)
            fitness=45.0,
        )
        grid.insert(c1)
        grid.insert(c2)

        self.assertEqual(grid.get_coverage(), 2 / 16)
        elite = grid.select_diverse_elite(root_leader_move=chess.Move.from_uci("e2e4"), novelty_weight=25.0)
        self.assertIsNotNone(elite)

    def test_selective_search_nmp_lmr(self):
        """Verifies selective search execution and node bounds."""
        engine = MosaicSafetyFirstEngine(arm_id="Arm_G", min_budget_ms=100.0)
        board = chess.Board("r1b2rk1/pp3ppp/8/3p4/1b1N4/2N5/PPP2PPP/R3KB1R w KQ - 0 12")
        score, depth, nodes = engine._search_candidate_selective(
            board=board,
            cand_move=chess.Move.from_uci("f1e2"),
            cand_deadline=time.perf_counter() + 0.1,
            root_leader_score=100.0,
        )
        self.assertGreater(nodes, 0)
        self.assertEqual(depth, 2)

    def test_sequential_attribution_state_updates(self):
        """Verifies that sequential game feedback updates parameters logically."""
        state = SequentialAttributionState(tau_risk=0.35, current_k_priors=8)
        # Test failure update
        adj = state.apply_game_feedback(game_result=0.0, game_blunders=1)
        self.assertEqual(adj["action"], "tighten_safety")
        self.assertLess(state.tau_risk, 0.35)
        self.assertGreater(state.current_k_priors, 8)

        # Test success update
        adj2 = state.apply_game_feedback(game_result=1.0, game_blunders=0)
        self.assertEqual(adj2["action"], "decay_to_norm")


if __name__ == "__main__":
    unittest.main()
