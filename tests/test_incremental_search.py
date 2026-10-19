"""Unit and integration tests for MOSAIC Experiment 022 Incremental Adaptive Search."""

from pathlib import Path
import chess
import pytest
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.adaptive_search import CombinedAdaptiveController
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.incremental_search import (
    IncrementalAdaptiveSearch,
    IncrementalSearchTree,
    SingleInvocationAdaptiveSearch,
    StagedRestartAdaptiveSearch,
)
from mosaic.search.profiler import SearchProfiler


@pytest.fixture
def evaluator():
    ckpt_path = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    if not ckpt_path.exists():
        pytest.skip(f"Checkpoint not found at {ckpt_path}")
    torch.set_num_threads(4)
    return BatchedNeuralLeafEvaluator.from_checkpoint(
        checkpoint_path=ckpt_path,
        model_class=SoftMoEMosaicModel,
        device=torch.device("cpu"),
    )


def test_profiler_metrics_tracking():
    profiler = SearchProfiler(enabled=True)
    profiler.record_neural_eval(0.005, count=2)
    profiler.record_cache_hit(0.0001)
    profiler.record_move_gen(0.0002)
    profiler.record_board_push(3, 0.0003)
    profiler.record_candidate_sort(0.0004)
    profiler.record_quiescence(0.002, nodes=5)
    profiler.record_controller_decision(0.0001)
    profiler.record_repeated_work(tree_nodes=10, q_nodes=5, pushes=10)
    metrics = profiler.finish()

    assert metrics.neural_forward_passes == 2
    assert metrics.cache_hits == 1
    assert metrics.board_pushes == 3
    assert metrics.quiescence_nodes_visited == 5
    assert metrics.repeated_tree_nodes == 10
    assert metrics.repeated_quiescence_nodes == 5
    assert metrics.repeated_board_pushes == 10
    assert metrics.tier_restarts_count == 1
    assert metrics.total_measured_latency_ms >= 0.0
    d = metrics.to_dict()
    assert "time_neural_forward_ms" in d
    assert "repeated_tree_nodes" in d


def test_incremental_tree_zero_repeated_work(evaluator):
    # Sharp tactical position
    fen = "r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 5"
    board = chess.Board(fen)
    profiler = SearchProfiler(enabled=True)

    tree = IncrementalSearchTree(
        board=board,
        evaluator=evaluator,
        profiler=profiler,
    )

    # 1. Initialize root and Ply 1 with tier 25
    tree.initialize_root_and_ply1(initial_budget=25)
    initial_tree_nodes = tree.tree_nodes
    assert initial_tree_nodes > 0
    assert len(tree.ply1_candidates) > 0
    assert len(tree.ply2_leaves) > 0

    tree.expand_budget(new_budget=25)
    nodes_at_25 = tree.total_nodes
    completed_at_25 = [l for l in tree.ply2_leaves if l.quiescence_status == "completed"]

    # 2. Expand to tier 50
    tree.expand_budget(new_budget=50)
    # Tree nodes must NOT increase during budget expansions!
    assert tree.tree_nodes == initial_tree_nodes
    # Total nodes must expand monotonically
    assert tree.total_nodes >= nodes_at_25

    # 3. Expand to tier 100
    tree.expand_budget(new_budget=100)
    assert tree.tree_nodes == initial_tree_nodes

    # 4. Expand to tier 200
    tree.expand_budget(new_budget=200)
    assert tree.tree_nodes == initial_tree_nodes

    # Verified invariant: Once a leaf is marked completed, it was never re-searched!
    for leaf in completed_at_25:
        assert leaf.quiescence_status == "completed"

    res = tree.resolve_best_move()
    assert res.selected_move_uci != ""
    assert res.selected_move_uci in [m.uci() for m in board.legal_moves]
    assert -1.0 <= res.selected_score <= 1.0


def test_move_legality_and_safety(evaluator):
    ctrl = CombinedAdaptiveController()
    search = IncrementalAdaptiveSearch(evaluator=evaluator, controller=ctrl)

    test_fens = [
        chess.STARTING_FEN,
        # Sharp check
        "rnbqk1nr/pppp1ppp/8/4p3/1b1PP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 1 4",
        # Endgame position
        "8/8/4k3/8/8/3K4/4P3/8 w - - 0 1",
        # Complex middlegame
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 4 8",
    ]

    for fen in test_fens:
        board = chess.Board(fen)
        res = search.select_move(board)

        assert res.selected_move_uci != ""
        move = chess.Move.from_uci(res.selected_move_uci)
        assert move in board.legal_moves
        assert res.selected_move_san == board.san(move)
        assert res.total_nodes > 0
        assert res.latency_ms > 0.0
        assert res.completed_depth >= 1


def test_single_invocation_adaptive_search(evaluator):
    search = SingleInvocationAdaptiveSearch(evaluator=evaluator)

    # 1. Quiet position -> allocate 25 or 100 nodes
    board_quiet = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    res_quiet = search.select_move(board_quiet)
    assert res_quiet.selected_move_uci in [m.uci() for m in board_quiet.legal_moves]
    assert res_quiet.allocated_budget in [25, 100]
    assert res_quiet.expansion_steps == 0  # Zero restarts!

    # 2. In check sharp position -> allocate 200 or 400 nodes
    board_sharp = chess.Board("rnbqk1nr/pppp1ppp/8/4p3/1b1PP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 1 4")
    res_sharp = search.select_move(board_sharp)
    assert res_sharp.selected_move_uci in [m.uci() for m in board_sharp.legal_moves]
    assert res_sharp.allocated_budget >= 200
    assert res_sharp.expansion_steps == 0


def test_differential_correctness_and_repeated_work_contrast(evaluator):
    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
    board = chess.Board(fen)
    ctrl = CombinedAdaptiveController()

    # 1. Staged Restart baseline
    staged_prof = SearchProfiler(enabled=True)
    staged_search = StagedRestartAdaptiveSearch(
        evaluator=evaluator,
        controller=ctrl,
        profiler=staged_prof,
    )
    res_staged = staged_search.select_move(board)
    metrics_staged = staged_prof.finish()

    # 2. Incremental Adaptive search
    inc_prof = SearchProfiler(enabled=True)
    inc_search = IncrementalAdaptiveSearch(
        evaluator=evaluator,
        controller=ctrl,
        profiler=inc_prof,
    )
    res_inc = inc_search.select_move(board)
    metrics_inc = inc_prof.finish()

    # Both must select legal moves
    assert res_staged.selected_move_uci in [m.uci() for m in board.legal_moves]
    assert res_inc.selected_move_uci in [m.uci() for m in board.legal_moves]

    # Staged restart MUST have accumulated repeated work if it expanded
    if res_staged.expansion_steps > 0:
        assert metrics_staged.repeated_tree_nodes > 0
        assert metrics_staged.tier_restarts_count > 0

    # Incremental search MUST have zero repeated work
    assert metrics_inc.repeated_tree_nodes == 0
    assert metrics_inc.repeated_quiescence_nodes == 0
    assert metrics_inc.tier_restarts_count == 0


def test_draw_and_terminal_safeguards(evaluator):
    ctrl = CombinedAdaptiveController()
    search = IncrementalAdaptiveSearch(evaluator=evaluator, controller=ctrl)

    # Forced single legal move (King capture)
    board_one_move = chess.Board("4k3/8/8/8/8/5r2/7r/6K1 w - - 0 1")
    assert len(list(board_one_move.legal_moves)) == 1

    res = search.select_move(board_one_move)
    assert res.stopping_reason == "forced_move"
    assert res.selected_move_uci == "g1h2"
    assert res.total_nodes == 0
