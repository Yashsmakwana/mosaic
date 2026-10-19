"""Unit tests for MOSAIC Experiment 025 Candidate Move Generators.

Verifies:
1. 100% Legal moves across standard, tactical, and check positions.
2. Strict deduplication (0 duplicates).
3. Deterministic proposal ordering.
4. Budget cap enforcement (candidate_budget = K).
5. State isolation: caller board is completely unmutated.
6. All modes G0 through G6 function without exceptions.
"""

import copy
import pytest
import chess

from mosaic.search.candidate_generator import CandidateGenerator, GeneratorMode, ProposedCandidate


TEST_FENS = [
    # Initial position
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    # Sharp tactical checkmate threat
    "1k5r/1pp1Q3/p5q1/4P3/6p1/2N3P1/PP3BK1/2R2R2 b - - 2 28",
    # King in check
    "r1b1k2r/pppp1ppp/8/8/1B1q4/8/PPP2PPP/R3KB1R w KQkq - 0 11",
    # Hanging pieces and tactical pins
    "r2q1bnr/pQN2ppp/5kb1/1B2p3/4P3/5N2/PPn2PPP/R1B2K1R b - - 4 12",
    # Quiet strategic pawn structure
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 8",
    # Endgame with passed pawns
    "8/5k2/4p3/3pP3/2pP4/2P5/5K2/8 w - - 0 45",
]


@pytest.mark.parametrize("fen", TEST_FENS)
@pytest.mark.parametrize("mode", [
    GeneratorMode.G0,
    GeneratorMode.G1,
    GeneratorMode.G2,
    GeneratorMode.G3,
    GeneratorMode.G4,
    GeneratorMode.G5,
    GeneratorMode.G6,
])
def test_generator_legality_and_deduplication(fen: str, mode: GeneratorMode):
    board = chess.Board(fen)
    board_copy = copy.deepcopy(board)

    # Mock policy moves: take first 5 legal moves with decaying probabilities
    legal_moves = list(board.legal_moves)
    mock_policy = [(m, 1.0 / (i + 1)) for i, m in enumerate(legal_moves[:5])]

    gen = CandidateGenerator(mode=mode)
    candidates = gen.generate(board, mock_policy, reference_best_uci=legal_moves[0].uci() if legal_moves else None)

    # 1. State isolation: board was not mutated
    assert board.fen() == board_copy.fen(), f"Board state was mutated by generator mode {mode}"

    # 2. Legality: every candidate must be strictly legal
    for m in candidates:
        assert m in board.legal_moves, f"Illegal move {m} generated in mode {mode} for FEN {fen}"

    # 3. Deduplication: no duplicate moves
    assert len(candidates) == len(set(candidates)), f"Duplicate moves generated in mode {mode} for FEN {fen}"

    # 4. Non-empty when legal moves exist
    if legal_moves:
        assert len(candidates) > 0, f"Generator returned empty candidate list for non-terminal position"


@pytest.mark.parametrize("budget", [1, 3, 5, 8])
def test_budget_capping(budget: int):
    fen = "r2q1bnr/pQN2ppp/5kb1/1B2p3/4P3/5N2/PPn2PPP/R1B2K1R b - - 4 12"
    board = chess.Board(fen)
    legal_moves = list(board.legal_moves)
    mock_policy = [(m, 1.0 / (i + 1)) for i, m in enumerate(legal_moves[:5])]

    for mode in [GeneratorMode.G0, GeneratorMode.G1, GeneratorMode.G2, GeneratorMode.G5]:
        gen = CandidateGenerator(mode=mode, candidate_budget=budget)
        candidates = gen.generate(board, mock_policy)
        assert len(candidates) <= budget, f"Mode {mode} exceeded candidate budget {budget}"


def test_determinism():
    fen = "1k5r/1pp1Q3/p5q1/4P3/6p1/2N3P1/PP3BK1/2R2R2 b - - 2 28"
    board = chess.Board(fen)
    legal_moves = list(board.legal_moves)
    mock_policy = [(m, 1.0 / (i + 1)) for i, m in enumerate(legal_moves[:5])]

    for mode in [GeneratorMode.G0, GeneratorMode.G1, GeneratorMode.G2, GeneratorMode.G3, GeneratorMode.G4, GeneratorMode.G5]:
        gen = CandidateGenerator(mode=mode)
        cands1 = [m.uci() for m in gen.generate(board, mock_policy)]
        cands2 = [m.uci() for m in gen.generate(board, mock_policy)]
        assert cands1 == cands2, f"Generator mode {mode} is non-deterministic"


def test_g6_oracle_contains_reference_move():
    fen = "1k5r/1pp1Q3/p5q1/4P3/6p1/2N3P1/PP3BK1/2R2R2 b - - 2 28"
    board = chess.Board(fen)
    ref_uci = "g6c6"  # winning check
    legal_moves = list(board.legal_moves)
    mock_policy = [(m, 1.0 / (i + 1)) for i, m in enumerate(legal_moves[:5])]

    gen = CandidateGenerator(mode=GeneratorMode.G6)
    cands = gen.generate(board, mock_policy, reference_best_uci=ref_uci)
    assert chess.Move.from_uci(ref_uci) in cands, "G6 Oracle failed to include reference best move"
