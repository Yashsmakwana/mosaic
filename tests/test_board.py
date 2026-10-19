"""Tests for chess board representation, PGN parsing, and objective move features."""

from pathlib import Path
import chess
import pytest

from mosaic.board.move_features import extract_board_features, extract_move_features
from mosaic.board.parser import PGNParser
from mosaic.board.position import BoardPosition
from mosaic.utils.config import get_project_root


def test_board_position_from_board():
    board = chess.Board()
    pos = BoardPosition.from_board(board, ply=0)

    assert pos.ply == 0
    assert pos.turn == "white"
    assert pos.is_check is False
    assert pos.is_game_over is False
    assert len(pos.legal_moves) == 20
    assert "e2e4" in pos.legal_moves
    assert len(pos.position_id) == 16


def test_pgn_parser_sample_game():
    root = get_project_root()
    pgn_path = root / "data/raw/pgn/sample_game.pgn"
    assert pgn_path.exists(), "Sample PGN must exist"

    parser = PGNParser()
    games = list(parser.parse_file(pgn_path))

    assert len(games) == 1
    game = games[0]
    assert game.white == "Garry Kasparov"
    assert game.black == "Veselin Topalov"
    assert game.result == "1-0"
    assert len(game.positions) > 30

    first_pos = game.positions[0]
    assert first_pos.ply == 0
    assert first_pos.played_move == "e2e4"


def test_extract_board_and_move_features():
    board = chess.Board()
    b_feats = extract_board_features(board)

    assert b_feats["turn"] == "white"
    assert b_feats["material_balance"] == 0
    assert b_feats["legal_move_count"] == 20
    assert b_feats["is_check"] is False

    m_feats = extract_move_features(board, "e2e4")
    assert m_feats["valid_uci"] is True
    assert m_feats["is_legal"] is True
    assert m_feats["piece_moved"] == "pawn"
    assert m_feats["is_capture"] is False
    assert m_feats["gives_check"] is False
