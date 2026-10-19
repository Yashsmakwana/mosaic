"""Position sampling and feature extraction pipeline."""

from typing import Any, Dict, List, Optional
import chess

from mosaic.board.move_features import extract_board_features, extract_move_features
from mosaic.board.parser import ParsedGame, ParsedGamePosition
from mosaic.utils.logging import get_logger

logger = get_logger("dataset.extraction")


class PositionExtractor:
    """Extracts targeted positions and objective features from parsed games."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        sampling_cfg = cfg.get("sampling", {})

        self.strategy = sampling_cfg.get("strategy", "ply_interval")
        self.ply_interval = sampling_cfg.get("ply_interval", 5)
        self.min_ply = sampling_cfg.get("min_ply", 8)
        self.max_ply = sampling_cfg.get("max_ply", 80)
        self.sample_size = sampling_cfg.get("sample_size")

    def extract_from_game(self, game: ParsedGame, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Extracts candidate positions from a single parsed game."""
        selected: List[ParsedGamePosition] = []

        for pos in game.positions:
            # Skip if out of ply bounds
            if pos.ply < self.min_ply or pos.ply > self.max_ply:
                continue

            # Skip terminal position without played move if required
            if pos.played_move is None:
                continue

            if self.strategy == "all":
                selected.append(pos)
            elif self.strategy == "ply_interval":
                if pos.ply % self.ply_interval == 0:
                    selected.append(pos)

        target_limit = limit or self.sample_size
        if target_limit and len(selected) > target_limit:
            selected = selected[:target_limit]

        extracted_records = []
        for pos in selected:
            board = chess.Board(pos.fen)
            board_features = extract_board_features(board)
            move_features = extract_move_features(board, pos.played_move) if pos.played_move else {}

            game_ctx = {
                "move_history": pos.move_history,
                "white_clock": pos.white_clock,
                "black_clock": pos.black_clock,
                "event": game.event,
                "white_elo": game.white_elo,
                "black_elo": game.black_elo,
                "time_control": game.time_control,
            }

            extracted_records.append(
                {
                    "game_id": game.game_id,
                    "position_id": pos.position_id,
                    "ply": pos.ply,
                    "fen": pos.fen,
                    "played_move": pos.played_move,
                    "game_context": game_ctx,
                    "board_features": board_features,
                    "move_features": move_features,
                }
            )

        logger.info(f"Extracted {len(extracted_records)} positions from game {game.game_id}")
        return extracted_records
