"""Dataset preparer and ground truth generator for MOSAIC MoE routing."""

from dataclasses import asdict, dataclass
import glob
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import chess
from mosaic.cache.specialist_cache import SpecialistCache
from mosaic.utils.logging import get_logger

logger = get_logger("routing.dataset_preparer")


@dataclass
class PositionRoutingRecord:
    """Consolidated position record for routing experiments."""

    position_id: str
    game_id: str
    fen: str
    source_type: str
    game_phase: str
    rating_tier: str
    pawn_structure_archetype: str
    played_move_uci: Optional[str]
    white_player: Optional[str]
    black_player: Optional[str]
    white_elo: Optional[int]
    black_elo: Optional[int]
    clock_remaining_seconds: Optional[float]
    speed_tier: Optional[str]

    # Feature representation
    feature_vector: List[float]
    raw_metadata: Dict[str, Any]

    # Specialist proposals: map of specialist_name -> list of top move UCIs
    specialist_moves: Dict[str, List[str]]

    # CPL relative to Stockfish Top-1 for every candidate move
    move_cpl: Dict[str, float]

    # Ground-truth binary usefulness label per specialist (1.0 = useful, 0.0 = redundant/unsound)
    expert_usefulness: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_cached_stockfish_analyses(cache_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Loads all cached Stockfish analysis results indexed by position FEN."""
    sf_dir = cache_dir / "stockfish"
    fen_to_sf: Dict[str, Dict[str, Any]] = {}

    if not sf_dir.exists():
        logger.warning(f"Stockfish cache dir not found: {sf_dir}")
        return fen_to_sf

    for json_file in sf_dir.glob("*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            ar = data.get("analysis_result", {})
            fen = ar.get("position_fen")
            if fen:
                fen_to_sf[fen] = ar
        except Exception as e:
            logger.debug(f"Failed to load cache file {json_file}: {e}")

    logger.info(f"Loaded {len(fen_to_sf)} cached Stockfish position analyses.")
    return fen_to_sf


def prepare_routing_dataset(
    evaluations_path: Path,
    sampled_positions_path: Path,
    cache_dir: Path,
    max_positions: Optional[int] = None,
    quality_threshold: float = 25.0,
) -> List[PositionRoutingRecord]:
    """Prepares and validates the unified ground-truth routing dataset.

    Args:
        evaluations_path: Path to specialist_evaluations.jsonl (from Exp 009-A).
        sampled_positions_path: Path to sampled_positions.jsonl (from Exp 009-A).
        cache_dir: Path to specialist cache directory.
        max_positions: Optional cap on positions to process.
        quality_threshold: Centipawn loss bound for objective soundness (default 25.0 cp).

    Returns:
        List of PositionRoutingRecord instances.
    """
    logger.info("Loading specialist evaluations and sampled positions...")
    with open(evaluations_path, "r", encoding="utf-8") as f:
        eval_lines = [json.loads(line) for line in f if line.strip()]

    with open(sampled_positions_path, "r", encoding="utf-8") as f:
        pos_lines = [json.loads(line) for line in f if line.strip()]

    if max_positions:
        eval_lines = eval_lines[:max_positions]
        pos_lines = pos_lines[:max_positions]

    pos_by_id = {p["position_id"]: p for p in pos_lines}
    fen_to_sf = load_cached_stockfish_analyses(cache_dir)

    records: List[PositionRoutingRecord] = []

    for ev in eval_lines:
        pos_id = ev["position_id"]
        pos_meta = pos_by_id.get(pos_id, {})
        fen = ev["fen"]

        # Collect top moves per specialist
        sf_moves = ev.get("stockfish_top_moves", [])
        lc0_moves = ev.get("lc0_top_moves", [])
        maia_moves = ev.get("maia_top_moves", [])
        otter_moves = ev.get("otter_top_moves", [])
        dragon_moves = ev.get("dragon_top_moves", [])

        specialist_moves = {
            "stockfish": sf_moves,
            "lc0": lc0_moves,
            "maia": maia_moves,
            "otter": otter_moves,
            "dragon": dragon_moves,
        }

        # Determine Stockfish evaluation and top move scores
        sf_ar = fen_to_sf.get(fen, {})
        sf_top_moves_raw = sf_ar.get("top_moves", [])

        # Build mapping of move -> score from Stockfish MultiPV
        move_score_map: Dict[str, float] = {}
        best_sf_score = 0.0

        if sf_top_moves_raw:
            best_sf_score = float(sf_top_moves_raw[0].get("score", {}).get("value", 0.0))
            for tm in sf_top_moves_raw:
                m = tm.get("move")
                val = tm.get("score", {}).get("value")
                if m and val is not None:
                    move_score_map[m] = float(val)
        elif sf_moves:
            best_sf_score = float(ev.get("stockfish_eval_cp", 0.0))
            # Fallback if raw cache missing
            move_score_map[sf_moves[0]] = best_sf_score

        # Determine 5th move CPL to establish lower bound for moves outside Top-5
        top5_cpl_bound = 50.0
        if len(sf_top_moves_raw) >= 5:
            move5_score = float(sf_top_moves_raw[4].get("score", {}).get("value", 0.0))
            top5_cpl_bound = max(0.0, best_sf_score - move5_score)

        # Compute exact or bounded CPL for every candidate move
        all_candidates: Set[str] = set()
        for moves in specialist_moves.values():
            all_candidates.update(moves)

        move_cpl: Dict[str, float] = {}
        for cand in all_candidates:
            if cand in move_score_map:
                cand_score = move_score_map[cand]
                cpl = max(0.0, best_sf_score - cand_score)
                move_cpl[cand] = round(cpl, 1)
            else:
                # Outside Stockfish Top-5: CPL is strictly >= top5_cpl_bound
                # Bound conservatively: max(top5_cpl_bound + 10.0, 30.0)
                conservative_cpl = max(30.0, top5_cpl_bound + 10.0)
                move_cpl[cand] = round(conservative_cpl, 1)

        # Ground-truth expert usefulness definition:
        # Stockfish is always 1.0 (quality anchor)
        expert_usefulness: Dict[str, float] = {"stockfish": 1.0}
        played_move = ev.get("played_move_uci")
        sf_top1 = sf_moves[0] if sf_moves else None

        for eng in ["lc0", "maia", "otter", "dragon"]:
            eng_top3 = specialist_moves[eng][:3]
            is_useful = False

            # Condition 1: Provided a sound alternative not identical to SF#1
            for m in eng_top3:
                if m != sf_top1 and move_cpl.get(m, 999.0) <= quality_threshold:
                    is_useful = True
                    break

            # Condition 2: Discovered the actual human move when SF#1 missed
            if not is_useful and played_move and sf_top1 != played_move:
                if played_move in eng_top3:
                    is_useful = True

            expert_usefulness[eng] = 1.0 if is_useful else 0.0

        # Feature vector (24D structural state features)
        feat_vec = pos_meta.get("feature_vector_24d")
        if not feat_vec or len(feat_vec) < 24:
            # Fallback zero-filled vector
            feat_vec = [0.0] * 24

        rec = PositionRoutingRecord(
            position_id=pos_id,
            game_id=str(pos_meta.get("game_id", pos_id)),
            fen=fen,
            source_type=ev.get("source_type", "unknown"),
            game_phase=ev.get("game_phase", "unknown"),
            rating_tier=ev.get("rating_tier", "unknown"),
            pawn_structure_archetype=ev.get("pawn_structure_archetype", "unknown"),
            played_move_uci=played_move,
            white_player=pos_meta.get("white_player"),
            black_player=pos_meta.get("black_player"),
            white_elo=pos_meta.get("white_elo"),
            black_elo=pos_meta.get("black_elo"),
            clock_remaining_seconds=pos_meta.get("clock_remaining_seconds"),
            speed_tier=pos_meta.get("speed_tier"),
            feature_vector=feat_vec,
            raw_metadata={
                "ply": pos_meta.get("ply", 0),
                "tactical_tension_score": ev.get("tactical_tension_score", 0.0),
                "legal_moves_count": pos_meta.get("legal_moves_count", 30),
                "material_balance": pos_meta.get("material_balance", 0),
                "material_asymmetry": pos_meta.get("material_asymmetry", 0),
                "is_check": pos_meta.get("is_check", False),
            },
            specialist_moves=specialist_moves,
            move_cpl=move_cpl,
            expert_usefulness=expert_usefulness,
        )
        records.append(rec)

    logger.info(f"Prepared {len(records)} PositionRoutingRecords.")
    return records
