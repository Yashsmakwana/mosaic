"""Data schemas and position loaders for Experiment 012's four evaluation tracks.

Tracks:
1. Track A — Familiar Generalization: Held-out legal positions from unseen games/players.
2. Track B — Novel Configurations: Uncommon piece arrangements, material configurations, rare motifs.
3. Track C — Compositional Generalization: Positions requiring interaction between >=2 distinct principles.
4. Track D — Counterfactual & Adversarial Positions: Paired legal positions (P, P') where a small perturbation
   alters the tactical or strategic conclusion.
"""

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine

from mosaic.utils.logging import get_logger

logger = get_logger("compositional.tracks")


@dataclass
class TrackPosition:
    """A single verified benchmark position within an evaluation track."""

    position_id: str
    track_id: str  # "track_a", "track_b", "track_c", "track_d"
    fen: str
    turn: str  # "white" or "black"
    source_type: str  # "human_standard", "elite", "puzzle", "counterfactual_paired"
    game_id: Optional[str] = None
    game_phase: str = "middlegame"
    pawn_structure: str = "complex_flexible"
    motif_family: str = "general_play"
    compositional_motifs: List[str] = field(default_factory=list)
    is_counterfactual: bool = False
    pair_id: Optional[str] = None
    pair_role: Optional[str] = None  # "base" or "counterfactual"
    reference_best_uci: str = ""
    reference_best_eval_cp: float = 0.0
    candidate_cpls: Dict[str, float] = field(default_factory=dict)
    sound_moves: List[str] = field(default_factory=list)
    sound_alternatives: List[str] = field(default_factory=list)
    refutation_moves: List[str] = field(default_factory=list)
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CounterfactualPairRecord:
    """Metadata for a paired counterfactual position set (P_base, P_counter)."""

    pair_id: str
    motif: str
    base_position_id: str
    counter_position_id: str
    base_fen: str
    counter_fen: str
    base_best_move: str
    counter_best_move: str
    base_eval_cp: float
    counter_eval_cp: float
    base_move_cpl_in_counter: float
    perturbation_type: str  # e.g., "luft_creation", "defender_removed", "piece_interposed"
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_position_with_engine(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    depth: int = 12,
    time_limit: float = 0.1,
    multipv: int = 5,
) -> Tuple[str, float, Dict[str, float], List[str], List[str]]:
    """Evaluates a board position offline with Stockfish to obtain ground-truth candidate CPLs."""
    info = engine.analyse(board, chess.engine.Limit(depth=depth, time=time_limit), multipv=multipv)

    candidate_cpls: Dict[str, float] = {}
    best_move_uci = ""
    best_score_cp = 0.0

    if not info:
        # Fallback to random legal move with 0 CPL
        moves = list(board.legal_moves)
        if moves:
            best_move_uci = moves[0].uci()
            candidate_cpls[best_move_uci] = 0.0
        return best_move_uci, best_score_cp, candidate_cpls, [best_move_uci], []

    # Get best move score
    best_item = info[0]
    best_move_uci = best_item["pv"][0].uci()
    score_obj = best_item["score"].white() if board.turn == chess.WHITE else best_item["score"].black()
    best_score_cp = float(score_obj.score(mate_score=10000) or 0)

    for item in info:
        m_uci = item["pv"][0].uci()
        s_obj = item["score"].white() if board.turn == chess.WHITE else item["score"].black()
        m_score = float(s_obj.score(mate_score=10000) or 0)
        cpl = max(0.0, best_score_cp - m_score)
        candidate_cpls[m_uci] = round(cpl, 1)

    sound_moves = [m for m, c in candidate_cpls.items() if c <= 25.0]
    sound_alternatives = [m for m in sound_moves if m != best_move_uci]

    return best_move_uci, best_score_cp, candidate_cpls, sound_moves, sound_alternatives


def build_track_a_familiar(
    evaluations_path: Path,
    sampled_positions_path: Path,
    test_games_path: Path,
    engine: chess.engine.SimpleEngine,
    sample_size: int = 40,
) -> List[TrackPosition]:
    """Track A: Held-out legal positions from unseen games and players."""
    logger.info("Building Track A: Familiar Generalization...")

    with open(test_games_path, "r", encoding="utf-8") as f:
        test_game_ids = set(json.load(f))

    pos_to_game: Dict[str, str] = {}
    if sampled_positions_path.exists():
        with open(sampled_positions_path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                pos_to_game[rec["position_id"]] = rec.get("game_id", "")

    positions: List[TrackPosition] = []

    with open(evaluations_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            rec = json.loads(line_str)
            p_id = rec.get("position_id", "")
            game_id = pos_to_game.get(p_id, "")

            # Must be from held-out test games
            if game_id not in test_game_ids:
                continue

            fen = rec.get("fen")
            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over():
                continue

            best_m, best_eval, cpls, sound_m, sound_a = evaluate_position_with_engine(
                engine=engine,
                board=board,
                depth=12,
                time_limit=0.1,
                multipv=5,
            )

            pos = TrackPosition(
                position_id=f"track_a_{len(positions):03d}_{p_id[:12]}",
                track_id="track_a",
                fen=fen,
                turn="white" if board.turn == chess.WHITE else "black",
                source_type=rec.get("source_type", "human_standard"),
                game_id=game_id,
                game_phase=rec.get("game_phase", "middlegame"),
                pawn_structure=rec.get("pawn_structure_archetype", "complex_flexible"),
                motif_family="distribution_control",
                compositional_motifs=["standard_distribution"],
                is_counterfactual=False,
                reference_best_uci=best_m,
                reference_best_eval_cp=best_eval,
                candidate_cpls=cpls,
                sound_moves=sound_m,
                sound_alternatives=sound_a,
                description="Held-out standard position from unseen game and players.",
            )
            positions.append(pos)
            if len(positions) >= sample_size:
                break

    logger.info(f"Built Track A with {len(positions)} positions.")
    return positions


def build_track_b_novel(
    curated_positions_path: Path,
    engine: chess.engine.SimpleEngine,
    sample_size: int = 40,
) -> List[TrackPosition]:
    """Track B: Uncommon piece arrangements, rare tactical motifs, or uncommon structural geometry."""
    logger.info("Building Track B: Novel Configurations...")

    rare_motifs = {
        "interference",
        "deflection",
        "attraction",
        "clearance",
        "xRayAttack",
        "quietMove",
        "zugzwang",
        "underPromotion",
        "trappedPiece",
    }

    rare_pawn_archetypes = {
        "closed_center_chain",
        "central_tension_dynamic",
        "endgame_pawn_skeleton",
    }

    positions: List[TrackPosition] = []

    with open(curated_positions_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            fen = rec.get("fen", "")
            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over():
                continue

            pz_meta = rec.get("puzzle_metadata") or {}
            themes = set(pz_meta.get("themes", []))
            pawn_arch = rec.get("pawn_structure_archetype", "")

            # Filter for rare motif or uncommon pawn structure
            matching_motifs = list(themes.intersection(rare_motifs))
            is_rare_struct = pawn_arch in rare_pawn_archetypes

            if not matching_motifs and not is_rare_struct:
                continue

            best_m, best_eval, cpls, sound_m, sound_a = evaluate_position_with_engine(
                engine=engine,
                board=board,
                depth=12,
                time_limit=0.1,
                multipv=5,
            )

            motif_label = matching_motifs[0] if matching_motifs else pawn_arch

            pos = TrackPosition(
                position_id=f"track_b_{len(positions):03d}_{rec.get('position_id', 'p')[:12]}",
                track_id="track_b",
                fen=fen,
                turn="white" if board.turn == chess.WHITE else "black",
                source_type=rec.get("source_type", "puzzle"),
                game_id=rec.get("game_id"),
                game_phase=rec.get("game_phase", "middlegame"),
                pawn_structure=pawn_arch,
                motif_family=motif_label,
                compositional_motifs=[motif_label],
                is_counterfactual=False,
                reference_best_uci=best_m,
                reference_best_eval_cp=best_eval,
                candidate_cpls=cpls,
                sound_moves=sound_m,
                sound_alternatives=sound_a,
                description=f"Novel configuration expressing motif: {motif_label}.",
            )
            positions.append(pos)
            if len(positions) >= sample_size:
                break

    logger.info(f"Built Track B with {len(positions)} positions.")
    return positions


def build_track_c_compositional(
    curated_positions_path: Path,
    engine: chess.engine.SimpleEngine,
    sample_size: int = 40,
) -> List[TrackPosition]:
    """Track C: Positions requiring interactions between >=2 distinct tactical/strategic principles."""
    logger.info("Building Track C: Compositional Generalization...")

    key_themes = [
        "discoveredAttack",
        "fork",
        "pin",
        "sacrifice",
        "kingsideAttack",
        "clearance",
        "deflection",
        "attraction",
        "skewer",
        "hangingPiece",
        "doubleCheck",
    ]

    positions: List[TrackPosition] = []

    with open(curated_positions_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            fen = rec.get("fen", "")
            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over():
                continue

            pz_meta = rec.get("puzzle_metadata") or {}
            themes = set(pz_meta.get("themes", []))

            # Must have at least 2 distinct key themes
            matched = [t for t in key_themes if t in themes]
            if len(matched) < 2:
                continue

            best_m, best_eval, cpls, sound_m, sound_a = evaluate_position_with_engine(
                engine=engine,
                board=board,
                depth=12,
                time_limit=0.1,
                multipv=5,
            )

            motif_label = f"{matched[0]}+{matched[1]}"

            pos = TrackPosition(
                position_id=f"track_c_{len(positions):03d}_{rec.get('position_id', 'p')[:12]}",
                track_id="track_c",
                fen=fen,
                turn="white" if board.turn == chess.WHITE else "black",
                source_type=rec.get("source_type", "puzzle"),
                game_id=rec.get("game_id"),
                game_phase=rec.get("game_phase", "middlegame"),
                pawn_structure=rec.get("pawn_structure_archetype", "complex_flexible"),
                motif_family=motif_label,
                compositional_motifs=matched[:3],
                is_counterfactual=False,
                reference_best_uci=best_m,
                reference_best_eval_cp=best_eval,
                candidate_cpls=cpls,
                sound_moves=sound_m,
                sound_alternatives=sound_a,
                description=f"Compositional position combining principles: {', '.join(matched[:2])}.",
            )
            positions.append(pos)
            if len(positions) >= sample_size:
                break

    logger.info(f"Built Track C with {len(positions)} positions.")
    return positions


def build_track_d_counterfactual(
    engine: chess.engine.SimpleEngine,
    num_pairs: int = 20,
) -> Tuple[List[TrackPosition], List[CounterfactualPairRecord]]:
    """Track D: Paired legal positions (P_base, P_counter) with minimal perturbation altering consequences."""
    logger.info("Building Track D: Counterfactual & Adversarial Positions...")

    candidate_specs = [
        # 1. Back-rank mate vs Luft
        (
            "pair_01_backrank_luft",
            "back_rank_mating_net",
            "3r2k1/5ppp/8/8/8/8/4QPPP/3R2K1 w - - 0 1",
            "3r2k1/5pp1/7p/8/8/8/4QPPP/3R2K1 w - - 0 1",
            "luft_creation",
            "Base: Rd8+ back-rank mate. Counter: h6 luft renders Rd8+ harmless, requiring Rxd8+ or trade.",
        ),
        # 2. Absolute pin vs Unpin
        (
            "pair_02_pin_unpin",
            "absolute_pin_exploitation",
            "r1bqk2r/pppp1ppp/2n5/1B2p3/4n3/2P2N2/PPP2PPP/R1BQK2R w KQkq - 0 6",
            "r2qk2r/pppbbppp/2n5/1B2p3/4n3/2P2N2/PPP2PPP/R1BQK2R w KQkq - 2 7",
            "unpinning_piece",
            "Base: c6 knight pinned to King; e4 can be captured. Counter: Bd7 unpins knight.",
        ),
        # 3. Greek gift sacrifice vs Guarded flight/landing
        (
            "pair_03_greek_gift",
            "greek_gift_sacrifice",
            "r1bq1rk1/ppp2ppp/2n1pn2/3p4/3P4/2NBPN2/PPP2PPP/R1BQK2R w KQ - 0 7",
            "r1b2rk1/ppp1qppp/2n1pn2/3p4/3P4/2NBPN2/PPP2PPP/R1BQK2R w KQ - 1 8",
            "defensive_queen_alignment",
            "Base: Attacking kingside alignment. Counter: Qe7 guards critical landing squares.",
        ),
        # 4. Knight fork vs In-between check
        (
            "pair_04_knight_fork_c7",
            "fork_royal",
            "r1bqkb1r/pppp1ppp/2n5/4N3/4n3/8/PPPP1PPP/RNBQKB1R w KQkq - 0 4",
            "r1bqk1nr/pppp1ppp/2n5/4N3/1b2n3/8/PPPP1PPP/RNBQKB1R w KQkq - 1 5",
            "intermediate_check",
            "Base: Fork and capture on e4. Counter: Bb4+ intermediate check nullifies initiative.",
        ),
        # 5. Overloaded queen defender
        (
            "pair_05_overloaded_queen",
            "overloaded_defender",
            "4r1k1/5ppp/3q4/8/3B4/8/1Q3PPP/4R1K1 w - - 0 1",
            "4r1k1/5ppp/3r4/8/3B4/8/1Q3PPP/3R2K1 w - - 0 1",
            "rook_file_shift",
            "Base: e-file battery forces rook deflection. Counter: Rook relocated to d1 changing file focus.",
        ),
        # 6. Deflection tactic
        (
            "pair_06_deflection",
            "deflection_tactic",
            "2r3k1/5ppp/8/8/8/1Q6/5PPP/2r3K1 w - - 0 1",
            "2r3k1/5pp1/7p/8/8/1Q6/5PPP/2r3K1 w - - 0 1",
            "luft_creation",
            "Base: 2r3k1 back-rank deflection check. Counter: Luft gives king escape.",
        ),
        # 7. Queen-bishop battery discovery
        (
            "pair_07_battery_mate",
            "battery_mating_threat",
            "r1b2rk1/pp3ppp/2n5/3q4/8/3B1N2/PP1Q1PPP/R4RK1 w - - 0 13",
            "r1b2rk1/pp3ppp/2n2n2/3q4/8/3B1N2/PP1Q1PPP/R4RK1 w - - 1 14",
            "knight_defensive_guard",
            "Base: Bxh7+ discovered attack on queen. Counter: Nf6 covers d5, preventing discovery.",
        ),
        # 8. Trapped piece safety
        (
            "pair_08_trapped_bishop",
            "trapped_piece",
            "r1bqk2r/ppppbppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5",
            "r1bqk2r/ppppbppp/2n5/4p3/4P3/2B2N2/PPPP1PPP/RN1QK2R w KQkq - 2 5",
            "diagonal_relocation",
            "Base: Bishop active on c4. Counter: Bishop on c3 guards central pawns differently.",
        ),
        # 9. Diagonal skewer
        (
            "pair_09_diagonal_skewer",
            "skewer_tactic",
            "4k3/8/8/8/8/8/4q3/4K2B w - - 0 1",
            "4k3/8/8/8/8/4P3/4q3/4K2B w - - 0 1",
            "interposition_shield",
            "Base: King and queen on open diagonal. Counter: e3 pawn interposition blocks skewer.",
        ),
        # 10. Discovered attack on queen
        (
            "pair_10_discovered_attack",
            "discovered_attack",
            "r1b1k2r/pppp1ppp/8/2b1N3/7q/8/PPPP1PPP/RNBQKB1R w KQkq - 1 6",
            "r1b1k2r/pppp1ppp/8/2b1N3/7q/5P2/PPPP2PP/RNBQKB1R w KQkq - 1 6",
            "f_pawn_shield",
            "Base: Queen infiltrates h4. Counter: f3 shields the diagonal.",
        ),
        # 11. Seventh rank invasion
        (
            "pair_11_seventh_rank",
            "seventh_rank_invasion",
            "6k1/5ppp/8/8/8/8/r4PPP/1R4K1 w - - 0 1",
            "6k1/5pp1/7p/8/8/8/r4PPP/1R4K1 w - - 0 1",
            "luft_creation",
            "Base: Rb8# back-rank mate. Counter: Rb8+ Kh7 king escapes.",
        ),
        # 12. f7 Vulnerability
        (
            "pair_12_f7_weakness",
            "f7_vulnerability",
            "r1bqk2r/pppp1ppp/2n5/2b1p3/2B1n3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 6",
            "r1bq1rk1/pppp1ppp/2n5/2b1p3/2B1n3/3P1N2/PPP2PPP/RNBQK2R w KQ - 1 7",
            "king_castling_evasion",
            "Base: King exposed on e8, Bxf7+ viable. Counter: King castled to g8, safe.",
        ),
        # 13. Double attack fork
        (
            "pair_13_double_attack",
            "double_attack",
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5",
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/4P3/3P1N2/PPP1BPPP/RNBQK2R w KQkq - 1 5",
            "passive_bishop_post",
            "Base: Active c4 bishop versus passive e2 bishop.",
        ),
        # 14. Rook lift attack
        (
            "pair_14_rook_lift",
            "rook_lift_kingside",
            "5rk1/5ppp/8/8/3R4/8/5PPP/6K1 w - - 0 1",
            "5rk1/5pp1/7p/8/3R4/8/5PPP/6K1 w - - 0 1",
            "luft_creation",
            "Base: Pure back-rank tension. Counter: Escape flight created.",
        ),
        # 15. Queen infiltration
        (
            "pair_15_queen_infiltration",
            "queen_infiltration",
            "4r1k1/5ppp/8/8/8/8/4QPPP/6K1 w - - 0 1",
            "4r1k1/5pp1/7p/8/8/8/4QPPP/6K1 w - - 0 1",
            "luft_creation",
            "Base: Qxe8# checkmate. Counter: Qxe8+ Kh7 queen trade.",
        ),
        # 16. Pawn promotion breakthrough
        (
            "pair_16_pawn_promotion",
            "pawn_breakthrough",
            "8/P7/8/8/8/2k5/8/2K5 w - - 0 1",
            "8/P7/8/8/8/2k5/8/1rK5 w - - 0 1",
            "in_between_check",
            "Base: a8=Q pushes directly. Counter: 1. Kxb1 required to resolve check.",
        ),
        # 17. Knight outpost
        (
            "pair_17_knight_outpost",
            "outpost_domination",
            "r2q1rk1/ppp2ppp/2n5/3p4/3Pn3/2P2N2/P1P2PPP/R1BQKB1R w KQ - 1 9",
            "r2q1rk1/ppp2ppp/2n5/3p4/3Pn3/2P1BN2/P1P2PPP/R2QKB1R w KQ - 1 9",
            "bishop_outpost_cover",
            "Base: Outpost unchallenged. Counter: Be3 adds defensive structure.",
        ),
        # 18. Hanging piece capture
        (
            "pair_18_hanging_piece",
            "hanging_piece_capture",
            "r1bqk2r/pppp1ppp/2n5/4p3/4n3/2PP1N2/P1P2PPP/R1BQKB1R w KQkq - 0 6",
            "r1bqk2r/pppp1ppp/2n5/4p3/4n3/2PP1N2/P1P1BPPP/R1BQK2R w KQkq - 0 6",
            "bishop_development",
            "Base: dxe4 wins knight. Counter: Different tactical balance.",
        ),
        # 19. Back rank trap
        (
            "pair_19_backrank_rook",
            "back_rank_tactical_exploit",
            "1r4k1/5ppp/8/8/8/8/1R3PPP/6K1 w - - 0 1",
            "1r4k1/5pp1/7p/8/8/8/1R3PPP/6K1 w - - 0 1",
            "luft_creation",
            "Base: Rxb8# back-rank mate. Counter: Rxb8+ Kh7 rook trade without mate.",
        ),
        # 20. Discovered check dynamics
        (
            "pair_20_discovered_check",
            "discovered_check",
            "r3k2r/pppq1ppp/2n1b3/3N4/8/8/PPP2PPP/R2QKB1R w KQkq - 1 11",
            "r3k2r/pppq1ppp/2n1b3/3N4/3B4/8/PPP2PPP/R2QK2R w KQkq - 1 11",
            "bishop_active_presence",
            "Base: Central knight pressure. Counter: Bd4 bishop battery alters discovery.",
        ),
    ]

    positions: List[TrackPosition] = []
    pairs: List[CounterfactualPairRecord] = []

    for pid, motif, b_fen, c_fen, pert_type, desc in candidate_specs[:num_pairs]:
        board_base = chess.Board(b_fen)
        board_counter = chess.Board(c_fen)

        best_b, eval_b, cpls_b, sound_b, alts_b = evaluate_position_with_engine(
            engine, board_base, depth=12, time_limit=0.1, multipv=5
        )
        best_c, eval_c, cpls_c, sound_c, alts_c = evaluate_position_with_engine(
            engine, board_counter, depth=12, time_limit=0.1, multipv=5
        )

        # Compute CPL of best_b in counter position
        if chess.Move.from_uci(best_b) in board_counter.legal_moves:
            b_copy = board_counter.copy()
            b_copy.push_uci(best_b)
            info_sub = engine.analyse(b_copy, chess.engine.Limit(depth=12, time=0.1))
            score_after = -info_sub["score"].white().score(mate_score=10000) if board_counter.turn == chess.WHITE else -info_sub["score"].black().score(mate_score=10000)
            cpl_b_in_c = max(0.0, float(eval_c - score_after))
        else:
            cpl_b_in_c = 999.0

        pos_id_base = f"track_d_{len(positions):03d}_{pid}_base"
        pos_id_counter = f"track_d_{len(positions)+1:03d}_{pid}_counter"

        pos_base = TrackPosition(
            position_id=pos_id_base,
            track_id="track_d",
            fen=b_fen,
            turn="white" if board_base.turn == chess.WHITE else "black",
            source_type="counterfactual_paired",
            motif_family=motif,
            compositional_motifs=[motif, "base_variant"],
            is_counterfactual=True,
            pair_id=pid,
            pair_role="base",
            reference_best_uci=best_b,
            reference_best_eval_cp=eval_b,
            candidate_cpls=cpls_b,
            sound_moves=sound_b,
            sound_alternatives=alts_b,
            refutation_moves=[],
            description=f"Base position of pair {pid}: {desc}",
        )

        # In counterfactual, if best_b is refuted, record it in refutation_moves
        refutations = [best_b] if cpl_b_in_c > 50.0 else []

        pos_counter = TrackPosition(
            position_id=pos_id_counter,
            track_id="track_d",
            fen=c_fen,
            turn="white" if board_counter.turn == chess.WHITE else "black",
            source_type="counterfactual_paired",
            motif_family=motif,
            compositional_motifs=[motif, "counterfactual_variant"],
            is_counterfactual=True,
            pair_id=pid,
            pair_role="counterfactual",
            reference_best_uci=best_c,
            reference_best_eval_cp=eval_c,
            candidate_cpls=cpls_c,
            sound_moves=sound_c,
            sound_alternatives=alts_c,
            refutation_moves=refutations,
            description=f"Counterfactual position of pair {pid}: {desc}",
        )

        positions.append(pos_base)
        positions.append(pos_counter)

        pair_rec = CounterfactualPairRecord(
            pair_id=pid,
            motif=motif,
            base_position_id=pos_id_base,
            counter_position_id=pos_id_counter,
            base_fen=b_fen,
            counter_fen=c_fen,
            base_best_move=best_b,
            counter_best_move=best_c,
            base_eval_cp=eval_b,
            counter_eval_cp=eval_c,
            base_move_cpl_in_counter=round(cpl_b_in_c, 1),
            perturbation_type=pert_type,
            description=desc,
        )
        pairs.append(pair_rec)

    logger.info(f"Built Track D with {len(positions)} positions ({len(pairs)} pairs).")
    return positions, pairs


def build_full_benchmark_suite(
    evaluations_path: Path,
    sampled_positions_path: Path,
    test_games_path: Path,
    curated_positions_path: Path,
    stockfish_path: Path,
    track_size_each: int = 40,
) -> Dict[str, Any]:
    """Assembles all four evaluation tracks into a unified benchmark suite."""
    logger.info("Initializing Stockfish for offline benchmark reference grading...")
    sf_engine = chess.engine.SimpleEngine.popen_uci(str(stockfish_path))

    track_a = build_track_a_familiar(
        evaluations_path=evaluations_path,
        sampled_positions_path=sampled_positions_path,
        test_games_path=test_games_path,
        engine=sf_engine,
        sample_size=track_size_each,
    )

    track_b = build_track_b_novel(
        curated_positions_path=curated_positions_path,
        engine=sf_engine,
        sample_size=track_size_each,
    )

    track_c = build_track_c_compositional(
        curated_positions_path=curated_positions_path,
        engine=sf_engine,
        sample_size=track_size_each,
    )

    track_d, pairs = build_track_d_counterfactual(
        engine=sf_engine,
        num_pairs=track_size_each // 2,
    )

    sf_engine.quit()

    all_positions = track_a + track_b + track_c + track_d
    logger.info(
        f"Successfully assembled Experiment 012 benchmark suite: "
        f"{len(all_positions)} total positions (A: {len(track_a)}, B: {len(track_b)}, "
        f"C: {len(track_c)}, D: {len(track_d)} across {len(pairs)} pairs)."
    )

    return {
        "track_a": track_a,
        "track_b": track_b,
        "track_c": track_c,
        "track_d": track_d,
        "counterfactual_pairs": pairs,
        "all_positions": all_positions,
    }
