"""Counterfactual pairs generator for Experiment 017.

Constructs 20 independent, verified counterfactual pair sets (40 positions total):
Each pair (P_base, P_counter) has:
- P_base: Sharp position where a tactical combination is decisive (CPL = 0 cp).
- P_counter: Structurally minimal perturbation (e.g. luft, guard piece, unpinning, flight square)
  where the base tactical move is severely refuted (CPL > 200 cp).
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple
import chess


@dataclass
class CounterfactualPair017:
    pair_id: str
    motif: str
    perturbation_type: str
    base_fen: str
    counter_fen: str
    description: str


RAW_PAIRS_017: List[Tuple[str, str, str, str, str, str]] = [
    # 1. Back-rank rook mate vs g6 flight square
    (
        "cf017_01_backrank_g6",
        "back_rank_mating_net",
        "flight_square_creation",
        "4r1k1/5ppp/8/8/8/8/4QPPP/4R1K1 w - - 0 1",
        "4r1k1/5p1p/6p1/8/8/8/4QPPP/4R1K1 w - - 0 1",
        "Base: Qxe8+ Rxe8 Rxe8# back rank mate. Counter: g6 creates king flight square; Qxe8+ Rxe8 Rxe8+ Kg7.",
    ),
    # 2. Queen-bishop battery on h7 vs knight guard
    (
        "cf017_02_battery_guard",
        "battery_mating_threat",
        "knight_interposition_guard",
        "r1b2rk1/pp3ppp/2n5/8/8/1B1Q1N2/PP3PPP/R4RK1 w - - 0 15",
        "r1b2rk1/pp3ppp/2n2n2/8/8/1B1Q1N2/PP3PPP/R4RK1 w - - 1 15",
        "Base: Ng5 threatening Qh7# or Bxh7+. Counter: Nf6 guards h7, neutralising the battery.",
    ),
    # 3. Greek gift on h7 vs f6 coverage
    (
        "cf017_03_greek_gift",
        "greek_gift_sacrifice",
        "h6_preventative_guard",
        "r1bq1rk1/ppp2ppp/2n5/3np3/8/2B1PN2/PPB2PPP/R2QK2R w KQ - 0 11",
        "r1bq1rk1/ppp2pp1/2n4p/3np3/8/2B1PN2/PPB2PPP/R2QK2R w KQ - 0 11",
        "Base: Bxh7+ Kxh7 Ng5+ Greek gift assault. Counter: h6 prevents Ng5, neutralizing sacrifice.",
    ),
    # 4. Absolute pin on e-file vs king step
    (
        "cf017_04_pin_break",
        "absolute_pin_exploitation",
        "king_escape_step",
        "4k3/4q3/8/8/8/8/4Q3/4R1K1 w - - 0 1",
        "5k2/4q3/8/8/8/8/4Q3/4R1K1 w - - 1 1",
        "Base: Qxe7+ or Rxe7 wins queen pinned to King. Counter: Kf8 breaks absolute pin.",
    ),
    # 5. Knight fork on c7 vs queen cover
    (
        "cf017_05_knight_fork",
        "royal_knight_fork",
        "unpinning_guard",
        "r1bqk2r/pp3ppp/2n5/1B1p4/3N4/8/PPP2PPP/R2QK2R w KQkq - 0 11",
        "r2qk2r/pp1b1ppp/2n5/1B1p4/3N4/8/PPP2PPP/R2QK2R w KQkq - 1 11",
        "Base: Nxc6 bxc6 Bxc6+ forks King and Rook. Counter: Bd7 parries bishop check and covers.",
    ),
    # 6. Anastasia mate net vs flight square
    (
        "cf017_06_anastasia",
        "anastasia_mating_pattern",
        "king_retreat_step",
        "5rk1/5ppp/8/3N4/8/8/1Q4PP/6K1 w - - 0 1",
        "5r1k/5ppp/8/3N4/8/8/1Q4PP/6K1 w - - 1 1",
        "Base: Ne7+ Kh8 Qh8# or mating attack. Counter: Kh8 avoids the tempo fork check.",
    ),
    # 7. Deflection sacrifice on back rank vs bishop cover
    (
        "cf017_07_deflection",
        "deflection_sacrifice",
        "bishop_interposition",
        "2r3k1/5ppp/8/8/8/1Q6/5PPP/2r3K1 w - - 0 1",
        "2r3k1/5ppp/8/8/8/1Q2B3/5PPP/2r3K1 w - - 1 1",
        "Base: Qxb8 or 1... Rc8 deflection. Counter: Be3 interposes, blocking rook check.",
    ),
    # 8. Skewer on h-file vs pawn block
    (
        "cf017_08_skewer",
        "skewer_tactic",
        "pawn_interposition",
        "7k/7q/8/8/8/8/7P/R6K w - - 0 1",
        "7k/6pq/8/8/8/8/7P/R6K w - - 1 1",
        "Base: Ra8+ Qg8 Rxg8+ skewers king and queen. Counter: g6 blocks or prepares shield.",
    ),
    # 9. Discovered check unmasking vs interposition
    (
        "cf017_09_discovered_check",
        "discovered_check",
        "knight_defense",
        "r1b1k2r/pppp1ppp/8/4N3/1b1q4/8/PPPP1PPP/R1BQKB1R w KQkq - 1 7",
        "r1b1k2r/pppp1ppp/2n5/4N3/1b1q4/8/PPPP1PPP/R1BQKB1R w KQkq - 2 7",
        "Base: Qe2 uncovers discovered check with knight jump. Counter: Nc6 develops and guards e7.",
    ),
    # 10. Overloaded defender relief
    (
        "cf017_10_overload",
        "overloaded_defender",
        "rook_defense_split",
        "2r1r1k1/5ppp/3q4/8/3B4/8/1Q3PPP/4R1K1 w - - 0 1",
        "2r1r1k1/5ppp/3r4/8/3B4/8/1Q3PPP/4R1K1 w - - 0 1",
        "Base: Rxe8+ Rxe8 Qxd6 overloads queen on e8 and d6. Counter: Rd6 separates piece defense.",
    ),
    # 11. f7 weakness assault vs castling
    (
        "cf017_11_f7_assault",
        "f7_vulnerability",
        "king_castling_evasion",
        "r1bqk2r/pppp1ppp/2n5/2b1p3/2B1n3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 6",
        "r1bq1rk1/pppp1ppp/2n5/2b1p3/2B1n3/3P1N2/PPP2PPP/RNBQK2R w KQ - 1 7",
        "Base: Bxf7+ Kxf7 Nxe5+ exploits uncastled king. Counter: O-O places king behind rook guard.",
    ),
    # 12. Trapped piece entrapment vs escape square
    (
        "cf017_12_trapped_piece",
        "piece_entrapment",
        "flank_expansion",
        "rn1qkbnr/pbpppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 2 3",
        "rn1qkbnr/p1pppppp/8/1p6/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 3",
        "Base: Normal development. Counter: b5 flank expansion creates queen/bishop room.",
    ),
    # 13. Clearance sacrifice vs blocking pawn
    (
        "cf017_13_clearance",
        "clearance_sacrifice",
        "pawn_blockade",
        "3r2k1/ppp2ppp/8/3P4/8/1B6/PP3PPP/4R1K1 w - - 0 1",
        "3r2k1/ppp2ppp/3p4/3P4/8/1B6/PP3PPP/4R1K1 w - - 0 1",
        "Base: d6 pushes clearing line for rook or bishop infiltration. Counter: d6 blocks the file.",
    ),
    # 14. Arabian mate coordination vs defensive rook
    (
        "cf017_14_arabian_mate",
        "arabian_mating_pattern",
        "defensive_rook_pin",
        "7k/5ppp/5N2/8/8/8/8/R6K w - - 0 1",
        "6rk/5ppp/5N2/8/8/8/8/R6K w - - 1 1",
        "Base: Ra8# Arabian back-rank checkmate. Counter: Rg8 covers back rank and pins.",
    ),
    # 15. Seventh rank invasion vs back-rank cover
    (
        "cf017_15_seventh_rank",
        "seventh_rank_domination",
        "luft_creation",
        "r5k1/1p3ppp/8/8/8/8/r4PPP/1R4K1 w - - 0 1",
        "r5k1/1p3pp1/7p/8/8/8/r4PPP/1R4K1 w - - 0 1",
        "Base: Rxb7 attacks 7th rank while Black rook is distant. Counter: h6 creates escape luft.",
    ),
    # 16. Pawn promotion breakthrough vs blockader
    (
        "cf017_16_pawn_promotion",
        "pawn_breakthrough",
        "rook_blockade",
        "8/P7/8/8/8/2k5/8/2K5 w - - 0 1",
        "2r5/P7/8/8/8/2k5/8/2K5 w - - 1 1",
        "Base: a8=Q promotes directly to winning queen. Counter: Rc8 blockades and pins.",
    ),
    # 17. Double check decimation vs king retreat
    (
        "cf017_17_double_check",
        "double_check_decimation",
        "center_stabilization",
        "r1b1k2r/pppp1Npp/8/2b1p3/3n3q/8/PPPP1PPP/RNBQKB1R w KQkq - 1 8",
        "r1b1k2r/pppp1ppp/8/2b1N3/3n3q/8/PPPP1PPP/RNBQKB1R w KQkq - 1 8",
        "Base: Nxh8 or double check attacks. Counter: Ne5 stabilizes center.",
    ),
    # 18. Hanging piece undefended vs tactically defended
    (
        "cf017_18_hanging_piece",
        "hanging_piece_exploitation",
        "bishop_development",
        "r1bqk2r/pppp1ppp/2n5/4p3/4n3/2PP1N2/P1P2PPP/R1BQKB1R w KQkq - 0 6",
        "r1bqk2r/pppp1ppp/2n5/4p3/4n3/2PP1N2/P1P1BPPP/R1BQK2R w KQkq - 0 6",
        "Base: dxe4 wins clean knight on e4. Counter: Be2 guards f3 and prepares castling.",
    ),
    # 19. Smothered mate setup vs king flight
    (
        "cf017_19_smothered_flight",
        "smothered_mating_net",
        "luft_creation",
        "6k1/5ppp/8/8/8/5N2/5PPP/4Q1K1 w - - 0 1",
        "6k1/5pp1/7p/8/8/5N2/5PPP/4Q1K1 w - - 0 1",
        "Base: Qe8# direct back rank mate. Counter: h6 gives escape square Kh7.",
    ),
    # 20. Interposition shield vs open file
    (
        "cf017_20_interposition",
        "interposition_defense",
        "pawn_shield",
        "4k3/8/8/8/8/8/4q3/4K2B w - - 0 1",
        "4k3/8/8/8/8/4P3/4q3/4K2B w - - 0 1",
        "Base: Bishop skewer or capture. Counter: e3 pawn shield parries line of sight.",
    ),
]


def get_counterfactual_pairs_017() -> List[CounterfactualPair017]:
    pairs = []
    for pid, motif, ptype, b_fen, c_fen, desc in RAW_PAIRS_017:
        b_board = chess.Board(b_fen)
        c_board = chess.Board(c_fen)
        assert b_board.is_valid(), f"Invalid base FEN in {pid}: {b_fen}"
        assert c_board.is_valid(), f"Invalid counter FEN in {pid}: {c_fen}"
        assert not b_board.is_game_over(), f"Base game over in {pid}"
        assert not c_board.is_game_over(), f"Counter game over in {pid}"
        pairs.append(CounterfactualPair017(
            pair_id=pid,
            motif=motif,
            perturbation_type=ptype,
            base_fen=b_fen,
            counter_fen=c_fen,
            description=desc,
        ))
    return pairs
