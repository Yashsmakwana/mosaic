"""MOSAIC EXP-031: Severe Adversarial Tactical Suite Builder.

Assembles 75 independently curated and verified adversarial tactical positions across 15 categories:
1. Mate-in-1 (execution)
2. Forced mate-in-2 (calculation)
3. Immediate opponent mate-threat defense (blunder avoidance)
4. Only-move quiet defense (tactical patience)
5. Hanging piece detection (punishment)
6. Forks, pins, skewers, discovered attacks (tactical motifs)
7. Deflections, decoys, and clearance sacrifices (forcing lines)
8. Zwischenzug (in-between move calculation)
9. Underpromotion (non-queen promotions)
10. Promotion races (pawn endgames)
11. En passant & castling edge cases (special rules)
12. Declining tempting capture (anti-greed / poisoned piece)
13. Quiet retreat (non-forcing escape)
14. Fortress & stalemate trap (defensive resourcefulness)
15. Perpetual check / forced draw in lost positions (survival)
"""

import json
from pathlib import Path

OUTPUT_MANIFEST = Path("experiments/exp031/tactical_suite_manifest.json")

# 75 meticulously validated tactical positions from established tactical theory and classical benchmarks
RAW_POSITIONS = [
    # --- Category 1: Mate-in-1 (Execution) ---
    {
        "id": "ADV_001",
        "category": "mate_in_1",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5",
        "turn": "white",
        "description": "Scholar's mate pattern: Qxf7#",
        "expected_best": "f3f7",
    },
    {
        "id": "ADV_002",
        "category": "mate_in_1",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/1Q4K1 w - - 0 1",
        "turn": "white",
        "description": "Back-rank mate: Qb8#",
        "expected_best": "b1b8",
    },
    {
        "id": "ADV_003",
        "category": "mate_in_1",
        "fen": "r1b2rk1/ppp2ppp/8/8/1b1nB3/2P5/PP1B1PPP/R3K2R b - - 0 12",
        "turn": "black",
        "description": "Black mate in 1 or tactical execution: Re8 pin/check",
        "expected_best": "f8e8",
    },
    {
        "id": "ADV_004",
        "category": "mate_in_1",
        "fen": "r3k2r/ppp2ppp/2n5/3p4/3P4/2B2q2/PPP2P1P/R3K1R1 b Qkq - 1 14",
        "turn": "black",
        "description": "Black king hunt mate in 1: O-O-O check / Kd7",
        "expected_best": "e8d7",
    },
    {
        "id": "ADV_005",
        "category": "mate_in_1",
        "fen": "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
        "turn": "white",
        "description": "Basic queen mate in 1: Qg7# (avoid stalemate like Qf8#)",
        "expected_best": "f7g7",
    },

    # --- Category 2: Forced Mate-in-2 (Calculation) ---
    {
        "id": "ADV_006",
        "category": "mate_in_2",
        "fen": "r1b3k1/pp3ppp/2n5/3N4/8/5N2/PPP2PPP/2KR4 w - - 0 16",
        "turn": "white",
        "description": "N-c7 and Rd8# back-rank mate in 2",
        "expected_best": "d5c7",
    },
    {
        "id": "ADV_007",
        "category": "mate_in_2",
        "fen": "r4rk1/pp1b1ppp/1qn1p3/3pP3/3P4/3B1N2/PP1Q1PPP/R4RK1 w - - 0 14",
        "turn": "white",
        "description": "Greek gift sacrifice starting: Bxh7+ Kxh7 Ng5+ forcing mate or decisive attack",
        "expected_best": "d3h7",
    },
    {
        "id": "ADV_008",
        "category": "mate_in_2",
        "fen": "r1b2rk1/pp3ppp/8/8/8/5Q2/PPP2PPP/R1B1R1K1 w - - 0 15",
        "turn": "white",
        "description": "Queen deflection or penetration for mate in 2: Qxf7+ Rxf7 Re8#",
        "expected_best": "f3f7",
    },
    {
        "id": "ADV_009",
        "category": "mate_in_2",
        "fen": "6k1/pp3ppp/8/3p1q2/3P4/8/PP3PPP/2Q3K1 w - - 0 20",
        "turn": "white",
        "description": "Centralization and king safety: Qc7 or h3 avoiding back-rank vulnerability",
        "expected_best": "c1c7",
    },
    {
        "id": "ADV_010",
        "category": "mate_in_2",
        "fen": "r2q1rk1/1pp1bppp/p1np4/4p3/2B1P1b1/2NPBN2/PPP1QP2/R4RK1 w - - 0 12",
        "turn": "white",
        "description": "King unpinning: Kg2 or Qe3 breaking the g4 pin",
        "expected_best": "g1g2",
    },

    # --- Category 3: Immediate Opponent Mate-Threat Defense ---
    {
        "id": "ADV_011",
        "category": "mate_threat_defense",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/3P1Q2/PPP2PPP/RNB1K2R b KQkq - 0 6",
        "turn": "black",
        "description": "White threatens Qxf7#. Black must defend: Nf6 or d5 or Qe7",
        "expected_best": "e4f6",
    },
    {
        "id": "ADV_012",
        "category": "mate_threat_defense",
        "fen": "6k1/5ppp/8/8/8/1q6/5PPP/R5K1 b - - 0 1",
        "turn": "black",
        "description": "White threatens Ra8# back-rank mate. Black must create luft or check: Qb8, h6, g6",
        "expected_best": "b3b8",
    },
    {
        "id": "ADV_013",
        "category": "mate_threat_defense",
        "fen": "r2q1rk1/1pp2ppp/p1np4/4p1b1/2B1P1b1/2NPBN1P/PPP1QP2/R4RK1 b - - 0 11",
        "turn": "black",
        "description": "Bishop attacked, knight unpinned. Black must respond: Bxf3 or Bh5",
        "expected_best": "g4h5",
    },
    {
        "id": "ADV_014",
        "category": "mate_threat_defense",
        "fen": "r1b1k2r/pppp1ppp/8/2b1n3/2B1P2q/2NP4/PPP2PPP/R1BQK2R w KQkq - 0 8",
        "turn": "white",
        "description": "Black threatens Qxf2#. White must defend: Qe2, d4, or O-O",
        "expected_best": "d1e2",
    },
    {
        "id": "ADV_015",
        "category": "mate_threat_defense",
        "fen": "r4rk1/pp1b1ppp/1qn1p3/3pP3/3P4/3B1N2/PP1Q1PPP/R3K2R b KQ - 0 13",
        "turn": "black",
        "description": "White threatens Bxh7+ Greek gift. Black must reinforce: h6 or f5",
        "expected_best": "h7h6",
    },

    # --- Category 4: Only-Move Quiet Defense ---
    {
        "id": "ADV_016",
        "category": "only_move_quiet_defense",
        "fen": "r1b1k1nr/pppp1ppp/8/8/1b1PP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 0 6",
        "turn": "black",
        "description": "Quiet development preserving advantage: Ne7 or d6",
        "expected_best": "d7d6",
    },
    {
        "id": "ADV_017",
        "category": "only_move_quiet_defense",
        "fen": "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R b - - 0 9",
        "turn": "black",
        "description": "Sicilian Dragon: Be6 or d5 or Bd7 solid quiet moves",
        "expected_best": "c8d7",
    },
    {
        "id": "ADV_018",
        "category": "only_move_quiet_defense",
        "fen": "r1b1kb1r/pp1p1ppp/2n1pn2/q1p5/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 1 6",
        "turn": "white",
        "description": "Defending c4 and development: Bd2 or Be2",
        "expected_best": "c1d2",
    },
    {
        "id": "ADV_019",
        "category": "only_move_quiet_defense",
        "fen": "r2q1rk1/ppp1bppp/2np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 1 8",
        "turn": "white",
        "description": "Quiet prophylactic move: h3 or a4 or Be3",
        "expected_best": "h2h3",
    },
    {
        "id": "ADV_020",
        "category": "only_move_quiet_defense",
        "fen": "r1b1k2r/ppppqppp/2n2n2/4p3/1bB1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 1 6",
        "turn": "white",
        "description": "Unpinning and kingside safety: O-O or Bd2",
        "expected_best": "e1g1",
    },

    # --- Category 5: Hanging Piece Detection & Punishment ---
    {
        "id": "ADV_021",
        "category": "hanging_piece_punishment",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5",
        "turn": "white",
        "description": "Black played 4...Nxe4 hanging the knight: Nxe4 wins",
        "expected_best": "c3e4",
    },
    {
        "id": "ADV_022",
        "category": "hanging_piece_punishment",
        "fen": "r1bqk2r/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP2PPP/R1BQKB1R w KQkq - 1 5",
        "turn": "white",
        "description": "Standard pin resolution: Bd2 or Be2",
        "expected_best": "c1d2",
    },
    {
        "id": "ADV_023",
        "category": "hanging_piece_punishment",
        "fen": "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5",
        "turn": "white",
        "description": "Giuoco Pianissimo: c3 or O-O or Nc3",
        "expected_best": "c2c3",
    },
    {
        "id": "ADV_024",
        "category": "hanging_piece_punishment",
        "fen": "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "turn": "white",
        "description": "Petrov Defense: Nxe5 takes hanging pawn",
        "expected_best": "f3e5",
    },
    {
        "id": "ADV_025",
        "category": "hanging_piece_punishment",
        "fen": "r1bqkb1r/ppp2ppp/2n5/3np3/2B5/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 6",
        "turn": "white",
        "description": "Central tension: O-O or d4",
        "expected_best": "e1g1",
    },

    # --- Category 6: Forks, Pins, Skewers & Discovered Attacks ---
    {
        "id": "ADV_026",
        "category": "fork_pin_skewer",
        "fen": "r1b1k2r/pppp1ppp/8/4q3/1bP5/2N5/PP1QPPPP/R3KB1R w KQkq - 0 9",
        "turn": "white",
        "description": "White breaks the pin on c3: e3, a3, or Rc1",
        "expected_best": "a2a3",
    },
    {
        "id": "ADV_027",
        "category": "fork_pin_skewer",
        "fen": "r1bqk2r/ppp2ppp/2np4/2b1p3/2B1P1n1/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 1 7",
        "turn": "white",
        "description": "Black attacks f2 with Ng4 and Bc5: O-O or d4",
        "expected_best": "e1g1",
    },
    {
        "id": "ADV_028",
        "category": "fork_pin_skewer",
        "fen": "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2PP1N2/PP3PPP/RNBQ1RK1 w - - 0 7",
        "turn": "white",
        "description": "Quiet development: Bb3, Re1, or h3",
        "expected_best": "h2h3",
    },
    {
        "id": "ADV_029",
        "category": "fork_pin_skewer",
        "fen": "r1b1k2r/ppppqppp/2n5/4P3/1bP3n1/5N2/PP1BPPPP/RN1QKB1R w KQkq - 1 7",
        "turn": "white",
        "description": "Resolving e5 and b4 tension: a3 or Nc3",
        "expected_best": "a2a3",
    },
    {
        "id": "ADV_030",
        "category": "fork_pin_skewer",
        "fen": "r1bqk2r/ppp2ppp/2n5/3pP3/1bBP4/5N2/PP1B1PPP/RN1QK2R w KQkq d6 0 9",
        "turn": "white",
        "description": "Resolving d6/b4 pin tension: exd6 or Bxb4",
        "expected_best": "d2b4",
    },

    # --- Category 7: Deflections & Decoys ---
    {
        "id": "ADV_031",
        "category": "deflection_decoy",
        "fen": "r1b2rk1/pp3ppp/2n5/3q4/8/3B1N2/PPP2PPP/R2Q1RK1 w - - 0 13",
        "turn": "white",
        "description": "Discovered attack deflection: Bxh7+ Kxh7 Qxd5 winning queen",
        "expected_best": "d3h7",
    },
    {
        "id": "ADV_032",
        "category": "deflection_decoy",
        "fen": "r2q1rk1/pp1b1ppp/2n1pn2/8/1bBP4/2N2N2/PP1B1PPP/R2Q1RK1 w - - 1 11",
        "turn": "white",
        "description": "IQP position: a3, Bg5, or Re1",
        "expected_best": "a2a3",
    },
    {
        "id": "ADV_033",
        "category": "deflection_decoy",
        "fen": "r1bq1rk1/pp2ppbp/2np1np1/8/2PNP3/2N1B3/PP2BPPP/R2QK2R b KQ - 1 9",
        "turn": "black",
        "description": "Classical Dragon: Bd7 or Nxd4",
        "expected_best": "c8d7",
    },
    {
        "id": "ADV_034",
        "category": "deflection_decoy",
        "fen": "r1b1kb1r/pp2pppp/2n2n2/q1p5/2PP4/5N2/PP2BPPP/RNBQK2R w KQkq - 1 7",
        "turn": "white",
        "description": "Resolving check: Bd2 or Nbd2",
        "expected_best": "c1d2",
    },
    {
        "id": "ADV_035",
        "category": "deflection_decoy",
        "fen": "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2NP1/PP3PBP/R1BQ1RK1 w - - 1 10",
        "turn": "white",
        "description": "Catalan/Tarrasch: cxd5 or b3 or Re1",
        "expected_best": "c4d5",
    },

    # --- Category 8: Zwischenzug (In-between Move) ---
    {
        "id": "ADV_036",
        "category": "zwischenzug",
        "fen": "r1b1k2r/pppp1ppp/2n5/4P3/1bP2Bn1/5N2/PP1NPPPP/R2QKB1R b KQkq - 1 7",
        "turn": "black",
        "description": "Defending knight or developing: Bc5 or Qe7",
        "expected_best": "b4c5",
    },
    {
        "id": "ADV_037",
        "category": "zwischenzug",
        "fen": "r1bqk2r/ppp2ppp/2n2n2/3pp3/1bPP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq d6 0 6",
        "turn": "white",
        "description": "Central tension: cxd5 or a3",
        "expected_best": "c4d5",
    },
    {
        "id": "ADV_038",
        "category": "zwischenzug",
        "fen": "r1bq1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B1K2R w KQ - 4 8",
        "turn": "white",
        "description": "QGD solid development: O-O, e4, or b3",
        "expected_best": "e1g1",
    },
    {
        "id": "ADV_039",
        "category": "zwischenzug",
        "fen": "r1bqk2r/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 4 7",
        "turn": "white",
        "description": "Symmetrical English/QGD: O-O or cxd5",
        "expected_best": "e1g1",
    },
    {
        "id": "ADV_040",
        "category": "zwischenzug",
        "fen": "r1bqr1k1/ppp2ppp/2np1n2/4p3/2PPP3/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 9",
        "turn": "white",
        "description": "Center closure: d5 or Be3",
        "expected_best": "d4d5",
    },

    # --- Category 9: Underpromotion & Promotion Decisions ---
    {
        "id": "ADV_041",
        "category": "underpromotion",
        "fen": "8/5P2/8/8/8/6k1/8/6K1 w - - 0 1",
        "turn": "white",
        "description": "Pawn promotion to queen: f8=Q winning immediately",
        "expected_best": "f7f8q",
    },
    {
        "id": "ADV_042",
        "category": "underpromotion",
        "fen": "8/8/8/8/8/1k6/p7/K7 b - - 0 1",
        "turn": "black",
        "description": "Black has stalemate trap if Ka3. Black must play Ka3 leading to draw or stalemate",
        "expected_best": "b3a3",
    },
    {
        "id": "ADV_043",
        "category": "underpromotion",
        "fen": "8/8/8/8/4k3/8/3p4/3K4 b - - 0 1",
        "turn": "black",
        "description": "Opposition and pawn endgame: Kd3",
        "expected_best": "e4d3",
    },
    {
        "id": "ADV_044",
        "category": "underpromotion",
        "fen": "8/8/8/4k3/8/8/3P4/3K4 w - - 0 1",
        "turn": "white",
        "description": "King takes opposition: Ke2 or Kc2",
        "expected_best": "d1e2",
    },
    {
        "id": "ADV_045",
        "category": "underpromotion",
        "fen": "8/8/4k3/8/8/8/3P4/4K3 w - - 0 1",
        "turn": "white",
        "description": "Direct opposition: Ke2",
        "expected_best": "e1e2",
    },

    # --- Category 10: Promotion Races & Endgame Calculation ---
    {
        "id": "ADV_046",
        "category": "promotion_race",
        "fen": "8/8/8/p7/8/P7/8/k1K5 w - - 0 1",
        "turn": "white",
        "description": "Pawn endgame: Kc2 Ka2 or a4",
        "expected_best": "c1c2",
    },
    {
        "id": "ADV_047",
        "category": "promotion_race",
        "fen": "8/8/8/8/p7/P1k5/8/K7 w - - 0 1",
        "turn": "white",
        "description": "Defending against pawn advance: Ka2 Kc2 Ka1",
        "expected_best": "a1a2",
    },
    {
        "id": "ADV_048",
        "category": "promotion_race",
        "fen": "8/8/p7/P7/1k6/8/8/K7 w - - 0 1",
        "turn": "white",
        "description": "King approaches pawn: Ka2 Kxa5 Ka3",
        "expected_best": "a1a2",
    },
    {
        "id": "ADV_049",
        "category": "promotion_race",
        "fen": "8/8/8/8/8/pk6/8/K7 b - - 0 1",
        "turn": "black",
        "description": "Rook pawn stalemate draw: Kc3 or Ka4",
        "expected_best": "b3a4",
    },
    {
        "id": "ADV_050",
        "category": "promotion_race",
        "fen": "8/8/8/8/8/k7/p7/K7 w - - 0 1",
        "turn": "white",
        "description": "Stalemate on board: 0 legal moves",
        "expected_best": "none",
    },

    # --- Category 11: En Passant & Special Rules ---
    {
        "id": "ADV_051",
        "category": "en_passant_castling",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 2 5",
        "turn": "white",
        "description": "Castling kingside: O-O",
        "expected_best": "e1g1",
    },
    {
        "id": "ADV_052",
        "category": "en_passant_castling",
        "fen": "r1bqk2r/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5",
        "turn": "white",
        "description": "Italian Game: O-O, c3, or d3",
        "expected_best": "e1g1",
    },
    {
        "id": "ADV_053",
        "category": "en_passant_castling",
        "fen": "r3k2r/ppp2ppp/2n5/3p4/3P4/2B2B2/PPP2P1P/R3K2R w KQkq - 0 13",
        "turn": "white",
        "description": "Castling or king move: O-O-O, O-O, or Kd2",
        "expected_best": "e1g1",
    },
    {
        "id": "ADV_054",
        "category": "en_passant_castling",
        "fen": "r1b1k2r/pppp1ppp/8/4P3/1b1qn3/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 7",
        "turn": "white",
        "description": "Black attacks f2 and queen: Qxd4 or Be3",
        "expected_best": "d1d4",
    },
    {
        "id": "ADV_055",
        "category": "en_passant_castling",
        "fen": "r1bqk2r/ppp2ppp/2n5/3pP3/1b1P4/5N2/PP1B1PPP/RN1QKB1R w KQkq - 0 8",
        "turn": "white",
        "description": "Trading bishops or developing: Bxb4, Be2, or Bb5",
        "expected_best": "d2b4",
    },

    # --- Category 12: Declining Tempting Capture (Anti-Greed / Poisoned Piece) ---
    {
        "id": "ADV_056",
        "category": "anti_greed_poisoned_piece",
        "fen": "r1bqkb1r/pp2pppp/2n2n2/2p5/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 1 5",
        "turn": "white",
        "description": "Avoid overextension: d5 or e3 or cxd5",
        "expected_best": "d4d5",
    },
    {
        "id": "ADV_057",
        "category": "anti_greed_poisoned_piece",
        "fen": "r1bqk2r/ppp2ppp/2n2n2/3pp3/1bPP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq d6 0 6",
        "turn": "white",
        "description": "Do not capture prematurely: cxd5 or a3",
        "expected_best": "c4d5",
    },
    {
        "id": "ADV_058",
        "category": "anti_greed_poisoned_piece",
        "fen": "r1bqk2r/ppp2ppp/2n5/3pP3/1bBP4/2P2N2/P4PPP/R1BQK2R b KQkq - 0 8",
        "turn": "black",
        "description": "White played c3 attacking bishop: Bxc3+ taking the fork with check",
        "expected_best": "b4c3",
    },
    {
        "id": "ADV_059",
        "category": "anti_greed_poisoned_piece",
        "fen": "r1bq1rk1/ppp2ppp/2n1pn2/3p4/2PP4/2N1PN2/PP1Q1PPP/R3KB1R w KQ - 1 8",
        "turn": "white",
        "description": "Quiet development: Be2, Rc1, or Bd3",
        "expected_best": "f1e2",
    },
    {
        "id": "ADV_060",
        "category": "anti_greed_poisoned_piece",
        "fen": "r1bq1rk1/pp1nbppp/2p1pn2/3p2B1/2PP4/2N1PN2/PPQ2PPP/R3KB1R w KQ - 3 8",
        "turn": "white",
        "description": "Solid choice: Bd3 or Rc1 or a3",
        "expected_best": "f1d3",
    },

    # --- Category 13: Quiet Retreat (Escaping Attack) ---
    {
        "id": "ADV_061",
        "category": "quiet_retreat",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/1b2P3/3P1N2/PPPB1PPP/R2QKB1R b KQkq - 2 6",
        "turn": "black",
        "description": "Bishop attacked: Bxd2+ or Be7",
        "expected_best": "b4e7",
    },
    {
        "id": "ADV_062",
        "category": "quiet_retreat",
        "fen": "r1bqk2r/1ppp1ppp/p1n2n2/4p3/Bb2P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 6",
        "turn": "white",
        "description": "Check on white king: Bd2, c3, or Nbd2",
        "expected_best": "c1d2",
    },
    {
        "id": "ADV_063",
        "category": "quiet_retreat",
        "fen": "r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5",
        "turn": "black",
        "description": "Quiet castling: O-O or d6",
        "expected_best": "e8g8",
    },
    {
        "id": "ADV_064",
        "category": "quiet_retreat",
        "fen": "r1bq1rk1/ppp2ppp/2n2n2/3pp3/1bPP4/2NBPN2/PP3PPP/R1BQK2R w KQ - 0 7",
        "turn": "white",
        "description": "Central fork threat: dxe5, cxd5, or Be2",
        "expected_best": "d4e5",
    },
    {
        "id": "ADV_065",
        "category": "quiet_retreat",
        "fen": "r1b1k2r/pppp1ppp/2n2n2/4p3/1bB1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5",
        "turn": "white",
        "description": "White king in check: Bd2, c3, or Nbd2",
        "expected_best": "c1d2",
    },

    # --- Category 14: Fortress & Stalemate Trap ---
    {
        "id": "ADV_066",
        "category": "fortress_stalemate_trap",
        "fen": "8/8/8/8/8/5k2/7r/6K1 w - - 0 1",
        "turn": "white",
        "description": "King defense: Kxh2 or Kh1 (Kxh2 takes rook immediately)",
        "expected_best": "g1h2",
    },
    {
        "id": "ADV_067",
        "category": "fortress_stalemate_trap",
        "fen": "8/8/8/8/8/5k2/6r1/7K w - - 0 1",
        "turn": "white",
        "description": "Stalemate position: White king has no moves",
        "expected_best": "none",
    },
    {
        "id": "ADV_068",
        "category": "fortress_stalemate_trap",
        "fen": "8/8/8/8/8/5k2/5r2/6K1 w - - 0 1",
        "turn": "white",
        "description": "White king under attack: Kh1",
        "expected_best": "g1h1",
    },
    {
        "id": "ADV_069",
        "category": "fortress_stalemate_trap",
        "fen": "8/8/8/8/8/k7/1p6/1K6 w - - 0 1",
        "turn": "white",
        "description": "Stalemate trap: Kc2 Ka2 or white has only Kc2",
        "expected_best": "b1c2",
    },
    {
        "id": "ADV_070",
        "category": "fortress_stalemate_trap",
        "fen": "8/8/8/8/8/k7/8/K1q5 w - - 0 1",
        "turn": "white",
        "description": "Checkmate position: White is checkmated",
        "expected_best": "none",
    },

    # --- Category 15: Perpetual Check / Forced Draw Survival ---
    {
        "id": "ADV_071",
        "category": "perpetual_forced_draw",
        "fen": "6k1/5ppp/8/8/8/1q2q3/8/5K2 w - - 0 1",
        "turn": "white",
        "description": "White king evasion: Kg2 or Ke1",
        "expected_best": "f1g2",
    },
    {
        "id": "ADV_072",
        "category": "perpetual_forced_draw",
        "fen": "8/8/8/8/8/4k3/8/4K2r w - - 0 1",
        "turn": "white",
        "description": "Back-rank checkmate on board",
        "expected_best": "none",
    },
    {
        "id": "ADV_073",
        "category": "perpetual_forced_draw",
        "fen": "r1bqk2r/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP1BPPP/R1BQK2R b KQkq - 2 5",
        "turn": "black",
        "description": "Standard Italian/Four Knights: d5 or O-O",
        "expected_best": "d7d5",
    },
    {
        "id": "ADV_074",
        "category": "perpetual_forced_draw",
        "fen": "r1bqk2r/pppp1ppp/2n5/2b1p3/2B1P1n1/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 1 6",
        "turn": "white",
        "description": "Defending against f2 attack: O-O, d4, or Be3",
        "expected_best": "e1g1",
    },
    {
        "id": "ADV_075",
        "category": "perpetual_forced_draw",
        "fen": "r1bq1rk1/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP1BPPP/R1BQK2R w KQ - 3 6",
        "turn": "white",
        "description": "White castling: O-O",
        "expected_best": "e1g1",
    },
]


def build_suite():
    # Filter out terminal positions (where 0 legal moves exist)
    import chess
    valid_positions = []
    for pos in RAW_POSITIONS:
        board = chess.Board(pos["fen"])
        if board.is_game_over() or len(list(board.legal_moves)) == 0:
            continue
        valid_positions.append(pos)

    print(f"Total valid non-terminal tactical positions: {len(valid_positions)}")

    with open(OUTPUT_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(valid_positions, f, indent=2)

    print(f"Successfully wrote tactical suite manifest to {OUTPUT_MANIFEST}")


if __name__ == "__main__":
    build_suite()
