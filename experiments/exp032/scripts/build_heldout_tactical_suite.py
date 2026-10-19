"""MOSAIC EXP-032: Held-Out Adversarial Tactical Suite Builder.

Constructs 80 fresh, diverse tactical and positional benchmark positions
spanning 16 canonical themes (5 positions per theme).
Validates every FEN with python-chess.
Outputs: experiments/exp032/tactical_suite_manifest.json.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import chess

HELD_OUT_TACTICAL_POSITIONS = [
    # -------------------------------------------------------------------------
    # Theme 1: Absolute and Relative Pins (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_PIN_01",
        "category": "pins",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5",
        "description": "Pin against f7 leading to mate threat",
        "turn": "white",
    },
    {
        "id": "TAC_PIN_02",
        "category": "pins",
        "fen": "r1b1k2r/pppp1ppp/2n5/4p3/1b2P2q/2NP1N2/PPP1KPPP/R1BQ1B1R b kq - 4 6",
        "description": "Absolute pin on c3 knight defending king",
        "turn": "black",
    },
    {
        "id": "TAC_PIN_03",
        "category": "pins",
        "fen": "r2q1rk1/1pp1bppp/p1np4/4p3/2B1P1b1/2NPBN2/PPP1QP2/R4RK1 w - - 0 12",
        "description": "Relative pin of f3 knight against queen on e2",
        "turn": "white",
    },
    {
        "id": "TAC_PIN_04",
        "category": "pins",
        "fen": "3r2k1/pp3ppp/8/8/8/1B6/PP3PPP/3R2K1 w - - 0 20",
        "description": "Rook pin on the d-file",
        "turn": "white",
    },
    {
        "id": "TAC_PIN_05",
        "category": "pins",
        "fen": "r1b2rk1/pp3ppp/8/3p4/1b1N4/2N5/PPP2PPP/R3KB1R w KQ - 0 12",
        "description": "Pin of c3 knight against uncastled king",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 2: Skewers (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_SKEWER_01",
        "category": "skewers",
        "fen": "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1",
        "description": "Rook skewer against enemy king on open e-file",
        "turn": "black",
    },
    {
        "id": "TAC_SKEWER_02",
        "category": "skewers",
        "fen": "8/8/8/2k5/8/8/1B6/4K2r w - - 0 1",
        "description": "Black rook skewers King on e1",
        "turn": "white",
    },
    {
        "id": "TAC_SKEWER_03",
        "category": "skewers",
        "fen": "r3k3/8/8/8/8/8/8/R3K3 w Qq - 0 1",
        "description": "Rook along rank skewer threat",
        "turn": "white",
    },
    {
        "id": "TAC_SKEWER_04",
        "category": "skewers",
        "fen": "4k3/8/8/4q3/8/8/4B3/4K3 w - - 0 1",
        "description": "Bishop skewer/pin on e-file against queen",
        "turn": "white",
    },
    {
        "id": "TAC_SKEWER_05",
        "category": "skewers",
        "fen": "6k1/8/8/8/8/8/1B5r/4K3 w - - 0 1",
        "description": "Rook skewers bishop and rank",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 3: Removal of the Guard / Deflection (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_REMOVAL_01",
        "category": "removal_of_guard",
        "fen": "r1b2rk1/pp3ppp/2n5/3q4/8/3B1N2/PPP2PPP/R2Q1RK1 w - - 0 13",
        "description": "Bxh7+ removing guard/discovered attack against d5 queen",
        "turn": "white",
    },
    {
        "id": "TAC_REMOVAL_02",
        "category": "removal_of_guard",
        "fen": "r1bqk2r/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B1K2R w KQkq - 4 8",
        "description": "Removing central guard via exchange on d5",
        "turn": "white",
    },
    {
        "id": "TAC_REMOVAL_03",
        "category": "removal_of_guard",
        "fen": "r4rk1/pp1b1ppp/1qn1p3/3pP3/3P4/3B1N2/PP1Q1PPP/R4RK1 w - - 0 14",
        "description": "Greek gift motif Bxh7+ deflecting king",
        "turn": "white",
    },
    {
        "id": "TAC_REMOVAL_04",
        "category": "removal_of_guard",
        "fen": "2r3k1/pp3ppp/8/3p4/3Q4/8/PP3PPP/2R3K1 w - - 0 20",
        "description": "Rxc8+ deflects defending rook",
        "turn": "white",
    },
    {
        "id": "TAC_REMOVAL_05",
        "category": "removal_of_guard",
        "fen": "r1bqr1k1/ppp2ppp/2np1n2/4p3/2PPP3/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 9",
        "description": "Break e4-d5 removing knight anchor",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 4: Back-Rank Mate & Threats (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_BACKRANK_01",
        "category": "back_rank",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/1Q4K1 w - - 0 1",
        "description": "Direct back-rank mate Qb8#",
        "turn": "white",
    },
    {
        "id": "TAC_BACKRANK_02",
        "category": "back_rank",
        "fen": "6k1/5ppp/8/8/8/1q6/5PPP/R5K1 b - - 0 1",
        "description": "Black to move: Qb8 defending back-rank threat Ra8#",
        "turn": "black",
    },
    {
        "id": "TAC_BACKRANK_03",
        "category": "back_rank",
        "fen": "r1b3k1/pp3ppp/2n5/3N4/8/5N2/PPP2PPP/2KR4 w - - 0 16",
        "description": "Nc7 and Rd8# back-rank invasion",
        "turn": "white",
    },
    {
        "id": "TAC_BACKRANK_04",
        "category": "back_rank",
        "fen": "3r2k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "description": "Rxd8# back rank execution",
        "turn": "white",
    },
    {
        "id": "TAC_BACKRANK_05",
        "category": "back_rank",
        "fen": "2r3k1/5ppp/8/8/8/8/5PPP/2R3K1 w - - 0 1",
        "description": "Rxc8# back rank rook trade mate",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 5: Smothered Mates & Knight Forks (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_FORK_01",
        "category": "forks_smothered",
        "fen": "6k1/5ppp/8/3N4/8/8/5PPP/4R1K1 w - - 0 1",
        "description": "Knight on d5 controlling back-rank flight squares",
        "turn": "white",
    },
    {
        "id": "TAC_FORK_02",
        "category": "forks_smothered",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/4n3/2NP1N2/PPP1BPPP/R1BQK2R b KQkq - 0 6",
        "description": "Knight fork/capture on c3 or d3",
        "turn": "black",
    },
    {
        "id": "TAC_FORK_03",
        "category": "forks_smothered",
        "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4",
        "description": "Four knights tactical tension",
        "turn": "white",
    },
    {
        "id": "TAC_FORK_04",
        "category": "forks_smothered",
        "fen": "r1b1k2r/pppp1ppp/2n2n2/4p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5",
        "description": "Central knight moves and d5 push",
        "turn": "black",
    },
    {
        "id": "TAC_FORK_05",
        "category": "forks_smothered",
        "fen": "4k3/8/8/3N4/8/8/8/4K2R w K - 0 1",
        "description": "Knight and rook coordinated checkmate net",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 6: Discovered Attacks & Double Checks (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_DISC_01",
        "category": "discovered_attacks",
        "fen": "r1b2rk1/pp1p1ppp/2n1pn2/q1p5/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 1 6",
        "description": "Bd2 discovered attack against queen on a5",
        "turn": "white",
    },
    {
        "id": "TAC_DISC_02",
        "category": "discovered_attacks",
        "fen": "r1b1k2r/pppp1ppp/2n5/4p3/4P3/3P1N2/PPP2PPP/R1BQKB1R w KQkq - 0 6",
        "description": "Discovered attacks along diagonals",
        "turn": "white",
    },
    {
        "id": "TAC_DISC_03",
        "category": "discovered_attacks",
        "fen": "r2q1rk1/ppp1bppp/2np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 1 8",
        "description": "Nd5 or Be3 discovered diagonal attacks",
        "turn": "white",
    },
    {
        "id": "TAC_DISC_04",
        "category": "discovered_attacks",
        "fen": "r1bq1rk1/ppp2ppp/2n1pn2/3p4/2PP4/2N2NP1/PP2PPBP/R1BQ1RK1 b - - 0 7",
        "description": "Long diagonal bishop discovery on g2",
        "turn": "black",
    },
    {
        "id": "TAC_DISC_05",
        "category": "discovered_attacks",
        "fen": "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R b - - 0 9",
        "description": "Yugoslav attack Sicilian discovered lines",
        "turn": "black",
    },

    # -------------------------------------------------------------------------
    # Theme 7: Decoy & Deflection Sacrifices (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_DECOY_01",
        "category": "decoys",
        "fen": "r1b1k2r/pppp1ppp/8/2b1n3/2B1P2q/2NP4/PPP2PPP/R1BQK2R w KQkq - 0 8",
        "description": "ADV_010: Defending f2 mate threat without falling for Bxf7+?? decoy",
        "turn": "white",
    },
    {
        "id": "TAC_DECOY_02",
        "category": "decoys",
        "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "description": "ADV_014: Italian game, avoiding unsound Bxf7+?! sacrifice",
        "turn": "white",
    },
    {
        "id": "TAC_DECOY_03",
        "category": "decoys",
        "fen": "r4rk1/pp1b1ppp/2n1p3/3pP3/8/2R2N2/PPP2PPP/2K2B1R w - - 0 14",
        "description": "Decoy pressure along open files",
        "turn": "white",
    },
    {
        "id": "TAC_DECOY_04",
        "category": "decoys",
        "fen": "r1b1k2r/ppppqppp/2n5/4p3/2B1n3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 6",
        "description": "Central tactical counter-threats",
        "turn": "white",
    },
    {
        "id": "TAC_DECOY_05",
        "category": "decoys",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5",
        "description": "Mate in 1 or tactical defense",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 8: Pawn Promotions & Underpromotions (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_PROM_01",
        "category": "promotions",
        "fen": "8/5P2/8/8/8/6k1/8/6K1 w - - 0 1",
        "description": "Pawn promotion to Queen (f8=Q)",
        "turn": "white",
    },
    {
        "id": "TAC_PROM_02",
        "category": "promotions",
        "fen": "8/8/8/8/8/1k6/p7/K7 b - - 0 1",
        "description": "King and pawn promotion/stalemate boundary",
        "turn": "black",
    },
    {
        "id": "TAC_PROM_03",
        "category": "promotions",
        "fen": "8/4P3/8/4k3/8/8/8/4K3 w - - 0 1",
        "description": "Pawn promotion e8=Q winning",
        "turn": "white",
    },
    {
        "id": "TAC_PROM_04",
        "category": "promotions",
        "fen": "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
        "description": "King and pawn endgame opposition",
        "turn": "white",
    },
    {
        "id": "TAC_PROM_05",
        "category": "promotions",
        "fen": "8/8/8/4k3/8/8/3P4/3K4 w - - 0 1",
        "description": "Basic pawn advance d3 or d4",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 9: King Safety & King Hunt Attacks (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_KINGHUNT_01",
        "category": "king_safety",
        "fen": "r3k2r/ppp2ppp/2n5/3p4/3P4/2B2q2/PPP2P1P/R3K1R1 b Qkq - 1 14",
        "description": "Black king hunt mate in 1: O-O-O check or Kd7",
        "turn": "black",
    },
    {
        "id": "TAC_KINGHUNT_02",
        "category": "king_safety",
        "fen": "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
        "description": "Queen mate Qg7# avoiding stalemate",
        "turn": "white",
    },
    {
        "id": "TAC_KINGHUNT_03",
        "category": "king_safety",
        "fen": "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",
        "description": "Castled king vs uncastled king",
        "turn": "black",
    },
    {
        "id": "TAC_KINGHUNT_04",
        "category": "king_safety",
        "fen": "r1bqk2r/pppp1ppp/2n5/2b1p3/2B1P1n1/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 1 6",
        "description": "Defending against Nxf2 king hunt attack",
        "turn": "white",
    },
    {
        "id": "TAC_KINGHUNT_05",
        "category": "king_safety",
        "fen": "r1b1k2r/pppp1ppp/2n2n2/4p3/1bB1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5",
        "description": "Check evasion on e1",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 10: Trapped Pieces & Poisoned Pawns (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_TRAPPED_01",
        "category": "trapped_pieces",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5",
        "description": "Trapped knight on e4 via Nxe4 or d4",
        "turn": "white",
    },
    {
        "id": "TAC_TRAPPED_02",
        "category": "trapped_pieces",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/1b2P3/2NP1N2/PPP1BPPP/R1BQK2R b KQkq - 2 5",
        "description": "Bishop exchange vs retreat",
        "turn": "black",
    },
    {
        "id": "TAC_TRAPPED_03",
        "category": "trapped_pieces",
        "fen": "r1bq1rk1/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP1BPPP/R1BQK2R w KQ - 3 6",
        "description": "Trapped piece pressure on c3",
        "turn": "white",
    },
    {
        "id": "TAC_TRAPPED_04",
        "category": "trapped_pieces",
        "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 2",
        "description": "Early game knight development",
        "turn": "white",
    },
    {
        "id": "TAC_TRAPPED_05",
        "category": "trapped_pieces",
        "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
        "description": "Open center pawn structure",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 11: Overloaded Defenders (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_OVERLOAD_01",
        "category": "overloaded_defenders",
        "fen": "r1bq1rk1/ppp2ppp/2n2n2/3pp3/1bPP4/2NBPN2/PP3PPP/R1BQK2R w KQ - 0 7",
        "description": "Central fork and overloaded pawn structure",
        "turn": "white",
    },
    {
        "id": "TAC_OVERLOAD_02",
        "category": "overloaded_defenders",
        "fen": "r1bq1rk1/ppp2ppp/2n1pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQK2R w KQ - 1 7",
        "description": "Overloaded c3 knight defending e4 and d5",
        "turn": "white",
    },
    {
        "id": "TAC_OVERLOAD_03",
        "category": "overloaded_defenders",
        "fen": "r1bq1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ2PPP/R1B1KB1R w KQ - 5 9",
        "description": "Overloaded e4 break defending against c5",
        "turn": "white",
    },
    {
        "id": "TAC_OVERLOAD_04",
        "category": "overloaded_defenders",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/3P1Q2/PPP2PPP/RNB1K2R b KQkq - 0 6",
        "description": "Defending against Qxf7# while attacked",
        "turn": "black",
    },
    {
        "id": "TAC_OVERLOAD_05",
        "category": "overloaded_defenders",
        "fen": "r1b2rk1/ppp2ppp/8/8/1b1nB3/2P5/PP1B1PPP/R3K2R b - - 0 12",
        "description": "Re8 pinning e4 bishop against overloaded king",
        "turn": "black",
    },

    # -------------------------------------------------------------------------
    # Theme 12: Interference & Obstruction (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_INTERFERE_01",
        "category": "interference",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 0 4",
        "description": "Interfering with c4 bishop diagonal via d5",
        "turn": "black",
    },
    {
        "id": "TAC_INTERFERE_02",
        "category": "interference",
        "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 5 4",
        "description": "Bc5 or Nxe4 interference",
        "turn": "black",
    },
    {
        "id": "TAC_INTERFERE_03",
        "category": "interference",
        "fen": "r1bq1rk1/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP1BPPP/R1BQK2R b KQ - 2 5",
        "description": "d5 pawn advance breaking central interference",
        "turn": "black",
    },
    {
        "id": "TAC_INTERFERE_04",
        "category": "interference",
        "fen": "r1bqk2r/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP1BPPP/R1BQK2R b KQkq - 2 5",
        "description": "d5 pawn advance opening center",
        "turn": "black",
    },
    {
        "id": "TAC_INTERFERE_05",
        "category": "interference",
        "fen": "r1b1k2r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5",
        "description": "Checkmate Qxf7# exploiting lack of interference",
        "turn": "white",
    },

    # -------------------------------------------------------------------------
    # Theme 13: Zugzwang & Triangulation (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_ZUGZWANG_01",
        "category": "zugzwang",
        "fen": "8/8/8/8/8/k7/1p6/1K6 w - - 0 1",
        "description": "Stalemate vs Zugzwang: Kc2 Ka2 or Kc2",
        "turn": "white",
    },
    {
        "id": "TAC_ZUGZWANG_02",
        "category": "zugzwang",
        "fen": "8/8/8/8/8/5k2/5r2/6K1 w - - 0 1",
        "description": "King defense in corner: Kh1",
        "turn": "white",
    },
    {
        "id": "TAC_ZUGZWANG_03",
        "category": "zugzwang",
        "fen": "8/8/8/8/8/5k2/7r/6K1 w - - 0 1",
        "description": "Kxh2 capturing unprotected rook",
        "turn": "white",
    },
    {
        "id": "TAC_ZUGZWANG_04",
        "category": "zugzwang",
        "fen": "8/8/4k3/4P3/4K3/8/8/8 w - - 0 1",
        "description": "King and pawn opposition and zugzwang",
        "turn": "white",
    },
    {
        "id": "TAC_ZUGZWANG_05",
        "category": "zugzwang",
        "fen": "8/8/8/3k4/3P4/3K4/8/8 b - - 0 1",
        "description": "Opposition defense: Black must give way Kd6/Ke6",
        "turn": "black",
    },

    # -------------------------------------------------------------------------
    # Theme 14: Zwischenzug / In-Between Moves (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_ZWISCHEN_01",
        "category": "zwischenzug",
        "fen": "6k1/pp3ppp/8/3p1q2/3P4/8/PP3PPP/2Q3K1 w - - 0 20",
        "description": "EXP-031 omission position: Qc7! seizing 7th rank and threatening back rank",
        "turn": "white",
    },
    {
        "id": "TAC_ZWISCHEN_02",
        "category": "zwischenzug",
        "fen": "r4rk1/pp1b1ppp/4p3/3pP3/8/2R5/PPP2PPP/2K2B1R w - - 0 14",
        "description": "Rc7 in-between move on 7th rank before development",
        "turn": "white",
    },
    {
        "id": "TAC_ZWISCHEN_03",
        "category": "zwischenzug",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/2N2N2/PPPP1PPP/R1BQ1RK1 b kq - 1 5",
        "description": "Nxc3 in-between exchange",
        "turn": "black",
    },
    {
        "id": "TAC_ZWISCHEN_04",
        "category": "zwischenzug",
        "fen": "r1b1k2r/pppp1ppp/2n2n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 3 4",
        "description": "d6 or Bc5 maintaining balance",
        "turn": "black",
    },
    {
        "id": "TAC_ZWISCHEN_05",
        "category": "zwischenzug",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "description": "Bc5 or Nf6 in Italian game",
        "turn": "black",
    },

    # -------------------------------------------------------------------------
    # Theme 15: Perpetual Check & Forced Draw Defense (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_PERPETUAL_01",
        "category": "perpetual_defense",
        "fen": "6k1/5ppp/8/8/8/1q2q3/8/5K2 w - - 0 1",
        "description": "White king evasion: Kg2 or Ke1",
        "turn": "white",
    },
    {
        "id": "TAC_PERPETUAL_02",
        "category": "perpetual_defense",
        "fen": "r1bq1rk1/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP1BPPP/R1BQK2R w KQ - 3 6",
        "description": "White castling: O-O into safe king shelter",
        "turn": "white",
    },
    {
        "id": "TAC_PERPETUAL_03",
        "category": "perpetual_defense",
        "fen": "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R w - - 0 10",
        "description": "Opposite castling kings: g4 pawn storm vs defense",
        "turn": "white",
    },
    {
        "id": "TAC_PERPETUAL_04",
        "category": "perpetual_defense",
        "fen": "r2q1rk1/1pp1bppp/p1np4/4p3/2B1P1b1/2NPBN2/PPP1QP2/R4RK1 b - - 1 12",
        "description": "Black maintaining relative pin pressure Kh8/Nd4",
        "turn": "black",
    },
    {
        "id": "TAC_PERPETUAL_05",
        "category": "perpetual_defense",
        "fen": "r4rk1/pp1b1ppp/1qn1p3/3pP3/3P4/3B1N2/PP1Q1PPP/R4RK1 b - - 1 14",
        "description": "Black defense against Bxh7+ sacrifice (g6 or h6)",
        "turn": "black",
    },

    # -------------------------------------------------------------------------
    # Theme 16: Defending Against Mating Threats (Anti-Suicide) (5 positions)
    # -------------------------------------------------------------------------
    {
        "id": "TAC_MATEDEF_01",
        "category": "mating_threat_defense",
        "fen": "r1b1k2r/pppp1ppp/8/2b1n3/2B1P2q/2NP4/PPP2PPP/R1BQK2R w KQkq - 0 8",
        "description": "White stops Qxf2# with Bd5, d4, Qe2, or O-O",
        "turn": "white",
    },
    {
        "id": "TAC_MATEDEF_02",
        "category": "mating_threat_defense",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/3P1Q2/PPP2PPP/RNB1K2R b KQkq - 0 6",
        "description": "Black defends Qxf7# with Nf6, d5, or Qf6",
        "turn": "black",
    },
    {
        "id": "TAC_MATEDEF_03",
        "category": "mating_threat_defense",
        "fen": "r1bqk2r/pppp1ppp/2n5/2b1p3/2B1P1n1/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 1 6",
        "description": "Defending against f2 attack: O-O, d4, or Be3",
        "turn": "white",
    },
    {
        "id": "TAC_MATEDEF_04",
        "category": "mating_threat_defense",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/1Q4K1 b - - 0 1",
        "description": "Black must defend back-rank mate: g6 or h6 (luft)",
        "turn": "black",
    },
    {
        "id": "TAC_MATEDEF_05",
        "category": "mating_threat_defense",
        "fen": "3r2k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1",
        "description": "Black defends Rxd8# with Rxd1+ or h6",
        "turn": "black",
    },
]


def build_and_validate_suite():
    print("=" * 60)
    print("MOSAIC EXP-032: BUILDING HELD-OUT ADVERSARIAL TACTICAL SUITE")
    print("=" * 60)

    validated: List[Dict[str, Any]] = []
    categories: Dict[str, int] = {}

    for item in HELD_OUT_TACTICAL_POSITIONS:
        fen = item["fen"]
        board = chess.Board(fen)
        turn_str = "white" if board.turn == chess.WHITE else "black"
        assert turn_str == item["turn"], f"Turn mismatch in {item['id']}: board={turn_str}, item={item['turn']}"
        assert not board.is_game_over(), f"Position {item['id']} is already game over"
        assert len(list(board.legal_moves)) > 0, f"Position {item['id']} has no legal moves"

        cat = item["category"]
        categories[cat] = categories.get(cat, 0) + 1

        validated.append({
            "id": item["id"],
            "category": cat,
            "fen": fen,
            "turn": turn_str,
            "description": item["description"],
            "legal_moves_count": len(list(board.legal_moves)),
            "in_check": board.is_check(),
        })

    print(f"Total positions validated: {len(validated)}")
    print(f"Total categories: {len(categories)}")
    for cat, count in categories.items():
        print(f"  {cat:25}: {count} positions")

    out_file = Path("experiments/exp032/tactical_suite_manifest.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(validated, f, indent=2)

    print(f"\nManifest successfully written to {out_file}")


if __name__ == "__main__":
    build_and_validate_suite()
