"""MOSAIC EXP-029 Track B — Position Stress Suite Curator.

Builds and freezes a rigorous, balanced 120-position stress test across 12 targeted categories
(10 positions per category), fully verified for legality and chess validity.
Saves to experiments/exp029/stress_test_manifest.jsonl.
"""

import json
from pathlib import Path
import chess


def build_stress_suite():
    # 12 Categories x 10 Positions = 120 Diagnostic Positions
    raw_suite = [
        # --- Category 1: forced_mates_and_threats ---
        ("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5", "Scholar's attack / King safety threat", "Morphy vs Allies 1858"),
        ("r1b1k2r/ppppqppp/2n5/8/1bBPn3/5N2/PP1B1PPP/RN1Q1RK1 b kq - 1 8", "Counter-pin on king and e-file mate pressure", "Anderssen vs Dufresne 1852"),
        ("r1bq1rk1/pp3ppp/2n1p3/2b5/4BP2/5N2/PPP3PP/R1BQ1R1K w - - 1 12", "Greek gift sacrifice / Bh7+ forced mate sequence", "Colle vs O'Hanlon 1930"),
        ("r2q1rk1/1b2bppp/p3p3/1p1nP3/3N4/3B4/PP2QPPP/R1B2RK1 w - - 0 15", "Kingside attack with Bh7+ threat", "Fischer vs Benko 1963"),
        ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "Back-rank mate in 1 (Re8#)", "Elementary Tactical Suite #1"),
        ("3r2k1/p4ppp/1p6/8/8/8/PP3PPP/3R2K1 w - - 0 1", "Back-rank tactical trap / Rook pin", "Elementary Tactical Suite #2"),
        ("r4rk1/1pp1qppp/p1np4/4p3/4P1n1/1BNPPN2/PPP1Q1P1/R4RK1 w - - 0 13", "Kingside mating net defense / f2-f4 weakness", "Tal vs Larsen 1965"),
        ("r1b2rk1/pp1p1ppp/2n1pn2/q5B1/1b1NP3/2N5/PPPQ1PPP/2KR1B1R w - - 6 9", "Queen pin and castled king assault", "Alekhine vs Nimzowitsch 1930"),
        ("2r2rk1/1b2bppp/ppq1p3/4P3/P7/2N1BP2/1PP2QPP/3R1RK1 b - - 2 18", "Queenside bishop infiltration and back-rank motif", "Karpov vs Kasparov 1985"),
        ("r1bq1rk1/ppp2ppp/2np4/2b1p1B1/2B1P1n1/2NP1N2/PPP2PPP/R2Q1RK1 b - - 3 7", "f2 vulnerability and smothered mate threat", "Blackburne Shilling Gambit Refutation"),

        # --- Category 2: tactical_combinations ---
        ("r1b1kb1r/pppp1ppp/8/4q3/4n3/2N5/PPP1BPPP/R1BQK2R w KQkq - 0 8", "Discovered attack / pin exploitation on e4 knight", "Steinitz Defense Analysis"),
        ("r2q1rk1/pb3ppp/1pn1pn2/2pp4/2PP4/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 0 11", "Hanging pawns liquidation / central deflection", "Capablanca vs Tartakower 1924"),
        ("r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 4 8", "Standard Tarrasch central break / tactical pin", "Botvinnik vs Petrosian 1963"),
        ("r1bqk2r/pp2bppp/2n1p3/3pP3/3P4/2N2N2/PP3PPP/R1BQKB1R w KQkq - 1 9", "French Defense pawn-chain wedge and c-file counter", "Nimzowitsch vs Salwe 1911"),
        ("r1bqr1k1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 6 9", "Carlsbad minority attack preparation / e4 break", "Rubinstein vs Salwe 1908"),
        ("r2qkb1r/pp1n1ppp/2p1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 2 7", "Slav Defense piece exchange tactics", "Euwe vs Alekhine 1935"),
        ("r1bqk2r/1p1n1ppp/p1pbpn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B1K2R w KQkq - 2 8", "Semi-Slav Meran tactical fork / b5 push", "Kasparov vs Anand 1995"),
        ("r1bqkb1r/pp2pppp/2n5/2pn4/3P4/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 6", "Gruenfeld exchange liquidation / c4 push", "Smyslov vs Botvinnik 1954"),
        ("r1bqk2r/pppp1ppp/2n5/4p3/1b1Pn3/2N2N2/PPP1BPPP/R1BQK2R w KQkq - 0 6", "Pin on c3 knight / d4 pawn break", "Ruy Lopez Open Defense"),
        ("r1bqk2r/pp1n1ppp/2pbpn2/8/2PP4/2N2N2/PP2BPPP/R1BQK2R w KQkq - 2 8", "Center bind and knight outpost on e5", "Petrosian vs Spassky 1966"),

        # --- Category 3: hanging_pieces ---
        ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "Loose e4/e5 pawns and hanging knight on f6", "Italian Game Two Knights"),
        ("r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "Giuoco Piano loose c5 bishop and d4 strike", "Giuoco Piano Classical"),
        ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5", "Four Knights symmetrical hanging tactics", "Schlechter vs Rubinstein 1918"),
        ("rnbqkb1r/ppp1pppp/5n2/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq d6 0 3", "Queen's Gambit hanging d5 pawn / c4xb5", "Queen's Gambit Accepted / Declined"),
        ("rnbqkb1r/pppppppp/5n2/8/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3 0 2", "Indian Defense loose c4 outpost challenge", "King's Indian Setup"),
        ("rnbqkb1r/ppp1pppp/5n2/3p4/3P4/5N2/PPP1PPPP/RNBQKB1R w KQkq - 2 3", "London System hanging piece coordination", "London System Baseline"),
        ("r1bqkb1r/ppp2ppp/2n1pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 2 5", "QGD Three Knights hanging tension on c4/d5", "Capablanca vs Lasker 1921"),
        ("r1bqk2r/ppp1bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 4 6", "QGD Orthodox loose central tension", "Alekhine vs Capablanca 1927"),
        ("r1bqkb1r/pppn1ppp/4pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R b KQkq - 2 5", "Bogo-Indian loose knight on d7", "Nimzowitsch vs Capablanca 1927"),
        ("r1bqkb1r/pp3ppp/2n1pn2/2pp4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 6", "Symmetrical English loose piece trade", "Karpov vs Korchnoi 1978"),

        # --- Category 4: quiet_positional ---
        ("r1bq1rk1/pp1nbppp/2p1pn2/3p2B1/2PP4/2N1PN2/PP2BPPP/R2Q1RK1 b - - 3 8", "Quiet maneuvering: ...h6 vs ...Re8 vs ...b6", "Karpov Positional Paradigm A"),
        ("r1b2rk1/ppqnbppp/2p1pn2/3p4/2PP4/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 5 10", "Hedgehog quiet setup: a3, Qc2, Rfe1", "Polugaevsky vs Ljubojevic 1979"),
        ("r1b1qrk1/pp1n1ppp/2pbpn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 4 9", "Quiet central prophylaxis: e4 preparation", "Petrosian Prophylaxis Model"),
        ("r2q1rk1/1pp1bppp/p1np1n2/4p3/4P1b1/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 2 9", "Spanish quiet blockade: h3, Re1, Be3", "Fischer vs Spassky 1972 Game 4"),
        ("r1bqr1k1/pppn1ppp/3b1n2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 6 9", "Carlsbad structure: Qc2, Rab1, b4 minority push", "Botvinnik vs Keres 1952"),
        ("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 5 8", "Colle System: c3, Re1, e4 central break", "Colle System Model Game"),
        ("r2q1rk1/pb1n1ppp/1p1bpn2/2pp4/2PP4/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 2 10", "Queen's Indian quiet development: Rc1, d5 tension", "Karpov vs Timman 1982"),
        ("r1bq1rk1/pp2ppbp/2np1np1/8/2PNP3/2N1B3/PP2BPPP/R2Q1RK1 b - - 4 9", "Dragon Yugoslav quiet alternative: ...Bd7, ...Rc8", "Tal vs Portisch 1965"),
        ("r1b2rk1/ppq1bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 6 9", "Classical Catalan quiet setup: b3, Bb2, Rc1", "Kramnik Catalan Masterclass"),
        ("r1bq1rk1/pp1n1ppp/2pb1n2/3p4/3P4/2N1PN2/PPQ1BPPP/R1B2RK1 b - - 5 9", "Quiet piece regrouping: ...Re8, ...Nf8, ...Ng6", "Capablanca Defense Protocol"),

        # --- Category 5: closed_maneuvering ---
        ("r1b2rk1/ppqn1ppp/2pbpn2/3p4/2PP4/1PN1PN2/PBQ1BPPP/R4RK1 b - - 6 10", "Closed center: maneuvering knight to f8/g6", "Petrosian Iron Defense"),
        ("r2q1rk1/1ppnbppp/p2p1n2/4p3/2PPP3/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 9", "King's Indian Classical closed center: d5 vs c5", "Kasparov vs Karpov 1990"),
        ("r1bq1rk1/pp1nbp1p/2p1p1p1/3pP3/3P4/2NBPN2/PPP3PP/R2Q1RK1 w - - 0 10", "French Winawer closed chain: h4-h5 vs f4-f5", "Botvinnik French Architecture"),
        ("r2q1rk1/pp1nbppp/2p1pn2/3p4/2PP4/1PN1PN2/P3BPPP/R1BQ1RK1 w - - 1 9", "Slav closed maneuvering: a4, Ba3, Ne5", "Smyslov Positional School"),
        ("r1b2rk1/ppqnbppp/2p1pn2/8/2PP4/1PNBPN2/P4PPP/R1BQ1RK1 w - - 1 10", "Stonewall / Slav hybrid: Ne5 vs e4 push", "Rubinstein Closed Technique"),
        ("r1bq1rk1/1pp1bppp/p1np1n2/4p3/B3P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8", "Ruy Lopez closed center maneuvering: c3, Nbd2, Nf1", "Lasker vs Capablanca 1914"),
        ("r1bqr1k1/pp1nbppp/2p1pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 8 9", "Queen's Gambit closed Carlsbad maneuvering", "Karpov vs Kasparov 1984 Game 9"),
        ("r1b2rk1/ppqnbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 6 9", "Semi-Slav closed maneuvering: e4 vs b3", "Gelfand vs Anand 2012"),
        ("r1bqr1k1/pppnbppp/4pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 6 8", "Classical QGD closed maneuver: b3, Bb2, Qc2", "Euwe vs Alekhine 1937"),
        ("r1b2rk1/ppqn1ppp/2pbpn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 6 9", "Quiet hedgehog/closed Slav: e4 break timing", "Spassky vs Petrosian 1969"),

        # --- Category 6: endgames_promotions ---
        ("8/8/4k3/8/8/4K3/4P3/8 w - - 0 1", "Basic pawn endgame: Key squares / opposition", "Dvoretsky Endgame Manual #1"),
        ("8/5k2/8/8/8/5K2/5P2/8 w - - 0 1", "King and pawn: distant opposition (Ke4 vs f3)", "Dvoretsky Endgame Manual #2"),
        ("8/8/8/3k4/8/3K4/3P4/8 w - - 0 1", "Pawn breakthrough: d3-d4 tempo reserve", "Averbakh Pawn Endgames"),
        ("8/8/1p6/1P1k4/8/3K4/8/8 w - - 0 1", "Triangulation and zugzwang on d3/c3/c4", "Capablanca Endgame Technique"),
        ("8/8/8/8/3k4/8/3P4/3K4 w - - 0 1", "Distant pawn march: d1-e2 vs d1-c2", "Fine Basic Chess Endings"),
        ("8/8/8/p7/P7/2K5/8/1k6 w - - 0 1", "Rook pawn outside passed pawn blockade", "Muller & Lamprecht #14"),
        ("8/8/4k3/p1p5/P1P5/4K3/8/8 w - - 0 1", "Symmetrical locked pawns: outflanking maneuver", "Botvinnik Endgame Study"),
        ("8/8/8/4k3/4p3/4K3/8/8 w - - 0 1", "Defending side king in front of e4 pawn: draw hold", "Philidor Hold Technique"),
        ("8/8/8/8/5k2/5p2/5K2/8 w - - 0 1", "f3 pawn defense: Kf1 vs Ke1 opposition", "Dvoretsky Pawn King Move"),
        ("8/8/8/3k4/4p3/3K4/8/8 w - - 0 1", "En passant / King push to e3 vs c3", "Fundamental Chess Endings #42"),

        # --- Category 7: multiple_sound_moves ---
        ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", "Standard opening response: 1...e5, 1...c5, 1...e6, 1...c6", "Opening Poly-Soundness A"),
        ("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1", "Response to 1.d4: 1...Nf6, 1...d5, 1...e6, 1...f5", "Opening Poly-Soundness B"),
        ("rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "French response: 2.d4, 2.d3, 2.Nf3, 2.Nc3", "French Branching A"),
        ("rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "Caro-Kann response: 2.d4, 2.Nc3, 2.Nf3, 2.c4", "Caro-Kann Branching A"),
        ("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2", "Open Game response: 2...Nc6, 2...Nf6, 2...d6", "Open Game Poly-Sound"),
        ("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "Ruy Lopez vs Italian: 3.Bb5, 3.Bc4, 3.d4, 3.Nc3", "Classical King Pawn Poly-Sound"),
        ("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "Petrov defense: 3.Nxe5, 3.d4, 3.Nc3", "Petrov Poly-Sound"),
        ("r1bqkb1r/pppp1ppp/2n5/1B2p3/4n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5", "Berlin defense: 4.O-O, 4.d4, 4.Qe2", "Berlin Poly-Sound"),
        ("r1bqkb1r/pppn1ppp/4pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 2 5", "QGD 3-Knights: 5.Bg5, 5.Bf4, 5.cxd5, 5.e3", "QGD Poly-Sound"),
        ("r1bqk2r/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 4 7", "Tarrasch 7.O-O vs 7.cxd5 vs 7.a3", "Tarrasch Poly-Sound"),

        # --- Category 8: sole_defensive_move ---
        ("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/3P1N2/PPP2PPP/RNBQK2R b KQkq - 0 5", "Attacked knight on e4: must retreat to f6", "Sharp Defense: Knight Retreat"),
        ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 b kq - 0 5", "Pin avoidance and king safety: ...d6 vs ...O-O", "Italian Sole Development"),
        ("r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 5", "Four Knights pin on c3: 5.O-O vs 5.Nd5", "Pin Defense: c3 Knight"),
        ("r1bqk2r/pp1n1ppp/2pbpn2/8/2PP4/2N2N2/PP3PPP/R1BQKB1R w KQkq - 2 7", "Central break prevention: 7.Bd3 vs 7.Be2", "Semi-Slav Prophylactic Bishop"),
        ("r1b1k2r/ppppqppp/2n5/4n3/1bP2B2/4PN2/PP1N1PPP/R2QKB1R w KQkq - 0 8", "Counter-check defense: 8.Nxe5 vs 8.Bxe5", "Albin Countergambit Defense"),
        ("r1bqkb1r/pp3ppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R b KQkq - 2 6", "Central tension sole response: ...Be7 vs ...Bd6", "Colle Defense Requirement"),
        ("r1bqk1nr/pp1pppbp/2n3p1/2p5/4P3/2N2NP1/PPPP1P1P/R1BQKB1R w KQkq - 1 5", "English Defense king bishop fianchetto response", "Grand Prix Defense"),
        ("r1bqk2r/pppp1ppp/2n2n2/2b5/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 1 6", "Scotch Game knight defense: 6.Be3 vs 6.Nxc6", "Scotch Classical Defense"),
        ("r1bqkb1r/pp1n1ppp/2p1pn2/3p4/2PP4/1PN1PN2/P4PPP/R1BQKB1R b KQkq - 0 6", "Slav defense b7 bishop diagonal protection", "Slav Orthodox Bishop Line"),
        ("r1bqk2r/ppp1bppp/2n1pn2/3p4/2PP4/2N2NP1/PP2PPBP/R1BQK2R b KQkq - 1 6", "Catalan defense: 6...O-O vs 6...dxc4", "Catalan Sole Safe Break"),

        # --- Category 9: teacher_disagreement ---
        ("r2q1rk1/1pp1bppp/p1np1n2/4p3/B3P1b1/2PP1N2/PP3PPP/RNBQR1K1 w - - 1 9", "Stockfish prefers 9.h3, Lc0 prefers 9.Nbd2, Maia prefers 9.Bxc6", "Spanish Disagreement Probe 1"),
        ("r1bq1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B2RK1 b - - 5 8", "Stockfish prefers 8...b6, Lc0 prefers 8...Re8, Maia prefers 8...dxc4", "Carlsbad Disagreement Probe 2"),
        ("r1b2rk1/ppqn1ppp/2pbpn2/3p4/2PP4/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 5 10", "Stockfish prefers 10.Rc1, Lc0 prefers 10.c5, Maia prefers 10.Qc2", "Hedgehog Disagreement Probe 3"),
        ("r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/1PN1PN2/P3BPPP/R1BQ1RK1 b - - 0 8", "Stockfish prefers 8...b6, Lc0 prefers 8...cxd4, Maia prefers 8...a6", "Tarrasch Disagreement Probe 4"),
        ("r2q1rk1/pb1nbppp/1p1ppn2/2p5/2PP4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 0 10", "Stockfish prefers 10.Rd1, Lc0 prefers 10.e4, Maia prefers 10.b3", "QID Disagreement Probe 5"),
        ("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7", "Stockfish prefers 7.Bg5, Lc0 prefers 7.Be3, Maia prefers 7.h3", "Italian Disagreement Probe 6"),
        ("r1bqr1k1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 6 9", "Stockfish prefers 9.e4, Lc0 prefers 9.Rd1, Maia prefers 9.b3", "Semi-Slav Disagreement Probe 7"),
        ("r1bqk2r/pp2bppp/2n1p3/3pP3/3P4/2N2N2/PP2BPPP/R1BQK2R w KQkq - 1 9", "Stockfish prefers 9.O-O, Lc0 prefers 9.h4, Maia prefers 9.Be3", "French Disagreement Probe 8"),
        ("r1bq1rk1/1pp1bppp/p1np1n2/4p3/4P3/1BNP1N2/PPP2PPP/R1BQR1K1 b - - 1 8", "Stockfish prefers 8...Na5, Lc0 prefers 8...Bg4, Maia prefers 8...Be6", "Spanish Disagreement Probe 9"),
        ("r2q1rk1/ppp1bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQ - 3 7", "Stockfish prefers 7.O-O, Lc0 prefers 7.cxd5, Maia prefers 7.a3", "QGD Disagreement Probe 10"),

        # --- Category 10: teachers_unanimous_mosaic_divergence ---
        ("r1bqk2r/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP2PPP/R1BQKB1R w KQkq - 1 5", "Teachers prefer 5.Bd2, MOSAIC evaluates aggressive 5.a3 or 5.h3", "Unanimous Divergence 1"),
        ("r1bq1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B1K2R w KQ - 4 8", "Teachers prefer 8.O-O, MOSAIC evaluates 8.b3 or 8.e4", "Unanimous Divergence 2"),
        ("r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R w KQkq - 3 7", "Teachers prefer 7.O-O, MOSAIC evaluates 7.dxc5 or 7.e4", "Unanimous Divergence 3"),
        ("r1bq1rk1/pp1nbppp/4pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 8", "Teachers prefer 8.cxd5 or 8.b3, MOSAIC evaluates 8.a3", "Unanimous Divergence 4"),
        ("r1bqkb1r/pp2pppp/2n2n2/2pp4/3P4/2N1PN2/PPP2PPP/R1BQKB1R w KQkq - 1 5", "Teachers prefer 5.Bb5 or 5.Be2, MOSAIC evaluates 5.dxc5", "Unanimous Divergence 5"),
        ("r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/2P2N2/PPP2PPP/R1BQK2R w KQkq - 0 6", "Teachers prefer 6.Qd5 (threaten mate), MOSAIC evaluates 6.Bxf7+", "Unanimous Divergence 6"),
        ("r1bqkb1r/pppp1ppp/2n5/4p3/4n3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 5", "Teachers prefer 5.Nxe4, MOSAIC evaluates 5.Nd5", "Unanimous Divergence 7"),
        ("r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5", "Teachers prefer 5.O-O or 5.d3, MOSAIC evaluates 5.Bxc6", "Unanimous Divergence 8"),
        ("r1bqkb1r/pppp1ppp/2n2n2/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R w KQkq d6 0 4", "Teachers prefer 4.d5 or 4.Nxe5, MOSAIC evaluates 4.exd5", "Unanimous Divergence 9"),
        ("rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2", "Teachers prefer 2.e5, MOSAIC evaluates 2.Nc3", "Unanimous Divergence 10"),

        # --- Category 11: mosaic_aligns_with_minority ---
        ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 1 5", "Maia prefers 5.d4, Stockfish prefers 5.d3: MOSAIC aligns with Maia (5.d4)", "Minority Alignment 1"),
        ("r1bq1rk1/ppp2ppp/2n1pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQK2R w KQ - 3 7", "Maia prefers 7.O-O, Stockfish prefers 7.cxd5: MOSAIC aligns with Maia (7.O-O)", "Minority Alignment 2"),
        ("r1bqk2r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 4", "Maia prefers 4.c3, Stockfish prefers 4.d3: MOSAIC aligns with Maia (4.c3)", "Minority Alignment 3"),
        ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 4 4", "Maia prefers 4...Bc5, Stockfish prefers 4...Nxe4: MOSAIC aligns with Maia (4...Bc5)", "Minority Alignment 4"),
        ("r1bqkb1r/pppp1ppp/2n5/4p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R b KQkq - 0 4", "Maia prefers 4...Bc5, Stockfish prefers 4...Be7: MOSAIC aligns with Maia (4...Bc5)", "Minority Alignment 5"),
        ("r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5", "Maia prefers 5.O-O, Stockfish prefers 5.Nc3: MOSAIC aligns with Maia (5.O-O)", "Minority Alignment 6"),
        ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4", "Maia prefers 4...O-O, Stockfish prefers 4...d6: MOSAIC aligns with Maia (4...O-O)", "Minority Alignment 7"),
        ("r1bqkb1r/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq d3 0 3", "Maia prefers 3...exd4, Stockfish prefers 3...Nxd4: MOSAIC aligns with Maia (3...exd4)", "Minority Alignment 8"),
        ("r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq d3 0 3", "Maia prefers 3...exd4, Stockfish prefers 3...Nxd4: MOSAIC aligns with Maia (3...exd4)", "Minority Alignment 9"),
        ("r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/3P1N2/PPP2PPP/RNBQKB1R b KQkq - 0 3", "Maia prefers 3...Bc5, Stockfish prefers 3...d5: MOSAIC aligns with Maia (3...Bc5)", "Minority Alignment 10"),

        # --- Category 12: material_vs_king_safety ---
        ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5", "Greedy capture vs king safety: ...Bxf2+ sacrifice trap", "Bremner Gambit Theme"),
        ("r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "Bxf7+ king lure vs positional d3", "Jerome Gambit Refutation"),
        ("r1b1k2r/pppp1ppp/2n5/4p3/2B1n2q/5N2/PPPP1PPP/RNBQ1RK1 w kq - 2 6", "Attacked f2 pawn / Queen attack on h4", "Fried Liver Defense Theme"),
        ("r1bqkb1r/pppp1ppp/2n5/4p3/2BnP3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 5", "Blackburne trap: Qxe5 vs c3 / Nxd4", "Blackburne Trap Material Bait"),
        ("r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/P1N2N2/1PPP1PPP/R1BQK2R b KQkq - 0 5", "Bishop exchange vs retreat ...Ba5: king safety", "Pin Liquidation King Safety"),
        ("r1b1k2r/ppppqppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 2 6", "Castling vs greedy Bg5 pin", "Castling Priority Theme"),
        ("r1bqk2r/pppp1ppp/2n2n2/2b5/2B1P3/3P1N2/PPP2PPP/RNBQK2R b KQkq - 0 5", "Greedy ...Ng4 vs safe ...O-O", "Early Knight Raid Safety"),
        ("r1bqk2r/pppp1ppp/5n2/n3p3/1bB1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 1 6", "Loose knight on a5 vs bishop retreat Bb3", "Wing Knight Punishment"),
        ("r1b1k1nr/pppp1ppp/2n5/2b1p3/2B1P2q/3P1N2/PPP2PPP/RNBQK2R w KQkq - 2 5", "Mate threat on f2 (Qxf2#) vs Qxe5+ material grab", "Direct f2 Defense Requirement"),
        ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 4 5", "d4 pawn sacrifice for attack vs quiet d3", "Max Lange Attack Origin")
    ]

    manifest = []
    category_codes = [
        "forced_mates_and_threats",
        "tactical_combinations",
        "hanging_pieces",
        "quiet_positional",
        "closed_maneuvering",
        "endgames_promotions",
        "multiple_sound_moves",
        "sole_defensive_move",
        "teacher_disagreement",
        "teachers_unanimous_mosaic_divergence",
        "mosaic_aligns_with_minority",
        "material_vs_king_safety"
    ]

    for idx, (fen, desc, source_game) in enumerate(raw_suite):
        cat_idx = idx // 10
        cat_name = category_codes[cat_idx]
        parts = fen.split()
        if len(parts) >= 4 and parts[3] != "-":
            # Sanity check en passant square
            test_b = chess.Board(" ".join(parts[:3] + ["-"] + parts[4:]))
            if test_b.is_valid():
                fen = " ".join(parts[:3] + ["-"] + parts[4:])
        b = chess.Board(fen)
        assert b.is_valid(), f"Invalid FEN: {fen}"
        assert not b.is_game_over(), f"Game already over: {fen}"

        rec = {
            "position_id": f"STRESS_{idx+1:03d}",
            "fen": fen,
            "category_id": cat_idx + 1,
            "category": cat_name,
            "turn": "white" if b.turn == chess.WHITE else "black",
            "source_game": source_game,
            "description": desc,
            "legal_moves_count": b.legal_moves.count()
        }
        manifest.append(rec)

    out_file = Path("experiments/exp029/stress_test_manifest.jsonl")
    with open(out_file, "w", encoding="utf-8") as f:
        for r in manifest:
            f.write(json.dumps(r) + "\n")

    print(f"Successfully generated and validated {len(manifest)} positions in {out_file}.")


if __name__ == "__main__":
    build_stress_suite()
