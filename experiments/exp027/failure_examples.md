# MOSAIC Experiment 027 — Qualitative Failure Case Taxonomy & Analysis

This document records representative tactical and ranking failure cases observed across conditions on the Sealed Test Benchmark.

### Example 1: Position `exp024_ho_001_pos_008_pz_6b93d9fcd3e2` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `1k5r/1pp1Q3/p5q1/4P3/6p1/2N3P1/PP3BK1/2R2R2 b - - 2 28`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['h8h2', 'g6e4', 'g6c6', 'c7c5', 'g6f5']`
- **Reference Best Move:** `g6c6`
- **Selected Move:** `g6f5`
- **Centipawn Loss:** 11285.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 2: Position `exp024_ho_002_pos_008_pz_5abbe12cb24c` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `r2qk2r/p1p2ppp/2pb1n2/3p2Q1/2P3b1/1PN1P3/PB3PPP/R3KB1R b KQkq - 5 12`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['d5c4', 'd6h2', 'e8g8', 'f6e4', 'd8e7']`
- **Reference Best Move:** `h7h6`
- **Selected Move:** `d5c4`
- **Centipawn Loss:** 707.0 cp
- **Assigned Taxonomy:** Class 1: Generation Limit (Zero Sound Moves in Pool)

---

### Example 3: Position `exp024_ho_004_pos_008_pz_272d3617ac07` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `r2q1bnr/pQN2ppp/5kb1/1B2p3/4P3/5N2/PPn2PPP/R1B2K1R b - - 4 12`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['d8d3', 'd8d1', 'c2e3', 'c2a1', 'd8c7']`
- **Reference Best Move:** `d8d1`
- **Selected Move:** `d8c7`
- **Centipawn Loss:** 20000.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 4: Position `exp024_ho_005_pos_008_pz_ab9c6ce41db1` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `r3r1k1/pp3ppp/5n2/2bP1Q2/2B2P1q/2P4P/PP1B2P1/R4R1K b - - 0 20`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['h4h3', 'f6d5', 'h4f4', 'f6e4', 'h7h6']`
- **Reference Best Move:** `f6e4`
- **Selected Move:** `h4f4`
- **Centipawn Loss:** 1403.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 5: Position `exp024_ho_008_pos_008_pz_69e5fa330b0f` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `rn3rk1/pp4pp/2p2q2/8/3PR3/2P5/P1P3PP/R1BQ2K1 b - - 0 17`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['f6f2', 'f6f1', 'f6d4', 'b8d7', 'f8e8']`
- **Reference Best Move:** `f6f2`
- **Selected Move:** `f6d4`
- **Centipawn Loss:** 10943.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 6: Position `exp024_ho_011_pos_008_pz_fdd6d39b78ad` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `rn2kbn1/ppp1p1p1/5p2/1b4p1/8/3BB3/PPP1QPPq/2KR4 w q - 0 17`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['d3b5', 'd3g6', 'e2h5', 'e3a7', 'e3g5']`
- **Reference Best Move:** `d3g6`
- **Selected Move:** `e3a7`
- **Centipawn Loss:** 10589.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 7: Position `exp024_ho_015_pos_008_pz_e4e6d1fcdc73` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `q1nb2k1/5pp1/7p/NQ1Pp3/1BP1n3/5B2/6PP/6K1 b - - 1 32`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['d8b6', 'a8a7', 'd8a5', 'a8a5', 'a8d5']`
- **Reference Best Move:** `c8d6`
- **Selected Move:** `a8a5`
- **Centipawn Loss:** 10177.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 8: Position `exp024_ho_016_pos_008_pz_d8d9e8f0fe9e` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `2kr1b2/pp6/1R6/1B1P2p1/Qp2P1n1/2P2KP1/P2N3r/R7 b - - 2 22`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['g4e5', 'h2f2', 'a7b6', 'h2d2', 'b4c3']`
- **Reference Best Move:** `g4e5`
- **Selected Move:** `a7b6`
- **Centipawn Loss:** 10678.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 9: Position `exp024_ho_017_pos_008_pz_a7fc916e70c9` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `r5k1/p2p1ppp/1p6/2rbP3/1K3P2/P5P1/1P4BP/R5R1 b - - 6 21`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['c5c4', 'a7a5', 'c5b5', 'd5g2', 'd7d6']`
- **Reference Best Move:** `a7a5`
- **Selected Move:** `d5g2`
- **Centipawn Loss:** 10004.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 10: Position `exp024_ho_018_pos_008_pz_24727f66c643` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `2n3k1/rb3ppp/p3p3/4P3/1P1P1P2/P4B2/6PP/5RK1 w - - 0 24`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['f3b7', 'h2h3', 'b4b5', 'g1h1']`
- **Reference Best Move:** `f1c1`
- **Selected Move:** `f3b7`
- **Centipawn Loss:** 694.0 cp
- **Assigned Taxonomy:** Class 1: Generation Limit (Zero Sound Moves in Pool)

---

### Example 11: Position `exp024_ho_021_pos_008_pz_f49d65fe1f0f` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `5K2/pp2R1rk/2p5/1rb2p2/5B2/2P3P1/P7/4R3 w - - 3 38`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['e1h1', 'f8e8', 'e1e4', 'f4d2']`
- **Reference Best Move:** `e1h1`
- **Selected Move:** `e1e4`
- **Centipawn Loss:** 11010.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 12: Position `exp024_ho_023_pos_008_pz_9b654832362d` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `7k/5Qpp/8/2p5/8/4q3/PP1r3P/1K3R2 b - - 9 33`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['d2b2', 'e3e4', 'e3d3', 'e3e1', 'd2d1']`
- **Reference Best Move:** `e3d3`
- **Selected Move:** `e3e4`
- **Centipawn Loss:** 10000.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 13: Position `exp024_ho_027_pos_008_pz_8a346780a856` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `2R5/8/7P/p2k4/5KP1/3b4/P1p2P2/8 b - - 0 47`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['c2c1q', 'c2c1b', 'c2c1r', 'c2c1n', 'd3f1']`
- **Reference Best Move:** `d3c4`
- **Selected Move:** `c2c1q`
- **Centipawn Loss:** 1044.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 14: Position `exp024_ho_031_pos_008_pz_dad13704b16d` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `6k1/p4ppp/1p2p2q/2n1n3/2P2N2/5QP1/P1Pr4/2KR4 w - - 0 27`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['f3a8', 'd1d2', 'f4e6', 'c1d2', 'f4g6']`
- **Reference Best Move:** `f3a8`
- **Selected Move:** `d1d2`
- **Centipawn Loss:** 10144.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

### Example 15: Position `exp024_ho_032_pos_008_pz_ae3d7726cad5` (sealed_test)

- **Condition:** C0_S0 (Frozen_Baseline_Search)
- **FEN:** `rnb2r1k/ppRpNnpp/1b6/4P1N1/8/8/Pq1BK1PP/5B1R w - - 0 16`
- **Stratum:** unseen_compositional_puzzles
- **Candidate Pool:** `['g5f7', 'e7g6', 'e7c8', 'c7c8', 'g5h7']`
- **Reference Best Move:** `g5f7`
- **Selected Move:** `c7c8`
- **Centipawn Loss:** 10655.0 cp
- **Assigned Taxonomy:** Class 5: Selector-Induced Severe Blunder

---

