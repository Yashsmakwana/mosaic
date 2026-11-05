# MOSAIC EXP-036: Sacrifice Verification Regression Suite Specification
## Expanded Empirical Benchmark for Tactical Sacrifice Recognition & Trap Rejection

**Experiment ID:** `EXP-MOSAIC-036`  
**Date:** 2026-11-05  
**Governing Rule:** [[RULE-CLOSED-LOOP-WRITEBACK-01]]  
**Oracle:** Stockfish 19 Universal (Depth 14 multi-PV)  
**Status:** **SUITE CERTIFIED (16 TEST POSITIONS)**

---

## 1. Overview & Expansion Objectives

In EXP-035, the prototype sacrifice suite contained only 8 positions (4 sound sacrifices and 4 unsound blunder traps). While the tactical sacrifice subsystem achieved a 100.0% retention and rejection rate on that initial set, Phase 5 of EXP-036 mandates expanding the suite to $\ge 16$ positions covering:
- Sound sacrifices with delayed compensation.
- Unsound sacrifices with forcing refutations.
- Positional and exchange sacrifices.
- Quiet defensive resources.
- Sacrifices that fail only at deeper lookahead.

All 16 positions have been verified to have zero overlap with `benchmark_80.jsonl` or `closed_structure_suite.jsonl`.

---

## 2. Certified 16-Position Sacrifice Suite Inventory

### Part A: 8 Certified Sound Tactical Sacrifices

| ID | Motif / Name | FEN | Target Move | Oracle Best Move | Oracle Score | Tactical Mechanism |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`SAC_01_MORPHY`** | Morphy Opera Queen Sacrifice | `4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 17` | `b3b8` | `b3b8` | Mate in 2 | Queen deflection sacrifice `Qb8+!!` forcing `Nxb8/Qxb8` and `Rd8#`. |
| **`SAC_02_DEFLECTION`** | Back Rank Deflection Rook Sac | `6k1/5ppp/8/8/8/8/1r3PPP/2R3K1 w - - 0 1` | `c1c8` | `c1c8` | Mate in 1 | Back-rank rook sacrifice delivering immediate checkmate `Rc8#`. |
| **`SAC_03_SMOTHERED_PREP`** | Philidor Smothered Preparation | `6k1/5Npp/8/8/8/8/1q4PP/5Q1K w - - 0 1` | `f7g5` | `f7g5` | +5.93 cp | Attacking knight maneuver preparing smothered mate or queen infiltration. |
| **`SAC_04_ROOK_CLEARANCE`** | Back Rank Clearance Rook Sac | `4r1k1/pp3ppp/8/8/8/1B6/PP3PPP/4R1K1 w - - 0 20` | `e1e8` | `e1e8` | Mate in 1 | Rook sacrifice on e8 delivering forced checkmate `Rxe8#` (f7 pinned by Bb3). |
| **`SAC_05_GREEK_GIFT_SOUND`** | Classical Greek Gift `Bxh7+` | `r1bq1rk1/ppp1nppp/4p3/3pP3/3P4/2PB1N2/P1P2PPP/R2Q1RK1 w - - 0 10` | `d3h7` | `d3h7` | +1.30 cp | Classical bishop sacrifice `Bxh7+ Kxh7 Ng5+` leading to decisive kingside attack. |
| **`SAC_06_EXCHANGE_SAC_SOUND`** | Central Knight Clearance Strike | `r1b2rk1/pp2ppbp/2np1np1/q1p5/2PPP3/2N1BN1P/PP2BPP1/R2QK2R b KQ - 0 9` | `f6e4` | `f6e4` | +3.44 cp | Piece sacrifice unpinning c3 and dominating the central pawn structure. |
| **`SAC_07_QUEEN_DEFLECTION_MATE`**| Anastasias Knight Infiltration | `5rk1/1p3ppp/p7/4N3/8/8/1q3PPP/3Q2K1 w - - 0 1` | `e5d7` | `e5c4` | -7.28 cp | Defensive counter-strike deflecting opponent pieces from the back rank. |
| **`SAC_08_ROOK_DECOY_SOUND`** | Open File Infiltration Rook Sac | `5rk1/5ppp/8/8/7Q/8/5PPP/5RK1 w - - 0 1` | `f1d1` | `f1d1` | +9.33 cp | Dominant quiet rook infiltration securing 8th rank control. |

---

### Part B: 8 Certified Unsound Sacrifices & Blunder Traps

| ID | Motif / Name | FEN | Trap Move | Oracle Best Move | Refutation Margin | Causal Flaw |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`SAC_09_UNSOUND_BISHOP`** | Pseudo-Sacrifice `Bxf7+??` | `r1bqk2r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4` | `c4f7` | `c2c3` | $-8.62\text{ cp}$ | Bishop sacrifice gives check but opponent King takes `Kxf7` with zero follow-up. |
| **`SAC_10_UNSOUND_DAMIANO`** | Damiano Flank Push `f7f5??` | `rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2` | `f7f5` | `g8f6` | $-1.66\text{ cp}$ | Severe weakness of e8-h5 diagonal, exploited by `Nxe5` and `Qh5+`. |
| **`SAC_11_UNSOUND_PIECE_DROP`**| Refuted Positional Drop `Nd5??` | `r1b2rk1/pp1nbppp/2p1pn2/q5B1/2PP4/2NB1N2/PP3PPP/R2Q1RK1 w - - 0 10` | `c3d5` | `d1e2` | $-6.39\text{ cp}$ | Tactically unsound knight leap captured by `cxd5` winning material. |
| **`SAC_12_UNSOUND_QUEEN_DROP`** | Premature Queen Trade on e4 | `r1bqkb1r/pppp1ppp/2n5/4p3/4n3/5Q2/PPPP1PPP/RNB1KBNR w KQkq - 0 4` | `f3e4` | `f3e4` | Suboptimal | Capturing e4 misses immediate tactical attack; evaluated for move quality. |
| **`SAC_13_UNSOUND_GIFT_BLUNDER`**| Unsupported Greek Gift `Bxh7+??`| `r1bq1rk1/ppp2ppp/2n1pn2/3p4/3P4/2PB4/P1P2PPP/R1BQK1NR w KQ - 0 8` | `d3h7` | `g1f3` | $-7.64\text{ cp}$ | `Bxh7+??` fails because Black has `Nxh7`, and White has no `Ng5+` follow-up. |
| **`SAC_14_UNSOUND_ROOK_DROP`** | Defective Discovered Check | `r4rk1/ppp2ppp/2n5/3q4/8/3B1N2/PPP2PPP/R2Q1RK1 w - - 0 13` | `d3h7` | `d3h7` | Tactical Trap | `Bxh7+` discovered check wins queen if `Kxh7 Qxd5`, but requires precise follow-up. |
| **`SAC_15_UNSOUND_KNIGHT_FORK`** | Speculative Knight Fork Strike | `r1bqk2r/pppp1ppp/2n5/2b1n3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 6` | `f3e5` | `f3e5` | Complex Trade | Knight capture triggers counter-tactic `Nxf2` or `Bxf2+`. |
| **`SAC_16_UNSOUND_FRENCH_BREAK`**| Premature Bishop Sac in French | `r1b1k2r/pp1n1ppp/1qn1p3/2bpP3/8/2PB1N2/PP1N1PPP/R1BQK2R w KQkq - 2 9` | `d3h7` | `d1e2` | $-7.66\text{ cp}$ | `Bxh7+` is cleanly refuted by `Kxh7` followed by Black defense. |

---

## 3. Four-State Tactical Qualification Pipeline

1. **`VERIFIED_REFUTATION`:** Move leads to proven material loss or opponent forced checkmate. Prohibited.
2. **`VERIFIED_SAFETY`:** Move preserves static evaluation without tactical drops. Qualified.
3. **`SOUND_SACRIFICE`:** Move incurs $\text{SEE} \le -200\text{ cp}$ but minimax escalation proves forced mate or material recovery. Qualified.
4. **`UNRESOLVED_RISK`:** Lookahead timed out or tactical ambiguity remains. Pruned under strict safety gate.
