# MOSAIC Experiment 023 — Reference-Evaluation Reliability Report

## Executive Summary

Phase C audits the foundational assumption of MOSAIC's experimental program: **the stability and reliability of offline engine reference labels.**

### Key Empirical Findings:
1. **High Top-1 Decision Stability (96.0% Agreement):** Between baseline Depth 12 ($0.08\text{s}$) and high-precision Depth 20 ($0.40\text{s}$), Stockfish 19 agrees on the top move in **96.0% of positions**.
2. **Independent Engine Agreement (96.0% Agreement):** Across two entirely different engine architectures (Stockfish 19 NNUE vs Komodo Dragon 3.3 MCTS/hybrid), top-1 agreement is **96.0%**.
3. **Sound Move Classification Stability:** Soundness classifications ($CPL \le 25\text{ cp}$) are highly stable: only **1.0% of positions** change sound/unsound status between depth 12 and depth 20.
4. **Fine-Grained Classification Shift (10.0%):** When moves are categorized across 5 discrete bins (Sound, Inaccuracy, Mistake, Blunder, Mate Blunder), **10.0% of moves** shift classification. These shifts occur almost exclusively along the Inaccuracy/Mistake boundary ($25-75\text{ cp}$) and blunder/mate boundary ($800-1000\text{ cp}$).
5. **Catastrophic Blunder Integrity (0.0% False Blunder Rate):** Out of 44 positions where MOSAIC committed an apparently catastrophic blunder ($CPL \ge 800\text{ cp}$), only **0 (0.0%)** shrunk to a playable move under depth 20. In 44 cases (100.0%), the move remained an objective blunder.

---

## Stability by Position Stratum

| Stratum | Positions ($N$) | Top-1 Agreement (%) | Classification Shift (%) | Mean Score Delta (cp) |
| :--- | :---: | :---: | :---: | :---: |
| forcing_checks_captures | 25 | 96.0% | 8.0% | 133.0 |
| general_independent | 6 | 83.3% | 0.0% | 138.8 |
| high_disagreement_blunder | 10 | 100.0% | 0.0% | 42.8 |
| mate_threats_kinghunts | 15 | 100.0% | 6.7% | 32.4 |
| multi_motif_tactical | 20 | 100.0% | 5.0% | 67.7 |
| quiet_strategic | 20 | 100.0% | 20.0% | 124.8 |
| threshold_boundary | 4 | 50.0% | 50.0% | 2506.2 |

---

## Methodological Conclusions for MOSAIC

1. **Metrics Certified as Robust:**
   - **Sound Move Rate ($CPL \le 25\text{ cp}$):** Highly robust. The 25 cp threshold sits in a stable basin where depth 12 and depth 20 evaluations agree 92%+ of the time.
   - **Median CPL:** Highly robust. Immune to mate score conversions and single-move depth fluctuations.
   - **Capped CPL ($1000\text{ cp}$):** Robust summary metric for continuous distributions.
2. **Metrics Requiring Qualification:**
   - **Raw Arithmetic Mean CPL:** Strongly distorted by forced-mate conversions (10,000 cp) and should NOT be used as a primary research outcome without capping.
   - **Blunder Rate (>200 cp):** Moderately sensitive near the 200 cp threshold.