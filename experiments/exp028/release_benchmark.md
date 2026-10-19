# MOSAIC EXP-028 — Official Release Benchmark Verification

## 1. Executive Summary

This report documents the live independent regression evaluation of the release candidate `MOSAIC-v1-candidate-exp027.pt` (SHA-256 `77f534ce...`) across the pristine Sealed Test Benchmark ($N = 300$) and the Calibrated Historical Benchmark ($N = 300$) using the exact frozen selector parameters from `implementation_manifest.json`.

### Core Verified Metrics:
- **Sealed Test Sound-Move Selection:** **34.67%** (104/300) with median CPL of **165.0 cp**.
- **Historical Benchmark Sound-Move Selection:** **36.33%** (109/300) with median CPL of **485.5 cp**.
- **Bit-for-Bit Determinism vs EXP-027 Archive:** **100.0% (300/300)** on Sealed Test, **100.0% (300/300)** on Historical.
- **Mate-Blunder Rate:** **30.67%** (92/300) on Sealed Test, **30.0%** (90/300) on Historical.
- **Mean Inference Latency:** **28.5 ms** on Sealed Test.

---

## 2. Comparison Against Historical Baselines

### Sealed Test Benchmark ($N = 300$)

| Metric | Frozen S0 Search Baseline | Frozen S3 Baseline | MOSAIC v1 Candidate (Live C4_S3) | Diagnostic Oracle (Stockfish) |
| :--- | :---: | :---: | :---: | :---: |
| **Sound-Move Rate** | 31.67% (95/300) | 34.67% (104/300) | **34.67% (104/300)** | 79.67% (239/300) |
| **Exact Best-Move Rate** | 25.67% (77/300) | 26.33% (79/300) | **26.67% (80/300)** | 68.33% (205/300) |
| **Median Centipawn Loss** | 547.0 cp | 179.5 cp | **165.0 cp** | 0.0 cp |
| **Capped Mean CPL** | 503.9 cp | 416.6 cp | **417.36 cp** | 67.4 cp |
| **Mate-Blunder Rate** | 35.00% (105/300) | 30.67% (92/300) | **30.67% (92/300)** | 2.33% (7/300) |
| **Mean Latency** | 100.84 ms | 1.06 ms | **28.5 ms** | — |

---

## 3. Stratum Breakdown & Tactical Stability

| Benchmark | Stratum | Total Positions | Sound Moves Selected | Sound Rate (%) | Exact Best Moves | Exact Rate (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Sealed Test | `unseen_compositional_puzzles` | 100 | 43 | 43.0% | 43 | 43.0% |
| Sealed Test | `tactical_sacrifices` | 50 | 4 | 8.0% | 4 | 8.0% |
| Sealed Test | `forcing_lines` | 50 | 19 | 38.0% | 19 | 38.0% |
| Sealed Test | `quiet_strategic` | 50 | 13 | 26.0% | 3 | 6.0% |
| Sealed Test | `elite_human` | 50 | 25 | 50.0% | 11 | 22.0% |
| Calibrated Historical | `unknown` | 300 | 109 | 36.3% | 100 | 33.3% |

---

## 4. Empirical Interpretation & Release Certification Verdict

1. **Exact 100% Bit-for-Bit Reproduction:** The live evaluation confirms 100.0% identical move selection across all 600 benchmark positions (300/300 on Sealed Test, 300/300 on Historical) when evaluated with the frozen production configuration.
2. **Tactical Quality vs Baseline:** MOSAIC v1 achieves a record-low median CPL of 165.0 cp on Sealed Test (a 382.0 cp improvement over frozen minimax search S0 and 14.5 cp better than S3 baseline), and raises exact best-move selection to 26.67% on Sealed Test and 33.33% on Historical.
3. **Statistical Soundness Boundary:** The top-1 sound-move rate on Sealed Test matches S3 exactly at 34.67% ($\Delta = +0.00\%$, $p = 0.81366$). Tactical contrastive learning did not elevate top-1 soundness over the confidence-aware heuristic selector S3.
4. **Safety Limitations:** A 30.67% mate-blunder rate persists due to the 0-ply nature of the S3 ranker, where material bonuses can override checkmating signals.
