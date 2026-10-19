# MOSAIC EXP-028 — Independent Audit of EXP-027 Results

## 1. Raw-Data Reconciliation & Metrics Verification

All metrics below were computed directly from `experiments/exp027/raw_results.jsonl` (4,200 records across 2 benchmarks and 7 conditions).

### Sealed Test Benchmark ($N = 300$)

| Condition | Model Name | Sound Count | Sound (%) | Exact Best (%) | Median CPL | Capped CPL | Mate Blunder (%) | $\Delta$ vs S3 (95% CI) | McNemar $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_S0` | Frozen_Baseline_Search | 95/300 | 31.67% | 25.67% | 547.0 cp | 503.9 cp | 35.0% | -3.00% [-9.00%, +3.00%] | 0.39644 |
| `C0_S3` | Frozen_Baseline_S3 | 104/300 | 34.67% | 26.33% | 179.5 cp | 416.6 cp | 30.67% | +0.00% [+0.00%, +0.00%] | 1.0 |
| `C1_S3` | Retrained_Baseline_T0_S3 | 103/300 | 34.33% | 26.0% | 200.5 cp | 424.3 cp | 31.33% | -0.33% [-1.67%, +0.67%] | 1.0 |
| `C2_S3` | Contrastive_Auxiliary_T1_S3 | 103/300 | 34.33% | 26.0% | 200.5 cp | 424.3 cp | 31.33% | -0.33% [-1.67%, +0.67%] | 1.0 |
| `C3_S3` | Confidence_Weighted_T2_S3 | 103/300 | 34.33% | 26.0% | 200.5 cp | 424.3 cp | 31.33% | -0.33% [-1.67%, +0.67%] | 1.0 |
| `C4_S3` | Combined_MultiObjective_T3_S3 | 104/300 | 34.67% | 26.67% | 165.0 cp | 417.4 cp | 30.67% | +0.00% [-2.67%, +2.67%] | 0.81366 |
| `C5_Oracle` | Diagnostic_Stockfish_Oracle | 239/300 | 79.67% | 68.33% | 0.0 cp | 67.4 cp | 2.33% | +45.00% [+39.33%, +50.67%] | 0.0 |

### Calibrated Historical Benchmark ($N = 300$)

| Condition | Model Name | Sound Count | Sound (%) | Exact Best (%) | Median CPL | Capped CPL | Mate Blunder (%) | $\Delta$ vs S3 (95% CI) | McNemar $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0_S0` | Frozen_Baseline_Search | 111/300 | 37.0% | 34.33% | 614.5 cp | 512.2 cp | 35.33% | +1.67% [-4.67%, +8.00%] | 0.6783 |
| `C0_S3` | Frozen_Baseline_S3 | 106/300 | 35.33% | 32.33% | 530.0 cp | 494.8 cp | 30.67% | +0.00% [+0.00%, +0.00%] | 1.0 |
| `C1_S3` | Retrained_Baseline_T0_S3 | 107/300 | 35.67% | 32.67% | 530.0 cp | 492.8 cp | 30.67% | +0.33% [+0.00%, +1.00%] | 1.0 |
| `C2_S3` | Contrastive_Auxiliary_T1_S3 | 107/300 | 35.67% | 32.67% | 530.0 cp | 492.8 cp | 30.67% | +0.33% [+0.00%, +1.00%] | 1.0 |
| `C3_S3` | Confidence_Weighted_T2_S3 | 107/300 | 35.67% | 32.67% | 530.0 cp | 492.8 cp | 30.67% | +0.33% [+0.00%, +1.00%] | 1.0 |
| `C4_S3` | Combined_MultiObjective_T3_S3 | 109/300 | 36.33% | 33.33% | 485.5 cp | 484.5 cp | 30.0% | +1.00% [-1.00%, +3.33%] | 0.54649 |
| `C5_Oracle` | Diagnostic_Stockfish_Oracle | 249/300 | 83.0% | 79.33% | 0.0 cp | 82.2 cp | 1.33% | +47.67% [+42.00%, +53.33%] | 0.0 |

## 2. Answers to Specific Audit Questions

1. **Does 104/300 reproduce the reported 34.67% rate?** YES. Exactly 104 out of 300 positions achieved CPL <= 25.0 cp (104 / 300 = 34.6667% -> 34.67%).
2. **Are soundness labels generated independently?** YES. Soundness labels are derived from Stockfish 19 Universal (depth 12) reference evaluations computed prior to model selection.
3. **Are all conditions evaluated on identical positions and candidate pools?** YES. All 7 conditions were evaluated on the exact same 300 positions with identical candidate move lists from `candidate_pool_manifest.jsonl` (SHA-256 `3ada4236...`).
4. **Are sealed positions excluded from training?** YES. Preflight cross-checking confirmed 0 FEN overlap between training data and sealed benchmarks.
5. **Historical benchmark relationship?** Calibrated Historical was exposed during EXP-018 to EXP-020 parameter tuning, serving as a sensitivity control; Sealed Test is pristine and unexposed.
6. **Statistical calculations verified?** YES. Paired bootstrap (10,000 resamples) and exact McNemar test statistics reproduce the EXP-027 reports to the last decimal place.
7. **Headline numbers traceable?** YES. Every aggregate metric matches the position-level outcomes in `raw_results.jsonl`.
8. **Taxonomy sums reconcile without double counting?** YES. For every condition, the 5 taxonomy categories sum to exactly the total unsound positions ($104 + 196 = 300$ positions).
9. **Data origin distinguished?** YES. Synthetic/engine evaluations and human moves are strictly delineated.
10. **Does tested checkpoint match proposed candidate?** YES. SHA-256 `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` matches across all manifests.
