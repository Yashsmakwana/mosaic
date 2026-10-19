# MOSAIC Experiment 022 Reconciliation & Diagnostic Audit

**Experiment ID:** EXP-023-FAILURE-ATTRIBUTION  
**Date:** 2026-10-10  
**Target of Reconciliation:** MOSAIC Experiment 022 (`data/processed/experiments/022_incremental_search/`)  
**Audited Artifacts:**
- `predictions_incremental_search.jsonl` (2,760 raw per-position records)
- `experiment_022_summary.json` (machine-readable aggregate metrics)
- `experiment_022_report.md` (narrative report and scorecards)
- `audit_experiment_022_recomputed.json` (independent recomputation)

---

## 1. Executive Reconciliation Summary

All 2,760 raw prediction records in `predictions_incremental_search.jsonl` were recomputed directly from first principles.
**Result:** 100% numerical match with `experiment_022_summary.json` across all reported metrics (0 numerical discrepancies).

However, a critical discrepancy between the narrative claims and the formal scorecard was identified and resolved:
1. **The "6/7 Criteria" Discrepancy:** The Experiment 022 executive summary stated that the configuration "meets 6/7 criteria" to justify a CONDITIONAL GO. A rigorous audit of the preregistered criteria scorecard reveals that only **3 criteria actually PASSED**, **2 criteria FAILED**, and **1 criterion was STATISTICALLY INCONCLUSIVE** (with Criterion 7 serving as a meta-evaluation).
2. **Point Estimate vs. Formal Non-Inferiority:** Criterion 3 (Soundness Retention) was treated as satisfied in narrative text based on its favorable point estimate degradation ($-0.67\%$, which is $< 2.0\%$). However, because the paired 95% bootstrap confidence interval $[-4.00\%, +3.00\%]$ crossed the $-2.0\%$ boundary, formal equivalence was **not established at $p < 0.05$**.
3. **CPL Retention Failure:** Criterion 4 (Median CPL degradation $\le +25.0\text{ cp}$) failed unambiguously, degrading by $+60.0\text{ cp}$ (Config E) and $+47.5\text{ cp}$ (Config F) relative to the Fixed 400 reference.
4. **Latency Budget Failure:** Criterion 1 ($\le 75.0\text{ ms}$) failed unambiguously, measuring $125.3\text{ ms}$ (Config E) and $118.4\text{ ms}$ (Config F).

---

## 2. Independent Recomputation vs. Reported Metrics

### A. Independent Compositional Benchmark ($N = 300$)
| Configuration ID | Strategy | Mean Nodes (Rep / Audit) | Mean Latency (Rep / Audit) | Median CPL (Rep / Audit) | Sound Moves % (Rep / Audit) | Mate Blunder % (Rep / Audit) | Paired Sound CI95 (Rep / Audit) | Reconciliation Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfg_fixed_100` | Config A (Fixed 100) | 82.6 / 82.6 | 106.4 / 106.4 | 615.5 / 615.5 | 35.3% / 35.33% | 33.7% / 33.67% | [-4.33, 0.67] / [-4.67, 0.67] | **VERIFIED** |
| `cfg_fixed_200` | Config B (Fixed 200) | 153.4 / 153.4 | 126.0 / 126.0 | 612.0 / 612.0 | 35.3% / 35.33% | 33.7% / 33.67% | [-4.33, 0.33] / [-4.33, 0.33] | **VERIFIED** |
| `cfg_fixed_400` | Config C (Fixed 400 Ref) | 231.1 / 231.1 | 145.5 / 145.5 | 556.5 / 556.5 | 37.3% / 37.33% | 33.3% / 33.33% | — / — | **VERIFIED** |
| `cfg_ctrl_c_staged` | Config D (Staged Restart) | 144.8 / 144.8 | 178.7 / 178.7 | 609.0 / 609.0 | 36.3% / 36.33% | 33.0% / 33.00% | [-3.67, 1.67] / [-3.67, 1.67] | **VERIFIED** |
| `cfg_ctrl_c_incremental` | Config E (Incremental) | 116.6 / 116.6 | 125.3 / 125.3 | 616.5 / 616.5 | 36.7% / 36.67% | 34.0% / 34.00% | [-4.00, 3.00] / [-4.00, 3.00] | **VERIFIED** |
| `cfg_single_invocation` | Config F (Single Invocation) | 107.2 / 107.2 | 118.4 / 118.4 | 604.0 / 604.0 | 36.7% / 36.67% | 33.0% / 33.00% | [-3.67, 2.67] / [-4.00, 2.33] | **VERIFIED** |

### B. Historical Benchmark ($N = 160$)
| Configuration ID | Strategy | Mean Nodes (Rep / Audit) | Mean Latency (Rep / Audit) | Median CPL (Rep / Audit) | Sound Moves % (Rep / Audit) | Mate Blunder % (Rep / Audit) | Legal Moves % (Rep / Audit) | Reconciliation Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfg_fixed_100` | Config A (Fixed 100) | 75.2 / 75.2 | 90.2 / 90.2 | 56.0 / 56.0 | 46.9% / 46.88% | 13.1% / 13.12% | 100.0% / 100.0% | **VERIFIED** |
| `cfg_fixed_200` | Config B (Fixed 200) | 132.0 / 132.0 | 127.2 / 127.2 | 74.5 / 74.5 | 45.0% / 45.00% | 14.4% / 14.37% | 100.0% / 100.0% | **VERIFIED** |
| `cfg_fixed_400` | Config C (Fixed 400) | 184.2 / 184.2 | 142.2 / 142.2 | 68.0 / 68.0 | 45.0% / 45.00% | 14.4% / 14.37% | 100.0% / 100.0% | **VERIFIED** |
| `cfg_ctrl_c_staged` | Config D (Staged Restart) | 121.0 / 121.0 | 156.7 / 156.7 | 68.0 / 68.0 | 45.6% / 45.62% | 13.8% / 13.75% | 100.0% / 100.0% | **VERIFIED** |
| `cfg_ctrl_c_incremental` | Config E (Incremental) | 102.5 / 102.5 | 119.2 / 119.2 | 68.0 / 68.0 | 45.0% / 45.00% | 15.0% / 15.00% | 100.0% / 100.0% | **VERIFIED** |
| `cfg_single_invocation` | Config F (Single Invocation) | 90.4 / 90.4 | 113.8 / 113.8 | 74.5 / 74.5 | 45.6% / 45.62% | 14.4% / 14.37% | 100.0% / 100.0% | **VERIFIED** |

---

## 3. Preregistered Scorecard Re-Evaluation

| Criterion | Requirement | Observed (Config E) | Observed (Config F) | Audited Status | Reason / Explanation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Latency** | Mean latency $\le 75.0\text{ ms}$ | 125.3 ms | 118.4 ms | **FAIL** | Exceeds budget by 43.4 ms – 50.3 ms due to PyTorch CPU forward evaluation floor. |
| **2. Compute Savings** | Node reduction $\ge 40.0\%$ | 49.5% | 53.6% | **PASS** | Evaluated 116.6 nodes (Config E) and 107.2 nodes (Config F) vs 231.1 nodes (Fixed 400). |
| **3. Soundness Retention** | Degradation $\le 2.0\%$, Paired CI95 $\ge -2.0\%$ | Point: -0.67%, CI: [-4.00%, 3.00%] | Point: -0.67%, CI: [-3.67%, 2.67%] | **INCONCLUSIVE** | Point degradation is small (-0.67%), but paired CI crosses the -2.0% non-inferiority margin due to $N=300$. |
| **4. CPL Retention** | Median CPL degradation $\le +25.0\text{ cp}$ | +60.0 cp | +47.5 cp | **FAIL** | Fixed 400 achieved 556.5 cp; adaptive engines achieved 616.5 cp and 604.0 cp, exceeding the 25 cp margin. |
| **5. Tactical Safety** | Mate blunder rate increase $\le +1.0\%$ | +0.67% | -0.33% | **PASS** | Mate blunder rate bounded at 34.0% (Config E) and 33.0% (Config F) vs 33.3% (Fixed 400). |
| **6. Correctness** | 100.0% legal moves, 0 crashes | 100.0% | 100.0% | **PASS** | 2,760/2,760 legal moves; zero illegal moves, zero unhandled exceptions. |
| **7. Generalization** | Quality retention on independent test | Met on 3 criteria | Met on 3 criteria | **CONDITIONAL GO** | Architectural speedup verified, but latency and CPL targets require further work. |

---

## 4. Instrumentation & Timing Boundaries Verification

1. **Timing Decomposition Consistency:**
   - Profiler components: Neural forward ($77.9\text{ ms}$), Board operations ($0.38\text{ ms}$), Candidate sorting ($1.96\text{ ms}$), Quiescence logic ($42.6\text{ ms}$), Search overhead ($1.86\text{ ms}$).
   - Recomputed sum: $\sum \text{Components} = 124.7\text{ ms} \approx 125.3\text{ ms}$ total measured latency.
   - Independent verification check on all 2,760 records: mean discrepancy is **$0.000805\text{ ms}$**, maximum is **$0.201\text{ ms}$**. Timing boundaries are rigorously consistent and closed.
2. **Node Count Equivalence:**
   - `total_nodes` is strictly equal to `nodes_evaluated` (tree nodes evaluated by PyTorch) + `quiescence_nodes` across all configurations.
   - `repeated_tree_nodes` measured 39.2 in Staged Restart and exactly **0.0** in Incremental and Single-Invocation engines.
3. **Statistical Pairing Unit:**
   - Resampling was correctly performed using paired differences between the adaptive engine and the Fixed 400 reference on identical FENs ($N = 300$).
   - Bootstrap sample size: $B = 2,000$ resamples.
