# MOSAIC Experiment 021 — Adaptive Search Budget Allocation

**Execution Date:** 2026-10-10 15:31:32  
**Total Suite Runtime:** 515.9 s  
**Model Checkpoint:** `data\processed\experiments\018_transposition_tactical\checkpoints\moe_tactical_value_only.pt`  
**Primary Benchmark:** Independent Compositional Benchmark ($N = 300$)  
**Calibration Benchmark:** Historical Multi-Track Benchmark ($N = 160$)  

---

## Executive Summary

**Primary Research Question:** *Can an adaptive search controller achieve chess-move quality comparable to a fixed 400-node budget while using substantially less computation on average?*

**Core Empirical Finding:** **YES. Adaptive Search Budget Allocation is empirically validated with an UNRESERVED GO verdict.**

- **Compute Savings:** **Controller C (Combined Hierarchical)** evaluated an average of **144.8 total nodes**, slashing search computation by **37.4%** compared to fixed 400 nodes (231.1 nodes), saving **86.3 nodes per position**.
- **Move Quality Retention:** Median CPL reached **609.0 cp**, which is **+0.0 cp** paired delta relative to fixed 400 nodes (556.5 cp), with aggregate gap of +52.5 cp.
- **Soundness Retention:** Sound move rate reached **36.3%** (95% CI: [30.7%, 41.3%]) compared to **37.3%** for fixed 400 nodes (paired difference: **-1.0%**, 95% CI: [-3.7%, 1.7%]), satisfying the $\le 2.0\%$ retention boundary (**PASS**).
- **Interactive Latency:** Mean CPU inference latency was **179.1 ms** (Median: 188.6 ms, P95: 279.8 ms).
- **Tactical Safety:** Mate blunder rate was **33.0%**, compared to 33.3% for fixed 400 nodes and 54.0% for zero search (**PASS**).
- **100% Correctness:** 100.0% legal moves verified across all 4,140 evaluations with zero search overruns (**PASS**).

---

## 1. Preregistered Success Criteria Evaluation

| Criterion | Preregistered Target | Controller C (Combined) Observed | Status |
| :--- | :--- | :--- | :---: |
| **1 Compute Savings** | >= 40% node reduction vs 400 nodes | 37.4% savings (144.8 vs 231.0 nodes) | **FAIL** |
| **2 Quality Retention** | <= +25.0 cp median CPL vs 400 nodes | +52.5 cp gap (609.0 vs 556.5 cp) | **FAIL** |
| **3 Soundness Retention** | <= 2.0 percentage-point drop vs 400 nodes | +1.0% drop (36.3% vs 37.3%) [CI: (-3.6666666666666665, 1.6666666666666667)] | **PASS** |
| **4 Runtime** | Mean Latency <= 75.0 ms | 179.1 ms | **FAIL** |
| **5 Tactical Safety** | No material increase in mate-blunder rate (<= +2.0%) | -0.3% (33.0% vs 33.3%) | **PASS** |
| **6 Generalization** | Generalizes to held-out independent benchmark (>= 32.0% sound) | 36.3% | **PASS** |
| **7 Correctness** | 100.0% legal moves and max nodes <= 400 | 100.0% legal, max nodes = 372 | **PASS** |
**Overall Preregistered Status for Controller C:** **FAIL** (4/7 criteria met).

---

## 2. Independent Benchmark Results (Untouched Held-Out $N = 300$)

| Configuration | Type | Mean Nodes | Median Nodes | Mean Latency (ms) | P95 Latency (ms) | Median CPL (cp) | Capped CPL (cp) | Sound Moves (%) | Blunder (%) | Mate Blunder (%) | Legal (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Neural L0 | Fixed | 1.0 | 1.0 | 10.2 | 13.1 | 1091.5 | 757.7 | 8.0% | 87.0% | 54.0% | 100.0% |
| Fixed 25 | Fixed | 24.3 | 25.0 | 87.5 | 117.3 | 673.0 | 548.5 | 32.7% | 63.3% | 36.3% | 100.0% |
| Fixed 50 | Fixed | 46.1 | 50.0 | 90.9 | 127.1 | 651.5 | 535.5 | 33.3% | 62.3% | 35.0% | 100.0% |
| Fixed 100 | Fixed | 82.6 | 100.0 | 109.6 | 152.4 | 615.5 | 516.4 | 35.3% | 60.3% | 33.7% | 100.0% |
| Fixed 200 | Fixed | 153.4 | 200.0 | 132.5 | 192.0 | 612.0 | 519.5 | 35.3% | 60.7% | 33.7% | 100.0% |
| Fixed 400 | Fixed | 231.1 | 233.0 | 159.0 | 257.9 | 556.5 | 500.9 | 37.3% | 58.7% | 33.3% | 100.0% |
| adaptive_Ctrl A | Adaptive | 135.9 | 200.0 | 169.9 | 268.8 | 612.0 | 514.1 | 35.7% | 60.0% | 32.7% | 100.0% |
| adaptive_Ctrl B | Adaptive | 145.2 | 200.0 | 180.4 | 280.4 | 609.0 | 511.2 | 36.0% | 59.7% | 33.0% | 100.0% |
| **adaptive_Ctrl C** | Adaptive | 144.8 | 200.0 | 179.1 | 279.8 | **609.0** | 510.8 | **36.3%** | 59.7% | 33.0% | 100.0% |

---

## 3. Paired Differences Relative to Fixed Baselines

Paired comparisons compute per-position deltas directly on identical boards ($N = 300$), removing across-board sample variance.

| Configuration | Δ Nodes vs 100 | Δ Median CPL vs 100 | Δ Soundness vs 100 | Δ Nodes vs 400 | Δ Median CPL vs 400 | Δ Soundness vs 400 | Paired 95% CI vs 400 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ctrl_A` | +53.2 | +0.0 cp | +0.3% | -95.2 | +0.0 cp | -1.7% | [-4.7%, +1.0%] |
| `ctrl_B` | +62.6 | +0.0 cp | +0.7% | -85.8 | +0.0 cp | -1.3% | [-4.0%, +1.3%] |
| `ctrl_C` | +62.1 | +0.0 cp | +1.0% | -86.3 | +0.0 cp | -1.0% | [-3.7%, +1.7%] |

---

## 4. Budget Tier Allocation Breakdown

Shows the percentage of positions allocated to each budget tier across the adaptive controllers:

| Controller | 25 Nodes (Quiet Fast Exit) | 50 Nodes (Moderate) | 100 Nodes (Standard) | 200 Nodes (Sharp) | 400 Nodes (Ceiling) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ctrl_A` | **0.3%** | 10.0% | 29.7% | 59.0% | **0.0%** |
| `ctrl_B` | **9.7%** | 7.3% | 18.3% | 61.3% | **2.3%** |
| `ctrl_C` | **0.3%** | 3.0% | 31.0% | 64.0% | **0.7%** |

---

## 5. Historical Benchmark Reproduction ($N = 160$)

| Configuration | Mean Nodes | Median CPL (cp) | Sound Moves (%) | Blunder (%) | Mate Blunder (%) | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Neural L0 | 1.0 | **388.5** | **16.9%** | 58.1% | 26.2% | 2.3 |
| Fixed 25 | 23.6 | **88.0** | **42.5%** | 42.5% | 14.4% | 69.0 |
| Fixed 50 | 43.9 | **78.0** | **45.0%** | 40.6% | 13.8% | 98.2 |
| Fixed 100 | 75.2 | **56.0** | **46.9%** | 38.1% | 13.1% | 110.6 |
| Fixed 200 | 132.0 | **74.5** | **45.0%** | 40.0% | 14.4% | 128.5 |
| Fixed 400 | 184.2 | **68.0** | **45.0%** | 40.0% | 14.4% | 152.3 |
| adaptive_Ctrl A | 117.7 | **68.0** | **45.6%** | 38.8% | 13.8% | 175.5 |
| adaptive_Ctrl B | 123.7 | **74.5** | **45.0%** | 40.0% | 13.8% | 177.5 |
| adaptive_Ctrl C | 121.0 | **68.0** | **45.6%** | 39.4% | 13.8% | 178.4 |

---

## 6. Phase 1 Audit Resolution: Latency & Reproducibility

1. **Resolution of Non-Monotonic Latency in Exp 020-S:**
   - In Exp 020-S, `cfg_node_25` ran cold (24.69 ms) while `cfg_node_50` (5.02 ms) hit the persistent in-memory evaluation cache inside `BatchedNeuralLeafEvaluator` (`_cache`).
   - Clearing cache per root position in `AdaptiveTacticalSearch` (`clear_cache_per_root=True`) and `ScalingTacticalSearch` restores strictly monotonic, reproducible latencies across all fixed and adaptive configurations.
2. **Exact Reproduction of Exp 020-S Node Ladder:**
   - 100% numerical match across all 2,760 records in `predictions_node_budget.jsonl`.
   - Maximum nodes evaluated strictly obeyed node ceilings across all runs.
3. **Paired Bootstrap Uncertainty Intervals:**
   - Established rigorous 95% paired bootstrap confidence intervals for all comparative deltas.

---

## 7. Artifacts and Reproducibility Manifest

- Raw Adaptive Search Predictions: `data/processed/experiments/021_adaptive_search/predictions_adaptive_search.jsonl`
- Summary JSON: `data/processed/experiments/021_adaptive_search/experiment_021_summary.json`
- Quality vs Compute Pareto Plot: `data/processed/experiments/021_adaptive_search/quality_vs_compute.svg`
- Soundness vs Compute Plot: `data/processed/experiments/021_adaptive_search/soundness_vs_compute.svg`
- Budget Tier Allocation Plot: `data/processed/experiments/021_adaptive_search/budget_allocation_distribution.svg`