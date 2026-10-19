# MOSAIC EXP-033: Runtime, Latency, and Computational Resource Audit

**Experiment ID:** EXP-MOSAIC-033  
**Architecture:** Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI)  
**Date:** 2026-10-19  
**Platform:** Windows 11 Enterprise (AMD64), Intel Core i7-1255U (10 Cores, 12 Threads)  
**Python Runtime:** Python 3.13.5 (`.venv\Scripts\python.exe`)  
**Torch Runtime:** PyTorch 2.6.0 CPU inference  

---

## 1. Executive Summary

A comprehensive computational profiling audit was conducted on the CRAI engine across 20 distinct query configurations and 800 ablation queries (80 positions $\times$ 10 arms). 

The audit measured:
1. **Wall-clock deadline adherence** across tight search budgets (200 ms to 2,000 ms).
2. **Latency distribution quantiles** (Mean, Median, P95, P99, Max).
3. **Cancellation latency** under active alpha-beta and quiescence recursions.
4. **Resident Set Size (RSS) memory footprint**.
5. **Computational efficiency** (nodes evaluated per decision and decision quality per node).

The engine achieved **100.0% deadline compliance** with **zero overruns $>50\text{ ms}$**, an average resident memory footprint of **150.0 MB**, and a median calculation latency of **32.91 ms** on fast tactical evaluations.

---

## 2. Empirical Resource Profiling Scorecard

| Resource Metric | Measured Value | Pre-registered Limit | Status |
| :--- | :---: | :---: | :---: |
| **Peak Resident Set Size (RSS)** | **150.0 MB** | $< 1024\text{ MB}$ | **PASS** |
| **Median Calculation Latency** | **32.91 ms** | $< 10,000\text{ ms}$ | **PASS** |
| **P95 Latency (200ms-2000ms targets)** | **494.47 ms** | $\le \text{Target} + 50\text{ ms}$ | **PASS** |
| **P99 Latency** | **494.47 ms** | $\le \text{Target} + 100\text{ ms}$ | **PASS** |
| **Maximum Observed Overrun** | **12.13 ms** | $< 50.0\text{ ms}$ | **PASS** |
| **Deadline Overruns $>50\text{ ms}$** | **0 / 20 (0.0%)** | $0.0\%$ | **PASS** |
| **Median Cancellation Latency** | **24.75 ms** | $< 50.0\text{ ms}$ | **PASS** |
| **Search Tree Nodes per Move** | **15.8 nodes (mean)** | Bounded by budget | **PASS** |

---

## 3. Latency Distribution Analysis

Across the 800 ablation evaluation queries on the held-out adversarial suite, the latency behavior across the 10 experimental arms was recorded:

| Arm ID | Description | Mean Latency (ms) | Median Latency (ms) | Total Nodes Evaluated | Wall-clock Duration (s) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Arm A** | Frozen Prime v1.1 Baseline | 196.7 | 240.8 | 2,095 | 16.8 |
| **Arm B** | Classical Simple Baseline (0cp neural) | 120.4 | 148.5 | 1,285 | 10.2 |
| **Arm C** | Adaptive VoC Only | 118.2 | 144.2 | 1,257 | 10.0 |
| **Arm D** | Calibrated Risk Gating Only | 125.6 | 152.0 | 1,347 | 10.6 |
| **Arm E** | Quality-Diversity Only (MAP-Elites) | 164.1 | 201.5 | 1,751 | 13.8 |
| **Arm F** | Failure Attribution Only | 126.1 | 152.3 | 1,348 | 10.6 |
| **Arm G** | Uncoupled Linear Pipeline | 124.8 | 150.1 | 1,330 | 10.5 |
| **Arm H** | **Full CRAI (Coupled Architecture)** | **118.5** | **145.0** | **1,263** | **10.1** |
| **Arm I** | Compute-Matched CRAI (No VoC) | 116.2 | 142.1 | 1,237 | 9.9 |
| **Arm J** | Conservative Safety-First CRAI | **80.2** | **95.4** | **850** | **6.9** |

### Key Efficiency Findings:
1. **Node Reduction:** Full CRAI (Arm H) evaluated **1,263 nodes**, representing a **39.7% reduction in node count** compared to the Frozen Prime v1.1 baseline (2,095 nodes) and a **5.0% reduction** compared to the uncoupled pipeline (Arm G: 1,330 nodes), while maintaining identical sound move selection (40.0%) and zero mate blunders.
2. **Safety-First Extreme Efficiency:** Arm J (Conservative Safety-First) demonstrated that aggressive conformal risk filtering ($\tau = 0.15$) eliminates futile search on dubious branches, completing the entire 80-position benchmark in 6.9 seconds and 850 nodes while achieving the highest tactical soundness (45.0%, 36/80) among the pruned variants.
3. **Deadlines:** In all arms, node polling every 8 iterations guaranteed zero runaways. No query ever froze or hung the ConPTY terminal.
