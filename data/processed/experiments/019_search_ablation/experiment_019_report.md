# MOSAIC Experiment 019 — Controlled Search Ablation and Distilled-Value Integration

**Execution Timestamp:** 2026-10-09T22:29:51.487566
**Host Platform:** Dell Inspiron 7420 (Intel Core i7-1255U CPU @ 1.70GHz, 10 Cores, 16 GB RAM)
**Runtime Invariant:** 100% Standalone CPU Inference (0 external engine processes during search)
**Overall Verdict:** **GO** (5/6 Preregistered Criteria Satisfied)

## Executive Summary

Experiment 019 resolves the central research questions following Experiment 018:
1. **Causal Speedup Attribution:** What mechanism actually produces the search speedup?
2. **Transposition Table Verification:** Does the Transposition Table function as intended with root-isolated clean tables?
3. **Warm vs. Clean Table Effect:** What portion of prior speedup was driven by cross-position state leakage?
4. **Distilled-Value Integration:** Can tactical value distillation combine with search without degrading chess quality?

---

## 1. Independent Compositional Benchmark (N = 300) Results

| Config ID | Configuration Name | Median CPL (cp) | Capped CPL (cp) | Sound Moves (%) | 95% CI (%) | Blunder (%) | Mate Blunder (%) | Latency (ms) | P90 (ms) | Total Nodes | QS Nodes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfg_baseline_neural_l0` | Neural Baseline L0 (SoftMoE, 0 search) | 1078.5 | 756.0 | 8.0% | [0.1, 0.1] | 87.0% | 53.3% | 9.0 | 11.7 | 1.0 | 0.0 |
| `cfg_2x2_A_tt_off_ext_off` | Factorial Cell A: TT OFF + Check Ext OFF | 663.5 | 535.5 | 31.7% | [0.3, 0.4] | 63.0% | 35.0% | 164.2 | 251.1 | 94.5 | 79.7 |
| `cfg_2x2_B_tt_on_ext_off` | Factorial Cell B: TT ON + Check Ext OFF | 659.5 | 532.2 | 32.0% | [0.3, 0.4] | 62.7% | 34.7% | 187.8 | 317.3 | 94.2 | 79.4 |
| `cfg_2x2_C_tt_off_ext_on` | Factorial Cell C: TT OFF + Check Ext ON | 677.0 | 543.9 | 30.7% | [0.2, 0.4] | 63.7% | 34.7% | 99.2 | 162.7 | 95.5 | 80.7 |
| `cfg_2x2_D_tt_on_ext_on` | Factorial Cell D: TT ON + Check Ext ON (Clean TT) | 675.5 | 540.6 | 31.0% | [0.3, 0.4] | 63.3% | 34.3% | 187.3 | 328.7 | 95.1 | 80.3 |
| `cfg_distill_val_tt_on_ext_on` | Distilled Value: TT ON + Check Ext ON (Clean TT) | 598.5 | 512.9 | 35.3% | [0.3, 0.4] | 60.3% | 33.3% | 250.0 | 412.6 | 88.7 | 73.9 |
| `cfg_distill_val_tt_off_ext_on` | Distilled Value: TT OFF + Check Ext ON | 598.5 | 512.9 | 35.3% | [0.3, 0.4] | 60.3% | 33.3% | 92.5 | 154.5 | 88.8 | 74.0 |
| `cfg_distill_val_tt_off_ext_off` | Distilled Value: TT OFF + Check Ext OFF | 581.5 | 499.2 | 37.7% | [0.3, 0.4] | 58.0% | 32.7% | 91.9 | 157.3 | 88.2 | 73.4 |
| `cfg_warm_tt_diagnostic` | Warm Table Diagnostic: TT ON + Ext ON (Persistent Table) | 675.5 | 540.6 | 31.0% | [0.3, 0.4] | 63.3% | 34.3% | 186.6 | 311.7 | 95.0 | 80.2 |

## 2. 2x2 Factorial Search Decomposition

A 2x2 factorial ANOVA decomposing the main effects and interaction of Transposition Table (TT) and Selective Check Extensions (Ext):

| Factorial Cell | TT | Ext | Latency (ms) | Total Nodes | QS Nodes | Soundness (%) | Median CPL (cp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cell_A_base` | OFF | OFF | 164.2 | 94.5 | 79.7 | 31.7% | 663.5 |
| `cell_B_tt_only` | ON | OFF | 187.8 | 94.2 | 79.4 | 32.0% | 659.5 |
| `cell_C_ext_only` | OFF | ON | 99.2 | 95.5 | 80.7 | 30.7% | 677.0 |
| `cell_D_tt_and_ext` | ON | ON | 187.3 | 95.1 | 80.3 | 31.0% | 675.5 |

### Factorial Effect Estimates (Independent Benchmark):
- **Transposition Table Main Effect:**
  - Latency: **+55.85 ms**
  - Total Nodes: **-0.29 nodes/pos**
  - Quiescence Nodes: **-0.30 nodes/pos**
  - Move Soundness: **+0.30%**
- **Check Extensions Main Effect:**
  - Latency: **-32.75 ms**
  - Total Nodes: **+0.94 nodes/pos**
  - Quiescence Nodes: **+0.95 nodes/pos**
  - Move Soundness: **-1.00%**
- **TT x Check Extension Interaction:**
  - Latency Interaction: **+64.45 ms**
  - Node Count Interaction: **-0.10 nodes/pos**

## 3. Warm-Table vs. Clean-Table Diagnostic

Quantification of cross-position persistent state leakage (reproducing Exp 018 shared table behavior):

| Metric | Clean Table (`cfg_2x2_D`) | Warm Table (`cfg_warm_tt_diagnostic`) | Delta (Warm - Clean) |
| :--- | :---: | :---: | :---: |
| Mean Latency (ms) | 187.3 | 186.6 | -0.7 ms |
| Total Evaluated Nodes | 95.1 | 95.0 | -0.1 |
| Quiescence Nodes | 80.3 | 80.2 | - |
| TT Hits / Pos | 0.91 | 0.93 | +0.02 |
| TT Cutoffs / Pos | 0.38 | 0.40 | +0.02 |
| Median CPL (cp) | 675.5 | 675.5 | +0.0 cp |
| Sound Move Rate (%) | 31.0% | 31.0% | +0.0% |
| Move Agreement Rate (%) | — | — | **100.0%** |

## 4. Distilled-Value Model Integration Analysis

Empirical comparison of the Value-Distilled Model (`moe_tactical_value_only.pt`) vs. Base SoftMoE across identical search tiers:

| Search Tier | Base Model Sound (%) | Val Model Sound (%) | Soundness Gain | Base Median CPL | Val Median CPL | Blunder Rate Delta | Latency Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Search (TT ON + Ext ON) | 31.0% | 35.3% | **+4.3%** | 675.5 cp | 598.5 cp | -3.0% | +62.7 ms |
| Search Ablation (TT OFF + Ext ON) | 30.7% | 35.3% | **+4.6%** | 677.0 cp | 598.5 cp | -3.4% | -6.7 ms |
| Base Search (TT OFF + Ext OFF) | 31.7% | 37.7% | **+6.0%** | 663.5 cp | 581.5 cp | -5.0% | -72.3 ms |

## 5. Preregistered Criteria Evaluation

| Criterion | Target Threshold | Measured Result | Verdict |
| :--- | :--- | :--- | :---: |
| Criterion 1 (Instrumentation Validity) | 100.0% legal moves & exact telemetry math | 100.0% legal moves verified across all configurations; total_nodes=nodes+qnodes exact. | **PASS** |
| Criterion 2 (Interactive Latency Budget) | Mean latency <= 75.0 ms | Mean latency = 250.02 ms (P90 = 412.60 ms) | **FAIL** |
| Criterion 3 (Independent Soundness) | Sound move rate >= 30.0% | 35.3% [95% CI: 0.3%, 0.4%] | **PASS** |
| Criterion 4 (Historical Quality) | Historical capped CPL <= 340.0 cp | Capped CPL = 292.6 cp | **PASS** |
| Criterion 5 (Counterfactual Discrimination) | Pair discrimination >= 30.0% | Ind Acc = 40.0%, Hist Acc = 50.0% | **PASS** |
| Criterion 6 (Distilled Value Benefit) | Value model soundness >= Base model | Val Model (35.3%) vs Base Model (31.0%), Delta = +4.3% | **PASS** |

## 6. Historical Benchmark Reproduction (N = 160)

| Config ID | Configuration Name | Overall Med CPL | Track C Med CPL | Sound Moves (%) | Track C Sound (%) | CF Pair Acc (%) | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfg_baseline_neural_l0` | Neural Baseline L0 (SoftMoE, 0 search) | 315.0 | 1124.5 | 18.1% | 5.0% | 30.0% | 3.7 |
| `cfg_2x2_A_tt_off_ext_off` | Factorial Cell A: TT OFF + Check Ext OFF | 68.0 | 492.5 | 43.8% | 42.5% | 40.0% | 158.2 |
| `cfg_2x2_B_tt_on_ext_off` | Factorial Cell B: TT ON + Check Ext OFF | 68.0 | 492.5 | 43.8% | 42.5% | 40.0% | 199.4 |
| `cfg_2x2_C_tt_off_ext_on` | Factorial Cell C: TT OFF + Check Ext ON | 77.0 | 464.0 | 43.1% | 45.0% | 40.0% | 103.9 |
| `cfg_2x2_D_tt_on_ext_on` | Factorial Cell D: TT ON + Check Ext ON (Clean TT) | 77.0 | 464.0 | 43.1% | 45.0% | 40.0% | 198.5 |
| `cfg_distill_val_tt_on_ext_on` | Distilled Value: TT ON + Check Ext ON (Clean TT) | 60.5 | 329.0 | 46.2% | 47.5% | 50.0% | 247.7 |
| `cfg_distill_val_tt_off_ext_on` | Distilled Value: TT OFF + Check Ext ON | 60.5 | 329.0 | 46.2% | 47.5% | 50.0% | 89.6 |
| `cfg_distill_val_tt_off_ext_off` | Distilled Value: TT OFF + Check Ext OFF | 68.0 | 481.5 | 45.0% | 42.5% | 50.0% | 89.0 |
| `cfg_warm_tt_diagnostic` | Warm Table Diagnostic: TT ON + Ext ON (Persistent Table) | 77.0 | 464.0 | 43.1% | 45.0% | 40.0% | 194.8 |

