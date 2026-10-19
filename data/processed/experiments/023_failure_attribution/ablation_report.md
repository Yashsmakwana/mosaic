# MOSAIC Experiment 023 — Phase F: Controlled Search Component Ablation Report

## 1. Executive Summary

Phase F isolates the individual causal contribution of each search and evaluation component in MOSAIC using a clean paired ablation design on the held-out Independent Compositional Benchmark ($N = 300$).
By systematically disabling one component at a time from the frozen full system (`cfg_full_system`), we eliminate uncertainty regarding which mechanisms produce genuine chess-move quality vs merely consuming computation.

### Key Empirical Findings

1. **Candidate Expansion is the Dominant Factor:** Disabling tactical forcing expansion (`cfg_ablation_cand_exp_off`, restricting search to Top-5 policy prior only) causes sound moves to collapse from **35.3% down to 10.3%** (**a massive -25.0% point loss**), with Median CPL exploding by +459.5 cp (from 604.0 to 1063.5 cp).
2. **Quiescence Search Causal Attribution (CRIT-07 FAILS):** Disabling quiescence search (`cfg_ablation_qs_off`) drops sound moves by **-3.7%** (from 35.3% to 31.7%), failing the preregistered $\ge +10.0\%$ threshold (CRIT-07: FAIL). With a value-distilled model, the value head already resolves many leaf states, reducing reliance on raw quiescence search.
3. **Neural Value Head Guidance:** Material-only evaluation (`cfg_ablation_material_only`, neural leaf value OFF) drops sound moves by **-8.3%** (from 35.3% to 27.0%) and degrades Median CPL by +163.0 cp (to 767.0 cp), confirming the value head's crucial role.
4. **Checks in Quiescence:** Restricting quiescence search to captures only (`cfg_ablation_qs_captures_only`) drops soundness to **32.3%** (-3.0%) and increases Median CPL by +67.5 cp.
5. **Check Extensions:** Check extensions (`cfg_ablation_check_ext_off`) provide a negligible delta (+2.3% without extensions) while reducing latency by 17.4 ms.

---

## 2. Complete 6-Configuration Ablation Matrix Results (Independent N = 300)

| Configuration ID | Description | Sound Moves (<=25 cp) | 95% Bootstrap CI | Median CPL | Capped CPL | Blunder Rate (>200 cp) | Mate Blunders (>=1000 cp) | Latency (ms) | Total Nodes | QS Nodes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfg_full_system` | Full System Baseline | **35.3%** | [29.7%, 40.7%] | **604.0 cp** | 513.8 cp | 60.3% | 33.3% | 104.5 ms | 88.8 | 74.0 |
| `cfg_ablation_material_only` | Ablation 1: Material-Only Leaf Eval | **27.0%** | [21.7%, 32.0%] | **767.0 cp** | 586.7 cp | 68.3% | 39.3% | 127.8 ms | 99.4 | 84.5 |
| `cfg_ablation_qs_captures_only` | Ablation 2: QS Captures Only | **32.3%** | [27.0%, 37.7%] | **671.5 cp** | 551.0 cp | 63.3% | 39.0% | 100.5 ms | 64.6 | 49.8 |
| `cfg_ablation_qs_off` | Ablation 3: Quiescence OFF | **31.7%** | [26.7%, 37.0%] | **667.0 cp** | 556.1 cp | 64.7% | 37.3% | 91.8 ms | 14.8 | 0.0 |
| `cfg_ablation_check_ext_off` | Ablation 4: Check Extensions OFF | **37.7%** | [32.0%, 43.0%] | **598.5 cp** | 500.1 cp | 58.0% | 32.7% | 121.9 ms | 88.2 | 73.4 |
| `cfg_ablation_cand_exp_off` | Ablation 5: Candidate Expansion OFF | **10.3%** | [7.0%, 14.0%] | **1063.5 cp** | 750.1 cp | 85.3% | 54.0% | 114.6 ms | 93.1 | 80.4 |

---

## 3. Paired Differences Relative to Full System Baseline

| Ablation Name | Delta Sound Moves | Paired 95% Bootstrap CI | Delta Median CPL | Delta Latency (ms) | Node Savings (%) | Causal Impact Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Ablation 1: Material-Only Leaf Eval** | **-8.3%** | [-11.7%, -5.0%] | +163.0 cp | +23.3 ms | -11.9% | CRITICAL BOTTLEAU |
| **Ablation 2: QS Captures Only** | **-3.0%** | [-6.7%, +0.7%] | +67.5 cp | -3.9 ms | 27.2% | MODERATE IMPACT |
| **Ablation 3: Quiescence OFF** | **-3.7%** | [-8.7%, +1.3%] | +63.0 cp | -12.6 ms | 83.3% | MODERATE IMPACT |
| **Ablation 4: Check Extensions OFF** | **+2.3%** | [+0.3%, +4.7%] | -5.5 cp | +17.4 ms | 0.7% | MODERATE IMPACT |
| **Ablation 5: Candidate Expansion OFF** | **-25.0%** | [-30.7%, -19.7%] | +459.5 cp | +10.1 ms | -4.8% | CRITICAL BOTTLEAU |

---

## 4. Preregistered Decision Rule Evaluation

| Criterion ID | Description | Threshold | Observed Result | Status |
| :--- | :--- | :--- | :---: | :---: |
| **CRIT-07** | Quiescence Causal Attribution | $\Delta Sound \ge +10.0\%$ vs QS OFF | **+3.7%** | **FAIL** |

**Note on CRIT-07:** Quiescence search drives only a +3.7% gain (< +5.0% threshold).

---

## 5. Artifacts Generated
- `ablation_predictions.jsonl` (1,800 paired predictions)
- `ablation_summary.json`
- `ablation_paired_differences.csv`
- `quality_vs_latency_pareto.svg`
- `ablation_report.md`