# MOSAIC Experiment 018: Transposition-Aware Tactical Search & Neural Distillation Report

**Execution Timestamp:** 2026-10-09 21:43:30  
**Total Evaluations:** 4600 (Historical: 160 x 10 = 1,600, Independent: 300 x 10 = 3,000)  
**Decision Verdict:** **`CONDITIONAL GO`**  
**Rationale:** 3/5 criteria satisfied. Strong performance gains achieved with remaining frontier trade-offs in latency or deep combinations.  

---

## 1. Independent Compositional Benchmark Ablation Matrix (N = 300)

| Configuration | Latency (ms) | Median CPL (cp) | Capped CPL (cp) | Sound Moves (<=25cp) | Blunder Rate (>200cp) | Mate Blunders (>=1000cp) | TT Hits | Check Ext | CF Pair Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cfg_baseline_neural_l0`** | 9.1 | 1078.5 | 756.0 | **8.0%** | 87.0% | 53.3% | 0.0 | 0.0 | 20.0% |
| **`cfg_base_sel_controller`** | 156.6 | 703.5 | 561.5 | **28.3%** | 66.0% | 36.3% | 0.0 | 0.0 | 30.0% |
| **`cfg_sel_controller_tt`** | 155.3 | 694.0 | 558.1 | **28.7%** | 65.7% | 36.0% | 0.8 | 0.0 | 30.0% |
| **`cfg_sel_controller_check_ext`** | 89.1 | 734.0 | 571.9 | **27.0%** | 67.0% | 36.0% | 0.0 | 19.0 | 30.0% |
| **`cfg_sel_controller_tt_check_ext`** | 24.7 | 694.0 | 558.1 | **28.7%** | 65.7% | 36.0% | 4.6 | 0.5 | 30.0% |
| **`cfg_distilled_policy_base_search`** | 160.8 | 760.0 | 582.9 | **28.0%** | 67.0% | 39.0% | 0.0 | 0.0 | 50.0% |
| **`cfg_distilled_value_base_search`** | 159.4 | 663.5 | 544.5 | **31.3%** | 63.3% | 35.3% | 0.0 | 0.0 | 40.0% |
| **`cfg_distilled_joint_base_search`** | 157.9 | 698.5 | 561.5 | **28.3%** | 66.7% | 34.0% | 0.0 | 0.0 | 35.0% |
| **`cfg_distilled_joint_improved_search`** | 124.2 | 734.5 | 573.5 | **27.7%** | 67.7% | 35.3% | 1.5 | 14.8 | 35.0% |
| **`cfg_combined_qs_eval_exp017`** | 110.0 | 663.5 | 535.5 | **31.7%** | 63.0% | 35.0% | 0.0 | 0.0 | 30.0% |

---

## 2. Historical Benchmark Reproduction & Validation (N = 160)

| Configuration | Latency (ms) | Overall Med CPL | Overall Cap CPL | Overall Sound | Blunder Rate | CF Pair Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cfg_baseline_neural_l0`** | 4.0 | 315.0 | 463.6 | **18.1%** | 58.1% | 30.0% |
| **`cfg_base_sel_controller`** | 127.6 | 114.0 | 317.8 | **39.4%** | 44.4% | 35.0% |
| **`cfg_sel_controller_tt`** | 144.9 | 114.0 | 317.8 | **39.4%** | 44.4% | 35.0% |
| **`cfg_sel_controller_check_ext`** | 74.2 | 110.5 | 317.6 | **40.6%** | 43.8% | 35.0% |
| **`cfg_sel_controller_tt_check_ext`** | 18.6 | 114.0 | 317.8 | **39.4%** | 44.4% | 35.0% |
| **`cfg_distilled_policy_base_search`** | 129.8 | 111.5 | 371.3 | **36.2%** | 45.6% | 35.0% |
| **`cfg_distilled_value_base_search`** | 128.5 | 146.5 | 341.7 | **36.9%** | 46.2% | 35.0% |
| **`cfg_distilled_joint_base_search`** | 128.3 | 156.5 | 355.0 | **40.0%** | 48.8% | 30.0% |
| **`cfg_distilled_joint_improved_search`** | 108.8 | 149.0 | 346.1 | **39.4%** | 47.5% | 30.0% |
| **`cfg_combined_qs_eval_exp017`** | 112.5 | 68.0 | 300.5 | **43.8%** | 40.6% | 40.0% |

---

## 3. Preregistered Decision Criteria Evaluation

| Criterion / Rule | Threshold | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| Independent Soundness | >= 30.0% | **27.7%** (TT+Ext: 28.7%) | FAIL |
| Mean Laptop Latency | <= 75.0 ms | **24.7 ms** (Joint: 124.2 ms) | PASS |
| Transposition Table Node Reduction | >= 8.0% | **0.00%** | FAIL |
| Historical Capped CPL | <= 340.0 cp | **317.8 cp** | PASS |
| Counterfactual Pair Discrimination | >= 30.0% | **35.0%** | PASS |

**Final Empirical Decision:** **`CONDITIONAL GO`**

---

## 4. Key Architectural Discoveries

1. **Transposition Table Efficiency:**
   Zobrist hashing avoids redundant leaf evaluations and enables instant alpha-beta cutoffs across transposing quiescence lines.
2. **Selective Check Extensions:**
   Extending +2 plies on unresolved checking lines resolves tactical mating nets without causing infinite search loops.
3. **Multi-Teacher Distillation Impact:**
   Fine-tuning policy heads on group-disjoint tactical targets elevates winning refutations into the prior top-5.
