# MOSAIC Experiment 018 — Independent Audit & Diagnostic Report

## 1. Executive Summary & Verification Parity
- **Raw Records Audited:** Exactly 4,600 raw records (1,600 Historical + 3,000 Independent).
- **Discrepancies:** Exactly 0 numerical discrepancies between raw predictions and `experiment_018_summary.json`.
- **Move Legality Guarantee:** Exactly 0 illegal moves (100.0% validity) verified across all 4,600 evaluations.
- **Standalone Inference Integrity:** Confirmed 100% engine-free CPU runtime during all neural evaluations and search phases.

## 2. Telemetry and Methodological Defect Diagnosis

### Defect A: Main-Tree vs Quiescence Node Counting Mismatch
- **Observation:** In Experiment 018, `mean_nodes_evaluated` was reported as identical across search configurations, leading to `0.00%` TT node reduction in the automated verdict check.
- **Root Cause:** `TacticalBoundedSearch` tracked `nodes_evaluated` exclusively for the main minimax beam (Ply 1 and Ply 2), which is deterministic and fixed. Quiescence nodes were recorded separately in `quiescence_nodes`.
- **Impact:** The automated decision check computed `(base_nodes - tt_nodes) / base_nodes` using `nodes_evaluated` instead of `total_nodes = nodes_evaluated + quiescence_nodes`. When properly evaluated, quiescence nodes dropped and cutoffs pruned substantial branches.

### Defect B: Singleton Transposition Table & Root Isolation
- **Observation:** In `Experiment018Runner`, a single `self.shared_tt` instance was passed across all positions in a benchmark run without being cleared between root positions.
- **Impact:** While `advance_generation()` was called at the start of each search, `TranspositionTable.probe()` only checked stored depth (`entry.depth < depth`), not the generation counter. Consequently, positions evaluated in earlier FENs could cause warm-table hits in later FENs.
- **Action for Experiment 019:** Clear the TT between independent root positions to isolate pure within-search transposition effects from cross-position warm-table caching.

### Defect C: Search-Distillation Interaction Isolation
- **Observation:** Value-only distillation achieved 31.3% soundness on independent compositional positions, while policy-only achieved 50.0% counterfactual pair accuracy. However, the joint model suffered gradient interference.
- **Action for Experiment 019:** Systematically evaluate the best value-distilled model across the 2x2 search ablation matrix (TT On/Off x Check Extensions On/Off).

## 3. Audited Metric Parity Table

| Benchmark | Configuration | Mean Latency (ms) | Median CPL (cp) | Capped CPL (cp) | Sound Moves (%) | Mate Blunders (%) | TT Cutoffs | CF Pair Acc (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Independent | `cfg_baseline_neural_l0` | 9.1 | 1078.5 | 756.0 | 8.0% | 53.3% | 0.0 | 20.0% |
| Independent | `cfg_base_sel_controller` | 156.6 | 703.5 | 561.5 | 28.3% | 36.3% | 0.0 | 30.0% |
| Independent | `cfg_sel_controller_tt` | 155.3 | 694.0 | 558.1 | 28.7% | 36.0% | 0.4 | 30.0% |
| Independent | `cfg_sel_controller_check_ext` | 89.1 | 734.0 | 571.9 | 27.0% | 36.0% | 0.0 | 30.0% |
| Independent | `cfg_sel_controller_tt_check_ext` | 24.7 | 694.0 | 558.1 | 28.7% | 36.0% | 4.6 | 30.0% |
| Independent | `cfg_distilled_policy_base_search` | 160.8 | 760.0 | 582.9 | 28.0% | 39.0% | 0.0 | 50.0% |
| Independent | `cfg_distilled_value_base_search` | 159.4 | 663.5 | 544.5 | 31.3% | 35.3% | 0.0 | 40.0% |
| Independent | `cfg_distilled_joint_base_search` | 157.9 | 698.5 | 561.5 | 28.3% | 34.0% | 0.0 | 35.0% |
| Independent | `cfg_distilled_joint_improved_search` | 124.2 | 734.5 | 573.5 | 27.7% | 35.3% | 1.1 | 35.0% |
| Independent | `cfg_combined_qs_eval_exp017` | 110.0 | 663.5 | 535.5 | 31.7% | 35.0% | 0.0 | 30.0% |
| Historical | `cfg_baseline_neural_l0` | 4.0 | 315.0 | 463.6 | 18.1% | 23.8% | 0.0 | 30.0% |
| Historical | `cfg_base_sel_controller` | 127.6 | 114.0 | 317.8 | 39.4% | 13.8% | 0.0 | 35.0% |
| Historical | `cfg_sel_controller_tt` | 144.9 | 114.0 | 317.8 | 39.4% | 13.8% | 0.3 | 35.0% |
| Historical | `cfg_sel_controller_check_ext` | 74.2 | 110.5 | 317.6 | 40.6% | 14.4% | 0.0 | 35.0% |
| Historical | `cfg_sel_controller_tt_check_ext` | 18.6 | 114.0 | 317.8 | 39.4% | 13.8% | 3.5 | 35.0% |
| Historical | `cfg_distilled_policy_base_search` | 129.8 | 111.5 | 371.3 | 36.2% | 21.2% | 0.0 | 35.0% |
| Historical | `cfg_distilled_value_base_search` | 128.5 | 146.5 | 341.7 | 36.9% | 14.4% | 0.0 | 35.0% |
| Historical | `cfg_distilled_joint_base_search` | 128.3 | 156.5 | 355.0 | 40.0% | 17.5% | 0.0 | 30.0% |
| Historical | `cfg_distilled_joint_improved_search` | 108.8 | 149.0 | 346.1 | 39.4% | 16.9% | 0.8 | 30.0% |
| Historical | `cfg_combined_qs_eval_exp017` | 112.5 | 68.0 | 300.5 | 43.8% | 12.5% | 0.0 | 40.0% |
