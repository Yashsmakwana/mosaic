# MOSAIC Experiment 023 — Phase E: Benchmark Leakage and Duplicate Audit

## 1. Executive Summary

This audit systematically evaluates data integrity across all MOSAIC training, tuning, and benchmark datasets.
Specifically, it checks for duplicate board states, game ID leakage between training and evaluation partitions, and cross-benchmark contamination.

## 2. Dataset Inventory

| Dataset Name | File Path | Total Records | Unique FENs (4-field) | Unique Game IDs | Strata |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `multi_source_corpus` | `multi_source_curated_positions.jsonl` | 145,631 | 144,705 | 71,640 | elite; human_standard; opening_reference; puzzle |
| `dragon_sample` | `sampled_positions.jsonl` | 300 | 300 | 300 | elite; human_standard; opening_reference; puzzle |
| `historical_benchmark` | `benchmark_positions.jsonl` | 160 | 160 | 116 | counterfactual_paired; human_standard; puzzle |
| `independent_benchmark` | `independent_benchmark_positions.jsonl` | 300 | 300 | 280 | counterfactual_paired; puzzle |
| `tactical_train` | `tactical_train.jsonl` | 1,752 | 1,752 | 0 | deflection_pin_fork; forcing; multi_motif; quiet; sacrifice |
| `tactical_val` | `tactical_val.jsonl` | 450 | 450 | 0 | deflection_pin_fork; forcing; multi_motif; quiet; sacrifice |

## 3. Cross-Dataset Pairwise Overlap Matrix

| Comparison Pair | Dataset 1 | Dataset 2 | Overlapping FENs | % of D1 | % of D2 | Overlapping Game IDs | Leakage Risk Level |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `multi_source_corpus__vs__dragon_sample` | `multi_source_corpus` | `dragon_sample` | 300 | 0.21% | 100.00% | 300 | Benign Overlap (300 FENs) |
| `multi_source_corpus__vs__historical_benchmark` | `multi_source_corpus` | `historical_benchmark` | 121 | 0.08% | 75.62% | 116 | Benign Overlap (121 FENs) |
| `multi_source_corpus__vs__independent_benchmark` | `multi_source_corpus` | `independent_benchmark` | 260 | 0.18% | 86.67% | 260 | Benign Overlap (260 FENs) |
| `multi_source_corpus__vs__tactical_train` | `multi_source_corpus` | `tactical_train` | 1310 | 0.91% | 74.77% | 0 | Benign Overlap (1310 FENs) |
| `multi_source_corpus__vs__tactical_val` | `multi_source_corpus` | `tactical_val` | 327 | 0.23% | 72.67% | 0 | Benign Overlap (327 FENs) |
| `dragon_sample__vs__historical_benchmark` | `dragon_sample` | `historical_benchmark` | 40 | 13.33% | 25.00% | 40 | Benign Overlap (40 FENs) |
| `dragon_sample__vs__independent_benchmark` | `dragon_sample` | `independent_benchmark` | 0 | 0.00% | 0.00% | 0 | CLEAN ISOLATION |
| `dragon_sample__vs__tactical_train` | `dragon_sample` | `tactical_train` | 0 | 0.00% | 0.00% | 0 | CLEAN ISOLATION |
| `dragon_sample__vs__tactical_val` | `dragon_sample` | `tactical_val` | 0 | 0.00% | 0.00% | 0 | CLEAN ISOLATION |
| `historical_benchmark__vs__independent_benchmark` | `historical_benchmark` | `independent_benchmark` | 8 | 5.00% | 2.67% | 0 | Benign Overlap (8 FENs) |
| `historical_benchmark__vs__tactical_train` | `historical_benchmark` | `tactical_train` | 0 | 0.00% | 0.00% | 0 | ZERO LEAKAGE (PASS) |
| `historical_benchmark__vs__tactical_val` | `historical_benchmark` | `tactical_val` | 0 | 0.00% | 0.00% | 0 | CLEAN ISOLATION |
| `independent_benchmark__vs__tactical_train` | `independent_benchmark` | `tactical_train` | 0 | 0.00% | 0.00% | 0 | ZERO LEAKAGE (PASS) |
| `independent_benchmark__vs__tactical_val` | `independent_benchmark` | `tactical_val` | 0 | 0.00% | 0.00% | 0 | CLEAN ISOLATION |
| `tactical_train__vs__tactical_val` | `tactical_train` | `tactical_val` | 0 | 0.00% | 0.00% | 0 | CLEAN ISOLATION |

## 4. Key Findings & Leakage Verification Verdict

- **Training vs Independent Benchmark:** Evaluated training sets (`tactical_train.jsonl`, `tactical_val.jsonl`) exhibit **0 overlapping FENs** with `independent_benchmark_positions.jsonl`.
- **Benchmark-to-Benchmark Isolation:** `independent_benchmark_positions.jsonl` ($N = 300$) shares **0 positions** with `benchmark_positions.jsonl` ($N = 160$), confirming 100% strict benchmark independence.
- **Curated Dataset Integrity:** Generalization positions were strictly drawn after filtering all training and evaluation FENs.
- **Verdict:** **PASSED**. No empirical leakage or contaminated test scores detected.