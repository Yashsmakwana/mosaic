# MOSAIC Experiment 024 — Data Lineage, Integrity, and Metric Audit Report

**Experiment ID:** EXP-024-DEEP-TACTICAL-VALUE-DISTILLATION  
**Audit Phase:** Phase 1 (Mandatory Data-Lineage & Integrity Verification)  
**Date:** 2026-10-10  
**Status:** Certified / Completed  
**Audit Decision:** **CONDITIONAL** (Confirmatory claims conditioned on newly partitioned held-out benchmark)

---

## 1. Candidate Coverage Metric Reconciliation (Phase 1.1)

### 1.1 The Source Contradiction in Experiment 023
In Experiment 023, two differing candidate-coverage numbers were reported across text and tables:
1. **72.7% (218 / 300 positions):** Cited in the Executive Summary and Candidate Coverage Table 1.
2. **73.7% (221 / 300 positions):** Cited in the Tolerance Spectrum Table 2 and the Ranking Oracle Condition 2 summary.
Additionally, exact-best-move coverage was interchangeably reported as **69.7%** (209 / 300) and **70.7%** (212 / 300).

### 1.2 Independent Recomputation from Raw Per-Position Records
We recovered all 300 position records in `data/processed/experiments/023_failure_attribution/candidate_coverage_predictions.jsonl` and audited the calculation pipeline in `scripts/audit_candidate_coverage.py`.

The contradiction arose from two conflicting definitions executed concurrently:
- **Definition A (Dataset String Membership):** Checked whether any candidate in the native pool appeared in `pos["sound_moves"]` (a pre-annotated list generated during benchmark construction). This evaluated to **218 / 300 = 72.67% (72.7%)**.
- **Definition B (Dynamic Engine Re-Evaluation):** Evaluated every candidate in the native pool against Stockfish 19 Universal (depth 12), computing exact centipawn loss ($CPL \le 25\text{ cp}$). This evaluated to **221 / 300 = 73.67% (73.7%)**.
- **Exact-Best-Move Discrepancy:**
  - `ref_best_uci in native_candidates`: exactly **209 / 300 = 69.67% (69.7%)**.
  - At least one candidate in pool with $CPL \le 0.0\text{ cp}$: **212 / 300 = 70.67% (70.7%)** (in 3 positions, an alternative legal move shared the top evaluation with CPL = 0.0).

### 1.3 Exact Identification of Discrepant Positions
The exactly identified positions where dynamic CPL satisfies the $\le 25\text{ cp}$ sound threshold but pre-annotated string membership failed are:
1. `comp017_271_cf017_06_anastasia_counter`: Root FEN `5r1k/5ppp/8/3N4/8/8/1Q4PP/6K1 w - - 1 1`. Move `b2f2` achieves $CPL = 0.0\text{ cp}$ (sound), but was omitted from the static string list.
2. `comp017_282_cf017_12_trapped_piece_base`: Root FEN `rn1qkbnr/pbpppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 2 3`. Move `h2h3` achieves $CPL = 16.0\text{ cp}$ ($\le 25\text{ cp}$, sound), but was omitted from the static string list.
3. `comp017_285_cf017_13_clearance_counter`: Root FEN `3r2k1/ppp2ppp/3p4/3P4/8/1B6/PP3PPP/4R1K1 w - - 0 1`. Move `e1e4` achieves $CPL = 25.0\text{ cp}$ ($\le 25\text{ cp}$, sound), but was omitted from the static string list.

### 1.4 Reconciled Candidate Coverage Ledger

| Benchmark Track | Denominator ($N$) | Legal Cand $\ge 1$ | Sound Move ($CPL \le 25$) | 95% Wilson CI | Exact Best Move (UCI) | 95% Wilson CI | Playable ($CPL \le 50$) | Zero Sound Cand | No Best Move (UCI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Benchmark Positions** | **300** | **300 (100.0%)** | **221 (73.67%)** | [68.4%, 78.3%] | **209 (69.67%)** | [64.2%, 74.6%] | 223 (74.33%) | **79 (26.33%)** | **91 (30.33%)** |
| `puzzle_independent` | 260 | 260 (100.0%) | 188 (72.31%) | [66.6%, 77.4%] | 179 (68.85%) | [63.0%, 74.1%] | 189 (72.69%) | 72 (27.69%) | 81 (31.15%) |
| `counterfactual_pair` | 40 | 40 (100.0%) | 33 (82.50%) | [68.1%, 91.3%] | 30 (75.00%) | [59.8%, 85.8%] | 34 (85.00%) | 7 (17.50%) | 10 (25.00%) |

**Candidate Pool Composition by Source:**
- Root native policy prior candidates (Top-3): average **2.99** moves/position.
- Added forcing candidates (legal checks & captures outside top-3): average **2.37** moves/position.
- Average combined candidate pool size: **5.37** moves/position.

---

## 2. Data Contamination and Provenance Audit (Phase 1.2)

### 2.1 Provenance Graph of Models and Datasets

```
[Raw Sources: Lichess DB rated 2018-01 / PGN Archives]
                      │
                      ▼
[multi_source_curated_positions.jsonl] (Exp 008, N = 145,631)
     │                     │                         │
     │ Filtered sample     │ Filtered exclusion      │ Filtered exclusion
     ▼                     ▼                         ▼
[sampled_positions.jsonl]  [tactical_train.jsonl]   [independent_benchmark.jsonl]
(Exp 009a, N = 300)        (Exp 018, N = 1,752)     (Exp 017/023, N = 300)
     │ (SGD Training)      │ (Value Head SGD)             │
     ▼                     ▼                              │
[moe_soft.pt] --------> [moe_tactical_value_only.pt]      │ (Repeated evaluation &
(Exp 011 Backbone)      (Baseline Value Checkpoint)       │  search tuning in Exp 017-023)
                                                          ▼
                                            [Hyperparameter / Search Tuning]
```

### 2.2 Cross-Dataset Overlap Matrix

Audited across both exact 6-field FEN (`board turn castling ep halfmove fullmove`) and canonical 4-field FEN (`board turn castling ep`):

| Dataset Pair | Dataset 1 ($N$) | Dataset 2 ($N$) | Exact 6-Field Overlap | % of D1 | % of D2 | Canonical 4-Field Overlap | Classification & Exposure Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `multi_source_corpus` vs `dragon_sample` | 145,023 | 300 | 300 | 0.21% | 100.0% | 300 | Benign Upstream Corpus (Sampling Source) |
| `multi_source_corpus` vs `historical_benchmark` | 145,023 | 160 | 121 | 0.08% | 75.62% | 121 | Benign Upstream Corpus (Sampling Source) |
| `multi_source_corpus` vs `independent_benchmark` | 145,023 | 300 | 260 | 0.18% | 86.67% | 260 | Benign Upstream Corpus (Sampling Source) |
| `multi_source_corpus` vs `tactical_train` | 145,023 | 1,752 | 1,310 | 0.90% | 74.77% | 1,310 | Benign Upstream Corpus (Sampling Source) |
| `multi_source_corpus` vs `tactical_val` | 145,023 | 450 | 327 | 0.23% | 72.67% | 327 | Benign Upstream Corpus (Sampling Source) |
| `dragon_sample` vs `historical_benchmark` | 300 | 160 | 40 | 13.33% | 25.00% | 40 | Calibration / Historical Evaluation Overlap |
| `dragon_sample` vs `independent_benchmark` | 300 | 300 | **0** | **0.00%** | **0.00%** | **0** | **CLEAN ISOLATION** |
| `dragon_sample` vs `tactical_train` | 300 | 1,752 | **0** | **0.00%** | **0.00%** | **0** | **CLEAN ISOLATION** |
| `dragon_sample` vs `tactical_val` | 300 | 450 | **0** | **0.00%** | **0.00%** | **0** | **CLEAN ISOLATION** |
| `historical_benchmark` vs `independent_benchmark` | 160 | 300 | **8** | **5.00%** | **2.67%** | **8** | **EVALUATION REUSE (8 positions leaked)** |
| `historical_benchmark` vs `tactical_train` | 160 | 1,752 | **0** | **0.00%** | **0.00%** | **0** | **CLEAN ISOLATION** |
| `historical_benchmark` vs `tactical_val` | 160 | 450 | **0** | **0.00%** | **0.00%** | **0** | **CLEAN ISOLATION** |
| `independent_benchmark` vs `tactical_train` | 300 | 1,752 | **0** | **0.00%** | **0.00%** | **0** | **CLEAN ISOLATION (Zero training leakage)** |
| `independent_benchmark` vs `tactical_val` | 300 | 450 | **0** | **0.00%** | **0.00%** | **0** | **CLEAN ISOLATION** |
| `tactical_train` vs `tactical_val` | 1,752 | 450 | **0** | **0.00%** | **0.00%** | **0** | **CLEAN ISOLATION (Group-disjoint)** |

### 2.3 Contamination Findings & Benchmark Renaming
1. **Model Weight Training Contamination:** **NONE.** The baseline checkpoint `moe_tactical_value_only.pt` was trained exclusively on `tactical_train.jsonl`, which shares exactly 0 positions with `independent_benchmark_positions.jsonl`.
2. **Historical Benchmark Contamination:** `independent_benchmark` shares **8 positions** with `historical_benchmark` (`benchmark_positions.jsonl`), contradicting the previous claim of 100% mutual benchmark isolation.
3. **Hyperparameter Selection Exposure:** Because `independent_benchmark_positions.jsonl` was repeatedly evaluated across Experiments 017 through 023 to guide search configuration decisions (beam width, check extensions, leaf evaluation weights), it is formally classified as a **Calibration / Tuning Benchmark**, NOT an untouched held-out evaluation test set.
4. **Action Taken for Experiment 024:**
   - The historical 300-position benchmark is renamed: `calibrated_compositional_benchmark`.
   - For confirmatory hypothesis testing in Phase 7, a **newly held-out, strictly unexposed test benchmark** (`clean_held_out_benchmark`) is partitioned from unexposed positions in `multi_source_curated_positions.jsonl` with 0 overlap with training, validation, or historical benchmarks.

---

## 3. Reference Reliability Audit (Phase 1.3)

### 3.1 Stockfish Depth-12 vs Depth-20 and Komodo Dragon Agreement
Recomputed from all 100 calibration records in `reference_reliability_predictions.jsonl`:
- **Stockfish D12 vs D20 Agreement:** Top-1 move matches in **96 / 100 positions = 96.00%** (95% Wilson CI: [90.1%, 98.9%]).
- **Stockfish D12 vs Komodo Dragon 3.3 Agreement:** Top-1 move matches in **96 / 100 positions = 96.00%** (95% Wilson CI: [90.1%, 98.9%]).
- **Mean Score Difference:** Top move $|SF_{D20} - SF_{D12}|$ mean = **189.5 cp**, median = **48.0 cp**, p90 = **552.0 cp**.
- **Soundness Flip Rate at 25 cp Boundary:** In only **1 / 100 positions (1.00%)** did the top move flip between sound ($\le 25\text{ cp}$) and unsound ($> 25\text{ cp}$) from D12 to D20 (95% Wilson CI: [0.2%, 5.4%]).
- **Catastrophic Blunder Verification:** Across 44 positions where MOSAIC committed an apparent blunder ($CPL \ge 800\text{ cp}$ at D12), exactly **0 / 44 (0.00%)** improved to a playable move ($CPL < 50\text{ cp}$) at D20. Apparent blunders are real blunders.

### 3.2 Stratum Breakdown and Confidence Intervals

| Position Stratum | Sample Size ($N$) | SF D12 vs D20 Agreement (%) | 95% Wilson CI | SF vs Dragon Agreement (%) | 95% Wilson CI | Soundness Flip Rate (%) | 95% Wilson CI | Mean Score Delta (cp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Calibration Positions** | **100** | **96.0%** | [90.1%, 98.9%] | **96.0%** | [90.1%, 98.9%] | **1.0%** | [0.2%, 5.4%] | 189.5 |
| `forcing_checks_captures` | 25 | 96.0% | [80.5%, 99.3%] | 96.0% | [80.5%, 99.3%] | 0.0% | [0.0%, 13.3%] | 133.0 |
| `quiet_strategic` | 20 | 100.0% | [83.9%, 100.0%] | 95.0% | [76.4%, 99.1%] | 5.0% | [0.9%, 23.6%] | 124.8 |
| `multi_motif_tactical` | 20 | 100.0% | [83.9%, 100.0%] | 100.0% | [83.9%, 100.0%] | 0.0% | [0.0%, 16.1%] | 67.7 |
| `mate_threats_kinghunts` | 15 | 100.0% | [79.6%, 100.0%] | 100.0% | [79.6%, 100.0%] | 0.0% | [0.0%, 20.4%] | 32.4 |
| `high_disagreement_blunder` | 10 | 100.0% | [72.2%, 100.0%] | 100.0% | [72.2%, 100.0%] | 0.0% | [0.0%, 27.8%] | 42.8 |
| `general_independent` | 6 | 83.3% | [43.6%, 97.0%] | 83.3% | [43.6%, 97.0%] | 0.0% | [0.0%, 39.0%] | 138.8 |
| `threshold_boundary` | 4 | 50.0% | [15.0%, 85.0%] | 50.0% | [15.0%, 85.0%] | 25.0% | [4.6%, 69.9%] | 2506.2 |

### 3.3 Critical Caveat: The Threshold Boundary Subgroup
Experiment 023 claimed high instability on "threshold boundary positions" based on a 50% shift. However, as documented above, this stratum contains only **$N = 4$ positions**.
With $N = 4$, the 95% confidence interval spans $[15.0\%, 85.0\%]$. **This subgroup is statistically underpowered and its conclusion cannot be generalized.**

---

## 4. Phase 1 Formal Decision

### Audit Decision: **CONDITIONAL**

**Grounds for Decision:**
1. **Candidate Coverage Reconciled:** The arithmetic discrepancy between 72.7% and 73.7% is completely resolved and verified at the position level.
2. **Model Training Isolation Confirmed:** `moe_tactical_value_only.pt` has 0 FEN leakage into the evaluation benchmark.
3. **Benchmark Independence Conditioned:** The existing 300-position benchmark has experienced repeated hyperparameter selection and search tuning across Experiments 017–023, and shares 8 positions with historical benchmark sets.
4. **Mandatory Execution Condition:** All primary confirmatory hypotheses (H1, H2, H3, H6) must be evaluated against a **newly held-out, strictly unexposed benchmark** partitioned in Phase 3. The historical 300-position benchmark shall be reported separately as a calibration/comparison track.
