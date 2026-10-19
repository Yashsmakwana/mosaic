# MOSAIC Experiment 026 — Architecture & Baseline Integrity Audit

**Audit Date:** October 11, 2026  
**Auditor:** MOSAIC Research Suite  
**Target:** Experiment 025 Baseline Reproduction & Selection Intelligence Architecture  
**Governed By:** `[[RULE-CLOSED-LOOP-WRITEBACK-01]]`, `[[RULE-AGENT-OPTIMAL-GRAPH-01]]`  

---

## 1. Executive Preflight Summary

Before initiating Experiment 026, an exhaustive preflight audit was conducted across the Experiment 025 codebase, artifacts, benchmark manifests, and raw position-level outcomes.

### Audit Verdict: **100% REPRODUCED & CERTIFIED**

All core metrics from Experiment 025 reproduced with zero numerical drift:
- Frozen G0 Baseline Sound Move Rate on Sealed Test ($N = 300$): **26.00% (78/300)**.
- Frozen G1 ($K = 5$) Candidate Sound Coverage on Sealed Test: **79.67% (239/300)**.
- Frozen G1 ($K = 5$) End-to-End Sound Move Rate: **31.67% (95/300)**.
- Diagnostic G6 Oracle End-to-End Sound Move Rate: **32.00% (96/300)**.
- McNemar test on discordant pairs ($b=22, c=5$): $\chi^2 = 9.4815, p = 0.00208$.

---

## 2. Benchmark Reconciliation & Arithmetic Partition Audit

The user preflight checklist requested reconciliation of reported partition counts across the benchmark hierarchy.

### Arithmetic Reconciliation:
The Master Generalization Pool comprises **500 unique positions**, partitioned as follows:
- **Development Partition (`dev`):** 100 positions (`experiments/exp025/data/exp025_dev_benchmark.jsonl`)
- **Validation Partition (`val`):** 100 positions (`experiments/exp025/data/exp025_val_benchmark.jsonl`)
- **Sealed Test Partition (`sealed_test`):** 300 positions (`experiments/exp025/data/exp025_sealed_test_benchmark.jsonl`)
- **Sum:** $100 + 100 + 300 = \mathbf{500}$ positions.

In addition, a separate **Calibrated Historical Track** of **300 positions** (`exp025_calibrated_historical_benchmark.jsonl`) was maintained strictly for longitudinal tracking against historical experiments (Exp 017–024).

### Overlap Cross-Audit:
Every partition was cross-checked using canonical 4-field FEN strings (`<piece_placement> <turn> <castling> <ep_square>`):
- `dev` vs `val`: **0 overlapping FENs**
- `dev` vs `sealed_test`: **0 overlapping FENs**
- `val` vs `sealed_test`: **0 overlapping FENs**
- `sealed_test` vs `training_corpus`: **0 overlapping FENs**
- `sealed_test` vs `calibrated_historical`: **0 overlapping FENs**

All partitions are cleanly separated, arithmetically reconciled, and cryptographically verified.

---

## 3. Raw Outcome & Statistical Verification

Independent recomputation from the raw JSONL records (`per_position_results.jsonl`, $N = 6,000$ records across 10 conditions and 2 benchmarks):

| Metric | Stated in Exp025 Report | Independent Raw Audit | Discrepancy |
| :--- | :---: | :---: | :---: |
| **G0 Sealed Sound Moves** | 26.00% (78/300) | 26.00% (78/300) | **0.00%** |
| **G0 Sealed Mate Blunders** | 39.67% (119/300) | 39.67% (119/300) | **0.00%** |
| **G1 Sealed Sound Moves** | 31.67% (95/300) | 31.67% (95/300) | **0.00%** |
| **G1 Sealed Mate Blunders** | 35.00% (105/300) | 35.00% (105/300) | **0.00%** |
| **G1 vs G0 Discordant Pairs** | $b=22, c=5$ | $b=22, c=5$ | **0 pairs** |
| **Both Sound Positions** | 73 positions | 73 positions | **0 positions** |
| **Both Unsound Positions** | 200 positions | 200 positions | **0 positions** |
| **G1 Coverage ($K = 5$)** | 79.67% (239/300) | 79.67% (239/300) | **0.00%** |
| **G6 Oracle Sound Moves** | 32.00% (96/300) | 32.00% (96/300) | **0.00%** |

### Statistical Verification:
- **Net Position Gain:** $22 - 5 = +17$ positions ($+5.67\%$ absolute).
- **Paired Bootstrap 95% CI:** $[+2.33\%, +9.00\%]$ (excludes zero).
- **Exact McNemar Test:** With Edwards continuity correction, $z = (|22 - 5| - 1) / \sqrt{27} = 16 / \sqrt{27} = 3.0792 \implies \chi^2 = 9.4815, p = 0.00208$.

---

## 4. Failure Class Calculation Audit & Taxonomy Refinement

In Exp025, errors were classified into 4 classes:
- **Class 1 (Generator Bottleneck):** Zero sound proposals in the uncapped generator pool. (Condition B: 55/300, 18.33%).
- **Class 2 (Budget Truncation):** Sound proposal generated uncapped, but discarded by budget $K = 5$. (Condition B: 6/300, 2.00%).
- **Class 3 (Misranking / Selector Failure):** At least one sound candidate was present in the final root pool $\mathcal{C}_K$, but the search and SoftMoE value head selected an unsound move. (Condition B: 144/300, 48.00%; Condition J: 183/300, 61.00%).
- **Class 4 (Horizon Truncation / Reference Anomaly):** Move appeared sound within search depth, but was refuted beyond search depth.

### Refinement for Experiment 026:
For Experiment 026, where the candidate pool is strictly **FROZEN** across all selectors (using G1 at $K = 5$), the failure classes are formally updated to:
1. **Class 1 (Generation Limit):** The frozen candidate pool contains zero sound moves ($\forall m \in \mathcal{C}, \text{CPL}(m) > 25\text{ cp}$). This is an invariant ceiling of the frozen pool (61 / 300 positions = 20.33%).
2. **Class 2 (Pure Ranking Failure):** At least one sound move exists in $\mathcal{C}$, but the selector ranks an unsound move above all sound moves without search intervention.
3. **Class 3 (Search Horizon / Cutoff Failure):** Bounded search re-ranks the candidates, but shallow minimax horizon truncation or quiescence cutoffs cause an unsound move to score higher than a sound move.
4. **Class 4 (Evaluation Anomaly / Indeterminate):** Reference evaluation discrepancy or ambiguous score boundary.
5. **Class 5 (Selector-Induced Severe Blunder):** The selector picks a move resulting in catastrophic material loss ($\text{CPL} > 200$) or forced mate ($\text{CPL} \ge 1000$).

---

## 5. Certification of Oracle & Feature Isolation

The audit verified:
1. Deployed search pipelines (`TacticalBoundedSearch`) contain **zero external engine calls**, zero network subprocesses, and zero lookahead to Stockfish evaluations.
2. In Condition J, G6 was used strictly as an offline diagnostic oracle (depth 12 Stockfish injection) to measure theoretical upper bounds.
3. In EXP-026, candidate generation is frozen before selector scoring. No selector will receive oracle features, ground-truth evaluations, or candidate lists that leak ranking order.

The baseline and experimental foundation are certified. Experiment 026 can proceed safely.
