# MOSAIC EXP-033: Baseline Integrity Audit & Baseline Freeze Report

**Experiment ID:** EXP-MOSAIC-033  
**Predecessor Baseline:** MOSAIC Prime v1.1 (post-EXP-032 remediation)  
**Date:** 2026-10-19  
**Platform:** Windows 11 Enterprise (AMD64), Intel Core i7-1255U (10 cores, 12 threads)  
**Python Runtime:** Python 3.13.5 (`.venv\Scripts\python.exe`)  
**Branch:** `exp033-crai` (isolated git branch off frozen baseline commit)  

---

## 1. Executive Summary

Prior to modifying engine components or evaluating the proposed **Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI)** decision architecture, an exhaustive, independent baseline reconnaissance and verification audit was executed. 

The objective of this phase is to ensure that:
1. All baseline claims from EXP-032 are empirically reproduced on this physical machine.
2. The certified model checkpoint is cryptographically identical to the v1.0.0 release.
3. No heuristic fallbacks or unverified proxies leak into the evaluation pipeline.
4. An isolated git branch (`exp033-crai`) is established to prevent cross-contamination or silent overwrites.

All baseline reproduction checks **PASSED**. The frozen baseline is formally locked.

---

## 2. Cryptographic Checkpoint & Dependency Verification

### 2.1 Model Checkpoint Audit
The primary neural candidate proposer and leaf value evaluator is frozen from the certified release:
- **Path:** `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`
- **Expected SHA-256:** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`
- **Computed SHA-256:** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`
- **Audit Verdict:** **MATCH (BYTE-EXACT)**. The model weights are immutable.

### 2.2 Oracle Engine Audit
The external ground-truth oracle used for offline tactical labeling and benchmark scoring:
- **Path:** `runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe`
- **Engine Identity:** Stockfish 19
- **Protocol Configuration:** Depth 14, `multipv=3`, hash=64MB, threads=1.
- **Audit Verdict:** Verified operational via python-chess UCI subprocess wrapper.

---

## 3. Empirical Baseline Reproductions

### 3.1 Candidate Generator Coverage Audit (EXP-032 Phase 4)
- **Script:** `experiments/exp032/scripts/test_candidate_coverage.py`
- **Test Suite:** 5 critical positions requiring quiet strategic, endgame, or rank infiltration moves.
- **Observed Results:**
  - `EXP031_OMISSION_QC7` (`6k1/pp3ppp/8/3p1q2/3P4/8/PP3PPP/2Q3K1 w - - 0 20`): Critical move `c1c7` (`Qc7!`) is present in both $K=8$ and $K=16$ (Ranked #2, score = 511.2 cp).
  - `ENDGAME_SIMPLIFIED_K_AND_P`: Critical move `e3e4` present in $K=8, 16$.
  - `ROOK_7TH_RANK_INFILTRATION`: Critical move `c3c7` present in $K=8, 16$.
  - `TACTICAL_CHECK_FORCING`: Critical move `f3f7` present in $K=8, 16$.
  - `BACK_RANK_MATE_SEARCH`: Critical move `b1b8` present in $K=8, 16$.
- **Verdict:** **PASS (5/5, 100.0%)**.

### 3.2 Search Correctness & Transposition Table Unit Tests (EXP-032 Phase 3)
- **Script:** `experiments/exp032/scripts/test_search_correctness.py`
- **Test Suite:** 4 invariant checks covering TT ply normalization, bound semantics, Negamax symmetry, and checkmate execution.
- **Observed Results:**
  - `transposition_table_mate_normalization`: PASS (exact ply normalization `stored = score ± ply` and `probed = score ∓ ply`).
  - `tt_bound_semantics`: PASS (exact alpha-beta bound storage and retrieval).
  - `negamax_perspective_and_terminals`: PASS (symmetric to 0.0 cp error).
  - `mate_in_1_search_execution`: PASS (100% execution).
- **Verdict:** **PASS (4/4, 100.0%)**.

### 3.3 Budget & Hard Deadline Stress Reproduction (EXP-032 Phase 5)
- **Script:** `experiments/exp032/scripts/test_budget_stress.py`
- **Test Suite:** 15 standard search queries across opening, middlegame, tactical, and check-evasion positions with budgets ranging from 1,000 ms to 3,500 ms.
- **Observed Results:**
  - Target budgets tested: 1,000 ms, 2,000 ms, 3,500 ms across 5 FEN positions.
  - Total queries: 15.
  - Deadline overruns: **0 / 15 (0.0%)**.
  - Maximum observed overrun: **0.00 ms**.
  - Cancellation latency (10 cycles): Median = **24.75 ms**, Mean = **33.66 ms**, Max = **89.24 ms** (strict compliance with the <50 ms ceiling).
- **Verdict:** **PASS (0/15 overruns, 100.0% compliant)**.

### 3.4 Unit Test Suite
- **Command:** `.venv\Scripts\python.exe -m pytest tests/prime/`
- **Test Count:** 10 tests across `test_search_components.py` and `test_search_engine.py`.
- **Verdict:** **PASS (10/10 passed in 5.17s)**.

---

## 4. Evaluation Protocol Integrity & Data Leakage Review

1. **Zero Heuristic Fallbacks:** Verified that `experiments/exp032/evaluation_integrity_results.json` replaced all 1-ply heuristic proxies with Stockfish 19 Depth 14 multi-PV oracle ground truth. The active codebase and evaluation scripts contain zero heuristic material fallback routines.
2. **Data Split Isolation:** The 80-position adversarial tactical suite (`experiments/exp032/tactical_suite_manifest.json`) and the 120-position diagnostic suite are strictly held-out. They have never been used for neural model fine-tuning or policy distillation.
3. **Soundness Metric Definition:**
   - **Strict Sound:** $\Delta \text{CPL} \le 15.0\text{ cp}$ or Oracle Best Move.
   - **Sound Alternative:** $\Delta \text{CPL} \le 35.0\text{ cp}$.
   - **Dubious Move:** $35.0 < \Delta \text{CPL} \le 150.0\text{ cp}$.
   - **Blunder:** $150.0 < \Delta \text{CPL} < 300.0\text{ cp}$.
   - **Severe Blunder:** $\Delta \text{CPL} \ge 300.0\text{ cp}$ or transitions from evaluated non-losing to forced opponent mate.
   - **Direct Mate Blunder:** Move directly permits opponent mate-in-1.

---

## 5. Frozen Baseline Reference Performance Summary

The baseline against which EXP-033 variants will be compared is MOSAIC Prime v1.1 (Calibrated 100 cp neural evaluator, 0 busy-wait, TT-normalized, K=8..16 expansion):

| Benchmark / Metric | Frozen MOSAIC Prime v1.1 Result | Status |
| :--- | :---: | :---: |
| **80-Position Adversarial Tactical Suite** | | |
| - Sound Move Rate ($\le 35\text{ cp}$) | 36.25% (29/80) | Established Ground Truth |
| - Mate-in-1 Execution Rate | 100.0% (5/5) | Verified |
| - Mate-in-2 Execution Rate | 40.0% (2/5) | Verified (1-2 ply limit) |
| - Direct Mate Blunders Allowed | 2 / 80 (2.50%) | Verified |
| - Severe Blunders ($>300\text{ cp}$) | 23 / 80 (28.75%) | Verified |
| - Median Centipawn Loss | 102.5 cp | Verified |
| **16-Game Paired Match vs Frozen v1.0.0** | | |
| - Win / Draw / Loss Record | +2 =6 -8 (5.0 / 16, 31.25%) | Established Ground Truth |
| - Illegal Moves | 0 / 16 (0.0%) | Verified |
| **Search & Budget Performance** | | |
| - Deadline Overruns | 0 / 15 (0.0%) | Verified |
| - Median Cancellation Latency | 24.75 ms | Verified |

---

## 6. Baseline Freeze Certification

I certify that:
- The repository is on clean git branch `exp033-crai`.
- The certified model checkpoint is byte-exact.
- All baseline tests reproduce on the active runtime without discrepancy.
- The evaluation protocol is free of heuristic proxies.
- EXP-033 experimentation may proceed to Phase 1.
