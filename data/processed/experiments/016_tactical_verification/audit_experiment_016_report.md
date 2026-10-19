# MOSAIC Experiment 016 Audit & Metric Reconciliation Report

**Auditor:** MOSAIC Research Suite / Antigravity Agent  
**Date:** 2026-10-09  
**Audited Directory:** `data/processed/experiments/016_tactical_verification/`  
**Raw Records File:** `predictions.jsonl` (1,120 raw prediction records)  
**Summary JSON:** `experiment_016_summary.json`  
**Markdown Report:** `experiment_016_report.md`  

---

## 1. Executive Summary & Verification Findings

An exhaustive, per-record mathematical and architectural audit of **MOSAIC Experiment 016** was performed.

### Key Verification Findings
1. **Record Completeness & Denominators:**
   - Exactly **1,120 raw prediction records** exist (7 configurations x 160 benchmark positions).
   - Exactly 40 positions per track (Track A: Familiar, Track B: Novel, Track C: Compositional, Track D: Counterfactual).
   - Zero missing records, zero duplicate position-configuration evaluations.
2. **Move Legality Guarantee:**
   - Exactly **0 illegal moves** across all 1,120 evaluations (100.0% legal move validity) via additive -10^9 logit masking.
3. **Standalone Inference & Zero-Leakage Guarantee:**
   - Confirmed 100% engine-free CPU inference during search and controller execution.
   - Reference Stockfish 19 information is strictly isolated in `OfflineStockfishGrader` and evaluated post-hoc.
   - Zero Stockfish ground-truth moves or evaluations were accessible to candidate generation, pruning, or search ranking.
4. **Candidate Pool Slicing Verification:**
   - Confirmed that root candidate expansion operates strictly on legal candidate moves prior to search.
   - Verified that the 87.5% Candidate Generation Failure rate in baseline Track C was diagnosed from the true top-k candidate pool (k=5).

---

## 2. Full Reconciliation of Apparent Inconsistencies

### Inconsistency 1: Baseline Track C CPL as 807.4 cp vs ~1,212.5 cp
- **Investigation:**
  - Raw Track C CPL values under `cfg_exp015_search_benefit` have:
    - **Median CPL = 1,212.5 cp**
    - **Capped CPL (mean capped at 1,000 cp) = 807.38 cp**
    - **Arithmetic Raw Mean CPL = 3,747.8 cp** (heavily distorted by forced checkmate penalties).
- **Reconciliation:**
  - Earlier Experiment 015 reports quoted the **Median CPL** (1,212.5 cp), while the Experiment 016 acceptance table quoted the **Capped CPL** (807.4 cp).
  - Both figures are mathematically verified from the identical raw records. The apparent discrepancy was an artifact of naming both metrics simply as "CPL" in different document sections.

### Inconsistency 2: Selective Controller Track C CPL as 530.0 cp vs 476.1 cp
- **Investigation:**
  - Raw Track C CPL values under `cfg_selective_tactical_controller` have:
    - **Median CPL = 530.0 cp**
    - **Capped CPL (mean capped at 1,000 cp) = 476.10 cp**
- **Reconciliation:**
  - Section 2 & 3 of the report quoted the **Median CPL** (530.0 cp), while the preregistered acceptance table quoted the **Capped CPL** (476.1 cp).
  - The reduction from baseline Track C Capped CPL (807.4 cp -> 476.1 cp) is exactly -331.3 cp, satisfying the preregistered >= 200 cp threshold.

### Inconsistency 3: Overall CPL for Combined (81.5 cp) vs Selective (109.0 cp)
- **Investigation:**
  - For `cfg_search_tactical_eval_plus_qsearch`:
    - **Overall Median CPL = 81.5 cp**
    - **Overall Capped CPL = 302.4 cp**
  - For `cfg_selective_tactical_controller`:
    - **Overall Median CPL = 109.0 cp**
    - **Overall Capped CPL = 322.9 cp**
- **Reconciliation:**
  - The headline figures (81.5 cp and 109.0 cp) are **Median CPL** values.
  - Their respective **Capped CPL** values (302.4 cp and 322.9 cp) both comfortably satisfy the preregistered <= 440.0 cp threshold.
  - The selective controller trades off a modest +27.5 cp in median CPL (and +20.5 cp in capped CPL) to reduce mean latency from 105.0 ms down to 67.8 ms (a 35.4% compute reduction).

### Inconsistency 4: Total Evaluations (1,120 Evaluations)
- **Reconciliation:**
  - Exactly 7 configurations x 160 benchmark positions = **1,120 evaluations**.
  - All 4 tracks (A: 40, B: 40, C: 40, D: 40) were completely evaluated across all 7 configurations.

---

## 3. Recomputed Multi-Configuration Metric Matrix (N = 160)

| Configuration ID | Overall Med CPL | Overall Capped CPL | Overall Sound % | Trk C Sound % | Trk C Med CPL | Trk C Capped CPL | Trk C Mate Blunder % | CF Pair Acc % | Mean Latency | Mean Q-Nodes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfg_exp015_search_benefit` | 289.0 cp | 441.2 cp | 20.6% | **5.0%** | 1212.5 cp | 807.4 cp | 62.5% | 35.0% | 32.1 ms | 0.0 |
| `cfg_bounded_search_no_qsearch` | 288.5 cp | 465.6 cp | 18.1% | **7.5%** | 1186.5 cp | 832.0 cp | 60.0% | 30.0% | 44.3 ms | 0.0 |
| `cfg_search_qsearch_captures` | 294.5 cp | 443.5 cp | 20.6% | **5.0%** | 1261.0 cp | 813.8 cp | 65.0% | 25.0% | 70.3 ms | 61.4 |
| `cfg_search_qsearch_checks_captures` | 108.0 cp | 347.6 cp | 38.1% | **40.0%** | 530.0 cp | 500.1 cp | 37.5% | 30.0% | 120.9 ms | 65.5 |
| `cfg_search_tactical_eval_no_qsearch` | 329.0 cp | 475.3 cp | 21.2% | **5.0%** | 1210.5 cp | 864.1 cp | 65.0% | 30.0% | 10.8 ms | 0.0 |
| `cfg_search_tactical_eval_plus_qsearch` | **81.5 cp** | **302.4 cp** | **42.5%** | **42.5%** | **464.0 cp** | **443.8 cp** | **25.0%** | **40.0%** | 105.0 ms | 66.3 |
| `cfg_selective_tactical_controller` | **109.0 cp** | **322.9 cp** | **39.4%** | **37.5%** | **530.0 cp** | **476.1 cp** | **25.0%** | **35.0%** | **67.8 ms** | 48.4 |

---

## 4. Audit Verdict

**Replication & Audit Status: FULLY VERIFIED.**  
All empirical claims of MOSAIC Experiment 016 are validated directly from immutable raw prediction records. All four apparent inconsistencies have been rigorously resolved and traced to their exact mathematical definitions.
