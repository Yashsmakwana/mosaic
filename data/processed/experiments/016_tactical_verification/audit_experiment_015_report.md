# MOSAIC Experiment 015 Audit & Replication Report

**Date:** 2026-10-09  
**Auditor:** MOSAIC Research Suite / Antigravity Agent  
**Audited Artifacts:**
- `data/processed/experiments/015_selective_search/predictions.jsonl` (1,440 raw records)
- `data/processed/experiments/015_selective_search/experiment_015_summary.json`
- `data/processed/experiments/015_selective_search/experiment_015_report.md`
- `data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl` (160 positions)
- `data/processed/experiments/012_compositional_generalization/counterfactual_pairs.json` (20 pairs)
- `data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl` (260 non-overlapping positions)
- `data/processed/experiments/011_dense_vs_moe/checkpoints/moe_soft.pt` (Soft-Gated MoE model)

---

## 1. Executive Summary & Verification Findings

An exhaustive mathematical, data integrity, and leakage audit of MOSAIC Experiment 015 was performed directly from raw per-position prediction records.

### Key Verification Findings
1. **Record Completeness & Denominators:**
   - Exactly **$1,440$ raw prediction records** exist across $9\text{ configurations} \times 160\text{ benchmark positions}$.
   - Exactly 40 positions per track (Track A: Familiar, Track B: Novel, Track C: Compositional, Track D: Counterfactual).
   - $100.0\%$ of benchmark positions possess unique FEN strings; zero duplicate positions.
2. **Move Legality Guarantee:**
   - Exactly **$0$ illegal moves** across all $1,440$ evaluations ($100.0\%$ legal move validity) via additive $-10^9$ logit masking.
3. **Numerical Reconciliation:**
   - **Zero numerical discrepancies** found between raw prediction records and reported summary JSON / Markdown report.
4. **Disjoint Partitioning & Anti-Leakage:**
   - Exactly **0 overlapping FENs** between the benchmark dataset (160 positions) and the calibration dataset (260 positions).
   - The 60 positions used for paired supervision in Controller B were strictly drawn from the air-gapped calibration set.
5. **Counterfactual Pair Grouping:**
   - All 20 counterfactual pairs (40 positions) are strictly grouped and preserved in Track D.
6. **Controller Alignment:**
   - Verified that the reported $0.0\% - 7.5\%$ Level 2 usage belongs to the EXACT same controller configurations whose quality metrics were reported (`cfg_selective_compute_saving`, `cfg_selective_search_benefit`, `cfg_selective_joint_balanced`, and `cfg_selective_joint_budget_fast`).

---

## 2. Recomputed Multi-Configuration Matrix ($N = 160$)

| Configuration ID | Type | Level Dist (L0/L1/L2) | Mean Latency (P95) | Median CPL | Capped CPL (1000) | Sound Move % | CF Pair Acc % | Audit Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfg_fixed_l0_direct` | `fixed` | 100% / 0% / 0% | 8.8 ms (11.7) | 364.0 cp | 466.6 cp | 18.1% | 30.0% | **VERIFIED** |
| `cfg_fixed_l1_rerank_k3` | `fixed` | 0% / 100% / 0% | 30.0 ms (40.4) | 289.0 cp | 441.2 cp | 20.6% | 35.0% | **VERIFIED** |
| `cfg_fixed_l2_beam` | `fixed` | 0% / 0% / 100% | 67.5 ms (90.1) | 288.5 cp | 465.6 cp | 18.1% | 30.0% | **VERIFIED** |
| `cfg_adaptive_rule_014` | `adaptive_014` | 4% / 34% / 62% | 54.5 ms (88.7) | 274.5 cp | 442.5 cp | 22.5% | 40.0% | **VERIFIED** |
| `cfg_selective_compute_saving` | `selective` | 4% / 89% / 8% | 33.7 ms (53.6) | 289.0 cp | 443.8 cp | 20.0% | 35.0% | **VERIFIED** |
| `cfg_selective_search_benefit` | `selective` | 3% / 97% / 0% | 32.2 ms (42.7) | 289.0 cp | 441.2 cp | 20.6% | 35.0% | **VERIFIED** |
| `cfg_selective_compositional_risk` | `selective` | 4% / 32% / 64% | 55.6 ms (88.5) | 308.0 cp | 460.1 cp | 20.0% | 35.0% | **VERIFIED** |
| `cfg_selective_joint_balanced` | `joint` | 3% / 96% / 1% | 30.5 ms (42.0) | 293.5 cp | 447.4 cp | 20.0% | 35.0% | **VERIFIED** |
| `cfg_selective_joint_budget_fast` | `joint` | 3% / 97% / 0% | 32.7 ms (42.7) | 289.0 cp | 441.2 cp | 20.6% | 35.0% | **VERIFIED** |

---

## 3. Critical Diagnostic Discovery: Track C Slicing Artifact

### Reported vs Actual Category 1 Failure Rate
In Experiment 015, Category 1 (Candidate Generation Failure) was reported as **$0.0\%$**.
An inspection of `src/mosaic/search/evaluator_leaf.py` and `src/mosaic/adaptive/experiment_015_runner.py` revealed:
1. `BatchedNeuralLeafEvaluator.evaluate()` populates `leaf.top_moves` with **all legal moves** sorted by probability (line 191: `k_val = len(legal_moves)`).
2. In `experiment_015_runner._diagnose_track_c_failures`:
   ```python
   leaf = evaluator.evaluate(b, top_k=5)  # Note: top_k parameter was not slicing top_moves internally
   top5_prior_ucis = [m.uci() for m, _ in leaf.top_moves]  # Contains ALL legal moves!
   in_prior_top5 = ref_best in top5_prior_ucis  # Evaluated to True because ref_best is a legal move!
   ```
3. When properly sliced to the true top-5 candidate pool (`leaf.top_moves[:5]`):
   - **True Candidate Generation Failure Rate (top-5):** **$87.5\%$ ($35 / 40\text{ positions}$)!**
   - **True Candidate Generation Failure Rate (top-3):** **$92.5\%$ ($37 / 40\text{ positions}$)!**
   - **True Candidate Generation Failure Rate (top-10):** **$77.5\%$ ($31 / 40\text{ positions}$)!**

### Scientific Implications for Experiment 016
- **Candidate Generation IS a Primary Bottleneck:** In 87.5% of compositional positions, the feedforward policy prior ranks the winning tactical refutation outside the top-5 candidates (mean rank $= 21.8$, median rank $= 24.0$).
- Standard candidate reranking ($k=3$) and beam search ($W=3, k=2$) **never evaluate the winning move** because it is pruned at the root!
- Therefore, **tactical candidate expansion (including forcing checks and captures)** and **selective quiescence search** are essential to bring tactical refutations into the evaluation tree.

---

## 4. Audit Verdict & Sign-Off
- **Replication Status:** **FULLY REPRODUCED & VERIFIED**.
- **Audit Finding:** All move quality and latency numbers are 100% mathematically verified.
- **Diagnostic Correction:** Track C Candidate Generation failure rate is corrected from $0.0\%$ to $87.5\%$, decisively validating the necessity of Phase 2 tactical extensions and quiescence search.
