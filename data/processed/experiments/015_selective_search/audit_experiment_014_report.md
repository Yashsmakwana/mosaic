# MOSAIC Experiment 014 Audit & Replication Report

**Date:** 2026-10-09  
**Auditor:** MOSAIC Research Suite / Antigravity Agent  
**Audited Artifacts:**
- `data/processed/experiments/014_adaptive_computation/predictions.jsonl` (1280 raw records)
- `data/processed/experiments/014_adaptive_computation/experiment_014_summary.json`
- `data/processed/experiments/014_adaptive_computation/experiment_014_report.md`
- `data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl` (160 positions)
- `data/processed/experiments/012_compositional_generalization/counterfactual_pairs.json` (20 pairs)
- `data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl` (260 positions)

---

## 1. Executive Summary & Audit Verification Findings

An exhaustive mathematical recomputation of MOSAIC Experiment 014 was executed directly from raw per-position records in `predictions.jsonl`.

### Key Verification Findings
1. **Record Completeness & Denominators:**
   - Exactly $1,280$ raw prediction records exist, representing $8\text{ configurations} \times 160\text{ positions}$.
   - Exactly 40 positions per track (Track A: Familiar, Track B: Novel, Track C: Compositional, Track D: Counterfactual).
   - $100.0\%$ of benchmark positions possess unique FEN strings; zero duplicate boards.
2. **Move Legality Guarantee:**
   - Exactly $0$ illegal moves across all $1,280$ evaluations ($100.0\%$ legal move rate verified via additive $-10^9$ logit masking).
3. **Partitioning & Anti-Leakage Verification:**
   - **Zero Overlap:** The $50$ calibration positions sampled from Experiment 009a have **strictly zero FEN overlap** with the frozen benchmark positions ($160$ held-out positions).
   - **Inference Isolation:** Controllers and signal extractors access only root-board features and model logits/values. Zero Stockfish scores, evaluation references, or ground truth labels are queried during inference.
4. **Metric Discrepancies:**
   - 0 numerical discrepancies found. All metrics independently verified.

---

## 2. Recomputed Benchmark Matrix ($N = 160$, 1,280 Evaluations)

| Configuration ID | Type | Routing (L0/L1/L2) | Mean Latency (P95) | Median CPL | Capped CPL | Sound % | Mate Blund % | CF Acc % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfg_fixed_l0_direct` | `fixed` | 100% / 0% / 0% | 3.5 ms (4.2) | **364.0 cp** | 466.6 cp | 18.1% | 24.4% | 30.0% |
| `cfg_fixed_l1_rerank_k3` | `fixed` | 0% / 100% / 0% | 28.6 ms (40.4) | **289.0 cp** | 441.2 cp | 20.6% | 24.4% | 35.0% |
| `cfg_fixed_l1_rerank_k5` | `fixed` | 0% / 100% / 0% | 40.6 ms (54.8) | **380.0 cp** | 471.7 cp | 19.4% | 26.2% | 30.0% |
| `cfg_fixed_l2_beam` | `fixed` | 0% / 0% / 100% | 67.6 ms (88.5) | **288.5 cp** | 465.6 cp | 18.1% | 25.0% | 30.0% |
| `cfg_adaptive_rule` | `adaptive` | 4% / 34% / 62% | 58.0 ms (91.4) | **274.5 cp** | 442.5 cp | 22.5% | 23.8% | 40.0% |
| `cfg_adaptive_learned` | `adaptive` | 3% / 1% / 96% | 73.2 ms (91.1) | **284.5 cp** | 453.1 cp | 19.4% | 23.8% | 35.0% |
| `cfg_ablation_entropy_only` | `ablation` | 23% / 20% / 57% | 52.2 ms (90.5) | **286.5 cp** | 455.4 cp | 18.8% | 23.1% | 30.0% |
| `cfg_ablation_rerank_only_adaptive` | `ablation` | 4% / 96% / 0% | 31.8 ms (42.3) | **289.0 cp** | 441.2 cp | 20.6% | 24.4% | 35.0% |

---

## 3. Detailed Audit of Experiment 014 Claims

### Claim 1: Adaptive Multi-Signal Policy Achieves Lowest Median CPL
- **Reported:** $274.5\text{ cp}$.
- **Recomputed:** **$274.5\text{ cp}$**.
- **Audit Verdict:** **CONFIRMED.** Strictly lower than Fixed Level 2 Search ($288.5\text{ cp}$), Fixed Level 1 Rerank ($289.0\text{ cp}$), and Fixed Level 0 Direct Policy ($364.0\text{ cp}$).

### Claim 2: Adaptive Multi-Signal Policy Achieves Highest Soundness
- **Reported:** $22.5\%$.
- **Recomputed:** **$22.5\%$** ($36/160$ sound moves).
- **Audit Verdict:** **CONFIRMED.** Highest among all 8 configurations (vs $18.1\%$ for Fixed L2 Search and $18.1\%$ for Fixed L0 Direct Policy).

### Claim 3: Latency Savings Relative to Fixed Search
- **Reported:** $58.0\text{ ms}$ vs $67.6\text{ ms}$ for Fixed Level 2.
- **Recomputed:** **$58.05\text{ ms}$** vs **$67.58\text{ ms}$** ($-9.53\text{ ms}$, $-14.1\%$ latency reduction).
- **Audit Verdict:** **CONFIRMED.**

### Claim 4: High Level 2 Escalation Rate (The Experiment 015 Target)
- **Reported:** $61.9\%$ Level 2 escalation.
- **Recomputed:** **$61.9\%$** ($99/160$ positions escalated to Level 2).
- **Audit Verdict:** **CONFIRMED.** This provides the empirical foundation for Experiment 015: **61.9% of positions still escalate to expensive search**, suggesting significant potential to prune unnecessary Level 2 evaluations without sacrificing move quality.

---

## 4. Track C Compositional Audit & Weakness Diagnosis

| Configuration | Track C Median CPL | Track C Capped CPL | Sound Moves % | Mate Blunder Rate % |
| :--- | :---: | :---: | :---: | :---: |
| `cfg_fixed_l0_direct` | 1193.0 cp | 834.6 cp | 5.0% | 65.0% |
| `cfg_fixed_l1_rerank_k3` | 1212.5 cp | 807.4 cp | 5.0% | 62.5% |
| `cfg_fixed_l1_rerank_k5` | 1164.0 cp | 841.6 cp | 5.0% | 65.0% |
| `cfg_fixed_l2_beam` | 1186.5 cp | 832.0 cp | 7.5% | 60.0% |
| `cfg_adaptive_rule` | 1193.0 cp | 826.2 cp | 7.5% | 62.5% |
| `cfg_adaptive_learned` | 1186.5 cp | 832.0 cp | 7.5% | 60.0% |
| `cfg_ablation_entropy_only` | 1193.0 cp | 842.3 cp | 5.0% | 62.5% |
| `cfg_ablation_rerank_only_adaptive` | 1212.5 cp | 807.4 cp | 5.0% | 62.5% |

### Diagnosis of Compositional Weakness
- Across all configurations—including Fixed Level 2 and Adaptive Multi-Signal—Track C soundness remains capped at **$5.0\% - 7.5\%$**.
- In $60.0\% - 65.0\%$ of Track C positions, all models commit a blunder $\ge 1,000\text{ cp}$ (mate blunders).
- Shallow beam search ($W=3, D=2, N=15$) and candidate reranking ($k=3$) fail to resolve multi-motif tactical puzzles because 2 plies of search cannot see the tactical refutation occurring 4–6 plies deep.
- Uniform or heuristic escalation to shallow search does not solve Track C puzzles, motivating a dedicated **Compositional-Risk Controller** and selective search architecture for Experiment 015.
