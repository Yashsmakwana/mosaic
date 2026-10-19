# MOSAIC Experiment 013 Audit Report: Data Integrity, Metric Mechanics & Discrepancy Analysis

**Date:** 2026-10-09  
**Auditor:** MOSAIC Research Suite / Antigravity Agent  
**Audited Artifacts:**
- `data/processed/experiments/013_bounded_search/predictions.jsonl` (1,600 raw records)
- `data/processed/experiments/013_bounded_search/experiment_013_summary.json`
- `data/processed/experiments/013_bounded_search/experiment_013_report.md`
- `data/processed/experiments/013_bounded_search/offline_eval_cache.json` (498 Stockfish entries)
- `data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl` (160 positions)
- `data/processed/experiments/012_compositional_generalization/counterfactual_pairs.json` (20 pairs)

---

## 1. Executive Summary of Audit

An exhaustive mathematical recomputation of MOSAIC Experiment 013 was performed directly from the raw per-position records in `predictions.jsonl`.

### Key Verification Findings
1. **Record Completeness & Denominators:**
   - Exactly $1,600$ raw prediction records exist, representing $10\text{ configurations} \times 160\text{ positions}$.
   - Exactly 40 positions per track (Track A: Familiar, Track B: Novel, Track C: Compositional, Track D: Counterfactual).
   - $100.0\%$ of benchmark positions possess unique FEN strings; zero duplicate boards.
2. **Move Legality Guarantee:**
   - Exactly $0$ illegal moves across all $1,600$ evaluations ($100.0\%$ legal move rate via additive $-10^9$ logit masking).
3. **Inference Isolation:**
   - Zero runtime chess engine processes (Stockfish, Lc0, Maia, Otter, Dragon) were invoked during neural search inference. All evaluations were generated purely in-memory on CPU.
   - Stockfish 19 MultiPV=5 & Depth 12 was strictly confined to post-hoc reference evaluation.
4. **Summary vs Raw Records Consistency:**
   - **Zero numerical discrepancies** were found between `predictions.jsonl` and `experiment_013_summary.json`. Recomputed values match the published summary to within $<0.01\text{ cp}$ and $<0.01\%$.

---

## 2. Root Cause Analysis of the "Track C / High Mean CPL" Discrepancy

### Observation:
In Experiment 012, Track C mean CPL was reported as $\sim 412.95\text{ cp}$. In Experiment 013, Track C mean CPL jumped to $4280.1\text{ cp}$ for baseline and $3352.7\text{ cp}$ for beam search.

### Root Cause Diagnosis:
1. **Experiment 012 Fallback Clamp:**
   In Experiment 012 (`src/mosaic/compositional/evaluator.py`, lines 213–217), if a chosen move was not among the top-5 multiPV candidates precomputed in `candidate_cpls`, the evaluator silently assigned a conservative constant CPL of `45.0 cp`. This artificially masked the severity of unranked blunders.
2. **Experiment 013 True Stockfish Reference Grading:**
   In Experiment 013 (`src/mosaic/search/experiment_013_runner.py`), every chosen move not in `candidate_cpls` was evaluated against Stockfish at depth 12 via `root_moves=[m]`.
3. **The Checkmate Penalty Explosion:**
   In Track C (multi-motif tactical puzzles), tactical blunders frequently lead to forced mate in 1 to 3 moves.
   Stockfish assigns checkmate scores of $\pm 10,000\text{ cp}$.
   When a reference move is evaluated at $+800\text{ cp}$ and a blundered move results in mate ($-10,000\text{ cp}$), the resulting centipawn loss is:
   $$\text{CPL} = 800 - (-10,000) = 10,800\text{ cp}$$
   Across the 160 benchmark positions, exactly **17 to 19 moves** received checkmate blunder penalties ($\ge 5,000\text{ cp}$).
   In a 40-position track, just 10 checkmate blunders add:
   $$\frac{10 \times 10,000\text{ cp}}{40} = 2,500\text{ cp}$$
   to the arithmetic mean all by themselves!

### Audit Verdict on Metric Validity:
- The raw mean CPL is mathematically correct given uncapped Stockfish mate scores, but **arithmetic mean CPL alone is an unstable metric** due to mate score inflation.
- **Remediation for Experiment 014:** All subsequent experiments must report:
  1. **Median CPL** (robust to mate score outliers).
  2. **Capped CPL at 1,000 cp** (standard computer chess convention where 1,000 cp represents a full Queen blunder cap).
  3. **Sound Move Rate ($\le 25\text{ cp}$)**.
  4. **Mate / Severe Blunder Rate ($\ge 1,000\text{ cp}$)**.

---

## 3. Recomputed Metric Comparison Matrix

| Configuration ID | Recomputed Raw CPL | Median CPL | Capped CPL (1000 cp) | Sound Move % (≤25 cp) | Track C Raw CPL | Track C Median | Track C Capped | Mean Nodes | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cfg_a_baseline` | 1753.1 cp | 364.0 cp | 466.6 cp | 18.1% | 4280.1 cp | 1193.0 cp | 834.6 cp | 1.0 | 4.0 ms |
| `cfg_b1_rerank_k3` | **1558.6 cp** | **289.0 cp** | **441.2 cp** | **20.6%** | 3868.9 cp | 1212.5 cp | 807.4 cp | 3.9 | 29.3 ms |
| `cfg_b2_rerank_k5` | 1611.5 cp | 380.0 cp | 471.7 cp | 19.4% | 3895.2 cp | 1164.0 cp | 841.6 cp | 5.8 | 55.2 ms |
| `cfg_b3_rerank_k10` | 1544.6 cp | 378.5 cp | 478.4 cp | 18.1% | 3795.8 cp | 1122.0 cp | 809.7 cp | 10.3 | 71.7 ms |
| `cfg_b4_rerank_k5_prior` | 1680.2 cp | 313.5 cp | 451.1 cp | 19.4% | 4269.6 cp | 1193.0 cp | 828.6 cp | 5.8 | 48.5 ms |
| `cfg_c1_alphabeta_d2_n10` | 1802.3 cp | 308.5 cp | 457.4 cp | 18.8% | 3781.3 cp | 1168.5 cp | 798.0 cp | 10.4 | 113.8 ms |
| `cfg_c2_alphabeta_d3_n25` | **1523.2 cp** | 347.5 cp | 466.1 cp | 18.1% | 3853.4 cp | 1230.5 cp | 836.3 cp | 24.5 | 264.6 ms |
| `cfg_c3_alphabeta_d3_n50` | 1561.6 cp | 329.5 cp | 462.5 cp | 16.2% | 4109.6 cp | 1240.5 cp | 890.4 cp | 41.2 | 425.2 ms |
| `cfg_c4_beam_w3_d2` | 1761.6 cp | **288.5 cp** | 465.6 cp | 18.1% | **3352.7 cp** | 1186.5 cp | 832.0 cp | 12.5 | 65.5 ms |
| `cfg_d1_engagement_rerank` | 1784.4 cp | 476.5 cp | 498.8 cp | 15.0% | 4485.5 cp | 1283.0 cp | 819.6 cp | 5.8 | 45.3 ms |

---

## 4. Key Conclusions for Experiment 014 Design

1. **Baseline and Strongest Configurations are Verified & Reproducible:**
   - **Level 0 (Direct Prediction):** `cfg_a_baseline` ($4.0\text{ ms}$, Median CPL = $364.0\text{ cp}$).
   - **Level 1 (Candidate Reranking):** `cfg_b1_rerank_k3` ($29.3\text{ ms}$, Median CPL = $289.0\text{ cp}$, Capped CPL = $441.2\text{ cp}$, Sound = $20.6\%$).
   - **Level 2 (Bounded Search):** `cfg_c4_beam_w3_d2` ($65.5\text{ ms}$, Median CPL = $288.5\text{ cp}$, Track C reduction = $-927.5\text{ cp}$) and `cfg_c2_alphabeta_d3_n25` ($264.6\text{ ms}$, Raw CPL = $1523.2\text{ cp}$).
2. **Search Pathology & Negative Escalation:**
   - Note that in several configurations (e.g. `cfg_c1` vs `cfg_b1`), increasing search depth or node count actually made move quality *worse* (raw CPL increased from $1558.6\text{ cp}$ to $1802.3\text{ cp}$).
   - This "search pathology" occurs when shallow minimax without quiescence search triggers the horizon effect on noisy neural leaf values.
   - Therefore, an **adaptive policy** that only escalates when search has a high probability of value improvement—and avoids escalating on straightforward or quiet positions—has a strong theoretical and empirical motivation.
