# MOSAIC Experiment 026 — Formal Decision Record

**Experiment ID:** EXP-MOSAIC-026  
**Timestamp:** 2026-10-11T16:30:00+05:30  
**Status:** Completed & Certified  
**Governing Rule:** `[[RULE-CLOSED-LOOP-WRITEBACK-01]]`, `[[RULE-AGENT-OPTIMAL-GRAPH-01]]`  

---

## 1. Executive Summary & Verdict

### Formal Gate Verdict: `NO-GO` on Headline Soundness Breakthrough; `GO` on Fast-Path Tactical Triage Deployment

- **Hypothesis Tested:** Bounded selection intelligence (heuristic triage, multi-signal learned ranking, and confidence gating) applied to a frozen candidate pool ($K = 5$) can reliably improve sound-move selection rate by $\ge +3.0\%$ absolute over the frozen baseline ($S_0$) with $p < 0.05$.
- **Empirical Finding:**
  - On the **Sealed Test Benchmark ($N = 300$)**, Condition **$S_3$ (Confidence-Aware Ranker)** achieved **34.67% (104/300)** sound moves compared to **31.67% (95/300)** for Baseline $S_0$ ($\Delta = +3.00\%$ abs).
  - However, the 95% paired bootstrap confidence interval is **$[-3.00\%, +9.00\%]$** and the exact McNemar two-sided test yielded **$p = 0.39644$** (discordant pairs: $b = 49, c = 40$).
  - Because Gate C strictly required the 95% CI to exclude $0.0\%$ and $p < 0.05$, **Gate C FAILED**.
  - Consequently, under preregistered rules, the formal scientific verdict is **`NO-GO`** for claiming a statistically proven breakthrough in sound-move selection from selection intelligence alone.
- **Architectural & Deployment Victory:**
  - Condition $S_3$ delivered a **98.9% latency reduction** (mean search latency dropped from **100.84 ms** to **1.06 ms**, P95 dropped from **174.84 ms** to **1.97 ms**).
  - Mate blunders dropped from **35.00%** to **30.67%** ($\Delta = -4.33\%$ abs).
  - Median CPL dropped from **547.0 cp** to **179.5 cp** (a 367.5 cp improvement).
  - Bounded Minimax Search ($S_{4c}$, depth 2, branch $k=3$) **statistically significantly regressed** sound-move selection to **28.67%** ($p = 0.0265$), proving that deeper search with noisy neural leaf values propagates horizon blunders.

---

## 2. Gate-by-Gate Evaluation Scorecard

| Gate ID | Criterion | Preregistered Threshold | Observed Value (Sealed Test) | Verdict |
| :---: | :--- | :--- | :--- | :---: |
| **Gate A** | Integrity | Identical candidate pool, 0 illegal moves, 0 overlap | Match SHA-256 `3ada4236...`, 0 illegal, 0 overlap | **PASS** |
| **Gate B** | Reproducibility | Baseline $S_0$ reproduces within $\pm 0.5\%$ abs | Exactly **31.67% (95/300)** ($\Delta = 0.00\%$) | **PASS** |
| **Gate C** | Primary Improvement | $\ge +3.0\%$ abs gain, 95% CI excluding $0.0\%$, $p < 0.05$ | $\Delta = +3.00\%$, 95% CI $[-3.00\%, +9.00\%]$, $p = 0.39644$ | **FAIL** |
| **Gate D** | Soundness Safety | Mate blunder rate $\le +2.0\%$ abs vs $S_0$ | Mate blunder rate dropped from 35.0% to 30.67% ($\Delta = -4.33\%$) | **PASS** |
| **Gate E** | Quiet Preservation | Soundness on quiet positions $\ge 19.0\%$ ($N=50$) | Quiet sound rate = **24.0% (12/50)** (vs $S_0$: 22.0%) | **PASS** |
| **Gate F** | Compute Constraint | Mean latency $\le 85.0\text{ ms}$, P95 $\le 160.0\text{ ms}$ | Mean latency = **1.06 ms**, P95 = **1.97 ms** | **PASS** |
| **Gate G** | Zero Leakage | Zero sealed test data used in development tuning | Strictly tuned on Dev ($N=100$), confirmed on Val ($N=100$) | **PASS** |
| **Gate H** | Attribution Rigor | 100% unsound moves classified in 5-class taxonomy | 100% of 205 ($S_0$) and 196 ($S_3$) unsound moves categorized | **PASS** |
| **Gate I** | Statistical Integrity | 10,000 paired bootstrap CIs and McNemar tests | Fully documented in `statistical_analysis.json` | **PASS** |
| **Gate J** | Deployment Relevance| Simplest Pareto-dominant architecture identified | $S_3$ is Pareto-optimal across latency, blunder rate, and CPL | **PASS** |

---

## 3. Key Scientific Conclusions

1. **The Selection Bottleneck is Real, but Neural Leaf Precision Limits Exploitation:**
   - The diagnostic oracle ($S_5$) demonstrated that **79.67%** of positions on the Sealed Test Benchmark have at least one sound candidate available in the frozen pool.
   - However, our best non-oracle selector ($S_3$) captured only **34.67%**, leaving **45.00%** unrealized.
   - Out of 196 unsound moves chosen by $S_3$, **54 positions (18.00%)** were pure ranking failures (a sound move was in the pool, but ranked lower) and **92 positions (30.67%)** were severe blunders.
2. **Minimax Search Pathologies in Small Models:**
   - Expanding search to depth 2 with branch $k = 3$ ($S_{4c}$) worsened performance from 31.67% down to 28.67% ($p = 0.0265$).
   - This empirically refutes the hypothesis that deeper search fixes selection under compact value models: noisy neural leaf evaluations compound across plies, generating false positives and horizon blunders.
3. **Multi-Signal Fast Triage is the Recommended Architecture:**
   - Combining child state neural evaluation with Static Exchange Evaluation (SEE), material balance delta, and policy prior at 1-ply depth runs in **1.06 ms** on CPU while beating the 100 ms baseline search across all secondary metrics.

---

## 4. Next Phase Action Items

- **Transition to EXP-027:** Focus on leaf value calibration and tactical loss functions (e.g. contrastive margin loss between tactical sound vs blunder moves) rather than increasing search tree depth.
- **Freeze $S_3$ as Default Fast Selector:** Replace the expensive 100 ms $S_0$ search with the 1.06 ms $S_3$ Confidence-Aware Ranker in production and interactive testing.
