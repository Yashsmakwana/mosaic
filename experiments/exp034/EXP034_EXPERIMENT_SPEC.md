# MOSAIC EXP-034: Experiment Specification & Preregistration
## Safety-First Quality-Diversity, Sequential Attribution & Search-Efficiency Qualification

**Experiment ID:** EXP-MOSAIC-034  
**Date:** 2026-10-19  
**Branch:** `exp034-safety-first`  
**Governing Baseline:** Frozen MOSAIC v1.0.0 (`MOSAIC-v1.0.0.pt`, SHA-256: `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`)  
**Predecessor Experiments:**
- EXP-032: MOSAIC Prime v1.1 Critical Remediation & Search Integrity
- EXP-033: Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI)

---

## 1. Mission & Governing Directives

The primary objective of EXP-034 is to resolve the central scientific and architectural dilemma emerging from EXP-033:
1. **Can a simple, safety-constrained chess engine (starting from the verified Arm J core) deliver superior tactical reliability, playing strength, and behavioral diversity per unit of computation than the Prime v1.1 baseline?**
2. **Can sequential counterfactual attribution improve decisions across complete games, even though static single-position closed-loop coupling failed in EXP-033?**

### Governing Directives
- **Correctness before strength. Strength before personality. Evidence before release.**
- **Novelty requires differentiation, not merely synthesis.**
- **Zero heuristic fallbacks in evaluation metrics.** Stockfish 19 Depth 14 multi-PV oracle provides ground truth.
- **External engines are offline oracles only.** Under no circumstances may Stockfish, Lc0, or any external engine be called during deployed inference.
- **Preserve baseline checkpoints byte-exact.**

---

## 2. Preregistered Hypotheses (H1 through H6)

### Hypothesis H1: Safety-First Quality-Diversity
*A correctly implemented two-tier tactical-risk gate can retain high behavioral diversity (MAP-Elites niche occupancy $\ge 50\%$) without increasing catastrophic tactical errors ($\le 0$ direct mate blunders, 0 severe blunders $> 300\text{ cp}$) relative to a non-creative safety baseline.*
- **Primary Endpoint:** Direct mate blunder rate ($0.0\%$) and severe blunder rate ($0.0\%$) on the 80-position adversarial benchmark.
- **Secondary Endpoints:** Behavioral niche occupancy across $4 \times 4$ grid ($\ge 50\%$), Shannon move entropy within 35 cp soundness ($> 1.0\text{ bit}$), cyclic piece oscillation rate ($0.0\%$).
- **Minimum Meaningful Effect:** 0 mate blunders (compared to $\ge 2$ mate blunders in unconstrained Arm D/E).
- **Statistical Test:** McNemar's exact test on blunder occurrences ($\alpha = 0.05$).
- **Falsification Condition:** If adding MAP-Elites with safety gating introduces even 1 mate blunder or severe blunder $> 300\text{ cp}$ across the benchmark, H1 is falsified.
- **Inconclusive Condition:** Niche occupancy drops below $25\%$ (reverting to pure argmax) while remaining safe.

### Hypothesis H2: Arm J Independent Reproducibility
*Arm J's reported efficiency advantage ($\le 900$ search nodes, $\approx 11\text{ s}$ total latency) and soundness advantage ($\ge 45.0\%$ sound moves) survives independent reproduction from scratch.*
- **Primary Endpoint:** Sound-move rate on the 80-position benchmark ($\ge 45.0\%$, $36 / 80$).
- **Secondary Endpoints:** Total search nodes $\le 900$, move selection agreement with EXP-033 Arm J $\ge 95.0\%$.
- **Minimum Meaningful Effect:** $\ge 35$ sound moves, $\le 1,000$ search nodes.
- **Statistical Test:** Binomial test against baseline sound rate ($40.0\%$), paired move agreement percentage.
- **Falsification Condition:** Sound moves $< 34 / 80$ ($< 42.5\%$) or search nodes $> 1,200$.

### Hypothesis H3: Search Efficiency via Selective Extensions (NMP & LMR)
*Selective search improvements (Null Move Pruning $R=2$, Late Move Reductions $R=1$) increase tactical sound-move selection or search depth at matched wall-clock budgets without introducing deadline overruns ($> 50\text{ ms}$) or catastrophic zugzwang regressions.*
- **Primary Endpoint:** Sound-move selection rate under 300 ms budget with selective search vs without selective search.
- **Secondary Endpoints:** Effective search depth reached ($+1$ to $+2$ plies), total nodes searched per unit time, deadline overrun count ($0 / 80$).
- **Minimum Meaningful Effect:** $\ge +3.75\%$ sound move gain ($+3 / 80$ positions) or $\ge 1.0$ ply depth increase without increasing severe blunders.
- **Statistical Test:** McNemar paired test on sound-move selection ($\alpha = 0.05$).
- **Falsification Condition:** Increase in severe blunders ($> 0$), zugzwang failure, or $\ge 2$ deadline overruns $> 50\text{ ms}$.

### Hypothesis H4: Sequential Attribution Across Complete Games
*Counterfactual feedback accumulated sequentially across complete games improves future decisions or compute allocation beyond a stateless, uncoupled pipeline.*
- **Primary Endpoint:** Head-to-head match win rate or average centipawn loss across 20 complete games between the sequential-attribution arm and the stateless uncoupled arm.
- **Secondary Endpoints:** Reduction in repeated blunder patterns, average computation allocated to tactically critical moves vs non-critical moves.
- **Minimum Meaningful Effect:** $\ge +10.0\%$ match score ($+4$ points out of 20) or statistically significant reduction in CPL ($p < 0.05$).
- **Statistical Test:** Paired Wilcoxon signed-rank test on game CPLs; two-tailed binomial test on match score.
- **Falsification Condition:** Match score difference within $[-2, +2]$ points ($p > 0.20$), showing no distinguishable performance difference from the stateless arm.

### Hypothesis H5: Diversity vs. Strength Trade-Off
*Behavioral diversity (MAP-Elites) can be maintained in match play without reducing playing strength by more than $5\%$ relative to a pure argmax engine.*
- **Primary Endpoint:** Match score percentage in 16 paired color-reversed games (Arm E/J vs Arm A/C).
- **Secondary Endpoints:** Game length (plies), unique opening structures reached, draw rate.
- **Minimum Meaningful Effect:** Match score $\ge 45.0\%$ (not statistically inferior to pure argmax at $\alpha = 0.05$).
- **Statistical Test:** Fisher's exact test on game outcomes.
- **Falsification Condition:** Match score $< 35.0\%$ with $p < 0.05$.

### Hypothesis H6: Risk Gate Generalization to Deep & Quiet Tactics
*The calibrated two-tier risk gate successfully generalizes to unseen positions, including quiet tactical threats, deep 3-ply refutations, and sacrifices, maintaining a false positive rejection rate $\le 20\%$ for objectively sound sacrifices.*
- **Primary Endpoint:** Sound sacrifice preservation rate ($\ge 80.0\%$ of objectively sound sacrifices accepted into qualified pool).
- **Secondary Endpoints:** Quiet threat defense rate ($\ge 75.0\%$).
- **Minimum Meaningful Effect:** $\ge 80.0\%$ sound sacrifice retention.
- **Statistical Test:** Binomial test against chance.
- **Falsification Condition:** Qualified candidate pool rejects $> 30.0\%$ of sound sacrifice moves.

---

## 3. Preregistered Experimental Arms (Arms A through J)

| Arm ID | Architectural Configuration | Core Pruning / Selection Policy | Primary Purpose |
| :---: | :--- | :--- | :--- |
| **Arm A** | **Prime v1.1 Baseline** | Iterative Deepening D2, Quiescence, SoftMoE Priors | Historical control |
| **Arm B** | **Simple Classical Baseline** | 0 cp neural weight, pure material + mobility | Measure neural value add |
| **Arm C** | **Safety Gate Only** | Two-tier risk gate, argmax selection, uniform search | Isolate risk qualification |
| **Arm D** | **Quality-Diversity Only** | Unconstrained 2D MAP-Elites, no risk gate | Reproduce diversity/blunder risk |
| **Arm E** | **Constrained Quality-Diversity** | Two-tier risk gate + 2D MAP-Elites | Simplest proposed system |
| **Arm F** | **Arm E + Adaptive VoC** | Constrained QD + VoC time allocation | Measure marginal VoC value |
| **Arm G** | **Arm E + Selective Search** | Constrained QD + NMP ($R=2$) + LMR ($R=1$) | Measure selective search value |
| **Arm H** | **Arm E + VoC + Selective Search**| Constrained QD + VoC + NMP + LMR | Test combined efficiency |
| **Arm I** | **Arm E + Sequential Attribution**| Constrained QD + Multi-game attribution updates | Test game-level feedback |
| **Arm J** | **Full Proposed Candidate** | Safety Gate + MAP-Elites + VoC + Selective + Attribution | Complete integrated engine |

---

## 4. Preregistered Acceptance Gates

- **Gate 1 (Zero Mate Blunders):** 0 direct mate blunders on the 80-position benchmark. (PASS / FAIL)
- **Gate 2 (100% Mate-in-1 Conversion):** 10 / 10 mate-in-1 positions converted. (PASS / FAIL)
- **Gate 3 (Severe Blunder Suppression):** Severe blunders ($> 300\text{ cp}$) $\le 1$ across all 80 positions. (PASS / FAIL)
- **Gate 4 (Deterministic Budget Compliance):** 0 / 80 deadline overruns $> 50\text{ ms}$; P95 latency within budget $+ 25\text{ ms}$. (PASS / FAIL)
- **Gate 5 (Behavioral Diversity):** Niche grid occupancy $\ge 50\%$ with zero cyclic oscillations. (PASS / FAIL)
- **Gate 6 (Search Efficiency):** Search node reduction $\ge 20\%$ or effective depth increase $+1$ ply at matched latency. (PASS / FAIL)
- **Gate 7 (Sequential Attribution Value):** Demonstrable win-rate or CPL advantage across complete games ($p < 0.05$). (PASS / FAIL)
- **Gate 8 (Reproducibility & Verification):** 100% reproducibility of arm scorecards across independent reruns. (PASS / FAIL)

---

## 5. Decision Rules
- **RESEARCH PASS:** Hypotheses H1, H2, and H3 supported with statistical significance ($p < 0.05$) and zero mate blunders.
- **RESEARCH PARTIAL:** Safety-first QD (H1, H2) verified, but sequential attribution (H4) or selective search (H3) fails to demonstrate statistical superiority.
- **INCONCLUSIVE:** Evidence confidence intervals overlap zero without sufficient sample power.
- **RESEARCH FAIL:** Introduction of tactical regressions (mate blunders) or failure to reproduce Arm J baseline.
- **PRODUCTION NOT QUALIFIED:** Regardless of research outcome, production release remains blocked if full-game match play demonstrates playing strength deficiency against classical baselines.
