# MOSAIC EXP-035: Experiment Specification & Preregistration
## Deeper Search, Sacrifice-Aware Verification & Tactical Reliability

**Experiment ID:** EXP-MOSAIC-035  
**Date:** 2026-10-19  
**Branch:** `exp035-sacrifice-search`  
**Governing Baseline:** Verified EXP-034 Research Candidate (`MOSAIC-v1.0.0.pt`, SHA-256: `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`)  
**Core Mission:** Investigate whether deeper selective search (nominal depths 4–6) combined with sacrifice-aware tactical verification can improve MOSAIC Prime's move quality while preserving tactical reliability, behavioral diversity, and bounded CPU inference.

---

## 1. Preregistered Hypotheses (H1 through H6)

### Hypothesis H1: Deeper Search at Matched Wall-Clock Budgets
*Selective alpha-beta search at depths 4–6 improves tactical and general move quality over the verified depth-2 baseline at matched wall-clock budgets (300 ms and 500 ms).*
- **Primary Endpoint:** Sound-move selection rate ($\text{CPL} \le 35\text{ cp}$) on the 80-position benchmark.
- **Secondary Endpoints:** Exact best-move agreement percentage, median centipawn loss, severe blunder rate ($> 300\text{ cp}$).
- **Minimum Meaningful Effect:** $\ge +5.0\%$ increase in sound moves ($+4 / 80$ positions) with zero mate blunders.
- **Statistical Test:** McNemar paired test on sound-move selection ($\alpha = 0.05$).
- **Falsification Condition:** If search at depth 4 or 5 yields no significant sound-move increase ($p > 0.20$) or increases severe blunders due to time-out truncation, H1 is falsified.
- **Inconclusive Condition:** Paired difference $95\%$ CI spans $[-5.0\%, +5.0\%]$.

---

### Hypothesis H2: Sacrifice-Aware Tactical Verification
*A bounded tactical verification policy can preserve objectively sound sacrifices (e.g. Greek gift, exchange sacrifices) currently blocked by static exchange evaluation ($\text{SEE} \le -300\text{ cp}$) without admitting an unacceptable number of unsound pseudo-sacrifices.*
- **Primary Endpoint:** Sound sacrifice preservation rate on Dataset A (Sacrifice Suite, target $\ge 75.0\%$).
- **Secondary Endpoints:** Unsound sacrifice rejection rate (target $\ge 90.0\%$), mate blunder count (target $= 0$).
- **Minimum Meaningful Effect:** $\ge +50.0\%$ increase in sound sacrifice retention (from $0 / 2$ in EXP-034 to $\ge 3 / 4$ in EXP-035).
- **Statistical Test:** Fisher's exact test on sacrifice classifications ($\alpha = 0.05$).
- **Falsification Condition:** If sacrifice verification admits $> 20.0\%$ of unsound sacrifices (traps like `Bxf7+??` or `f7f5??`) or introduces a direct mate blunder, H2 is falsified.

---

### Hypothesis H3: Search and Safety Interaction
*The combination of deeper search ($d \ge 4$) and sacrifice-aware verification outperforms either component evaluated in isolation.*
- **Primary Endpoint:** Sound-move selection rate on the joint benchmark (Sacrifice Suite + Held-Out Benchmark).
- **Secondary Endpoints:** Total nodes searched, mean centipawn loss.
- **Minimum Meaningful Effect:** Combined arm (Arm I) achieves higher sound-move rate than Arm G (search only) and Arm H (verification only) by $\ge +3.75\%$.
- **Statistical Test:** Factorial ANOVA / paired regression analysis on move quality score.
- **Falsification Condition:** Interaction term is zero or negative (sub-additive interference).

---

### Hypothesis H4: Pruning Efficiency via NMP and LMR at Deeper Depths
*Null Move Pruning ($R=2$) and Late Move Reductions ($R=1$) improve decision quality per unit of computation at depths 4–6 without introducing tactical regressions or zugzwang blunders.*
- **Primary Endpoint:** Search node reduction at depth 4 ($\ge 25.0\%$ reduction) with equivalent or superior sound-move selection ($p \ge 0.50$ on non-inferiority).
- **Secondary Endpoints:** Effective depth increase, deadline overrun count ($0 / 80$).
- **Minimum Meaningful Effect:** $\ge 25.0\%$ node reduction with zero mate blunders.
- **Statistical Test:** Paired t-test on nodes searched; McNemar test on blunder occurrences.
- **Falsification Condition:** NMP or LMR introduces any mate blunder or drops sound-move rate by $> 5.0\%$.

---

### Hypothesis H5: Behavioral Diversity Preservation
*The introduction of deeper search and sacrifice verification preserves useful behavioral variety without reintroducing cyclic piece shuffling.*
- **Primary Endpoint:** MAP-Elites niche grid coverage ($\ge 50.0\%$) and cyclic repetition rate ($0.0\%$).
- **Secondary Endpoints:** Shannon move entropy within 35 cp soundness ($> 1.0\text{ bit}$).
- **Minimum Meaningful Effect:** Niche occupancy $\ge 50.0\%$ across the $4 \times 4$ behavioral grid.
- **Falsification Condition:** Cyclic repetition rate $> 0.0\%$ or niche coverage drops to $< 25.0\%$.

---

### Hypothesis H6: Generalization to Full Games and Unseen Positions
*The qualified engine demonstrates positive playing strength and tactical reliability across complete tournament games against both Prime v1.1 and classical baselines.*
- **Primary Endpoint:** Match score percentage in 24 paired color-reversed tournament games ($\ge 50.0\%$).
- **Secondary Endpoints:** Blunder rate per game ($0.00$), average game length, draw rate.
- **Minimum Meaningful Effect:** Score $\ge 50.0\%$ with 0 blunders.
- **Falsification Condition:** Match score $< 40.0\%$ with $p < 0.05$.

---

## 2. Experimental Arms (Arms A through K)

All arms evaluated on identical hardware, positions, and budgets:

| Arm ID | Configuration Description | Search Depth | Pruning Mechanisms | Sacrifice Verification | Purpose |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **Arm A** | **Verified EXP-034 Baseline** | Depth 2 | None | Static SEE ($\le -300\text{ cp}$) | Historical control |
| **Arm B** | **Depth 4 Ordinary Search** | Depth 4 | None | Static SEE | Measure plain depth 4 gain |
| **Arm C** | **Depth 5 Ordinary Search** | Depth 5 | None | Static SEE | Measure plain depth 5 gain |
| **Arm D** | **Depth 6 Ordinary Search** | Depth 6 | None | Static SEE | Measure depth 6 ceiling |
| **Arm E** | **Depth 4 + Null Move Pruning** | Depth 4 | NMP ($R=2$) | Static SEE | Isolate NMP effect |
| **Arm F** | **Depth 4 + Late Move Reductions** | Depth 4 | LMR ($R=1$) | Static SEE | Isolate LMR effect |
| **Arm G** | **Depth 4 + NMP + LMR** | Depth 4 | NMP + LMR | Static SEE | Test joint pruning efficiency |
| **Arm H** | **Depth 4 + Sacrifice Verification** | Depth 4 | None | Bounded Escalation | Test sacrifice retention |
| **Arm I** | **Full Proposed Candidate** | Depth 4 | NMP + LMR | Bounded Escalation | Test full integrated system |
| **Arm J** | **Conservative Safety Fallback** | Depth 2 | None | Strict Safety ($\tau=0.15$) | Safety-first reference |
| **Arm K** | **Oracle Reference (Stockfish 19)**| Depth 14 | Stockfish NNUE | Multi-PV 3 | Offline quality ceiling |

---

## 3. Preregistered Acceptance Gates

- **Gate 1 (Zero Mate Blunders):** Exactly 0 mate blunders on the benchmark suite. (PASS / FAIL)
- **Gate 2 (100% Mate-in-1 Conversion):** 10 / 10 mate-in-1 positions converted. (PASS / FAIL)
- **Gate 3 (Sacrifice Retention Rate):** $\ge 75.0\%$ of objectively sound sacrifices preserved. (PASS / FAIL)
- **Gate 4 (Unsound Sacrifice Rejection):** $\ge 90.0\%$ of unsound sacrifices rejected. (PASS / FAIL)
- **Gate 5 (Search Node Efficiency):** $\ge 25.0\%$ node reduction in Arm G vs Arm B. (PASS / FAIL)
- **Gate 6 (Match Play Non-Inferiority):** $\ge 50.0\%$ tournament score in paired games with 0 blunders. (PASS / FAIL)
- **Gate 7 (Deadline Compliance):** 0 / 80 deadline overruns $> 50\text{ ms}$ at 300 ms and 500 ms budgets. (PASS / FAIL)
- **Gate 8 (Peak RSS Limit):** Process RSS $< 1,024\text{ MB}$. (PASS / FAIL)
