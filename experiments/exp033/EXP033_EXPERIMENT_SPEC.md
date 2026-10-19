# MOSAIC EXP-033: Preregistered Experiment Specification

**Experiment ID:** EXP-MOSAIC-033  
**Project:** MOSAIC — Multi-Perspective Chess Intelligence  
**Program:** MOSAIC Prime  
**Title:** Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI)  
**Date:** 2026-10-19  
**Status:** PREREGISTERED  
**Governing Principle:** *Correctness before strength; strength before personality; evidence before release. Novelty requires differentiation, not merely synthesis.*  

---

## 1. Research Questions & Hypotheses

### Primary Research Question
Can a unified chess decision algorithm coupling **Counterfactual Failure Attribution**, **Value-of-Computation Search Allocation**, and **Risk-Constrained Quality-Diversity Selection (CRAI)** achieve superior strategic interestingness and behavioral diversity compared to independent modular baselines, while strictly maintaining tactical soundness and adhering to bounded computation budgets?

### Formal Hypotheses
- **H1 (Tactical Safety Invariant):** Risk-constrained candidate qualification in CRAI will maintain or improve tactical soundness on the held-out adversarial suite compared to Frozen Prime v1.1, achieving $\le 2$ direct mate blunders and sound move rate $\ge 35.0\%$.
- **H2 (Strategic Diversity & Behavioral Non-Repetition):** CRAI's 2D behavioral MAP-Elites grid will achieve a statistically significant increase in move entropy and strategic plan divergence ($\ge 25.0\%$ distinct strategic classes explored across games) while maintaining repetition rate $\le 5.0\%$.
- **H3 (Value of Computation Efficiency):** Candidate-specific VoC allocation will achieve equal or superior decision quality (measured by Centipawn Loss) using $\le 75\%$ of the search nodes compared to compute-matched uniform search.
- **H4 (Coupling Differentiation):** Full coupled CRAI (Arm H) will outperform the straightforward uncoupled pipeline of its independent components (Arm G) by a statistically significant margin (McNemar $p < 0.05$ or paired difference CI strictly positive) on tactical soundness and decision efficiency.
- **H5 (Playing Strength Preservation):** In paired head-to-head matches against Frozen v1.0.0, CRAI (Arm H) will achieve a win rate $\ge 35.0\%$ with 0 illegal moves, avoiding the tactical collapses caused by unconstrained creative sampling.

---

## 2. Experimental Comparison Arms (A through J)

To isolate every component and rigorously test the coupling hypothesis, 10 distinct configurations are preregistered:

| Arm ID | Name | Candidate Expansion | Tactical Risk Gating | Computation Allocation | Strategic Preference Selection | Counterfactual Coupling |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm A** | **Frozen Prime v1.1 Baseline** | $K=8..16$ heuristic | 1-ply SEE + Quiescence | Global PCI (1-10s) | Prime Softmax ($\tau=0.5$) | None |
| **Arm B** | **Classical Simple Baseline** | $K=8..16$ heuristic | 1-ply SEE + Quiescence | Uniform time (1000ms) | Strict Minimax Argmax (0 cp neural) | None |
| **Arm C** | **Adaptive VoC Only** | $K=8..16$ heuristic | 1-ply SEE + Quiescence | Candidate-level VoC | Strict Minimax Argmax | None |
| **Arm D** | **Calibrated Risk Gating Only** | $K=8..16$ heuristic | Two-Tier Conformal Risk | Global PCI (1-10s) | Strict Minimax Argmax | None |
| **Arm E** | **Quality-Diversity (QD) Only** | $K=8..16$ heuristic | None (Raw search score) | Uniform time (1000ms) | 2D MAP-Elites Grid | None |
| **Arm F** | **Attribution Only** | $K=8..16$ heuristic | 1-ply SEE + Quiescence | Global PCI (1-10s) | Strict Minimax Argmax | Diagnostic post-search only |
| **Arm G** | **Uncoupled Linear Pipeline** | $K=8..16$ heuristic | Two-Tier Conformal Risk | Candidate-level VoC | 2D MAP-Elites Grid | Decoupled (No feedback loop) |
| **Arm H** | **Full CRAI (Coupled Architecture)** | Adaptive Expansion | Two-Tier Conformal Risk | Attribution-Guided VoC | Risk-Constrained MAP-Elites | **Closed-Loop Feedback Active** |
| **Arm I** | **Compute-Matched CRAI (No VoC)** | Adaptive Expansion | Two-Tier Conformal Risk | Uniform 1000ms/move | Risk-Constrained MAP-Elites | Closed-Loop Feedback Active |
| **Arm J** | **Conservative Safety-First CRAI** | Adaptive Expansion | Strict Conformal Risk ($\delta=0.01$)| Attribution-Guided VoC | Zero-Diversity Argmax | Closed-Loop Feedback Active |

---

## 3. Evaluation Benchmarks & Datasets

### 3.1 Held-Out Adversarial Tactical Suite (80 Positions)
- **Path:** `experiments/exp032/tactical_suite_manifest.json`
- **Composition:** 80 positions spanning 16 tactical themes (Forks, Pins, Skewers, Discoveries, Back-Rank, Removal of Defender, Deflection, Decoy, Smothered Mate, Desperado, Trapped Piece, Clearance, Intermezzo, Zugzwang, Mate-in-1, Mate-in-2).
- **Oracle Standard:** Stockfish 19 Depth 14 multi-PV (`multipv=3`).

### 3.2 Strategic Diversity & Playability Benchmark (40 Positions)
- **Composition:** 40 open, semi-open, and closed middlegame and endgame positions with multiple playable sound plans ($\ge 3$ candidate moves within 35 cp of oracle best).
- **Evaluation:** Measures behavioral entropy, strategic plan classification (King Attack, Central Break, Flank Infiltration, Prophylaxis), and move divergence across repeated seeds.

### 3.3 Paired Head-to-Head Match Suite (16 Games)
- **Format:** Color-reversed paired matches across 8 canonical openings (Ruy Lopez, Italian, Sicilian Open, French, Caro-Kann, Queen's Gambit, King's Indian, English).
- **Clock:** Blitz (500 ms target calculation budget per move).
- **Opponent:** Frozen MOSAIC v1.0.0 (`MOSAIC-v1.0.0.pt`).

---

## 4. Evaluation Metrics & Success Criteria

### 4.1 Tactical Reliability Metrics
1. **Sound Move Selection Rate:** Percentage of moves with Stockfish 19 D14 $\Delta \text{CPL} \le 35.0\text{ cp}$.
2. **Direct Mate Blunder Rate:** Percentage of positions where the selected move allows immediate opponent checkmate in 1.
3. **Severe Blunder Rate:** Percentage of positions where selected move has $\Delta \text{CPL} \ge 300.0\text{ cp}$.
4. **Mate-in-1 Execution Rate:** Percentage of mate-in-1 positions where mate is successfully executed (Target: 100%).

### 4.2 Decision Quality & Compute Efficiency
1. **Median Centipawn Loss (cp):** 50th percentile of $\Delta \text{CPL}$.
2. **Mean & P95 Calculation Latency (ms):** Wall-clock time per move.
3. **Deadline Overrun Rate:** Percentage of moves exceeding target budget by $>50\text{ ms}$ (Target: 0.0%).
4. **Node Efficiency:** Ratio of sound moves selected per 1,000 search nodes evaluated.

### 4.3 Behavioral Quality & Diversity Metrics
1. **Strategic Plan Divergence:** Number of distinct strategic niches occupied in the MAP-Elites grid across diverse positions.
2. **Move Entropy:** Shannon entropy $H = -\sum p(m) \log_2 p(m)$ across candidate selections.
3. **Repetition Rate:** Fraction of moves that repeat identical board positions in game contexts.

---

## 5. Formal Acceptance Gates (EXP-033)

| Gate ID | Criterion | Mandatory Threshold | Target |
| :---: | :--- | :--- | :--- |
| **Gate 1** | **Implementation Correctness** | 100% legal moves; zero crashes; 100% unit tests pass | 100% Pass |
| **Gate 2** | **Tactical Soundness Invariant** | Sound move rate $\ge 35.0\%$ on 80-position adversarial suite | $\ge 40.0\%$ |
| **Gate 3** | **Mate-in-1 Execution & Defense** | 100% mate-in-1 execution (5/5); $\le 2$ mate blunders overall | 100% Exec / $\le 1$ Blunder |
| **Gate 4** | **Deadline & Budget Compliance** | 0 overruns $>100\text{ ms}$; median cancellation latency $<50\text{ ms}$ | 0% Overruns / $<35\text{ ms}$ |
| **Gate 5** | **Coupling Superiority (H4)** | Full CRAI (Arm H) strictly outperforms Uncoupled Pipeline (Arm G) on Soundness or CPL | Statistically Significant ($p < 0.05$) |
| **Gate 6** | **Strategic Diversity Verification (H2)**| $\ge 20\%$ increase in behavioral feature space coverage vs Arm A | $\ge 30\%$ Increase |
| **Gate 7** | **Compute Efficiency (H3)** | VoC allocation evaluates fewer nodes than compute-matched Arm I for equal or better CPL | Node reduction $\ge 15\%$ |
| **Gate 8** | **Match Play Resilience (H5)** | Win rate vs Frozen v1.0.0 $\ge 30.0\%$; 0 illegal moves; 0 forfeit crashes | $\ge 40.0\%$ Win Rate |

---

## 6. Falsification Protocol

CRAI shall be declared **FALSIFIED / NO-GO** if:
1. Full CRAI (Arm H) does not outperform the straightforward uncoupled pipeline (Arm G) on either tactical soundness or compute efficiency (Falsifying the Core Coupling Hypothesis).
2. CRAI allows $>3$ direct mate blunders on the held-out adversarial suite (Falsifying Tactical Risk Qualification).
3. Strategic diversity optimization degrades playing strength below 25.0% against Frozen v1.0.0.

In the event of falsification, the result will be reported honestly as a negative scientific finding without manufactured substitute data.
