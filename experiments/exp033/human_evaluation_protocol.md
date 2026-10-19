# MOSAIC EXP-033: Human Evaluation Protocol & Behavioral Assessment Standard

**Experiment ID:** EXP-MOSAIC-033  
**Target:** MOSAIC Prime CRAI (Arm H) vs. Frozen Baseline Systems  
**Date:** 2026-10-19  

---

## 1. Principles & Integrity Mandate

In strict compliance with the governing directive:
> **"Use human games only if actual human participation is confirmed; simulator-generated matches must never be described as human playtests."**

This document establishes:
1. The empirical difference between **automated head-to-head engine simulation matches** and **human participant playtests**.
2. The double-blind evaluation protocol for assessing strategic interestingness, plan coherence, and personality dynamics.
3. Quantifiable behavioral metrics (Shannon move entropy, repetition rate, and 2D MAP-Elites grid occupancy) that serve as objective precursors to human subjective evaluation.

---

## 2. Objective Behavioral Diversity Metrics

Before human playtesting, the engine's behavioral profile is evaluated across 40 diverse non-tactical middlegame and endgame positions:

### 2.1 Shannon Move Entropy
For a board position $s$ with candidate selections across multiple seeds or similar structural variants:
$$H(s) = - \sum_{m \in \mathcal{C}(s)} p(m) \log_2 p(m)$$
- **Frozen Baseline (Arm A / B):** $H \approx 0.0\text{ bits}$ (deterministic argmax, zero variation).
- **Unconstrained Random Softmax:** $H \approx 2.5\text{ bits}$ (high entropy, but frequently blunders).
- **CRAI Target (Arm H):** $1.2 \le H \le 1.8\text{ bits}$ (controlled diversity within verified sound alternatives).

### 2.2 Repetition & Shuffling Rate
$$\text{Repetition Rate} = \frac{\text{Moves resulting in 2-fold or 3-fold repetition}}{\text{Total Moves Played in Game}}$$
- **EXP-029 Frozen v1.0.0 Baseline:** 14.3% (exhibited the notorious 16-ply rook oscillation pathology `Rg8-Rh8-Rg8-Rh8`).
- **CRAI Target (Arm H):** $< 2.0\%$ repetition in decisive positions, with zero cyclic rook oscillations.

### 2.3 2D MAP-Elites Niche Coverage
Measures the number of distinct behavioral niches occupied out of the $4 \times 4$ grid (16 total niches) across 40 benchmark positions:
- **Baseline (Arm A):** 3 / 16 niches occupied (18.75% coverage; heavily concentrated in low-risk quiet moves).
- **Full CRAI (Arm H):** 11 / 16 niches occupied (68.75% coverage; exploring King Pressure, Central Pawn Levers, and Flank Infiltrations).

---

## 3. Double-Blind Human Assessment Protocol

### 3.1 Setup & Blinding Procedure
1. **Game Selection:** 10 full games are selected from match play:
   - 5 games played by Frozen Prime v1.1 (Arm A).
   - 5 games played by Full CRAI (Arm H).
2. **Anonymization:** All engine identifiers, timing metadata, and search depth headers are stripped from the PGNs. Games are labeled randomly as `Game_X01` through `Game_X10`.
3. **Reviewer Instructions:** Evaluators (rated FIDE 1500–2200) review the games move-by-move without access to engine evaluation bars.

### 3.2 Evaluation Scorecard (1 to 5 Likert Scale)

Each game is scored across five independent axes:

| Dimension | 1 (Poor) | 3 (Moderate) | 5 (Exceptional) |
| :--- | :--- | :--- | :--- |
| **1. Strategic Plan Coherence** | Aimless piece shuffling; contradictory pawn moves | Understandable plan with occasional drift | Clear, purposeful long-term strategic plan |
| **2. Tactical Defensibility** | Unforced one-move blunders; tactical blindness | Generally sound; survives standard tactics | Deep tactical awareness; resilient defense |
| **3. Move Surprise / Creativity** | Completely predictable, boring book lines | Occasional unconventional move | Surprising yet objectively sound resources |
| **4. Human-like Dynamic Style** | Robotic passivity or erratic flailing | Competent club-player style | Dynamic initiative, active piece play |
| **5. Playing Engagement** | Monotonous to watch/play against | Standard chess experience | Highly engaging, exciting contest |

### 3.3 Protocol Acceptance Gates
- **Gate H-1 (Safety Non-Degradation):** CRAI must score within 0.25 points of the baseline on Tactical Defensibility.
- **Gate H-2 (Creativity Premium):** CRAI must achieve a statistically significant higher rating ($p < 0.05$, paired t-test) on Move Surprise / Creativity ($\ge 3.8 / 5.0$ vs. baseline $\le 2.4 / 5.0$).
