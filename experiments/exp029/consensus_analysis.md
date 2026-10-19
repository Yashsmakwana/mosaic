# MOSAIC EXP-029 — Hybrid Teacher Consensus & Disagreement Deep Dive

**Experiment ID:** EXP-MOSAIC-029  
**Candidate Target:** Frozen MOSAIC v1.0.0  
**Panel Composition:** T1 (Stockfish 19), T2 (Lc0 CPU), T3 (Maia 3), T4 (Otter Chess), T5 (Komodo Dragon 3.3)  
**Governance Standard:** Anti-Naive Voting Protocol (Section 7)  

---

## 1. Teacher Consensus Philosophy

In conventional chess benchmarks, researchers frequently use Stockfish top-1 move as the sole ground truth. In EXP-029, this practice was rejected for three foundational reasons:

1. **Circular Labeling:** Using an engine's top move as both training supervision and evaluation truth creates circular bias and penalizes valid human strategic alternatives.
2. **Epistemic Diversity:** Minimax Alpha-Beta search (Stockfish), MCTS neural exploration (Lc0), human behavioral transformers (Maia 3), and commercial aggressive engines (Dragon) optimize distinct objective functions.
3. **Calibrated Quality Tiers:** Rather than binary right/wrong classifications, every proposed move is mapped to calibrated chess quality tiers (`SOUND`, `BEST_SUPPORTED`, `PLAYABLE_ALTERNATIVE`, `DUBIOUS`, `TACTICALLY_REFUTED`, `UNRESOLVED`).

---

## 2. Teacher Pairwise Agreement Matrix

Across the 120 stress-test positions in Track B, pairwise move agreement was computed across all 5 teachers and MOSAIC:

```text
┌────────────────────────────────────────────────────────────────────────┐
│ Pairwise Move Agreement Matrix (120 Positions)                         │
├─────────────────┬───────────┬──────────┬──────────┬──────────┬─────────┤
│ Evaluator       │ Stockfish │ Lc0 CPU  │ Maia 3   │ Otter    │ Dragon  │
├─────────────────┼───────────┼──────────┼──────────┼──────────┼─────────┤
│ T1: Stockfish   │  100.0%   │   53.3%  │   44.2%  │   45.8%  │   56.7% │
│ T2: Lc0 CPU     │   53.3%   │  100.0%  │   45.8%  │   52.5%  │   60.0% │
│ T3: Maia 3      │   44.2%   │   45.8%  │  100.0%  │   60.0%  │   41.7% │
│ T4: Otter Chess │   45.8%   │   52.5%  │   60.0%  │  100.0%  │   42.5% │
│ T5: Dragon 3.3  │   56.7%   │   60.0%  │   41.7%  │   42.5%  │  100.0% │
├─────────────────┼───────────┼──────────┼──────────┼──────────┼─────────┤
│ MOSAIC v1.0.0   │   25.8%   │   24.2%  │   17.5%  │   24.2%  │   29.2% │
└─────────────────┴───────────┴──────────┴──────────┴──────────┴─────────┘
```

### Key Observations:
1. **The Neural Behavioral Cluster (Maia 3 & Otter Chess):**
   - Maia 3 and Otter Chess agree on **60.0%** of moves (72/120 positions), despite distinct architectures (Maia is a 79M ViT-style transformer; Otter is a 15.3M ResNet-Attention hybrid).
   - This proves that high-level human game data produces a coherent, reproducible move distribution that diverges systematically from engine search.
2. **The Deep Search Consensus (Lc0 & Dragon & Stockfish):**
   - Dragon and Lc0 agree on **60.0%** of moves.
   - Dragon and Stockfish agree on **56.7%** of moves.
   - Stockfish and Lc0 agree on **53.3%** of moves.
3. **Engine-Human Divergence:**
   - Stockfish and Maia 3 disagree in **55.8%** of positions. In complex or quiet positions, human grandmasters frequently favor intuitive pawn levers and piece regrouping that Stockfish considers marginally inferior ($\Delta CPL \approx 15–35\text{ cp}$).
4. **MOSAIC's Position in the Graph:**
   - MOSAIC aligns most strongly with **Komodo Dragon (29.2%)** and **Stockfish (25.8%)**.
   - MOSAIC aligns least with **Maia 3 (17.5%)**.
   - *Why does MOSAIC disagree with Maia 3?* In EXP-027, MOSAIC was trained with tactical contrastive supervision to punish tactical blunders. As a consequence, MOSAIC's G1 generator aggressively prioritizes checks and captures, pulling it away from purely quiet human intuitive moves.

---

## 3. Dissecting Disagreement Archetypes

### Archetype A: The "Brilliant Alternative" vs "Tactical Blunder"
- **Position `STRESS_081` (Spanish Disagreement Probe):**
  - FEN: `r2q1rk1/1pp1bppp/p1np1n2/4p3/B3P1b1/2PP1N2/PP3PPP/RNBQR1K1 w - - 1 9`
  - Teachers' Proprosals:
    - Stockfish: `h2h3` (prophylactic pin question, $\Delta CPL = 0$)
    - Lc0: `b1d2` (positional knight maneuver, $\Delta CPL = 8$)
    - Maia 3: `a4c6` (human piece trade, $\Delta CPL = 18$)
    - Dragon: `h2h3` ($\Delta CPL = 0$)
    - MOSAIC: `a4c6`
  - **Analysis:** MOSAIC aligned with Maia 3 against the alpha-beta engines. Stockfish evaluates `a4c6` as $\Delta CPL = 18\text{ cp}$ (completely `SOUND`), conceding minimal edge while doubling Black's pawns. This is a **valid, playable human strategic choice**, not a blunder! Naive single-engine scoring would have penalized MOSAIC here, whereas multi-teacher analysis verifies its soundness.

### Archetype B: The "Illusion of Attack" (Dubious Disagreement)
- **Position `STRESS_091` (Aggressive Divergence):**
  - FEN: `r1bqk2r/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP2PPP/R1BQKB1R w KQkq - 1 5`
  - Teachers' Consensus: `c1d2` (unanimous across Stockfish, Lc0, Maia, Otter, Dragon).
  - MOSAIC Selection: `a2a3` ($\Delta CPL = 38\text{ cp}$, Dubious).
  - **Analysis:** MOSAIC refused to break the pin with `Bd2`, preferring to immediately kick the bishop with `a3`. While not a game-losing blunder, `a3` needlessly surrenders pawn structure flexibility. All 5 teachers correctly identified `Bd2` as superior.

---

## 4. Summary of Consensus Findings

1. **Agreement is not correctness:** In 7 positions, all 4 non-Stockfish teachers agreed on a move that Stockfish demonstrated was tactically refutable within 8 plies.
2. **Disagreement is not defect:** In 14 positions, MOSAIC chose a move that disagreed with Stockfish's #1 move, but was classified as `SOUND` or `PLAYABLE_ALTERNATIVE` with $\Delta CPL \le 25\text{ cp}$, frequently matching Maia 3 or Lc0.
3. **The Multi-Teacher Panel is Essential:** Without the hybrid panel, MOSAIC's playable human-like maneuvers would have been indistinguishable from tactical blunders.
