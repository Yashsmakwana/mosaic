# MOSAIC EXP-029 — Stress Test Results Dashboard

**Experiment ID:** EXP-MOSAIC-029  
**Candidate Target:** Frozen MOSAIC v1.0.0 (`77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`)  
**Evaluation Mode:** Zero Retraining, Zero In-Flight Tuning, Multi-Teacher Adversarial Evaluation  
**Status:** **CAPABILITY PROFILE ESTABLISHED**  

---

## 1. Executive Headline Metrics

| Benchmark Track | Sample Size | Sound Move Rate | Median CPL | Mate Blunders | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Track A: Sealed Test Reproduction** | $N=300$ | **34.67%** (104/300) | 165.0 cp | 30.67% (92/300) | 24.92 ms |
| **Track A: Historical Reproduction** | $N=300$ | **36.33%** (109/300) | 485.5 cp | 30.00% (90/300) | 34.35 ms |
| **Track B: 12-Category Stress Test** | $N=120$ | **49.17%** (59/120) [95% CI: 40.4–58.0%] | 26.0 cp | 0.00% (0/120) | 36.18 ms |
| **Track C: Direct Match Play** | $N=12\text{ games}$ | **0.0%** (0W - 0D - 12L) | N/A | 3 direct mates allowed | 38.2 ms |

---

## 2. Track B — Performance Stratified by Category

| Category | Positions ($N$) | Sound Rate | Refuted Rate | Median CPL | Mean CPL | Primary Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Multiple Sound Moves** | 10 | **80.0%** (8/10) | 0.0% | 10.0 cp | 24.5 cp | None (Strong branching coverage) |
| **Endgames & Promotions** | 10 | **70.0%** (7/10) | 20.0% | 6.0 cp | 95.4 cp | Opposition calculations |
| **Material vs King Safety** | 10 | **70.0%** (7/10) | 0.0% | 0.5 cp | 14.0 cp | Greedy piece sacrifice traps |
| **Sole Defensive Move** | 10 | **50.0%** (5/10) | 0.0% | 27.0 cp | 53.9 cp | G1 misses quiet retreat squares |
| **Quiet Positional** | 10 | **50.0%** (5/10) | 0.0% | 17.0 cp | 22.2 cp | Shuffling / oscillation tendency |
| **Tactical Combinations** | 10 | **50.0%** (5/10) | 10.0% | 22.0 cp | 78.1 cp | Multi-ply combinations |
| **Unanimous Divergence** | 10 | **50.0%** (5/10) | 0.0% | 17.5 cp | 51.9 cp | Candidate pruning |
| **Closed Maneuvering** | 10 | **40.0%** (4/10) | 20.0% | 38.5 cp | 148.5 cp | Long-term outpost evaluation |
| **Teacher Disagreement** | 10 | **40.0%** (4/10) | 0.0% | 37.5 cp | 47.3 cp | Value head confidence dispersion |
| **Forced Mates & Threats** | 10 | **30.0%** (3/10) | **20.0%** | **85.5 cp** | **165.5 cp** | Missing multi-ply mate horizon |
| **Hanging Pieces** | 10 | **30.0%** (3/10) | 0.0% | 36.0 cp | 39.6 cp | Overloaded defender identification |
| **Aligns with Minority** | 10 | **30.0%** (3/10) | 0.0% | 37.0 cp | 46.1 cp | Suboptimal human intuition bias |

---

## 3. Failure Attribution Breakdown (Root Cause Register)

Across the 61 non-sound selections in Track B:

```text
┌─────────────────────────────────────────────────────────────┐
│ Failure Category Distribution                               │
├────────────────────────────────┬───────┬──────────┬─────────┤
│ Category                       │ Count │ % Suite  │ % Fails │
├────────────────────────────────┼───────┼──────────┼─────────┤
│ GENERATION_FAILURE             │    51 │   42.5%  │  83.6%  │
│ RANKING_FAILURE                │     8 │    6.7%  │  13.1%  │
│ POSITION_EVALUATION_FAILURE    │     2 │    1.7%  │   3.3%  │
│ NONE (Sound Selections)        │    59 │   49.2%  │    --   │
└────────────────────────────────┴───────┴──────────┴─────────┘
```

> **Key Empirical Discovery:** Over **83.6% of all failures** (51/61) occur because the candidate generator G1 ($K=5$) **omits every sound move from the candidate pool**. The neural value head never receives an opportunity to select a sound move.

---

## 4. Track D — Teacher Agreement & Consensus

| Evaluator / Teacher | Type | Agreement with MOSAIC v1.0.0 | Consensus with Stockfish |
| :--- | :--- | :---: | :---: |
| **T5 — Komodo Dragon 3.3** | Commercial Hybrid NNUE | **29.2%** (35/120) | 56.7% (68/120) |
| **T1 — Stockfish 19 Universal** | Alpha-Beta NNUE | **25.8%** (31/120) | 100.0% (Reference) |
| **T2 — Lc0 CPU (v0.32.1)** | MCTS Deep Neural | **24.2%** (29/120) | 53.3% (64/120) |
| **T4 — Otter Chess (15.3M)** | Compact CNN-Attention | **24.2%** (29/120) | 45.8% (55/120) |
| **T3 — Maia 3 (79M)** | Human Behavioral Transformer | **17.5%** (21/120) | 44.2% (53/120) |

- **Highest Inter-Teacher Consensus:** Lc0 vs Dragon (**60.0%**) and Maia 3 vs Otter (**60.0%**).
- **Behavioral Independence:** Neural human-like models (Maia, Otter) agree strongly with each other, while Alpha-Beta engines (Stockfish, Dragon) agree strongly with each other. MOSAIC agrees most frequently with Komodo Dragon (**29.2%**), reflecting Dragon's active, tactical piece play.

---

## 5. Track C — Direct Match Summary

- **Overall Match Record:** **0-12-0** across 12 color-balanced paired games.
  - vs Stockfish 19 (depth 3): 0-4 (Losses at plies 38, 31, 48, 87)
  - vs Dragon 3.3 (depth 3): 0-4 (Losses at plies 28, 55, 46, 55)
  - vs Lc0 CPU (nodes 30): 0-4 (Losses at plies 14, 27, 22, 33)
- **Rules & Runtime Integrity:** **0 illegal moves** (100% legal moves verified across 484 total match plies).
- **Observed In-Game Failure Modes:**
  1. **Mate Vulnerability:** Conceded direct 1-ply mates under queenside counterattack (e.g., `G02` ply 31: `15... Nxe4 16. Qxf7#`).
  2. **Tactical Overreach:** Grabbing central pawns with early knight incursions while king safety was compromised (`G01` plies 12–16).
  3. **Quiet Shuffling Pathology:** In `G04`, when no forcing checks or captures were present, MOSAIC fell into an oscillating rook shuffle (`Rg8 - Rh8 - Rg8 - Rh8`) for 16 consecutive moves.
