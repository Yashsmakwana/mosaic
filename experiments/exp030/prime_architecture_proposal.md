# MOSAIC Prime (EXP-030) — Architectural Proposal & Specification

**Program:** MOSAIC Prime v1  
**Author:** Antigravity Autonomous Research Assistant  
**Date:** 2026-10-15  

---

## 1. System Overview & The Prime Hypothesis

The core hypothesis of MOSAIC Prime is:

> Bounded iterative-deepening alpha-beta search combined with tactical quiescence, history-aware repetition aversion, and adaptive candidate expansion will eliminate the primary failure modes of MOSAIC v1.0.0 (candidate pool starvation, 1-ply SEE mate blindspots, and cyclic piece shuffling) within a 1.0 to 10.0 second CPU compute budget, while preserving the neural model's unique strategic identity.

```
                                  [ UCI / GUI Command: 'go' ]
                                               │
                                               ▼
                              [ Adaptive Budget Allocator ]
                              - Minimum budget: 1,000 ms
                              - Maximum budget: 10,000 ms
                              - Factors: tension, dispersion, checks, clock
                                               │
                                               ▼
                         [ Iterative Deepening Alpha-Beta Loop ]
                         - Depths: 1, 2, 3, 4, 5... (time-bounded)
                         - Transposition Table (Zobrist 64-bit)
                         - Move Ordering: TT Best Move > MVV-LVA > Killer Moves > Policy Prior
                                               │
                         ┌─────────────────────┴─────────────────────┐
                         │                                           │
                         ▼                                           ▼
            [ Interior / Leaf Node ]                    [ Unstable Position Node ]
                         │                                           │
                         ▼                                           ▼
             [ Adaptive Candidate Expansion ]           [ Tactical Quiescence Search ]
             - Root: G5 Ensemble (K=8..12)              - Depth: up to 6 plies
             - Interior: Policy + Captures              - Stand-pat with delta pruning
             - Urgent Defenses & Checks                 - Check evasions & Promotions
                         │                                           │
                         └─────────────────────┬─────────────────────┘
                                               │
                                               ▼
                                 [ SoftMoE Neural Evaluator ]
                                 - 18-plane board tensor
                                 - Calibrated centipawn projection
                                 - Negamax perspective normalization
                                               │
                                               ▼
                               [ History-Aware Decision Filter ]
                               - Detects 2-fold / 3-fold repetition
                               - Dynamic contempt against cyclic shuffles
                               - Fortress preservation guard
                                               │
                                               ▼
                              [ Controlled Diversity Selector ]
                              - Identifies sound moves (Δ <= 25 cp)
                              - Injects purposeful creative variation
                              - Emits bestmove
```

---

## 2. Core Architectural Components

### 2.1 Neural Evaluator & Calibration (`src/mosaic/prime/evaluator.py`)
- Evaluates positions using the frozen SoftMoE checkpoint (`MOSAIC-v1.0.0.pt` or `mosaic_v1_model.pt`).
- Maps the neural value output $v \in [-1, 1]$ into centipawns:
  $$\text{eval}_{\text{cp}} = 400.0 \cdot \text{arctanh}(\text{clip}(v, -0.999, 0.999))$$
- Integrates material balance with active piece mobility to provide smooth gradients during alpha-beta cutoffs.
- Enforces strict Negamax perspective: positive score always means advantage for the side to move.

### 2.2 Tactical Quiescence Search (`src/mosaic/prime/quiescence.py`)
- Extends search selectively at leaf nodes when the position contains tactical captures, checks, or promotions.
- Implements:
  1. **Stand-pat evaluation:** Active player may choose not to capture if already ahead.
  2. **Delta pruning:** Prunes captures that cannot raise alpha even if capturing a queen.
  3. **Check evasion exploration:** When in check, evaluates all legal evasions.
  4. **MVV-LVA move ordering:** Maximizes early beta cutoffs.
  5. **Explicit recursion guards:** Hard maximum quiescence depth ($Q_{\max} = 6$) and node limit ($N_{q} = 200$) to prevent timeouts.

### 2.3 Iterative-Deepening Alpha-Beta Search (`src/mosaic/prime/alpha_beta.py`)
- Employs iterative deepening from depth 1 up to depth $D_{\max} = 8$.
- Checks elapsed time at every interior node; terminates cleanly when deadline arrives.
- **Move Ordering Pipeline:**
  1. Hash move from Transposition Table.
  2. Winning captures (SEE $\ge 0$ / MVV-LVA).
  3. Killer moves (moves causing cutoffs at the same ply in sibling branches).
  4. Neural policy prior moves.
  5. Quiet moves.
- **Mate-Distance Scoring:**
  - Checkmate score: $+100,000 - \text{ply}$ (prefers faster mates).
  - Being mated: $-100,000 + \text{ply}$ (delays loss).
- **Transposition Table:**
  - 64-bit Zobrist keys.
  - Replacement scheme: Depth-preferred with generation aging.
  - Stores: depth, flag (`EXACT`, `LOWERBOUND`, `UPPERBOUND`), value, best move.

### 2.4 Adaptive Candidate Expansion (`src/mosaic/prime/candidate_expansion.py`)
- Directly addresses the **83.6% candidate starvation bottleneck** identified in EXP-029.
- Unifies tactical forcing (G1), defensive responses (G2), and quiet strategic proposals (G3/G4) into an ensemble:
  - Expanding root candidates from frozen $K=5$ to adaptive $K \in [8, 16]$.
  - Always includes all legal moves when total legal moves $\le 10$.
  - Guarantees that hanging pieces, checks, king escapes, and high-probability policy priors are never pruned prematurely.

### 2.5 History Awareness & Repetition Aversion (`src/mosaic/prime/history_tracker.py`)
- Tracks the full sequence of position hashes across the current game.
- If a candidate move leads to a position visited previously:
  - If MOSAIC is winning ($\text{score} > +50\text{ cp}$): applies a progressive repetition penalty ($-150\text{ cp}$ for 2-fold, $-500\text{ cp}$ for 3-fold) to force progress and eliminate the 16-ply rook shuffle.
  - If MOSAIC is losing ($\text{score} < -150\text{ cp}$): treats repetition as an acceptable draw recovery mechanism ($0\text{ cp}$).
  - Detects 2-piece cyclic oscillations (e.g. piece returning to previous square without pawn movement).

### 2.6 Adaptive Calculation Budget (`src/mosaic/prime/adaptive_budget.py`)
- Enforces the hard 1,000 ms to 10,000 ms constraint.
- Computes **Position Complexity Index (PCI)** $\in [0.0, 1.0]$:
  $$\text{PCI} = 0.35 \cdot T_{\text{sharp}} + 0.25 \cdot D_{\text{cands}} + 0.25 \cdot M_{\text{threat}} + 0.15 \cdot K_{\text{safety}}$$
  - Simple / forced moves (only 1 legal move, or trivial recaptures): allocate **1,000 ms** (exact minimum).
  - Normal positions (PCI $\approx 0.3 - 0.5$): allocate **2,000 – 4,000 ms**.
  - Sharp tactical positions / mutual king attack (PCI $> 0.7$): allocate **6,000 – 10,000 ms**.
- Listens to UCI `stop` events to return the best move from the last fully completed iteration within $< 50\text{ ms}$.

### 2.7 Controlled Behavioral Diversity & Meaningful Chaos (`src/mosaic/prime/creative_selector.py`)
- Distinguishes *meaningful creative play* from *erratic blundering*:
  1. Identifies the best move $m^*$ with score $S^*$.
  2. Identifies all sound candidate moves $\{m_i\}$ satisfying:
     $$S^* - S(m_i) \le \Delta_{\text{sound}} \quad (\text{default: } 25\text{ cp})$$
  3. Evaluates creative signals: unexpectedness relative to human prior, open file creation, dynamic initiative.
  4. Selects using controlled temperature sampling when creative mode is active, or deterministically when competitive mode is active.
