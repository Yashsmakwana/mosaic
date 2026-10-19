# MOSAIC Experiment 025 — Technical Specification & Architecture

**Experiment ID:** `EXP-MOSAIC-025`  
**Mission:** Candidate Generation, Tactical Proposal Quality, and Sound-Move Coverage  
**Date:** 2026-10-11  
**Operating Environment:** Dell Inspiron 7420 (Intel Core i7-1255U CPU, 16 GB RAM), PyTorch 2.14.1+cpu, python-chess 1.11.2  
**Baseline Model:** `moe_tactical_value_only.pt` (SHA-256: `a8e16929...`)  
**Baseline Search Configuration:** `cfg_mosaic_v1_frozen` (SHA-256: `0fbb9d87...`)  

---

## 1. Architectural Motivation & Problem Statement

In MOSAIC Experiments 016–024, decision quality was shown to rely heavily on root candidate proposal:
- In Exp023 and Exp024, turning off candidate expansion caused move soundness to collapse by **-16.0% to -25.0%** ($28.67\% \to 12.67\%$).
- Concurrently, deep value distillation in Exp024 yielded **zero decision quality improvement** ($\Delta = -0.33\%$, McNemar $p = 1.0$), because leaf value differences in shallow depth-2 minimax search rarely change root move selection when winning moves are absent from the root pool.
- In Exp024's baseline audit, **33.00% of clean held-out positions (99/300)** contained **zero sound candidates** in the root pool.

### The Generator Bottleneck
The baseline generator (G0) uses a naive heuristic:
1. It selects the top 3 moves proposed by the feedforward policy head (`root_eval.top_moves[:3]`).
2. If tactical candidate expansion is enabled, it adds up to 3 legal moves that satisfy `board.is_capture(m) or board.gives_check(m)`, sorted by `mvv_lva_score(board, m) if board.is_capture(m) else 1000`.

This introduces two severe structural failure modes:
1. **Forcing Move Truncation & Capture Bias:** In positions with multiple tactical lines, non-capturing checks are assigned a flat score of `1000`, while captures can receive scores up to `50,000`. Consequently, captures crowd out winning checks, and positions with $> 3$ forcing moves arbitrarily drop winning continuations (accounting for 44 of the 99 zero-sound positions).
2. **Blindness to Non-Forcing Tactics:** The generator possesses zero mechanisms to propose quiet defensive moves, check evasions, defensive interpositions against pins and line attacks, or prophylactic pawn breaks (accounting for 55 of the 99 zero-sound positions).

---

## 2. Generator Taxonomy & Modular Proposal Architecture

To systematically isolate which tactical mechanisms solve these failures, we define 7 candidate generator configurations:

```mermaid
flowchart TD
    subgraph Input["Input State"]
        Board["chess.Board"]
        PolicyPrior["Top-K Policy Prior (SoftMoE)"]
    end

    subgraph Modules["Proposal Modules (Legal Moves Only)"]
        G0["G0: Baseline Prior + Naive Forcing (Top-3 Policy + ≤3 Checks/Captures)"]
        G1["G1: Tactical Forcing Expansion<br/>(Checks, Captures, Promotions, Recaptures, Dynamic Priority)"]
        G2["G2: Defensive Response Expansion<br/>(Mating Threat Evasions, Hanging Piece Defense, Interpositions)"]
        G3["G3: Quiet Tactical Proposals<br/>(Piece Defenses, Escape Squares, Counter-Threat Preparations)"]
        G4["G4: Strategic Quiet Proposals<br/>(Pawn Breaks, King Safety, Prophylaxis)"]
    end

    subgraph Ensembles["Ensemble & Diagnostic Oracles"]
        G5["G5: Combined Generator (Ablation-Validated Multi-Module Ensemble)"]
        G6["G6: Diagnostic Reference Oracle (Stockfish Depth 12 Reference Move Upper Bound)"]
    end

    Board & PolicyPrior --> G0 & G1 & G2 & G3 & G4
    G1 & G2 & G3 & G4 --> G5
    Board --> G6
```

### Detailed Generator Specifications:

#### G0 — Baseline Generator (Frozen Reproduction)
- **Rules:**
  - Base moves: Top $B$ policy moves (default $B = 3$).
  - Expansion: Up to $M$ forcing moves ($M = 3$) where `board.is_capture(m) or board.gives_check(m)`.
  - Ordering: `mvv_lva_score if is_capture else 1000`.
  - Max pool size: $3 + 3 = 6$.

#### G1 — Tactical Forcing Expansion
- **Objective:** Overcome capture bias and arbitrary check truncation.
- **Rules:**
  - Base moves: Top 3 policy moves.
  - Tactical checks: Evaluates all legal checking moves. Prioritizes double checks, discovered checks, and checks that restrict enemy king mobility.
  - Tactical captures: MVV-LVA scored captures, including en passant and pawn promotion captures.
  - Promotions: All pawn promotions ($=Q, =N, etc.$).
  - Recaptures: Moves that capture on the square of the opponent's last move.
  - Deduplication: Strict set union preserving highest priority rank.

#### G2 — Defensive Response Expansion
- **Objective:** Answer immediate opponent threats without requiring checks or captures.
- **Rules:**
  - **Check Evasions:** When in check, all legal king moves and interpositions are evaluated.
  - **Mating Threat Scan:** Identifies squares adjacent to own king attacked by $\ge 2$ enemy pieces with queen participation; proposes moves adding defenders or blocking line attacks.
  - **Hanging Piece Defense:** Detects own pieces attacked by enemy pieces with lower or equal value, or pieces with zero defenders under attack (`attackers - defenders > 0`). Proposes retreats to safe squares, interpositions, or moves adding defenders.
  - **Defensive Interpositions:** Moves that step onto rays between enemy sliding pieces (R, B, Q) and high-value friendly targets (K, Q, R).

#### G3 — Quiet Tactical Proposal Expansion
- **Objective:** Non-checking, non-capturing tactical resources.
- **Rules:**
  - **Escape Square Creation:** Pawn pushes or piece vacating moves that open flight squares for trapped or constrained pieces.
  - **Tactical Reinforcement:** Defending an already attacked piece with a pawn or piece of lower value.
  - **Counter-Threat Preparation:** Moves that create a direct attack on an enemy major piece (Q, R) or unpin a defending piece.

#### G4 — Strategic Quiet Proposal Expansion
- **Objective:** Positional soundness on quiet/balanced boards where no direct tactics exist.
- **Rules:**
  - **Pawn Breaks:** Lever moves advancing pawns to challenge enemy pawn chains (`pawn_attacks`).
  - **King Safety:** Castling (if available) or quiet king moves off open/semi-open files.
  - **Piece Activation:** Knight moves to central outposts (e4, d4, e5, d5), bishop moves to long diagonals.

#### G5 — Combined Generator
- **Objective:** Pareto-optimal combination of G1–G4 based on empirical validation set ablations.
- **Deduplication & Budget:**
  - Slices candidates into ranked priority tiers:
    1. Critical check evasions and direct mating defenses.
    2. High-value forcing moves (high MVV-LVA captures and checking refutations).
    3. Top policy moves.
    4. Hanging piece defenses and interpositions.
    5. Quiet tactical preparations and pawn breaks.
  - Enforces configurable maximum candidate budget $K$.

#### G6 — Reference-Assisted Oracle Diagnostic
- **Objective:** Diagnostic ceiling measurement only.
- **Rules:** Queries Stockfish 19 Universal offline at depth 12 to verify if any sound move exists outside G0–G5. Never deployable; strictly an offline analysis tool.

---

## 3. Experimental Matrix (Conditions A through J)

| Condition ID | Generator | Selector / Search Engine | Target Diagnostic Purpose |
| :---: | :---: | :---: | :--- |
| **A** | **G0** | Frozen Baseline (`cfg_mosaic_v1_frozen`) | Baseline reproduction on frozen benchmark |
| **B** | **G1** | Frozen Baseline | Effect of expanded forcing checks/captures |
| **C** | **G2** | Frozen Baseline | Effect of defensive response & threat detection |
| **D** | **G3** | Frozen Baseline | Effect of quiet tactical proposals |
| **E** | **G4** | Frozen Baseline | Effect of strategic quiet proposals |
| **F** | **G5** | Frozen Baseline | Combined multi-module generation effect |
| **G** | **G0** | Frozen Selector + Quiescence Depth Extension ($Q=6$) | Isolating search/verification vs generation |
| **H** | **G5** | Frozen Baseline (Budget-Matched $K = 5$) | Generator-only final fair-budget comparison |
| **I** | **G5** | Tuned Selector (Trained Ranking / QS) | End-to-end best candidate system |
| **J** | **G6** | Offline Reference Engine | Coverage upper-bound ceiling |

---

## 4. Evaluation Regimes & Compute Standardization

1. **Regime 1: Fixed Candidate Budget ($K = 5$)**
   - The baseline G0 evaluates an average of 5.5 candidates per position.
   - Under Regime 1, all generators G0–G5 are strictly truncated to $K = 5$ using their respective internal priority ranking.
   - Directly tests whether intelligent proposal ordering beats naive policy + forcing moves under identical candidate counts.

2. **Regime 2: Fixed Compute Budget ($N_{\max} = 30, Q_{\max} = 20$)**
   - Search tree expansion is bounded by the exact node budget from `cfg_mosaic_v1_frozen`.
   - Node count and wall-clock latency (ms) are recorded with microsecond timestamps.
   - Evaluates whether latency remains within the interactive laptop CPU budget ($\le 85\text{ ms}$).

---

## 5. Statistical Inference Protocol

1. **Paired Bootstrap Confidence Intervals:**
   - 10,000 paired resamples per comparison on identical positions.
   - 95% two-sided intervals reported for $\Delta \text{Coverage}$, $\Delta \text{Soundness}$, $\Delta \text{Median CPL}$, and $\Delta \text{Mate Blunder Rate}$.
2. **Exact McNemar Significance Tests:**
   - Evaluated on discordant pairs $(b, c)$ for move soundness and candidate coverage.
   - Continuity-corrected $\chi^2$ and exact two-tailed $p$-values computed.
3. **Failure Classification Taxonomy:**
   - Class 1: No sound candidate generated in pool.
   - Class 2: Sound candidate generated but excluded by candidate budget cap $K$.
   - Class 3: Sound candidate retained in pool but ranked lower than unsound move by value head / search.
   - Class 4: Search horizon truncation or reference evaluation anomaly.
