# MOSAIC v1.0.0 — Known Limitations & Architectural Boundaries

**Document ID:** LIM-MOSAIC-V1-001  
**Release Target:** MOSAIC v1.0.0  
**Candidate Checkpoint:** `MOSAIC-v1-candidate-exp027.pt` (SHA-256 `77f534ce...`)  
**Scope:** Operating envelope, tactical failure mechanisms, and recommended usage restrictions.

---

## 1. Primary Operating Limitations

MOSAIC v1.0.0 is an experimental compact neural chess agent designed for strategic expression, responsive interactive play, and low-compute execution. It is **NOT** a conventional engine designed to maximize competitive Elo or brute-force tactical solutions.

The following fundamental limitations must be understood before deploying MOSAIC v1.0.0:

### 1.1 0-Ply Horizon Blindness & Mate Vulnerability
- **Empirical Observation:** On the sealed benchmark of 300 tactical positions, MOSAIC v1 selects a move resulting in an evaluation loss $\ge 1000$ cp in **30.67% of positions (92/300)**.
- **Root Mechanism:** The production selector `ConfidenceAwareRanker S3` evaluates candidate moves at 0 plies using a multi-signal ensemble combining neural root value, normalized material balance ($w_{mat}=0.5$), policy prior ($w_{pol}=0.5$), and 1-ply SEE safety ($w_{see}=0.5$).
- **The "Material Trap":** Because neural value $v_{root}$ is bounded in $[-1.0, +1.0]$, winning a minor piece awards $+0.30$ to $+0.40$ in additive material bonus. In sharp tactical positions where an opponent threatens an unavoidable mate, the 0-ply selector cannot "see" the opponent's reply unless the destination square itself is defended. Consequently, the agent will frequently capture a hanging piece while walking into a forced mate.

### 1.2 Candidate Generation Ceiling
- **Empirical Observation:** In **16.67% of positions (50/300)**, the candidate generator (G1 tactical-forcing expansion at $K=5$) fails to propose any move with centipawn loss $\le 25$ cp.
- **Consequence:** Even an infallible downstream evaluator cannot select a sound move if the move was never proposed. Any improvement in evaluation accuracy will be capped at the candidate generator's coverage ceiling (currently ~79.67% across all candidates).

### 1.3 Statistical Non-Superiority Over Heuristic Baseline
- **Empirical Observation:** The top-1 sound-move rate on the sealed benchmark is **34.67% (104/300)**, exactly identical to the frozen S3 heuristic baseline ($\Delta = +0.00\%$, $p = 0.81366$, 95% CI $[-2.67\%, +2.67\%]$).
- **Consequence:** Contrastive learning significantly improved move quality in terms of median CPL (dropping from 179.5 cp to 165.0 cp) and exact best-move rate (increasing to 26.67%), but it did **not** increase the percentage of moves achieving Stockfish depth-12 sound classification ($\le 25$ cp).

### 1.4 Extreme Endgame Tactical Limitations
- **Empirical Observation:** Deep pawn endgames (e.g., distant king opposition, pawn breakthroughs, zugzwang) require deep calculation that 0-ply heuristic rankers cannot perform. In simple K+R vs K or K+Q vs K, the engine plays legal moves, but without syzygy tablebases or deep search, it may shuffle or take sub-optimal paths to conversion.

---

## 2. Safe Operating Boundaries

| Use Case / Domain | Supported Status | Recommended Configuration |
| :--- | :---: | :--- |
| **Interactive Casual Human Play** | **SUPPORTED** | Default `MosaicEngine` (fast 28 ms response, engaging natural moves). |
| **Chess Education & Style Modeling** | **SUPPORTED** | Excellent demonstration of SoftMoE specialist routing and human-like strategic intuition. |
| **Ultra-Low-Power Edge Devices (ESP32-S3)** | **SUPPORTED (TARGET)** | Model weights (7.4 MB) and low FLOP count fit microcontroller memory profiles. |
| **High-Stakes Tournament Engine Play** | **NOT RECOMMENDED** | Requires deep Alpha-Beta / MCTS search with transposition tables (deferred to v2). |
| **Tactical Puzzle Solving / Automated Grading** | **NOT RECOMMENDED** | High blunder rate (30.7%) on sharp tactical combinations. |

---

## 3. Mitigation Strategies for Deployments

For deployments where tactical blunders must be minimized:
1. **External Tactical Shield:** Integrate a shallow 2-ply mini-search or Stockfish/Fairy-Stockfish verification filter for top-ranked moves.
2. **Move Verification Callback:** In `MosaicEngine.select_move(board, verify_mate=True)`, reject moves that permit immediate mate-in-1.
3. **Syzygy Tablebase Integration:** Delegate positions with $\le 5$ pieces to standard Syzygy endgame tablebases.
