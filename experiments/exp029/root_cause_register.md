# MOSAIC EXP-029 — Root Cause Register & Failure Attribution

**Experiment ID:** EXP-MOSAIC-029  
**Candidate Target:** Frozen MOSAIC v1.0.0  
**Operating Principle:** Measure first, explain second, intervene third. Strictly intervention-free diagnostic ledger.  

---

## 1. Overview of Failure Mechanisms

Out of 120 stress-test positions evaluated in Track B, **61 positions resulted in non-sound move selections** ($\Delta CPL > 25\text{ cp}$). In addition, all 12 match games in Track C resulted in losses.

Through detailed per-position tracing across candidate generator proposals, neural value head logits, and multi-ply Stockfish refutation trees, failures are attributed to four distinct structural mechanisms:

```text
┌────────────────────────────────────────────────────────────────────────┐
│ Empirical Root Cause Taxonomy (Track B: 61 Failures)                   │
├───────────────────────────────┬───────┬────────────┬───────────────────┤
│ Failure Mechanism             │ Count │ % of Fails │ Primary Component │
├───────────────────────────────┼───────┼────────────┼───────────────────┤
│ GENERATION_FAILURE            │    51 │      83.6% │ Candidate Gen G1  │
│ RANKING_FAILURE               │     8 │      13.1% │ SoftMoE Value Head│
│ POSITION_EVALUATION_FAILURE   │     2 │       3.3% │ SoftMoE Value Head│
│ MATE_HANDLING_FAILURE (Match) │     3 │      Match │ 1-Ply SEE Shield  │
└───────────────────────────────┴───────┴────────────┴───────────────────┘
```

---

## 2. Detailed Root Cause Registry

### RC-01: Candidate Pool Truncation & Sound Move Exclusion (`GENERATION_FAILURE`)
- **Frequency:** 51 positions (83.6% of all diagnostic failures in Track B).
- **Observed Behavior:** The candidate generator G1 with budget $K=5$ prioritizes immediate checks, captures, promotions, and raw policy priors. In positions requiring quiet retreats, interpositions, or prophylactic king moves, **zero sound moves are proposed**.
- **Case Evidence (`STRESS_001` - Morphy King Safety Defense):**
  - FEN: `r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5`
  - Teachers' Consensus: `e1g1` (Castling, $\Delta CPL = 0$) or `d2d3` ($\Delta CPL = 15$).
  - G1 Proposed Candidates: `['c4f7', 'f3e5', 'c4b5', 'h2h4']`.
  - Sound Moves in Pool: **0**. Castling (`e1g1`) and `d2d3` were completely pruned.
  - S3 Selection: `c4b5` ($\Delta CPL = 52\text{ cp}$, Dubious).
- **Underlying Mechanism:** Hard budget $K=5$ with naive tactical-forcing priority (checks/captures first) starves positional and prophylactic moves when aggressive tactical checks exist.
- **Affected Component:** `mosaic.search.candidate_generator.CandidateGenerator (G1)`.
- **Plausible Intervention for MOSAIC Prime:** Dynamic candidate expansion (G2/G5 defensive and quiet proposal integration) or adaptive budget ($K=8$ in unresolved tactical tension).

---

### RC-02: Direct 1-Ply Checkmate Blindspot (`MATE_HANDLING_FAILURE`)
- **Frequency:** 3 instances in Track C Match Play (`G01`, `G02`, `G03`), and ~30.7% in Track A sealed benchmark.
- **Observed Behavior:** MOSAIC greedily captures undefended pieces or pawns while ignoring an immediate, unpreventable mate on the following ply.
- **Case Evidence (`G02` Match vs Stockfish - Ply 30-31):**
  - Board State: White queen on f3, white bishop on c4, black king on g8, black knight on f6 defending f7.
  - MOSAIC Move (Black): `15... Nxe4??` (grabbing an unprotected pawn).
  - Stockfish Response: `16. Qxf7#` (Checkmate).
  - S3 Evaluation of `15... Nxe4`: Score = 0.94, Uncertainty = 0.08. S3 assigned high confidence to `Nxe4` because 1-ply SEE calculated $+100$ material gain and failed to evaluate opponent's forcing reply.
- **Underlying Mechanism:** S3's tactical safety shield only evaluates 1-ply Static Exchange Evaluation ($SEE$). A 1-ply SEE checks whether the move itself loses material on the destination square, but cannot detect when the departure square unpins or vacates a mating line.
- **Affected Component:** `ConfidenceAwareRanker` tactical safety shield & leaf evaluation horizon.
- **Plausible Intervention for MOSAIC Prime:** 2-ply shallow quiescence / mate-threat verification filter for top-ranked candidates prior to selection.

---

### RC-03: SoftMoE Value Head Tactical Misranking (`RANKING_FAILURE`)
- **Frequency:** 8 positions (13.1% of Track B failures).
- **Observed Behavior:** A sound candidate was present in the G1 pool, but the neural value head and heuristic ranker scored an inferior tactical move higher.
- **Case Evidence (`STRESS_011` - Steinitz Counter-Pin):**
  - FEN: `r1b1kb1r/pppp1ppp/8/4q3/4n3/2N5/PPP1BPPP/R1BQK2R w KQkq - 0 8`
  - Legal Candidates in G1 Pool: `['c3e4', 'e1g1', 'd2d4', 'c1e3']`.
  - Sound Moves: `c3e4` ($\Delta CPL = 0$) and `e1g1` ($\Delta CPL = 12$).
  - S3 Selection: `d2d4` ($\Delta CPL = 68\text{ cp}$).
  - Value Head Prediction: `d2d4` was assigned higher value due to central pawn push heuristics despite losing the c3 knight to `...Nxc3`.
- **Underlying Mechanism:** SoftMoE value head overweights static board features (central space, mobility) relative to immediate tactical piece exchanges.
- **Affected Component:** `SoftMoEMosaicModel` value projection head.
- **Plausible Intervention for MOSAIC Prime:** Contrastive tactical fine-tuning with multi-ply target supervision.

---

### RC-04: Quiet Shuffling / Cyclic Oscillation Pathology (`POSITION_EVALUATION_FAILURE`)
- **Frequency:** 2 positions in Track B (`STRESS_040`, `STRESS_050`) and persistent in Match `G04` (moves 6–27).
- **Observed Behavior:** In closed or semi-closed positions where no captures or checks exist, MOSAIC falls into an oscillating cyclic loop, shuffling pieces back and forth between two squares (e.g., `Rg8 - Rh8 - Rg8 - Rh8`).
- **Case Evidence (`G04` Match vs Stockfish - Plies 12–54):**
  - In a closed Slav structure, MOSAIC as Black moved `...Rg8` on move 6, `...Rh8` on move 7, `...Rg8` on move 8, `...Rh8` on move 11, `...Rg8` on move 12, continuing for 16 moves while Stockfish calmly developed, organized a queenside breakthrough, and won a piece.
- **Underlying Mechanism:** When G1 finds no tactical forcing moves, the policy priors for neutral non-committal moves (like rook toggling) dominate because the value model evaluates both post-move states as identical static values.
- **Affected Component:** Policy head prior distribution & repetition penalty absence.
- **Plausible Intervention for MOSAIC Prime:** Repetition aversion penalty in S3 ranker and candidate generator G4 (strategic quiet proposal expansion: pawn breaks, central outposts).
