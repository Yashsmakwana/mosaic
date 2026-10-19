# MOSAIC EXP-034: Dataset Manifest & Data Leakage Audit

**Audit Date:** 2026-10-19  
**Auditor:** MOSAIC Prime Autonomous Research Team  
**Audit Status:** **PASS — ZERO LEAKAGE DETECTED**

---

## 1. Test Dataset Topography

To ensure rigorous, uncontaminated evaluation, EXP-034 uses two distinct frozen evaluation suites:

### Suite 1: Frozen 80-Position Adversarial Tactical Benchmark
- **File:** `experiments/exp032/tactical_suite_results.jsonl`
- **Total Positions:** $N = 80$
- **Categories (16 total, 5 positions each):**
  1. `pins` (TAC_PIN_01 .. 05)
  2. `skewers` (TAC_SKEWER_01 .. 05)
  3. `forks` (TAC_FORK_01 .. 05)
  4. `discovered_attacks` (TAC_DISC_01 .. 05)
  5. `double_attacks` (TAC_DBL_01 .. 05)
  6. `deflections` (TAC_DEFL_01 .. 05)
  7. `decoying` (TAC_DECOY_01 .. 05)
  8. `overloading` (TAC_OVER_01 .. 05)
  9. `back_rank` (TAC_BACK_01 .. 05)
  10. `clearance` (TAC_CLEAR_01 .. 05)
  11. `interference` (TAC_INTER_01 .. 05)
  12. `x_ray` (TAC_XRAY_01 .. 05)
  13. `zugzwang` (TAC_ZUG_01 .. 05)
  14. `quiet_moves` (TAC_QUIET_01 .. 05)
  15. `underpromotion` (TAC_PROMO_01 .. 05)
  16. `mate_in_1` (TAC_M1_01 .. 10; expanded to 10 positions for high-precision mate conversion verification)

### Suite 2: Frozen Phase 7 Adversarial Falsification Suite
- **File:** `experiments/exp034/adversarial_stress_suite.jsonl`
- **Total Positions:** $N = 24$
- **Target Challenges (12 categories, 2 positions each):**
  1. Immediate forced mate-in-1 execution
  2. Defensive moves against immediate opponent mating threats
  3. Quiet tactical threats (non-checking, non-capturing winning moves)
  4. Objectively sound sacrifices (short-term material drop yielding decisive advantage)
  5. Objectively unsound sacrifices (tactical traps, pseudo-sacrifices)
  6. Deep tactical refutations requiring $> 2$ plies
  7. Zugzwang and low-material endgame precision
  8. Repetition avoidance vs legitimate repetition for a draw
  9. Candidate-generation omission probes (deep quiet infiltration moves)
  10. Severe neural vs classical evaluation disagreement positions
  11. Extreme budget stress (100 ms wall-clock cancellation during quiescence)
  12. Diversity trap positions (where king assault / pawn dynamism descriptors favor blunders)

---

## 2. Anti-Contamination & Data Leakage Audit

1. **Separation from Training Corpora:**
   - The neural weights (`MOSAIC-v1.0.0.pt`) were frozen in EXP-027 (2026-10-09) and have not been retrained, fine-tuned, or adapted on any positions from the EXP-032, EXP-033, or EXP-034 evaluation suites.
   - Zero gradient updates or fine-tuning occur during EXP-034.
2. **Oracle Isolation:**
   - Ground truth labels are derived exclusively from an offline, independent Stockfish 19 Depth 14 multi-PV oracle.
   - No engine under evaluation has access to Stockfish during move selection.
3. **No Metric Contamination:**
   - All centipawn loss and soundness evaluations are computed post-hoc from the oracle's root evaluation and board state evaluations.
   - No move is awarded a favorable score merely because it avoids an obvious material loss; true centipawn loss is measured against Stockfish's top move.
4. **Partition Integrity:**
   - Suite 1 (80 benchmark positions) is used strictly for paired ablation scoring across Arms A through J.
   - Suite 2 (24 stress positions) is held completely separate for Phase 7 adversarial falsification and failure taxonomy.
