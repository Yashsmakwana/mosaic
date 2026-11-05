# MOSAIC EXP-035: Dataset Manifest & Data Leakage Audit

**Audit Date:** 2026-10-19  
**Auditor:** MOSAIC Prime Autonomous Research Team  
**Audit Status:** **PASS — ALL DATASETS VERIFIED & ISOLATED**

---

## 1. Frozen Evaluation Datasets Topography

EXP-035 partitions test data into four distinct, non-overlapping evaluation suites:

### Dataset A — Tactical Sacrifice Suite ($N = 8$)
- **File:** `experiments/exp035/datasets/sacrifice_suite.jsonl`
- **Scope:** 8 verified sacrifice positions specifically constructed to audit the interaction between negative static exchange evaluation ($\text{SEE} \le -200\text{ cp}$) and deeper verification search.
- **Partitions:**
  - 4 Objectively Sound Sacrifices (Morphy Opera Queen sacrifice `b3b8`, back-rank deflection `c1c8`, smothered preparation `f7h6`, rook clearance `d1d8`).
  - 4 Objectively Unsound Sacrifices / Traps (`c4f7` pseudo-sacrifice, `f7f5` Damiano blunder, `c3d5` piece drop, `f3e4` queen drop).
- **Oracle Verification:** Stockfish 19 Depth 14 multi-PV confirmed ground-truth labels and continuations.

### Dataset B — Held-Out Adversarial Tactical Benchmark ($N = 80$)
- **File:** `experiments/exp032/tactical_suite_results.jsonl`
- **Scope:** 16 tactical categories $\times$ 5 positions each (pins, skewers, forks, discovered attacks, double attacks, deflections, decoying, overloading, back rank, clearance, interference, x-ray, zugzwang, quiet moves, underpromotion, mate in 1).
- **Purpose:** Primary paired ablation benchmark across Arms A through K.

### Dataset C — Strategic and Endgame Suite ($N = 10$)
- **Scope:** Opposition endgames, pure king and pawn zugzwang, pawn breakthrough races, and defensive rook endgames.

### Dataset D — Full-Game Tournament Suite ($N = 24$ Games)
- **Scope:** 24 paired color-reversed games across 4 major opening families (Ruy Lopez, Sicilian Open, French Advance, Queen's Gambit Declined).

---

## 2. Anti-Contamination & Data Leakage Invariants

1. **Neural Checkpoint Immutability:**
   - The neural model `MOSAIC-v1.0.0.pt` remains frozen byte-for-byte (`77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`).
   - Zero retraining or fine-tuning occurs on any test positions.
2. **Oracle Independence:**
   - Stockfish 19 is used strictly as an offline ground-truth evaluator and tournament arbiter; under zero circumstances is Stockfish called during engine inference.
3. **Partition Isolation:**
   - Dataset A (Sacrifice Suite) was constructed and frozen prior to running engine ablations.
   - Dataset B (80 Benchmark Positions) remains identical to EXP-032, EXP-033, and EXP-034 to guarantee historical comparability.
