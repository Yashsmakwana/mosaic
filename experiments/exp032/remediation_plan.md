# MOSAIC PRIME v1.1 — Remediation & Engineering Plan

**Experiment ID:** EXP-MOSAIC-032  
**Target:** MOSAIC Prime v1.0.0 → v1.1 Candidate  
**Core Directive:** Fix one class of defect at a time, verify with unit tests, measure incremental effects, and retain only verified improvements.

---

## 1. Remediation Architecture & Phased Work Breakdown

```
 Phase 1: Baseline Audit & Reproduction [COMPLETE]
    │
    ▼
 Phase 2: Evaluation Integrity Repair
    ├─ Eliminate 1-ply heuristic fallbacks
    ├─ Implement multi-metric Stockfish 19 / reference pipeline
    └─ Recalculate 120-position stress and 71-position tactical suites
    │
    ▼
 Phase 3: Search Correctness Repair
    ├─ Fix Transposition Table mate-distance ply normalization (score ± ply)
    ├─ Unify MATE_SCORE and MATE_THRESHOLD constants across all modules
    └─ Add regression tests for chess rules (castling, promotions, repetitions)
    │
    ▼
 Phase 4: Candidate Starvation Elimination
    ├─ Re-engineer PrimeCandidateGenerator to proposal pools:
    │   (Priors + Checks + Captures + Quiet Infiltrations + Pawn Advances)
    ├─ Guarantee retention of critical quiet moves (e.g. Qc7!)
    └─ Benchmark candidate coverage on difficult tactical/strategic suites
    │
    ▼
 Phase 5: Hard Wall-Clock Search Deadlines
    ├─ Integrate monotonic time checks in recursive search and quiescence
    ├─ Ensure safe unwinding to previous completed iterative-deepening depth
    └─ Stress test with 15 standard queries + expanded adversarial timing set
    │
    ▼
 Phase 6: Neural Evaluator Calibration & Scaling
    ├─ Compare: Frozen v1 vs Material+Mobility vs Scaled Neural (100cp vs 300cp)
    └─ Determine optimal blend to prevent aggressive checking sacrifices (Bxf7+)
    │
    ▼
 Phase 7: Rebuilt Held-Out Tactical Qualification Suite
    ├─ Construct fresh un-tuned 80-position adversarial suite
    └─ Evaluate sound-move rate, mate blunders, and severe blunders
    │
    ▼
 Phase 8: Behavioral Quality & Opening Line Defense
    ├─ Prevent unsound opening thrusts (e.g. 3...d5?!)
    └─ Ensure clean draw acceptance in losing positions
    │
    ▼
 Phase 9: Systematic Component Ablations (Variants A-J)
    │
    ▼
 Phase 10: Head-to-Head Match Play (v1.1 vs v1.0.0) & Playtests
    │
    ▼
 Phase 11: Release Certification Gates & Deliverables
```

---

## 2. Gate Criteria for MOSAIC Prime v1.1 Candidate Advancement

- **Gate A (Integrity):** Checkpoint `MOSAIC-v1.0.0.pt` preserved byte-for-byte (`77f534...`).
- **Gate B (Evaluation Validity):** Zero heuristic material fallbacks; 100% of benchmark moves evaluated via certified depth-14 engine analysis.
- **Gate C (Search Correctness):** Transposition table mate scores normalized by ply; score conventions unified; 0 regression failures.
- **Gate D (Candidate Coverage):** `Qc7` and quiet strategic infiltrations retained in candidate pools.
- **Gate E (Tactical Reliability):** 0 mate blunders on qualification suite; severe blunder rate reduced by $\ge 50\%$.
- **Gate F (Deadline Compliance):** Deadline overrun rate $< 5\%$ across all timing tests; cancellation latency $< 100\text{ ms}$.
- **Gate G (Evaluator Contribution):** Positional weight calibrated; neural evaluation measurably helps search or is held constant with documented constraints.
- **Gate H (Playing Strength):** Statistically superior head-to-head performance vs frozen v1.0.0 ($\ge 65\%$ match score over paired games).
