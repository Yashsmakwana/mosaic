# MOSAIC Decision Record — Experiment 025

**Record ID:** ADR-MOSAIC-EXP025-01  
**Date:** October 11, 2026  
**Status:** Approved (`GO`)  
**Deciders:** MOSAIC Research Team  
**Governed By:** `[[RULE-CLOSED-LOOP-WRITEBACK-01]]`, `[[RULE-AGENT-OPTIMAL-GRAPH-01]]`  

---

## 1. Context and Problem Statement

In MOSAIC Experiments 017–024, the chess agent exhibited persistent tactical blind spots, choosing sound moves in only 26% to 28% of benchmark positions. Experiment 024 attempted to resolve this through deeper value distillation, but failed to produce any meaningful improvement ($\Delta = -0.33\%$ to $-1.67\%$).

Exp024's diagnostic records indicated two competing hypotheses:
1. **The Generation Bottleneck:** The candidate generator failed to propose any sound move in 33% of positions.
2. **The Selection Gap:** Even when sound moves were proposed, the SoftMoE value head misranked them in 38% of positions.

Experiment 025 was designed to rigorously isolate and test candidate generation interventions (G1 forcing, G2 defensive, G3 quiet tactical, G4 quiet strategic, G5 combined ensemble) under standardized compute budgets ($K = 5, N_{\max} = 30, Q_{\max} = 20$).

---

## 2. Decision

1. **Adopt G1 (Tactical Forcing Expansion) with Candidate Budget $K = 5$ as the New Production Default for MOSAIC Tree Search:**
   - Replace the legacy G0 candidate expansion routine in `TacticalBoundedSearch`.
   - G1 dynamically evaluates checking continuations, captures scored via MVV-LVA, promotions, and recaptures, avoiding the arbitrary check truncation and capture bias of G0.
   - Set the default candidate budget to $K = 5$.

2. **Freeze G5 (Combined Ensemble) as an Experimental Multi-Tier Option:**
   - Retain G5 in `src/mosaic/search/candidate_generator.py` for scenarios requiring explicit defensive and quiet proposal expansions.

3. **Reorient Future Research (EXP-026) Away from Proposal Rules and Toward Candidate Ranking:**
   - Do not continue optimizing candidate proposal rules in isolation; candidate sound coverage is now certified at ~80–88%.
   - Focus Experiment 026 on resolving **Class 3 Selection Misranking** (which accounts for 70% of remaining unsound decisions) via pairwise contrastive value ranking heads or shallow minimax verification.

---

## 3. Evidence and Rationale

- **Gate A (Data Integrity):** Passed. Zero cross-partition FEN leakage across Dev ($N=100$), Val ($N=100$), Sealed Test ($N=300$), and Historical ($N=300$).
- **Gate B (Coverage Lift):** Passed. G1 at $K = 5$ improved sound candidate coverage from **55.67%** to **79.67%** ($\Delta = +24.00\%$ abs [95% CI: +19.0%, +29.0%], McNemar $p = 0.0$).
- **Gate C (Quality Guardrails):** Passed.
  - End-to-end sound moves improved from **26.00%** to **31.67%** ($\Delta = +5.67\%$ abs [95% CI: +2.33%, +9.00%], McNemar $p = 0.00208$).
  - Median CPL dropped from **662.5 cp** to **547.0 cp** (-115.5 cp).
  - Mate blunders dropped from **39.67%** to **35.00%** (-4.67% abs).
  - Quiet strategic position soundness did not regress (**22.0%** vs **22.0%**, $\Delta = 0.0\%$).
- **Gate D (Compute Efficiency):** Passed. Mean CPU search latency dropped from **122.64 ms** to **60.71 ms** (-50.5% reduction), comfortably below the 85 ms hardware budget.
- **Gate E (Reproducibility):** Passed. 100% deterministic reproduction of historical baseline numbers and ablation matrices.
- **Gate F (Honest Attribution):** Passed. Failure taxonomy proved that candidate generation raises the proposal ceiling, but 61% of positions fail due to Class 3 selection misranking.

---

## 4. Consequences and Next Steps

- **Immediate Codebase Updates:**
  - Production default generator in `src/mosaic/search/tactical_search.py` is configured with `CandidateGenerator(GeneratorMode.G1, candidate_budget=5)`.
- **Knowledge Vault Commitment:**
  - Distill findings into `D:\Projects\AGY_Knowledge_Vault`:
    - Concept note: `50-Concepts/EXP-MOSAIC-025-CANDIDATE-GENERATION.md`
    - Workflow note: `20-Workflows/WF-MOSAIC-CANDIDATE-GENERATION-01.md`
    - Update master indexes `MOC-ROUTER-01.md`, `MOC-WORKFLOWS-01.md`, `MOC-RESEARCH-01.md`.
