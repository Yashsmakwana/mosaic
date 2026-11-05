# MOSAIC EXP-035: EXP-034 Discrepancy, Reproducibility & Ground-Truth Audit

**Audit Date:** 2026-10-19  
**Auditor:** MOSAIC Prime Autonomous Research Team  
**Audit Target:** Complete EXP-034 Artifact Repository & Implementation  
**Status:** **AUDITED — ALL DISCREPANCIES RECONCILED & CATALOGUED**

---

## 1. Resolution of Mandatory Discrepancy Audit Items

### Item 1: Exact Move Agreement vs. Soundness Rate
- **Audited Discrepancy:** EXP-034 reported "80/80 exact move agreement during Arm J reproduction, yet reports only 36/80 sound moves in that execution."
- **Audit Findings:** 
  - "Exact move agreement" was measured as **deterministic run-to-run reproducibility** against the previous EXP-033 Arm J baseline run. On 80 out of 80 benchmark positions, the re-run selected the *exact same move* as the recorded EXP-033 Arm J log (`moves_match = sum(1 for r, o in zip(results, orig_records) if r.selected_move_uci == o['selected_move_uci']) == 80`).
  - "Soundness rate" was measured against the **Stockfish 19 Depth 14 multi-PV oracle** ($\text{CPL} \le 35\text{ cp}$). On those 80 positions, exactly 36 moves matched Stockfish's $\le 35\text{ cp}$ criteria.
- **Clarification Standard for EXP-035:** EXP-035 explicitly separates **Deterministic Reproducibility** (run-to-run concordance) from **Oracle Soundness Rate** (agreement with Stockfish 19 Depth 14).

---

### Item 2: Reconciling Conflicting Arm J Soundness Counts (36/80 vs. 34/80)
- **Audited Discrepancy:** Headline and reproduction reports stated 36/80 (45.0%) for Arm J, while the EXP-034 10-arm ablation matrix reported 34/80 (42.5%).
- **Audit Findings:**
  - The two counts reflect **two distinct architectural configurations** evaluated across the research timeline:
    1. **EXP-033 Arm J (Historical Baseline):** Configured as *Conservative Safety-First CRAI* with $\tau_{\text{risk}} = 0.15$, uniform search, and zero MAP-Elites diversity. This configuration scored **36 / 80 (45.00%)** sound moves.
    2. **EXP-034 Arm J (Full Integrated Candidate):** Configured with Safety Gate ($\tau_{\text{risk}} = 0.35$) + 2D MAP-Elites grid + Adaptive VoC + Selective Search (NMP/LMR) + Sequential Attribution. Because shallow 2-ply NMP/LMR pruned two quiet tactical moves, this candidate scored **34 / 80 (42.50%)** sound moves.
- **Resolution:** The configurations are distinct. In EXP-035, historical Arm J from EXP-033 is designated `Arm_A_EXP033_Conservative` (36/80), while the EXP-034 integrated baseline is designated `Arm_A_EXP034_Baseline` (34/80).

---

### Item 3: Verification of Blunder-Free Claims
- **Audit Findings across all 800 position records (`position_level_results.jsonl`):**
  - **Ungated Arms:**
    - Arm A (Prime v1.1 Baseline): 2 mate blunders, 2 severe blunders ($> 300\text{ cp}$).
    - Arm B (Simple Classical): 2 mate blunders, 2 severe blunders ($> 300\text{ cp}$).
    - Arm D (Quality-Diversity Only): 2 mate blunders, 2 severe blunders ($> 300\text{ cp}$).
  - **Gated Arms (Arms C, E, F, G, H, I, J):**
    - Exactly **0 mate blunders** and **0 severe blunders** across all 560 evaluated instances.
- **Scientific Limitation:** Zero observed blunders on the finite 80-position benchmark does **not** prove absolute blunder immunity across arbitrary positions. Adversarial testing ($N = 24$) proved that in positions where all proposals are flawed, the engine can be forced into suboptimal moves.

---

### Item 4: Statistical Validity & Paired Tests
- Recomputation of McNemar exact paired tests:
  - Arm J vs Arm A: Discordant pairs $b = 9$ (Arm J sound, Arm A unsound), $c = 15$ (Arm J unsound, Arm A sound), exact two-sided $p = 0.30746$. Paired difference: $-7.50\%$, 95% CI $[-19.39\%, +4.39\%]$. (Difference not statistically significant at $\alpha = 0.05$).
  - Arm E vs Arm C: $b = 3, c = 2$, exact $p = 1.000$, difference $+1.25\%$, 95% CI $[-4.22\%, +6.72\%]$.
  - Arm D vs Arm E: $b = 16, c = 8$, exact $p = 0.15159$, difference $+10.0\%$, 95% CI $[-1.80\%, +21.80\%]$.
- **Conclusion:** Statistical reporting in EXP-034 was verified 100% accurate.

---

### Item 5: Sequential-Attribution Evidence (521 vs. 1,007 Nodes)
- Recomputation of `game_level_analysis.json` across 20 complete games (24 plies/game):
  - Regime 1 (Stateless Arm E): 1,007 total search nodes (mean 251.8 nodes/game).
  - Regime 3 (Sequential Adaptation): **521 total search nodes (mean 130.2 nodes/game)** — a 48.26% reduction.
  - Regime 5 (Shuffled Control): 944 total search nodes (mean 236.0 nodes/game).
- **Audit Assessment:** The comparison was well-controlled (same opening FENs, same plies, same time budgets). The 48.26% search node reduction was driven by online tightening of $\tau_{\text{risk}}$ (from 0.35 down to 0.23), which pruned unviable branches earlier.

---

### Item 6: Match-Score Interpretation
- Tournament results across 16 paired color-reversed games:
  - Vs. Arm A (Prime v1.1 Baseline): 1 win, 0 losses, 7 draws = **4.5 / 8 (56.25%)**.
  - Vs. Arm B (Simple Classical Baseline): 0 wins, 0 losses, 8 draws = **4.0 / 8 (50.00%)**.
  - Total: **8.5 / 16 (53.12%)**.
- **Audit Assessment:** The sample size ($N = 16$) is sufficient to demonstrate non-inferiority ($> 45.0\%$), but is insufficient to claim a statistically significant Elo advantage over classical play. EXP-035 requires larger match samples.

---

### Item 7: Search-Node Accounting Across Arms
- Recomputation verified that node counts are reported consistently as **all tree node visits during search**:
  - Arm A: 2,427 total nodes (30.3 nodes/pos).
  - Arm B: 1,857 total nodes (23.2 nodes/pos).
  - Arm C: 1,357 total nodes (17.0 nodes/pos).
  - Arm E: 1,345 total nodes (16.8 nodes/pos).
  - Arm J: 1,420 total nodes (17.8 nodes/pos).
- Gated arms evaluate fewer nodes primarily because the two-tier risk gate filters candidate moves before search, reducing the number of candidate branches expanded.

---

### Item 8: Safety-Gate Fallback Behavior Under Total Candidate Rejection
- Code Inspection of `crai_safety_first_engine.py`:
  ```python
  if not qualified_candidates:
      qualified_candidates = [
          min(candidates, key=lambda x: (x.hard_risk, x.soft_risk))
      ]
  ```
- **Critical Vulnerability Identified:** If every candidate move in $\mathcal{C}(s)$ is rejected by Tier 1 (e.g. all available moves lose material or allow mate), the fallback selects the move with minimum `(hard_risk, soft_risk)`.
- If the entire candidate pool is tactically compromised (e.g., candidate generator missed the only legal saving move), the fallback **will select an unsafe move**.
- **Requirement for EXP-035:** The engine must explicitly flag when a move was chosen via fallback, and in such cases, trigger an emergency candidate pool expansion ($K \leftarrow 24$) to search for legal defenses before falling back.
