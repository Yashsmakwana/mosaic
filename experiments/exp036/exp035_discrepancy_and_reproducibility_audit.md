# MOSAIC EXP-035: Discrepancy, Reproducibility & Causal Failure Audit
## Pre-Experiment Scientific Verification for MOSAIC EXP-036

**Experiment ID:** `EXP-MOSAIC-036-AUDIT`  
**Date:** 2026-11-05  
**Auditor:** Independent Research Lead  
**Governing Baseline:** MOSAIC Prime v1.1 / EXP-035 Candidate Checkpoint (`releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`)  
**Audited Target:** Complete EXP-035 artifact tree (`experiments/exp035/`)  
**Status:** **AUDIT COMPLETE — 2 CRITICAL PATHOLOGIES DISCOVERED & ISOLATED**

---

## 1. Executive Summary & Audit Verdict

In accordance with Phase 0 of the EXP-036 mandate, an exhaustive clean-room audit was conducted across all 26 artifacts of EXP-035, the frozen certified model checkpoint, raw position-level evaluations ($N=968$), tournament PGNs ($N=24$), runtime traces, and statistical reports.

### Key Audit Findings:
1. **Model Checkpoint Integrity Certified:**
   The certified weights file `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt` matches the immutable master SHA-256 hash `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` byte-for-byte.
2. **Ablation Data Recomputed with 100.0% Exact Concordance:**
   Recomputation from the 968 raw records in `experiments/exp035/results/position_level_results.jsonl` reproduced all headline metrics in `ablation_results.csv` and `final_research_report.md` with zero divergence:
   - Arm A (EXP-034 Baseline, $d=2$): 36 / 80 sound (45.00%)
   - Arm B (Ordinary $d=4$): 37 / 80 sound (46.25%)
   - Arm C (Ordinary $d=5$): 40 / 80 sound (50.00%)
   - Arm D (Ordinary $d=6$): 39 / 80 sound (48.75%)
   - Arm G ($d=4$ + NMP + LMR): 37 / 80 sound (46.25%)
   - Arm H ($d=4$ + SacVerify): 37 / 80 sound (46.25%)
   - Arm I (Full Candidate): 39 / 80 sound (48.75%), strict sound 34 / 80 (42.50%), 0 mate blunders, 19 severe blunders, median latency 294.9 ms, median CPL 38.5 cp.
   - Arm J (Conservative Safety): 47 / 80 sound (58.75%) in 856 nodes.
3. **Critical Discovery 1: The Tier-2 Risk Sign Inversion Pathology (Root Cause of Games 23 & 24):**
   In `mosaic_deeper_search_engine.py`, the drop calculation was implemented as:
   $$\Delta_{\text{drop}} = \max(0.0, -qs\_score - v\_static)$$
   Because both `v_static` and `qs_score` are evaluated *after* `board.push(move)` from the side-to-move's (opponent's) perspective, negating `qs_score` inverts the metric. When the position favors the mover (i.e. the opponent's score is negative, e.g. $-97.7\text{ cp}$), the expression computes:
   $$-(-97.7) - (-97.7) = +195.4\text{ cp}$$
   This triggers an artificial drop of nearly $200\text{ cp}$, producing $P_{\text{risk}} = 0.974 > 0.35$ and **pruning winning moves and piece recaptures**!
   - In Game 24 (Ply 6), Black played `c5??` instead of `exd5` or `Nxd5` because the safety gate pruned both winning recaptures ($P_{\text{risk}} = 0.974$ and $0.992$).
   - In Game 23 (Ply 15 & 17), White played erratic pawn pushes (`11. f5??`) and hung the Queen with `12. Bd2??` for the same reason.
4. **Critical Discovery 2: Pre-Search Bottleneck (Root Cause of 8 Deadline Overruns):**
   All 8 overrun positions ($>350\text{ ms}$, max 470.04 ms) exhibited `nodes = 1`. Profiling revealed that the 300 ms budget was fully exhausted **before alpha-beta search even started**: candidate generation and per-candidate two-tier evaluation executed up to 9 neural forward passes on CPU and 8 full unconstrained quiescence searches with zero deadline checks. By the time `_alpha_beta_search` was entered, `time.perf_counter() >= deadline` was already true, immediately returning after 1 node.
5. **Artifact Manifest Timestamp Discrepancy:**
   Artifact `experiments/exp035/final_research_report.md` exhibited a hash mismatch with `checkpoint_and_artifact_manifest.json` because the manifest was generated at 22:45:00Z before the vault scribe subagent wrote the final publication-grade markdown at 22:49:21Z.

---

## 2. Checkpoint and Manifest Audit

| Artifact Path | Expected SHA-256 | Actual SHA-256 | Status | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt` | `77f534ce...` | `77f534ce...` | **PASS** | Exact certified model checkpoint (1,939,078 parameters) |
| `experiments/exp035/EXP035_EXPERIMENT_SPEC.md` | `c36ffefb...` | `c36ffefb...` | **PASS** | Preregistration specification |
| `experiments/exp035/mathematical_and_implementation_spec.md` | `6713377d...` | `6713377d...` | **PASS** | 4-state taxonomy and NMP/LMR math spec |
| `experiments/exp035/nmp_lmr_correctness_audit.md` | `93b2f31b...` | `93b2f31b...` | **PASS** | Pruning safety audit |
| `experiments/exp035/dataset_manifest_and_leakage_audit.md` | `a6714b43...` | `a6714b43...` | **PASS** | Zero-leakage dataset manifest |
| `experiments/exp035/datasets/sacrifice_suite.jsonl` | `7fa83ca9...` | `7fa83ca9...` | **PASS** | 8 certified sacrifice test positions |
| `experiments/exp035/arm_definitions_and_hashes.json` | `49d62e2c...` | `49d62e2c...` | **PASS** | Arm configuration hashes |
| `experiments/exp035/mosaic_deeper_search_engine.py` | `6e8f2232...` | `6e8f2232...` | **PASS** | Reference search engine |
| `experiments/exp035/results/position_level_results.jsonl` | `424bdaee...` | `424bdaee...` | **PASS** | 968 raw evaluations |
| `experiments/exp035/results/ablation_results.csv` | `e3db4ce2...` | `e3db4ce2...` | **PASS** | 11-arm summary table |
| `experiments/exp035/results/match_play_results.json` | `4caa69e8...` | `4caa69e8...` | **PASS** | 24 tournament games |
| `experiments/exp035/results/match_play_pgns.pgn` | `67652120...` | `67652120...` | **PASS** | Match PGN records |
| `experiments/exp035/results/statistical_report.json` | `ea4ad341...` | `ea4ad341...` | **PASS** | Statistical analysis |
| `experiments/exp035/results/runtime_profiling.json` | `1a6516a8...` | `1a6516a8...` | **PASS** | Multi-budget sweep |
| `experiments/exp035/results/adversarial_failure_catalogue.json` | `97b33ead...` | `97b33ead...` | **PASS** | 24 adversarial stress positions |
| `tests/prime/test_exp035_deeper_search.py` | `008220c1...` | `008220c1...` | **PASS** | 7/7 unit tests passing |
| `experiments/exp035/final_research_report.md` | `d7b7b6da...` | `e7f0e5b7...` | **RECONCILED** | Scribe subagent wrote final version post-manifest generation |

---

## 3. Recomputed 11-Arm Ablation Metrics & Statistical Verification

All metrics were recomputed from the 968 raw position records in `experiments/exp035/results/position_level_results.jsonl`:

| Arm ID | Architectural Configuration | Sound Moves ($\le 35\text{ cp}$) | Sound Rate (%) | Wilson 95% Confidence Interval | Strict Sound ($\le 15\text{ cp}$) | Mate Blunders | Severe Blunders ($>300\text{ cp}$) | Mean Nodes / Move | Median Latency (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A** | Baseline ($d=2$) | 36 / 80 | 45.00% | [34.58%, 55.88%] | 30 / 80 (37.50%) | 0 | 18 | 18.6 | 291.7 |
| **Arm B** | Ordinary ($d=4$) | 37 / 80 | 46.25% | [35.75%, 57.10%] | 32 / 80 (40.00%) | 0 | 19 | 22.0 | 294.5 |
| **Arm C** | Ordinary ($d=5$) | 40 / 80 | 50.00% | [39.30%, 60.70%] | 31 / 80 (38.75%) | 0 | 16 | 28.4 | 295.2 |
| **Arm D** | Ordinary ($d=6$) | 39 / 80 | 48.75% | [38.11%, 59.51%] | 34 / 80 (42.50%) | 0 | 16 | 33.3 | 293.8 |
| **Arm E** | $d=4$ + NMP ($R=2$) | 35 / 80 | 43.75% | [33.41%, 54.66%] | 28 / 80 (35.00%) | 0 | 20 | 26.2 | 292.4 |
| **Arm F** | $d=4$ + LMR ($R=1$) | 34 / 80 | 42.50% | [32.26%, 53.43%] | 30 / 80 (37.50%) | 0 | 19 | 24.8 | 294.2 |
| **Arm G** | $d=4$ + NMP + LMR | 37 / 80 | 46.25% | [35.75%, 57.10%] | 30 / 80 (37.50%) | 0 | 18 | 23.9 | 296.3 |
| **Arm H** | $d=4$ + SacVerify | 37 / 80 | 46.25% | [35.75%, 57.10%] | 31 / 80 (38.75%) | 0 | 20 | 24.5 | 293.6 |
| **Arm I** | **Full Candidate** | **39 / 80** | **48.75%** | **[38.11%, 59.51%]** | **34 / 80 (42.50%)** | **0** | **19** | **26.2** | **294.9** |
| **Arm J** | Conservative Safety | 47 / 80 | 58.75% | [47.80%, 68.89%] | 38 / 80 (47.50%) | 0 | 18 | 10.7 | 300.3 |
| **Arm K** | Stockfish 19 Oracle ($d=14$) | 75 / 80 | 93.75% | [86.19%, 97.30%] | 71 / 80 (88.75%) | 0 | 1 | 44,498.9 | 52.1 |

### Paired McNemar Test Results (vs Arm A Baseline):
- **Arm A vs Arm B ($d=4$):** $b=4, c=5 \implies \chi^2 = 0.0000, p = 1.00000$. Fails to establish significant superiority for Depth 4 over Depth 2 under 300 ms constraints.
- **Arm A vs Arm C ($d=5$):** $b=5, c=9 \implies \chi^2 = 0.6429, p = 0.42268$. Depth 5 achieves $+5.00\text{ pp}$ improvement, but sample size $N=80$ yields wide confidence intervals ($p=0.42$).
- **Arm A vs Arm I (Full Candidate):** $b=3, c=6 \implies \chi^2 = 0.4444, p = 0.50499$.
- **Arm A vs Arm J (Conservative Safety):** $b=4, c=15 \implies \chi^2 = 5.2632, p = 0.02178 < 0.05$. Statistically significant superior soundness over baseline.

---

## 4. Causal Failure Attribution of Tournament Games 23 & 24

In EXP-035 match play, Arm I scored 11.0 / 24 (45.83%), dropping 2 games by checkmate against Arm J in the Queen's Gambit Declined opening:
`rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4`

### Game 24 (White: Arm_J, Black: Arm_I; Result: 1-0 in 15 Plies)
- **Ply 5:** White plays `6. Nxd5` attacking Black's knight on `f6`.
- **Ply 6:** Black (Arm_I) plays `6... c5??` (+6.12 Stockfish eval), completely ignoring the attacked piece.
- **Ply 7:** White plays `7. Nxf6+ gxf6 8. dxc5 Bxc5 9. Qe4+ Kf8 10. Bh6+ Kg8 11. Qg4# 1-0`.

#### Causal Root Cause:
When evaluating Black's candidate moves at Ply 6:
- Policy proposed `exd5` and `Nxd5` as the top recaptures.
- In `_evaluate_two_tier_risk(board, move)`:
  - After `board.push(exd5)`, White's turn has static evaluation $v_{\text{static}} = -97.7\text{ cp}$ and quiescence evaluation $qs_{\text{score}} = -97.7\text{ cp}$.
  - The drop was computed as:
    $$\Delta_{\text{drop}} = \max(0.0, -(-97.7) - (-97.7)) = +195.4\text{ cp}$$
  - This yielded $P_{\text{risk}} = 0.974 > 0.35$, causing the safety gate to **prune `exd5` as a catastrophic tactical blunder**!
  - Similarly, `Nxd5` computed $\Delta_{\text{drop}} = +210.0\text{ cp} \implies P_{\text{risk}} = 0.992$, and was also pruned!
  - Both natural recaptures were eliminated. The engine fell back to non-recapturing moves (`c5??` in the game, `e5??` in testing), leading to instant checkmate.

### Game 23 (White: Arm_I, Black: Arm_J; Result: 0-1 in 17 Plies)
- White (Arm_I) pushed pawns with `9. Qb5+ Nbd7 10. f4 Qe7 11. f5??` (hanging the Queen to a check fork).
- Black played `11... Qb4+`.
- White played `12. Bd2??` blocking check while leaving the Queen on `b5` undefended.
- Black played `12... Qxb5`, winning the Queen and delivering mate on move 17.

#### Causal Root Cause:
The identical sign inversion pathology caused White's tactical qualification to assign massive artificial drops to solid developing moves (`Nf3`, `Be2`, `Qc4`), filtering them out and promoting reckless pawn thrusts and undefended blockades.

---

## 5. Audit of the 8 Deadline Overruns (>350 ms)

All 8 positions in EXP-035 exceeding 350 ms under the 300 ms target were inspected:

| Position ID | Category | Measured Latency | Delta vs Target | Nodes Searched | Reached Depth | Move Selected |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `TAC_PIN_02` | Pins | 417.63 ms | +117.63 ms | 1 | 4 (effective 1) | `e8g8` |
| `TAC_PIN_03` | Pins | 419.77 ms | +119.77 ms | 1 | 4 (effective 1) | `d3d4` |
| `TAC_REMOVAL_01` | Removal of guard | 377.75 ms | +77.75 ms | 1 | 4 (effective 1) | `c2c4` |
| `TAC_REMOVAL_03` | Removal of guard | 360.12 ms | +60.12 ms | 1 | 4 (effective 1) | `f3g5` |
| `TAC_DISC_03` | Discovered attack | 409.25 ms | +109.25 ms | 1 | 4 (effective 1) | `d3d4` |
| `TAC_DECOY_01` | Decoy | 470.04 ms | +170.04 ms | 1 | 4 (effective 1) | `e1g1` |
| `TAC_DECOY_04` | Decoy | 360.05 ms | +60.05 ms | 1 | 4 (effective 1) | `c3e4` |
| `TAC_OVERLOAD_05` | Overloaded defender | 420.19 ms | +120.19 ms | 1 | 4 (effective 1) | `f7f5` |

### Architectural Flaw Identified:
Every single overrun record reported `nodes = 1`.
In `MosaicDeeperSearchEngine.select_move()`:
1. `deadline` was set at start: `deadline = start_time + 0.300`.
2. Candidate generation called `evaluator.evaluate_detailed(board)` (1 neural evaluation on CPU, ~20 ms).
3. The qualification loop evaluated all $K=8$ candidate moves via `_evaluate_two_tier_risk()`. Each candidate required:
   - `evaluator.evaluate(board)` (1 neural evaluation per candidate, $8 \times 20\text{ ms} = 160\text{ ms}$)
   - `quiescence.search(board, -MATE_SCORE, MATE_SCORE)` (exploring deep capture chains with **ZERO deadline checks**, adding 150–250 ms)
4. By the time `_alpha_beta_search` was invoked, **350–450 ms had already elapsed**.
5. At the root of `_alpha_beta_search`:
   `if time.perf_counter() >= deadline: return ..., nodes=1`
   The search aborted immediately, having wasted the entire budget on unconstrained pre-search filtering!

---

## 6. Sacrifice Suite Provenance & Ground Truth Independence

The 8 sacrifice suite positions in `experiments/exp035/datasets/sacrifice_suite.jsonl` were examined:
- **Oracle Independence:** All ground-truth best moves and score types were produced using standalone Stockfish 19 at Depth 14 multi-PV, completely external to the MOSAIC neural model.
- **Empirical Validation:**
  - Arm H and Arm I retained **4 / 4 (100.0%)** sound sacrifices (Morphy Opera `b3b8!`, Deflection `c1c8`, Clearance `d1d8`, Smothered check), whereas baseline Arm A retained only 3 / 4 (75.0%), missing `b3b8`.
  - Unsound traps (`Bxf7+??`, Damiano `f7f5??`, piece drop `c3d5`, queen drop `f3e4`) were rejected at **4 / 4 (100.0%)** in Arms H and I.

---

## 7. Conclusions & Requirements for EXP-036

1. **Fix the Sign Inversion in Tier-2 Risk Evaluation:**
   Replace `-qs_score - v_static` with `max(0.0, qs_score - v_static)` so that only genuine opponent tactical improvements trigger risk penalties.
2. **Implement Universal Hard Deadline & Cancellation Checkpoints:**
   Inject deadline checks before and inside every neural forward pass, inside candidate risk filtering, and inside quiescence recursion every 8 nodes.
3. **Tactical Volatility Gating for NMP & LMR:**
   Pruning must only trigger when tactical volatility metrics confirm the position is non-forcing and safe.
4. **Closed-Structure Positional Coordination:**
   Repair pawn structure mobility assessment and piece coordination in locked centers.
