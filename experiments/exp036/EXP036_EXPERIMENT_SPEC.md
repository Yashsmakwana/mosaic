# MOSAIC EXP-036: Experiment Specification & Preregistration
## Tactical Volatility Gating, Quiescence Deadline Integrity & Positional Coordination

**Experiment ID:** `EXP-MOSAIC-036`  
**Date:** 2026-11-05  
**Branch:** `exp036-volatility-gating`  
**Governing Baseline:** Verified EXP-035 Candidate Checkpoint (`releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`, SHA-256: `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`)  
**Mission:** Resolve the three failed acceptance gates from EXP-035 (Search Node Efficiency, Match Play Non-Inferiority, Deadline Compliance) while preserving sound tactical sacrifices, zero mate blunders, and behavioral diversity under strict CPU laptop budget constraints (300 ms).

---

## 1. Governing Principles & Epistemic Invariants

> **"Correctness before strength. Strength before personality. Evidence before release. Novelty requires differentiation, not merely synthesis."**

1. **Strict Wall-Clock Budget Invariant:** The 300 ms per-move target is a hard operational deadline. Cancellation must be propagated through all recursive search and evaluation routines.
2. **Zero Heuristic Fallbacks in Evaluation:** All move quality evaluations are scored against Stockfish 19 at Depth 14 multi-PV ground truth.
3. **Immutable Certified Checkpoint:** The model checkpoint `MOSAIC-v1.0.0.pt` remains frozen and byte-exact.
4. **Adversarial Falsification Priority:** Every hypothesis is subjected to explicit falsification tests before any promotion.

---

## 2. Preregistered Hypotheses

### Primary Hypothesis H1 — Tactical-Volatility-Gated Pruning
* **Statement:** Applying Null Move Pruning (NMP, $R=2$) and Late Move Reductions (LMR, $R=1$) selectively—conditioned on search depth ($d \ge 5$), subtree node count ($N > 50$), and a low tactical volatility score ($V_{\text{tactical}} \le \tau_{\text{vol}}$)—improves sound-move selection ($\ge 48.0\%$) and reduces search node overhead relative to unconditional pruning (Arm C) without dropping below unpruned search quality (Arm B).
* **Primary Endpoint:** Sound-move rate ($\le 35\text{ cp}$) and mean nodes per move on the 80-position benchmark.
* **Effect Size Threshold:** $\ge 15.0\%$ node reduction compared to Arm B (unpruned $d=5$) while preserving sound-move rate within $\pm 2.5\text{ pp}$ of Arm B ($50.0\%$).
* **Statistical Method:** Paired Wilcoxon signed-rank test on node counts; McNemar test on sound-move classifications ($\alpha = 0.05$).
* **Falsification Condition:** If gated pruning increases nodes or reduces sound-move rate by $> 3.0\text{ pp}$ vs Arm B, H1 is formally falsified.

### Primary Hypothesis H2 — Universal Hard-Deadline Enforcement
* **Statement:** Propagating monotonic deadline cancellation checkpoints across candidate qualification, per-candidate neural inference, quiescence recursion (every 8 nodes), and sacrifice verification bounds deadline overruns ($>350\text{ ms}$ on 300 ms target) to $\le 2.5\%$ (at most 2 / 80 queries) without degrading move soundness by more than $2.0\text{ pp}$.
* **Primary Endpoint:** Overrun count ($>350\text{ ms}$), P95 latency, and max latency.
* **Effect Size Threshold:** Overruns reduced from $10.0\%$ (8 / 80 in EXP-035) to $\le 2.5\%$ ($\le 2 / 80$), with max latency $< 400.0\text{ ms}$.
* **Statistical Method:** One-sided binomial test vs historical rate ($p_0 = 0.10$, $\alpha = 0.05$).
* **Falsification Condition:** If overruns exceed $5.0\%$ (4 / 80) or sound-move selection drops by $> 3.0\text{ pp}$, H2 is falsified.

### Primary Hypothesis H3 — Closed-Structure Positional Coordination
* **Statement:** Correcting the Tier-2 risk sign inversion pathology ($\Delta_{\text{drop}} = \max(0.0, qs\_score - v\_static)$) combined with pawn-structure mobility compensation eliminates tactical self-blunders in closed and semi-closed pawn centers (e.g., QGD / French structures) without overfitting to Games 23 and 24.
* **Primary Endpoint:** Sound-move selection on closed-structure diagnostic suite ($N=20$) and full-game match performance in QGD matches.
* **Effect Size Threshold:** 0 blunder collapses in Games 23/24 replay; $\ge 60.0\%$ soundness on closed-structure suite.
* **Statistical Method:** Exact Fisher's test on blunder incidence; paired McNemar test on closed-structure positions.
* **Falsification Condition:** If candidate recaptures (`exd5`, `Nxd5`) remain pruned or the engine commits unforced material blunders in closed positions, H3 is falsified.

### Secondary Hypotheses
* **H4 (Sacrifice Verification Preservation):** Sacrifice-aware verification retains $\ge 80\%$ sound retention and $\ge 80\%$ unsound rejection under the gated search and deadline contract.
* **H5 (Behavioral Diversity Recovery):** MAP-Elites niche coverage recovers to $\ge 50.0\%$ (8 / 16 niches) under calibrated quality tolerance ($\le 50\text{ cp}$).
* **H6 (Tournament Non-Inferiority):** The full candidate (Arm I) achieves non-inferior match score ($\ge 50.0\%$) across a 24-game paired color-reversed tournament vs baselines with 0 checkmate losses.

---

## 3. Preregistered Experimental Arms

| Arm ID | Architectural Configuration | Depth ($d$) | Pruning Policy | Sacrifice Verifier | Deadline Checkpoints | Closed-Structure Fix |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm A** | EXP-035 Baseline Candidate | 4 | Unconditional NMP+LMR | Yes (Buggy Tier-2) | Minimal (Root only) | No |
| **Arm B** | Depth 5 Unpruned Search | 5 | None ($R=0$) | No | Minimal | No |
| **Arm C** | Depth 5 Unconditional NMP+LMR | 5 | Unconditional ($R=2,1$) | No | Minimal | No |
| **Arm D** | Depth 5 Depth/Node Gated Pruning | 5 | $d \ge 5, N > 50$ | No | Minimal | No |
| **Arm E** | Depth 5 Volatility Gated Pruning | 5 | $V_{\text{tactical}} \le \tau$ | No | Minimal | No |
| **Arm F** | Depth 5 Combined Gating | 5 | $d \ge 5, N > 50, V \le \tau$| No | Minimal | No |
| **Arm G** | Arm F + Sacrifice-Aware Verification | 5 | Combined Gating | Yes (Corrected Tier-2)| Minimal | No |
| **Arm H** | Arm G + Strict Deadline Enforcement | 5 | Combined Gating | Yes (Corrected Tier-2)| Universal (Quiescence/Inference)| No |
| **Arm I** | **Full Proposed Candidate** | **5** | **Combined Gating** | **Yes (Corrected Tier-2)**| **Universal** | **Yes (Mobility/Coord)** |
| **Arm J** | Conservative Safety-First Fallback | 2 | Minimal | No | Universal | Fallback |

---

## 4. Preregistered Acceptance Gates

| Gate ID | Criterion | Preregistered Pass Threshold | Primary Metric Source |
| :---: | :--- | :---: | :--- |
| **Gate 1** | Checkpoint & Manifest Integrity | 100% SHA-256 match on certified checkpoint and artifacts | `checkpoint_and_artifact_manifest.json` |
| **Gate 2** | Mate Blunder Elimination | 0 mate blunders across all 80 benchmark positions | `results/statistical_report.json` |
| **Gate 3** | Sacrifice Verification Integrity | $\ge 80.0\%$ sound retention, $\ge 80.0\%$ unsound rejection | `results/position_level_results.jsonl` |
| **Gate 4** | Hard Deadline Compliance | $\le 2.5\%$ queries exceeding $+50\text{ ms}$ overrun (350 ms on 300 ms target) | `results/runtime_profiling.json` |
| **Gate 5** | Search Efficiency via Gated Pruning | Arm I node efficiency beats Arm C by $\ge 10\%$ with non-inferior soundness | `results/ablation_results.csv` |
| **Gate 6** | Closed-Structure Generalization | $\ge 60.0\%$ soundness on closed positions; 0 unforced blunders | `results/position_level_results.jsonl` |
| **Gate 7** | Behavioral Diversity Recovery | $\ge 50.0\%$ MAP-Elites niche coverage (8 / 16 cells) | `results/ablation_results.csv` |
| **Gate 8** | Match Play Non-Inferiority | $\ge 50.0\%$ score across 24 paired games vs baselines; 0 mate losses | `results/match_play_report.md` |
| **Gate 9** | Deterministic Reproducibility | 100.0% reproducible moves on benchmark re-run | `results/statistical_report.json` |

---

## 5. Candidate Volatility Gating Signals

The tactical volatility gating score $V_{\text{tactical}}(s) \in [0, 1]$ will be computed from 5 orthogonal indicators:
1. **Forcing Density:** Fraction of legal moves that are checks or captures: $f_{\text{forcing}} = \frac{|\text{Checks}| + |\text{Captures}|}{|\text{LegalMoves}|}$.
2. **King Exposure Metric:** In-check status ($1.0$ if in check, else $0.0$) and King ring attack pressure.
3. **Material Instability / Capture Threats:** Difference between static eval and 1-ply capture ceiling.
4. **Static Exchange Evaluation (SEE) Minimum:** Negative SEE extremity: $\sigma(-\min_{m} \text{SEE}(m) / 100.0)$.
5. **Endgame Zugzwang Danger Guard:** Pieces remaining (non-pawn material $\le 1$ minor piece $\implies$ prune disabled).

If $V_{\text{tactical}} > 0.40$, pruning (NMP & LMR) is **completely inhibited**, forcing full selective search.
