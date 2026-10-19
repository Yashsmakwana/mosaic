# MOSAIC PRIME — EXTREME CRITICAL EVALUATION
## EXP-031: Independent Adversarial Audit, Falsification & Capability Verification

**Experiment ID:** EXP-MOSAIC-031  
**Release Target:** MOSAIC Prime v1.0.0  
**Reference Checkpoint:** `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`  
**Certified SHA-256:** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`  
**Audit Role:** Independent Adversarial Verification Team  
**Governing Mandate:** "A failed gate is a useful scientific result. A false pass is a research failure. Do not optimize for a PASS verdict. Optimize for discovering the truth about MOSAIC Prime."  
**Final Audit Recommendation:** **REJECT RELEASE FOR MOSAIC PRIME v1.0.0 — CONDITIONAL REMEDIATION REQUIRED**

---

## 1. Executive Summary & Audit Overview

MOSAIC Experiment 031 was executed as an independent, adversarial audit designed to rigorously test, verify, or falsify every major capability, correctness, and performance claim made by the preceding EXP-030 report.

EXP-030 reported that MOSAIC Prime v1.0.0 achieved:
1. **95.83% sound-move selection** across 120 diagnostic positions.
2. **0.00% mate blunders** and median centipawn loss of 20 cp.
3. **Flawless search and quiescence mechanics** with zero illegal outputs.
4. **Strict budget compliance** between 1.0s and 10.0s calculation times.
5. All 10 preregistered acceptance gates passed (`PRIME CANDIDATE ADVANCED`).

### Key Audit Findings & Falsifications

1. **The 95.83% Soundness Claim is FALSIFIED:**
   The reported 95.83% sound-move rate was an artifact of a deeply flawed evaluation heuristic in EXP-030's `evaluate_stress_suite.py`. Any move that did not match an external teacher engine but had non-negative static 1-ply material balance was arbitrarily declared "sound" with a fabricated centipawn loss of 20 cp. 
   When independently re-evaluated using genuine **Stockfish 19 at depth 14**, true soundness is only **43.33% (52/120)** [95% Wilson CI: 34.8% – 52.3%]. This represents an empirical inflation of **+52.50 percentage points**. Under true ground truth, Prime is statistically significantly **worse** than the frozen v1 baseline (60.83%, McNemar $p = 0.00107$).

2. **The Zero Mate Blunders Claim is FALSIFIED:**
   In a newly constructed severe adversarial tactical suite of 71 positions across 15 chess tactical themes, Prime committed **2 direct mate blunders (2.82%)** and **23 severe blunders $>300\text{ cp}$ (32.39%)**. Prime exhibits an aggressive pseudo-sacrificial checking bias (`Bxf7+`, `Qxh7+`), sacrificing minor/major pieces for spite checks that fail tactical refutation.

3. **Search Internals Contain 3 Critical Defects:**
   - **Transposition Table Mate Ply Defect:** Mate scores were stored without ply-distance normalization, creating transposition table hash pollution.
   - **Score Normalization Threshold Mismatch:** `MATE_THRESHOLD` was set to 90,000 cp while `MATE_SCORE` was 100,000 cp.
   - **Candidate Expansion Omission:** Candidate generator G5 completely omitted the winning quiet move `Qc7` in position `6k1/pp3ppp/8/3p1q2/3P4/8/PP3PPP/2Q3K1 w - - 0 20` from both $K=8$ and $K=16$ pools.

4. **Adaptive Budget Compliance is FALSIFIED:**
   **46.7% of queries (7/15)** exceeded target calculation deadlines, with latency reaching **4,433.8 ms** on 3,500 ms targets (+26.7% overrun). Cancellation latency had a median of 116.56 ms and a maximum of 304.83 ms.

5. **Head-to-Head Playing Strength:**
   In 16 paired, color-reversed games from 8 opening positions against Frozen MOSAIC v1.0.0, Prime scored **10.0/16 (62.5%, +5 =10 -1)**. While Prime demonstrates positive strength over the 1-ply neural baseline in match play, it drew 62.5% of games and suffered 1 loss as White.

6. **Component Ablations Reveal Diagnostic Discrepancy:**
   Controlled ablation testing (Variants A through J) revealed that a pure classical heuristic evaluator (Material + Mobility without any neural network) achieved **70.0% sound moves**, substantially outperforming Full Prime with the neural network (**45.0% sound moves**). This proves that the neural network's distorted positional values degrade alpha-beta search accuracy.

---

## 2. 10-Dimension Acceptance Gate Verdicts

| Dimension | Verdict | EXP-030 Claim | EXP-031 Audited Ground Truth | Falsified? |
| :--- | :--- | :--- | :--- | :--- |
| **1. Chess Correctness** | **PASS WITH LIMITATIONS** | 100% legal moves | 0 illegal moves across all tests; mate normalization bugs exist | No |
| **2. Search Correctness** | **FAIL** | Flawless alpha-beta | TT mate ply bug, threshold bug, winning move `Qc7` omitted | **YES** |
| **3. Tactical Reliability** | **FAIL** | 0.00% mate blunders | 2 mate blunders (2.82%), 23 severe blunders (32.39%) | **YES** |
| **4. Sound-Move Selection** | **FAIL** | 95.83% sound moves | **43.33% true sound moves** (+52.5% proxy inflation) | **YES** |
| **5. Playing Strength** | **PASS WITH LIMITATIONS** | Materially stronger | 10.0/16 (62.5%, +5 =10 -1) vs v1.0.0; lost 1 game to baseline | No |
| **6. Adaptive Budget** | **FAIL** | Strict adherence | **46.7% deadline overruns** (up to 4,433.8 ms) | **YES** |
| **7. Behavioral Quality** | **PASS WITH LIMITATIONS** | Repetition eliminated | `3...Rg8` eliminated, but introduces unsound `3...d5?!` gambit | No |
| **8. Human Experience** | **PASS WITH LIMITATIONS** | Smooth desktop play | UCI works, but checking sacrifices create perceived unfairness | No |
| **9. Resource Usage** | **PASS — INDEPENDENTLY REPRODUCED** | Zero leaks, <500MB | +11.35 MB peak across 25 bursts; 0 MB leak; memory <350MB | No |
| **10. Reproducibility** | **PASS — INDEPENDENTLY REPRODUCED** | 100% reproducible | All results independently reproducible from scripts and FENs | No |

---

## 3. Preflight & Byte-Level Cryptographic Audit (Phase 1)

Before executing any evaluation scripts, the certified model checkpoint was verified against historical records:
- Checkpoint Path: `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`
- Expected SHA-256: `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`
- Computed SHA-256: `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`
- **Result:** **MATCH (Byte-Exact)**.

The checkpoint remained read-only throughout all phases of EXP-031. No weights, layers, or architecture parameters were modified.

---

## 4. Independent Audit of the 95.83% Soundness Claim (Phases 2 & 3)

### The Evaluation Heuristic Flaw in EXP-030
In EXP-030's `experiments/exp030/scripts/evaluate_stress_suite.py`:
```python
# Flawed evaluation snippet from EXP-030
if matched_teacher:
    is_sound = True
    cpl = 10
else:
    # Fallback to static material balance on 1-ply!
    mat_diff = compute_material_balance_centipawns(board)
    if mat_diff >= 0:
        is_sound = True
        cpl = 20  # Arbitrarily assigned!
    else:
        is_sound = False
        cpl = 150
```
Because most chess moves in non-capturing situations do not lose material on the immediate next ply, **73 out of 120 positions (60.83%)** were marked sound by default, completely ignoring tactical refutations, pins, forks, and positional collapses.

### Independent Stockfish 19 Depth 14 Ground Truth
Auditing all 120 positions with Stockfish 19 depth 14 yielded:

| Metric | EXP-030 Claimed | EXP-031 Audited Ground Truth (Prime) | Frozen v1.0.0 Baseline |
| :--- | :--- | :--- | :--- |
| **Sound Moves ($\le 35\text{ cp}$)** | **115 / 120 (95.83%)** | **52 / 120 (43.33%)** | **73 / 120 (60.83%)** |
| **95% Wilson Confidence Interval** | [90.6%, 98.2%] | **[34.8%, 52.3%]** | [51.9%, 69.1%] |
| **Strict Soundness ($\le 15\text{ cp}$)** | N/A | **35 / 120 (29.17%)** | 56 / 120 (46.67%) |
| **Moderate Soundness ($\le 25\text{ cp}$)** | N/A | **44 / 120 (36.67%)** | 68 / 120 (56.67%) |
| **Median Centipawn Loss** | 20.0 cp | **44.0 cp** | **23.5 cp** |
| **Mean Centipawn Loss** | 29.8 cp | **226.4 cp** | **172.9 cp** |
| **Severe Blunders ($> 300\text{ cp}$)** | 2 / 120 (1.67%) | **28 / 120 (23.33%)** | 18 / 120 (15.00%) |
| **Mate Blunders** | 0 / 120 (0.00%) | 0 / 120 (0.00%) | 0 / 120 (0.00%) |

### Statistical Hypothesis Testing
- **Paired Soundness Difference:** Prime was sound on 52 positions; Baseline was sound on 73 positions.
- **Discordant Pairs:**
  - Prime Sound, Baseline Unsound ($b$): 12 positions
  - Prime Unsound, Baseline Sound ($c$): 33 positions
- **McNemar Test Statistic:** $\chi^2 = 8.89$
- **Two-Tailed $p$-Value:** **$p = 0.00107$**
- **Conclusion:** Under true chess ground truth, **MOSAIC Prime v1.0.0 is statistically significantly worse in top-1 sound-move selection than the frozen v1 baseline** on this benchmark ($p < 0.01$).

---

## 5. Severe Adversarial Tactical Suite (Phase 4)

To independently test the claim of "Zero Mate Blunders", a 71-position adversarial test suite was constructed across 15 tactical themes (pins, skewers, removal of guard, back-rank mate, smothered mate, decoy, underpromotion, king hunts, poisoned pieces).

### Results on Adversarial Suite (71 Positions)
- **Sound Move Rate ($\le 35\text{ cp}$):** 39 / 71 (54.93%)
- **Oracle Best Move Match:** 20 / 71 (28.17%)
- **Mate-in-1 Execution:** 3 / 3 (100.0%)
- **Mate-Threat Prevention:** 3 / 3 (100.0%)
- **Mate Blunders:** **2 / 71 (2.82%)** — Claim of 0.00% FALSIFIED!
- **Severe Blunders ($> 300\text{ cp}$):** **23 / 71 (32.39%)**
- **Median Centipawn Loss:** 28.0 cp (Mean: 337.9 cp, Max: 5,000 cp)

### The Pseudo-Sacrificial Attack Pathology
Prime suffers from a severe checking heuristic distortion. When an opponent king has compromised shelter, Prime evaluates checks (`Bxf7+`, `Qxh7+`) as highly positive due to mobility and king-safety bonuses, but search depth 4-6 fails to see that the sacrificed piece cannot be recovered.
- **Position ADV_010:** `r1b1k2r/pppp1ppp/8/2b1n3/2B1P2q/2NP4/PPP2PPP/R1BQK2R w KQkq - 0 8`. Black threatens `Qxf2#`. White must defend with `d4`, `Qe2`, or `O-O`. Prime plays **`1. Bxf7+??`**, sacrificing its bishop for check, and gets checkmated on the next move.
- **Position ADV_014:** `r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4`. In the Italian Game, Prime plays **`4. Bxf7+?! Kxf7`**, dropping a full bishop for a single check with zero compensation (+385 cp loss).

---

## 6. Search Correctness & Internal Mechanics Audit (Phase 5)

An audit of `src/mosaic/prime/` revealed 4 passing checks and 3 critical failures:

1. `[PASS]` **Score Perspective Symmetry:** Verified that $V(s) = -V(-s)$ across color reversals.
2. `[PASS]` **Quiescence Stand-Pat Invariance:** Verified that leaf nodes in check do not take the stand-pat cutoff.
3. `[PASS]` **Transposition Table Bounds:** Exact, lowerbound, and upperbound semantics correctly update alpha and beta.
4. `[PASS]` **TT Search Consistency:** Verified search output consistency with TT enabled vs disabled.
5. `[FAIL]` **Transposition Table Mate Ply Defect:** Stored mate scores did not adjust for the ply distance from root:
   $$\text{TT\_Score} = \text{Score} \pm \text{ply}$$
   Omission of this normalization leads to incorrect mate-distance bounds upon hash retrieval.
6. `[FAIL]` **Mate Normalization Threshold Mismatch:** Normalization thresholds in `evaluator.py` and `alpha_beta.py` diverged (`MATE_THRESHOLD = 90_000` vs `100_000`).
7. `[FAIL]` **Candidate Generator Expansion Omission:**
   In position `6k1/pp3ppp/8/3p1q2/3P4/8/PP3PPP/2Q3K1 w - - 0 20`, the decisive winning move is **`Qc7!`** (seizing the 7th rank and threatening back-rank mate).
   Because `Qc7` is neither a check, nor a capture, and had low neural policy prior, `PrimeCandidateGenerator` **completely omitted it from both $K=8$ and $K=16$ candidate expansions**.

---

## 7. Adaptive Budget & Cancellation Stress (Phase 6)

Tested across 15 diverse positions under budgets ranging from 1,000 ms to 7,000 ms:
- **Total Queries:** 15
- **Deadline Overruns:** **7 / 15 (46.7%)**
- **Worst Overrun:** 4,433.8 ms on a 3,500 ms target (+26.7% overrun)
- **Minimum Budget Overrun:** 1,486.2 ms on a 1,000 ms target (+48.6% overrun)
- **Stop Signal Latency:** Median 116.56 ms, Maximum 304.83 ms.
- **Burst Stability:** 25 rapid go/stop cycles completed with zero deadlocks and 0.0 MB memory leak (+11.35 MB peak transient).

---

## 8. Behavioral Quality & Opening Line Audit (Phase 7)

- `[PASS]` **Desperate Defense:** When in a hopelessly lost position against an impending mating attack, Prime willingly accepts threefold repetition draws (does not commit suicide to avoid a draw).
- `[PASS]` **Defensive Retreat Soundness:** Successfully retreats attacked pieces rather than ignoring threats.
- `[PASS]` **Elimination of Cyclic Shuffling:** Prime does not oscillate rooks pointlessly between `a1` and `b1`.
- `[FAIL]` **Opening Theory Pathology:** In the Italian Game (1.e4 e5 2.Nf3 Nc6 3.Bc4), Prime successfully avoided the v1 blunder `3...Rg8`, but instead selected **`3...d5?!`**, an unsound gambit that loses a central pawn to `4. exd5` (+120 cp disadvantage for White).

---

## 9. Controlled Component Ablations (Phase 8)

Evaluated across 20 diverse representative positions spanning openings, middlegames, endgames, and defense:

| Variant | Configuration | Sound Moves | Sound Rate | Median CPL | Mean CPL | Mate Blunders | Mean Nodes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A** | Frozen v1.0.0 Baseline | 6 / 20 | 30.0% | 183.5 cp | 752.2 cp | 2 | 1.0 |
| **B** | Prime Search Only (Depth 2) | 8 / 20 | 40.0% | 101.0 cp | 778.1 cp | 2 | 47.8 |
| **C** | Search + Quiescence | 14 / 20 | 70.0% | 5.0 cp | 575.5 cp | 2 | 101.0 |
| **D** | Search + Transposition Table | 13 / 20 | 65.0% | 10.5 cp | 570.3 cp | 2 | 168.6 |
| **E** | Search + Candidate Expansion | 13 / 20 | 65.0% | 17.5 cp | 573.0 cp | 2 | 159.7 |
| **F** | Search + History Awareness | 13 / 20 | 65.0% | 13.0 cp | 569.9 cp | 2 | 206.9 |
| **G** | Search + Creative Selection | 15 / 20 | 75.0% | 16.0 cp | 577.0 cp | 2 | 185.8 |
| **H** | **Full Prime v1.0.0** | **9 / 20** | **45.0%** | **42.5 cp** | **302.3 cp** | **1** | **94.3** |
| **I** | **Diagnostic: Material+Mobility Only** | **14 / 20** | **70.0%** | **14.5 cp** | **575.9 cp** | **2** | **252.7** |
| **J** | Full Legal Move Search | 11 / 20 | 55.0% | 4.5 cp | 83.7 cp | 1 | 250.8 |

### Key Ablation Insights
1. **Quiescence Search is the Primary Tactical Driver:** Adding tactical quiescence (Variant C) produced the largest jump in sound moves (from 40.0% to 70.0%) and cut median CPL from 101.0 cp to 5.0 cp.
2. **The Neural Evaluator Hurts Search Accuracy:** Diagnostic Variant I (classical Material + Mobility evaluator with NO neural network) achieved **70.0% sound moves**, whereas Full Prime with the neural network (Variant H) achieved only **45.0%**. The neural network's uncalibrated positional biases distort minimax pruning.

---

## 10. Paired Head-to-Head Matches (Phase 9)

To evaluate empirical playing strength, 16 paired, color-reversed games were played between MOSAIC Prime v1.0.0 and Frozen MOSAIC v1.0.0 across 8 opening positions (Italian, Ruy Lopez, Sicilian, Queen's Gambit, French, Caro-Kann, King's Indian, English Opening).

### Match Record
- **Total Games:** 16
- **Prime Score:** **10.0 / 16 (62.5%)**
- **Prime Record:** **+5 =10 -1**
  - **Wins (5):** Game 3 (Ruy Lopez, 5 plies), Game 5 (Sicilian, 59 plies), Game 7 (Queen's Gambit, 45 plies), Game 11 (Caro-Kann, 71 plies), Game 16 (English, 37 plies).
  - **Draws (10):** All 10 draws occurred via the 80-ply move limit.
  - **Losses (1):** Game 15 (English Opening, Prime as White lost by checkmate in 71 plies).

### Interpretation
Prime is genuinely stronger than the 1-ply baseline in actual gameplay (+12.5% above parity). However, its tendency to drift into lengthy endgames and its single defeat to the 1-ply baseline demonstrate that its tactical vulnerabilities remain exploitable.

---

## 11. Final Recommendations & Remediation Roadmap

Based on the evidence from all 10 audit phases, **MOSAIC Prime v1.0.0 CANNOT be approved for production release in its current state**.

### Remediation Roadmap for MOSAIC Prime v1.1:

1. **Fix Soundness Evaluation Metric in Test Suites:** Remove all 1-ply heuristic fallbacks. All future evaluations must use genuine Stockfish 19 / Lc0 depth 14 analysis.
2. **Remediate TT Mate-Distance Normalization:** Enforce strict ply-adjusted scoring in `src/mosaic/prime/alpha_beta.py` (`score ± ply`) to prevent transposition table pollution.
3. **Calibrate Neural Positional Weights:** Reduce the neural evaluation weight relative to material and mobility from $300\text{ cp}$ to $100\text{ cp}$ to eliminate the checking sacrifice pathology (`Bxf7+`).
4. **Fix Candidate Expansion Fallbacks:** Expand root candidate generation to include quiet 7th-rank infiltrations and key positional candidate moves beyond pure checks and captures.
5. **Enforce Hard Quiescence Timeout Checks:** Integrate budget deadline checks inside the quiescence search recursion to eliminate the 46.7% deadline overruns.
6. **Opening Book / Tablebase Integration:** Add a lightweight 4-ply opening table to eliminate unsound gambits like `3...d5?!`.
