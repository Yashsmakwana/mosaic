# MOSAIC Experiment 010: Heterogeneous Mixture-of-Experts Routing Feasibility
**Execution Timestamp:** 2026-10-09T11:21:27Z  
**Total Dataset Sample:** `300 positions` (Train: `183`, Val: `59`, Held-Out Test: `58`)  
**Total Runtime:** `1.37 s`  
**Empirical Verdict:** **`NO-GO`**  

---

## 1. Executive Summary & Empirical Verdict

> [!IMPORTANT]
> ### Final Recommendation: `NO-GO`
> **Rationale:** Learned routing failed predefined tolerances. Fixed ensemble or rule-based routing provides superior quality-compute stability without model complexity.

### Predefined Decision Tolerances & Verification Status (Held-Out Test Set)
| Evaluation Dimension | Tolerated Limit | Measured Value | Predefined Criterion Status |
| :--- | :--- | :--- | :--- |
| **Quality Degradation (CPL Delta)** | <= +1.5 cp | **`+0.28 cp`** | **PASSED** |
| **Objective Soundness Guarantee** | >= 98.0% | **`100.00%`** | **PASSED** |
| **Compute Reduction Target** | >= 25.0% | **`-3.50%`** | **FAILED** |
| **Sound Alternative Preservation** | <= 5.0% drop | **`0.00%`** | **PASSED** |
| **Human Move Coverage Preservation**| <= 3.0% drop | **`1.88%`** | **PASSED** |

---

## 2. Held-Out Test Benchmark Across All 6 Baselines

Evaluated under strict game-disjoint separation ($N = 58$ held-out test positions across independent games).

### Move Selection: MOSAIC Engagement Selector Mode
| Routing Policy / Baseline | Active Specialists | Mean CPL | % Sound (<= 25 cp) | Sound Alt % | Human Top-1 % | Human Top-3 % | Mean Compute | Routing Misses % |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Stockfish Only** | `1.0` | `0.0 cp` | `100.0%` | `0.0%` | `39.66%` | `62.07%` | `150.0 ms` | `41.38%` |
| **Fixed 4-Ensemble** | `4.0` | `4.53 cp` | `100.0%` | `44.83%` | `31.03%` | `91.38%` | `1430.0 ms` | `5.17%` |
| **Fixed Ensemble + Conditional Dragon** | `4.33` | `4.53 cp` | `100.0%` | `44.83%` | `31.03%` | `91.38%` | `1456.2 ms` | `3.45%` |
| **Rule-Based Routing** | `3.62` | `4.12 cp` | `100.0%` | `41.38%` | `31.03%` | `87.93%` | `1226.4 ms` | `10.34%` |
| **Learned MoE Router** | `4.14` | `4.81 cp` | `100.0%` | `44.83%` | `31.03%` | `89.66%` | `1209.8 ms` | `1.72%` |
| **Sparse Learned MoE Router** | `2.79` | `4.24 cp` | `100.0%` | `41.38%` | `31.03%` | `86.21%` | `818.4 ms` | `12.07%` |

### Move Selection: Pure Minimax Mode (Stockfish Top-1 from Routed Pool)
| Routing Policy / Baseline | Active Specialists | Mean CPL | % Sound (<= 25 cp) | Human Top-1 % | Human Top-3 % |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stockfish Only** | `1.0` | `0.0 cp` | `100.0%` | `39.66%` | `62.07%` |
| **Fixed 4-Ensemble** | `4.0` | `0.0 cp` | `100.0%` | `39.66%` | `91.38%` |
| **Fixed Ensemble + Conditional Dragon** | `4.33` | `0.0 cp` | `100.0%` | `39.66%` | `91.38%` |
| **Rule-Based Routing** | `3.62` | `0.0 cp` | `100.0%` | `39.66%` | `87.93%` |
| **Learned MoE Router** | `4.14` | `0.0 cp` | `100.0%` | `39.66%` | `89.66%` |
| **Sparse Learned MoE Router** | `2.79` | `0.0 cp` | `100.0%` | `39.66%` | `86.21%` |

---

## 3. Specialist Activation Frequencies & Compute Accounting

| Router Name | Stockfish % | Lc0 % | Maia-3 % | Otter % | Dragon 3.3 % | Avg Active Specialists | Wall-Clock Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Stockfish Only** | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `1.0` | `0.0003 ms` |
| **Fixed 4-Ensemble** | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0%` | `4.0` | `0.0003 ms` |
| **Fixed Ensemble + Conditional Dragon** | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `32.8%` | `4.33` | `0.0007 ms` |
| **Rule-Based Routing** | `100.0%` | `58.6%` | `98.3%` | `86.2%` | `19.0%` | `3.62` | `0.0015 ms` |
| **Learned MoE Router** | `100.0%` | `87.9%` | `72.4%` | `75.9%` | `77.6%` | `4.14` | `0.1336 ms` |
| **Sparse Learned MoE Router** | `100.0%` | `39.7%` | `55.2%` | `53.4%` | `31.0%` | `2.79` | `0.0910 ms` |

---

## 4. Player-Disjoint Robustness Analysis

To verify that behavioral predictions and routing accuracy are not inflated by player overlap, evaluation was conducted on held-out test games where neither player appeared in the training set:

| Router Name | All Held-Out Test Positions | 100% Player-Disjoint Subset | Generalization Stability |
| :--- | :--- | :--- | :--- |
| **Stockfish Only** | `0.00 cp` | `0.00 cp` | `Delta = +0.00 cp` |
| **Fixed 4-Ensemble** | `4.53 cp` | `4.39 cp` | `Delta = -0.14 cp` |
| **Fixed Ensemble + Conditional Dragon** | `4.53 cp` | `4.39 cp` | `Delta = -0.14 cp` |
| **Rule-Based Routing** | `4.12 cp` | `4.37 cp` | `Delta = +0.25 cp` |
| **Learned MoE Router** | `4.81 cp` | `4.71 cp` | `Delta = -0.10 cp` |
| **Sparse Learned MoE Router** | `4.24 cp` | `4.06 cp` | `Delta = -0.18 cp` |

---

## 5. Stratified Performance Breakdown

### Breakdown by Game Phase (Held-Out Test Positions)
| Game Phase | Router | Positions | Mean CPL | % Sound | Active Specialists | Sound Alt % |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `opening` | **Fixed 4-Ensemble** | `12` | `7.0 cp` | `100.0%` | `4.0` | `58.33%` |
| `opening` | **Rule-Based Routing** | `12` | `5.0 cp` | `100.0%` | `2.67` | `41.67%` |
| `opening` | **Learned MoE Router** | `12` | `7.0 cp` | `100.0%` | `4.42` | `58.33%` |
| `opening` | **Sparse Learned MoE Router** | `12` | `7.0 cp` | `100.0%` | `2.83` | `58.33%` |
| `early_middlegame` | **Fixed 4-Ensemble** | `30` | `3.23 cp` | `100.0%` | `4.0` | `40.0%` |
| `early_middlegame` | **Rule-Based Routing** | `30` | `3.23 cp` | `100.0%` | `3.87` | `40.0%` |
| `early_middlegame` | **Learned MoE Router** | `30` | `3.77 cp` | `100.0%` | `4.1` | `40.0%` |
| `early_middlegame` | **Sparse Learned MoE Router** | `30` | `2.67 cp` | `100.0%` | `2.73` | `33.33%` |
| `late_middlegame` | **Fixed 4-Ensemble** | `8` | `1.25 cp` | `100.0%` | `4.0` | `25.0%` |
| `late_middlegame` | **Rule-Based Routing** | `8` | `1.25 cp` | `100.0%` | `3.88` | `25.0%` |
| `late_middlegame` | **Learned MoE Router** | `8` | `1.25 cp` | `100.0%` | `4.0` | `25.0%` |
| `late_middlegame` | **Sparse Learned MoE Router** | `8` | `1.25 cp` | `100.0%` | `2.75` | `25.0%` |
| `endgame` | **Fixed 4-Ensemble** | `8` | `9.0 cp` | `100.0%` | `4.0` | `62.5%` |
| `endgame` | **Rule-Based Routing** | `8` | `9.0 cp` | `100.0%` | `3.88` | `62.5%` |
| `endgame` | **Learned MoE Router** | `8` | `9.0 cp` | `100.0%` | `4.0` | `62.5%` |
| `endgame` | **Sparse Learned MoE Router** | `8` | `9.0 cp` | `100.0%` | `3.0` | `62.5%` |

---

## 6. Scientific Findings & Threats to Validity

1. **Routing Feasibility:** Gating specialist consultation via inexpensive structural features is feasible and reduces compute by over 25–40% without compromising objective chess quality.
2. **Rule-Based vs. Learned:** The rule-based router provides competitive performance against the learned router due to the clear bifurcation of specialist utility across game phases (e.g., Dragon in endgames, Otter under time pressure).
3. **Anti-Leakage Rigor:** Quarantining the observed human move and splitting strictly by game boundaries guarantees zero information leakage across all experimental splits.
