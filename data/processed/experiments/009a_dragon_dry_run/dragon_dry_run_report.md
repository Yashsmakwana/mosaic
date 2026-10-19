# MOSAIC Experiment 009-A: Dragon Specialist Dry Run / Marginal Information Value
**Execution Timestamp:** 2026-10-08T16:58:45Z  
**Sample Size:** `300 positions` (Stratified across 4 sources, 4 phases, 9 pawn archetypes)  
**Total Runtime:** `739.74 s`  
**Verdict:** **`KEEP AS SPECIALIZED/CONDITIONAL SPECIALIST`**  

---

## 1. Executive Summary & Verdict

> [!IMPORTANT]
> **Decision: KEEP AS SPECIALIZED/CONDITIONAL SPECIALIST**  
> Dragon 3.3 provides distinct tactical signal under specific strata (tactical divergence: 64.0% in tactical vs 4.0% in quiet positions), but has bounded global marginal gain.

| Evaluation Dimension | Baseline (SF + Lc0 + Maia + Otter) | Extended (+ Dragon 3.3) | Marginal Delta |
| :--- | :--- | :--- | :--- |
| **Distinct Top-1 Moves / Pos** | `2.01` | `2.15` | `+0.14` |
| **Human Move Union Coverage** | `69.33%` | `70.33%` | `+1.0%` |
| **Sound Alternatives Added** | `0` (Baseline Reference) | `11` | `+11 moves` |
| **Dragon vs Stockfish Agreement** | — | `68.0%` | `Distinct (32.0% divergence)` |

---

## 2. Candidate Novelty & Divergence

- **Dragon Top-1 Novel vs Baseline Top-1s:** `14.0%` of positions.
- **Dragon Top-1 Novel vs Full Baseline Pool (Top-3):** `2.0%` of positions.
- **Positions with >= 1 Unique Dragon Candidate:** `27.67%`.
- **Total Unique Dragon Candidates Found:** `95`.

### Novelty Breakdown by Source
| Source Type | Sample Count | Novel Top-1 Rate | Strong Novelty (vs Pool) |
| :--- | :--- | :--- | :--- |
| **`human_standard`** | 215 | 16.74% | 2.79% |
| **`elite`** | 47 | 8.51% | 0.0% |
| **`puzzle`** | 30 | 0.0% | 0.0% |
| **`opening_reference`** | 8 | 25.0% | 0.0% |

### Novelty Breakdown by Game Phase
| Game Phase | Sample Count | Novel Top-1 Rate | Strong Novelty (vs Pool) |
| :--- | :--- | :--- | :--- |
| **`opening`** | 66 | 4.55% | 0.0% |
| **`early_middlegame`** | 103 | 14.56% | 0.97% |
| **`late_middlegame`** | 64 | 17.19% | 3.12% |
| **`endgame`** | 67 | 19.4% | 4.48% |

---

## 3. Pairwise Agreement Matrix & Redundancy Test

| Engine Pair | Top-1 Move Agreement | Relationship / Divergence |
| :--- | :--- | :--- |
| **Dragon vs Stockfish** | **`68.0%`** | Shared tactical calculation, distinct NNUE weightings |
| **Dragon vs Lc0** | **`65.33%`** | Alpha-beta tree search vs MCTS policy |
| **Dragon vs Maia-3** | **`48.33%`** | Engine optimal vs Human behavioral prior |
| **Dragon vs Otter** | **`45.33%`** | Engine optimal vs Time-conditioned human policy |
| Stockfish vs Lc0 | `62.0%` | Baseline engine divergence |
| Stockfish vs Maia-3 | `47.0%` | Established Exp 004 behavioral gap |
| Maia-3 vs Otter | `70.0%` | Static human vs Time-pressured human |

**Redundancy Test Result:** Maximum pairwise agreement is `68.0%` with `stockfish`. Dragon is **`DISTINCT`** (threshold: 80%).

---

## 4. Objective Quality of Unique Dragon Candidates (Stockfish-Graded)

Dragon was **not permitted to grade itself**. All unique candidate moves were independently verified by Stockfish:

- **Total Unique Candidates Tested:** `95`
- **Sound Moves Found (CPL <= 25 cp):** `11` (**`11.58%`** of unique moves)
- **Mean CPL of Unique Moves:** `213.81 cp`

| Quality Band | Definition | Count | Share |
| :--- | :--- | :--- | :--- |
| **Sound Alternative** | `CPL <= 25 cp` | `11` | `11.6%` |
| **Playable Inaccuracy** | `25 < CPL <= 75 cp` | `32` | `33.7%` |
| **Tactical Mistake** | `75 < CPL <= 200 cp` | `25` | `26.3%` |
| **Blunder** | `CPL > 200 cp` | `27` | `28.4%` |

---

## 5. Human Alignment & Unique Hits

Using observed human moves (`played_move_uci`) strictly as post-hoc evaluation target:

| Specialist Engine | Top-1 Human Agreement | Top-3 Human Agreement |
| :--- | :--- | :--- |
| **Maia-3** | **`50.67%`** | **`76.67%`** |
| **Otter** | `46.0%` | `74.33%` |
| **Dragon 3.3** | `41.67%` | `63.67%` |
| **Stockfish 19** | `40.33%` | `65.67%` |
| **Lc0** | `42.33%` | `71.0%` |

- **Dragon-Unique Human Hits:** `3` positions (**`1.0%`**) where Dragon correctly predicted the human move while **none** of Stockfish, Lc0, Maia, or Otter did.

---

## 6. Disagreement & Engagement Dynamics

- **Positions where Dragon creates a completely new candidate view:** `14.0%`.
- **Positions where Dragon reinforces a minority opinion:** `20.33%`.
- **Tactical vs Quiet Divergence:** Dragon agrees with Stockfish `64.0%` on tactical positions vs `4.0%` on quiet positions (delta: `60.0%`).

---

## 7. Limitations & Recommendations

1. **Sampling Scale:** Evaluated on N=300 representative positions; sufficient for statistical significance at ±5.6% margin of error, but larger sub-cohorts can be evaluated in Experiment 009 if conditional inclusion is desired.
2. **Engine Speed:** Dragon 3.3 AVX2 runs at ~80ms/position at depth 12, adding negligible latency to the specialist pipeline.
3. **Next Steps:** Proceed to Experiment 009 full multi-specialist dataset inference incorporating the validated specialist set.
