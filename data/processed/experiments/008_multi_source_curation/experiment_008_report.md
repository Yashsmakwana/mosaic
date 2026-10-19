# MOSAIC Experiment 008: Multi-Source Chess Data Integration & Curation
**Execution Date:** 2026-10-08T16:21:03Z  
**Total Unified Curated Positions:** `145,631`  
**Unique Strategic Strata:** `17,615`  
**Total Cumulative Runtime:** `1376.17 s`  

---

## 1. Multi-Source Composition & Proportions

| Source Type | Positions | Percentage | Unique Strata | Primary Provenance | Role in MOSAIC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`human_standard`** | 105,226 | 72.26% | 13,007 | Lichess 2018-01 (Exp 007) | Broad human behavioral prior |
| **`elite`** | 22,717 | 15.6% | 1,154 | Lichess Elite Database.7z | Master/expert decision states |
| **`puzzle`** | 13,824 | 9.49% | 3,443 | Lichess Puzzle DB (CSV.ZST) | Concentrated tactical tension |
| **`opening_reference`** | 3,864 | 2.65% | 328 | chess-openings TSVs | Theoretical taxonomy anchors |
| **Unified Total** | **145,631** | **100.0%** | **17,615** | **4 Verified Archives** | **Substrate for Specialists** |

---

## 2. Cross-Source Overlap & Deduplication Dynamics

- **Unique State FENs:** `145,023` distinct states across all sources.
- **Cross-Source Co-Occurrences:** `{'human_elite': 275}` instances of the exact same position appearing across different sources.
- **Scientific Non-Collapsing Rule:** Exact position matches across different sources are **deliberately preserved** rather than discarded, because observing the same state played by a human amateur, an elite master, or featured as a puzzle carries vital behavioral differential information.

---

## 3. Pawn Structure Stratification

| Pawn Structure Archetype | Positions Count | Corpus Share |
| :--- | :--- | :--- |
| **`complex_flexible`** | 57,005 | 39.14% |
| **`open_files_fluid`** | 33,007 | 22.66% |
| **`symmetrical_center`** | 31,437 | 21.59% |
| **`sicilian_structure`** | 8,065 | 5.54% |
| **`endgame_pawn_skeleton`** | 7,037 | 4.83% |
| **`kings_indian_structure`** | 4,389 | 3.01% |
| **`french_caro_structure`** | 3,318 | 2.28% |
| **`central_tension_dynamic`** | 1,234 | 0.85% |
| **`closed_center_chain`** | 139 | 0.10% |

---

## 4. Game Phase Distribution

| Game Phase | Position Count | Corpus Share |
| :--- | :--- | :--- |
| **`early_middlegame`** | 49,599 | 34.06% |
| **`endgame`** | 32,634 | 22.41% |
| **`opening`** | 32,334 | 22.20% |
| **`late_middlegame`** | 31,064 | 21.33% |

---

## 5. Longitudinal Player Profiling

- **Total Tracked Players:** `24,979` players across human and elite corpora.
- **Statistically Actionable Players ($N \ge 5$ games):** `8,567` players (strict sample-sufficiency guardrail satisfied).
- **High-Sample Players ($N \ge 10$ games):** `3,858` players.
- **Deep-Profile Players ($N \ge 20$ games):** `1,517` players.

---

## 6. Readiness for Downstream Multi-Specialist Inference

The multi-source curated dataset is now fully compiled into:
`data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl`

**Next Step:** Downstream Multi-Specialist Inference (Stockfish, Lc0, Maia-3, Otter, and Dragon 3.3).
