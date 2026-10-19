# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_03`
**Execution Window:** `2026-10-07T16:03:06.426330+00:00` to `2026-10-07T16:07:18.232277+00:00`  
**Stream Offset:** Game `10,000` to `15,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **15,000** | Processed through streaming decompressor |
| **Valid Games** | **4,882** | **14,634** | Standard chess & minimum ply threshold |
| **Retained Positions** | **11,183** | **36,928** | Selected into curated high-info dataset |
| **Batch Runtime** | **251.81 s** | **1,166.3 s** | Wall-clock execution time |
| **Stream Throughput** | **19.9 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **44.41 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 3039 |
| **Queen's Pawn Game** | 2452 |
| **French Defense** | 1933 |
| **Scandinavian Defense** | 1741 |
| **Zukertort Opening** | 1489 |
| **English Opening** | 1467 |
| **King's Pawn Game** | 1218 |
| **Italian Game** | 1147 |
| **Indian Defense** | 1079 |
| **Philidor Defense** | 983 |
| **Caro-Kann Defense** | 982 |
| **Queen's Gambit Declined** | 939 |
| **Ruy Lopez** | 925 |
| **Horwitz Defense** | 924 |
| **Hungarian Opening** | 881 |
| **Van't Kruijs Opening** | 874 |
| **Bishop's Opening** | 851 |
| **Modern Defense** | 802 |
| **Pirc Defense** | 748 |
| **Nimzo-Larsen Attack** | 651 |
| **Mieses Opening** | 618 |
| **Benoni Defense** | 612 |
| **Scotch Game** | 518 |
| **Alekhine Defense** | 507 |
| **Nimzowitsch Defense** | 498 |
| **Owen Defense** | 481 |
| **Petrov's Defense** | 451 |
| **Bird Opening** | 442 |
| **Center Game** | 415 |
| **Queen's Gambit Accepted** | 399 |
| **Vienna Game** | 384 |
| **Slav Defense** | 369 |
| **Van Geet Opening** | 366 |
| **King's Gambit Declined** | 295 |
| **King's Gambit Accepted** | 287 |
| **Englund Gambit** | 262 |
| **Dutch Defense** | 262 |
| **King's Indian Defense** | 242 |
| **English Defense** | 240 |
| **Grob Opening** | 230 |
| **King's Indian Attack** | 228 |
| **Four Knights Game** | 208 |
| **King's Knight Opening** | 199 |
| **Nimzo-Indian Defense** | 192 |
| **Old Indian Defense** | 185 |
| **Saragossa Opening** | 177 |
| **Three Knights Opening** | 175 |
| **Mikenas Defense** | 157 |
| **Polish Opening** | 129 |
| **Barnes Opening** | 125 |
| **King's Gambit** | 115 |
| **Rat Defense** | 114 |
| **Englund Gambit Declined** | 98 |
| **Blackmar-Diemer Gambit** | 96 |
| **Réti Opening** | 92 |
| **St. George Defense** | 86 |
| **Ponziani Opening** | 82 |
| **Elephant Gambit** | 72 |
| **Trompowsky Attack** | 67 |
| **Danish Gambit Accepted** | 60 |
| **Barnes Defense** | 60 |
| **East Indian Defense** | 58 |
| **Duras Gambit** | 57 |
| **Kádas Opening** | 55 |
| **Semi-Slav Defense** | 54 |
| **Grünfeld Defense** | 54 |
| **Latvian Gambit** | 53 |
| **Torre Attack** | 51 |
| **Danish Gambit** | 47 |
| **Borg Defense** | 46 |
| **Queen's Indian Defense** | 45 |
| **Clemenz Opening** | 36 |
| **Anderssen's Opening** | 36 |
| **Rapport-Jobava System** | 34 |
| **Lion Defense** | 33 |
| **Ware Opening** | 30 |
| **Yusupov-Rubinstein System** | 26 |
| **Benko Gambit** | 24 |
| **London System** | 24 |
| **Queen's Gambit** | 24 |
| **Vienna Gambit** | 22 |
| **Goldsmith Defense** | 21 |
| **Richter-Veresov Attack** | 21 |
| **Gunderam Defense** | 20 |
| **Ware Defense** | 18 |
| **Slav Indian** | 18 |
| **Paleface Attack** | 18 |
| **Pseudo Queen's Indian Defense** | 15 |
| **Lasker Simul Special** | 15 |
| **Neo-Grünfeld Defense** | 15 |
| **King's Pawn Opening** | 15 |
| **Amazon Attack** | 12 |
| **Kangaroo Defense** | 12 |
| **Queen's Indian Accelerated** | 12 |
| **Benko Gambit Accepted** | 12 |
| **Portuguese Opening** | 12 |
| **Amar Opening** | 12 |
| **Center Game Accepted** | 12 |
| **Latvian Gambit Accepted** | 12 |
| **Tarrasch Defense** | 12 |
| **Canard Opening** | 11 |
| **Polish Defense** | 9 |
| **Montevideo Defense** | 9 |
| **Mexican Defense** | 9 |
| **Sodium Attack** | 9 |
| **Catalan Opening** | 9 |
| **Blackmar-Diemer Gambit Accepted** | 8 |
| **Fried Fox Defense** | 6 |
| **Bogo-Indian Defense** | 6 |
| **Czech Defense** | 6 |
| **Valencia Opening** | 6 |
| **Pterodactyl Defense** | 5 |
| **Carr Defense** | 4 |
| **Basque Opening** | 3 |
| **Wade Defense** | 3 |
| **Danish Gambit Declined** | 3 |
| **Benko Gambit Declined** | 3 |
| **Global Opening** | 3 |
| **Hippopotamus Defense** | 2 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 17424 |
| **open_files_fluid** | 7984 |
| **symmetrical_center** | 7746 |
| **sicilian_structure** | 1486 |
| **endgame_pawn_skeleton** | 868 |
| **kings_indian_structure** | 696 |
| **french_caro_structure** | 574 |
| **central_tension_dynamic** | 123 |
| **closed_center_chain** | 26 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_03.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_03_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `15,000`
- **Resume Command:** `mosaic experiment007 resume`
