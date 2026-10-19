# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_11`
**Execution Window:** `2026-10-08T14:25:28.706401+00:00` to `2026-10-08T14:28:33.687266+00:00`  
**Stream Offset:** Game `50,000` to `55,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **55,000** | Processed through streaming decompressor |
| **Valid Games** | **4,850** | **53,564** | Standard chess & minimum ply threshold |
| **Retained Positions** | **6,055** | **99,294** | Selected into curated high-info dataset |
| **Batch Runtime** | **184.98 s** | **2,809.2 s** | Wall-clock execution time |
| **Stream Throughput** | **27.0 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **32.73 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 5635 |
| **Queen's Pawn Game** | 4530 |
| **French Defense** | 3887 |
| **Scandinavian Defense** | 3854 |
| **Zukertort Opening** | 3468 |
| **English Opening** | 3379 |
| **Italian Game** | 2997 |
| **King's Pawn Game** | 2965 |
| **Indian Defense** | 2784 |
| **Ruy Lopez** | 2726 |
| **Philidor Defense** | 2666 |
| **Horwitz Defense** | 2547 |
| **Caro-Kann Defense** | 2536 |
| **Van't Kruijs Opening** | 2485 |
| **Queen's Gambit Declined** | 2435 |
| **Bishop's Opening** | 2316 |
| **Pirc Defense** | 2193 |
| **Hungarian Opening** | 2184 |
| **Modern Defense** | 2068 |
| **Benoni Defense** | 1992 |
| **Nimzo-Larsen Attack** | 1866 |
| **Scotch Game** | 1814 |
| **Nimzowitsch Defense** | 1705 |
| **Alekhine Defense** | 1675 |
| **Petrov's Defense** | 1569 |
| **Owen Defense** | 1471 |
| **Mieses Opening** | 1463 |
| **Center Game** | 1440 |
| **Queen's Gambit Accepted** | 1340 |
| **Bird Opening** | 1322 |
| **Vienna Game** | 1315 |
| **Slav Defense** | 1277 |
| **Van Geet Opening** | 1164 |
| **King's Indian Defense** | 996 |
| **King's Gambit Declined** | 969 |
| **King's Gambit Accepted** | 926 |
| **Four Knights Game** | 915 |
| **Englund Gambit** | 912 |
| **English Defense** | 803 |
| **King's Indian Attack** | 764 |
| **Dutch Defense** | 720 |
| **Old Indian Defense** | 673 |
| **King's Knight Opening** | 655 |
| **Grob Opening** | 644 |
| **Saragossa Opening** | 605 |
| **Three Knights Opening** | 598 |
| **Nimzo-Indian Defense** | 593 |
| **Polish Opening** | 514 |
| **Mikenas Defense** | 491 |
| **King's Gambit** | 411 |
| **Rat Defense** | 391 |
| **Blackmar-Diemer Gambit** | 371 |
| **Ponziani Opening** | 367 |
| **Réti Opening** | 357 |
| **Elephant Gambit** | 342 |
| **Englund Gambit Declined** | 331 |
| **Trompowsky Attack** | 312 |
| **Barnes Opening** | 272 |
| **Danish Gambit Accepted** | 266 |
| **Kádas Opening** | 254 |
| **Grünfeld Defense** | 238 |
| **St. George Defense** | 232 |
| **Semi-Slav Defense** | 208 |
| **East Indian Defense** | 208 |
| **Duras Gambit** | 199 |
| **Latvian Gambit** | 188 |
| **Torre Attack** | 186 |
| **Danish Gambit** | 152 |
| **Rapport-Jobava System** | 142 |
| **Latvian Gambit Accepted** | 130 |
| **Barnes Defense** | 118 |
| **London System** | 118 |
| **Queen's Gambit** | 117 |
| **Anderssen's Opening** | 109 |
| **Clemenz Opening** | 108 |
| **Borg Defense** | 106 |
| **Amar Opening** | 101 |
| **Ware Opening** | 99 |
| **Queen's Indian Defense** | 98 |
| **Lion Defense** | 96 |
| **Slav Indian** | 83 |
| **Ware Defense** | 82 |
| **Goldsmith Defense** | 81 |
| **Benko Gambit** | 78 |
| **King's Pawn Opening** | 74 |
| **Yusupov-Rubinstein System** | 73 |
| **Amazon Attack** | 67 |
| **Carr Defense** | 67 |
| **Bogo-Indian Defense** | 64 |
| **Blackmar-Diemer Gambit Accepted** | 61 |
| **Pseudo Queen's Indian Defense** | 60 |
| **Polish Defense** | 59 |
| **Gunderam Defense** | 56 |
| **Canard Opening** | 56 |
| **Benko Gambit Accepted** | 51 |
| **Paleface Attack** | 46 |
| **Tarrasch Defense** | 46 |
| **Richter-Veresov Attack** | 45 |
| **Lasker Simul Special** | 44 |
| **Vienna Gambit** | 43 |
| **Center Game Accepted** | 42 |
| **Queen's Indian Accelerated** | 41 |
| **Kangaroo Defense** | 40 |
| **Pterodactyl Defense** | 37 |
| **Mexican Defense** | 36 |
| **Portuguese Opening** | 36 |
| **Neo-Grünfeld Defense** | 31 |
| **Czech Defense** | 30 |
| **Catalan Opening** | 29 |
| **Wade Defense** | 26 |
| **Valencia Opening** | 26 |
| **Danish Gambit Declined** | 24 |
| **Vienna Gambit, with Max Lange Defense** | 24 |
| **Sodium Attack** | 21 |
| **Benko Gambit Declined** | 21 |
| **Hippopotamus Defense** | 20 |
| **Basque Opening** | 15 |
| **Creepy Crawly Formation** | 14 |
| **Blackmar-Diemer Gambit Declined** | 12 |
| **Irish Gambit** | 11 |
| **Fried Fox Defense** | 9 |
| **Montevideo Defense** | 9 |
| **Australian Defense** | 9 |
| **Global Opening** | 6 |
| **Lemming Defense** | 6 |
| **Blumenfeld Countergambit Accepted** | 3 |
| **Döry Defense** | 3 |
| **Rubinstein Opening** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 40731 |
| **open_files_fluid** | 22941 |
| **symmetrical_center** | 21557 |
| **sicilian_structure** | 4804 |
| **endgame_pawn_skeleton** | 4771 |
| **kings_indian_structure** | 2222 |
| **french_caro_structure** | 1815 |
| **central_tension_dynamic** | 387 |
| **closed_center_chain** | 65 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_11.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_11_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `55,000`
- **Resume Command:** `mosaic experiment007 resume`
