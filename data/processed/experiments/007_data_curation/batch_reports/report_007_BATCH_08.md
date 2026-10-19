# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_08`
**Execution Window:** `2026-10-08T14:14:35.318903+00:00` to `2026-10-08T14:17:57.464415+00:00`  
**Stream Offset:** Game `35,000` to `40,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **40,000** | Processed through streaming decompressor |
| **Valid Games** | **4,860** | **38,982** | Standard chess & minimum ply threshold |
| **Retained Positions** | **7,384** | **79,933** | Selected into curated high-info dataset |
| **Batch Runtime** | **202.15 s** | **2,238.6 s** | Wall-clock execution time |
| **Stream Throughput** | **24.7 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **36.53 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 4996 |
| **Queen's Pawn Game** | 3944 |
| **French Defense** | 3407 |
| **Scandinavian Defense** | 3389 |
| **Zukertort Opening** | 3008 |
| **English Opening** | 2823 |
| **King's Pawn Game** | 2468 |
| **Italian Game** | 2429 |
| **Indian Defense** | 2257 |
| **Ruy Lopez** | 2190 |
| **Philidor Defense** | 2110 |
| **Caro-Kann Defense** | 2097 |
| **Van't Kruijs Opening** | 2062 |
| **Horwitz Defense** | 2029 |
| **Queen's Gambit Declined** | 1935 |
| **Bishop's Opening** | 1881 |
| **Pirc Defense** | 1860 |
| **Hungarian Opening** | 1817 |
| **Modern Defense** | 1660 |
| **Benoni Defense** | 1592 |
| **Nimzo-Larsen Attack** | 1477 |
| **Scotch Game** | 1398 |
| **Alekhine Defense** | 1318 |
| **Nimzowitsch Defense** | 1294 |
| **Petrov's Defense** | 1236 |
| **Mieses Opening** | 1199 |
| **Owen Defense** | 1145 |
| **Center Game** | 1085 |
| **Slav Defense** | 1033 |
| **Queen's Gambit Accepted** | 1028 |
| **Bird Opening** | 995 |
| **Vienna Game** | 994 |
| **Van Geet Opening** | 875 |
| **King's Gambit Declined** | 770 |
| **King's Indian Defense** | 756 |
| **King's Gambit Accepted** | 697 |
| **Englund Gambit** | 662 |
| **Four Knights Game** | 659 |
| **King's Indian Attack** | 606 |
| **Dutch Defense** | 595 |
| **English Defense** | 573 |
| **Old Indian Defense** | 519 |
| **Grob Opening** | 506 |
| **King's Knight Opening** | 488 |
| **Saragossa Opening** | 467 |
| **Nimzo-Indian Defense** | 439 |
| **Three Knights Opening** | 432 |
| **Polish Opening** | 361 |
| **Mikenas Defense** | 339 |
| **King's Gambit** | 311 |
| **Rat Defense** | 279 |
| **Ponziani Opening** | 267 |
| **Blackmar-Diemer Gambit** | 264 |
| **Réti Opening** | 255 |
| **Englund Gambit Declined** | 251 |
| **Trompowsky Attack** | 233 |
| **Barnes Opening** | 222 |
| **Elephant Gambit** | 208 |
| **Danish Gambit Accepted** | 193 |
| **St. George Defense** | 179 |
| **Grünfeld Defense** | 170 |
| **East Indian Defense** | 159 |
| **Latvian Gambit** | 158 |
| **Semi-Slav Defense** | 152 |
| **Torre Attack** | 150 |
| **Kádas Opening** | 140 |
| **Duras Gambit** | 131 |
| **Danish Gambit** | 110 |
| **Barnes Defense** | 108 |
| **Rapport-Jobava System** | 98 |
| **Queen's Indian Defense** | 81 |
| **Lion Defense** | 81 |
| **Anderssen's Opening** | 81 |
| **London System** | 80 |
| **Clemenz Opening** | 78 |
| **Borg Defense** | 76 |
| **Latvian Gambit Accepted** | 73 |
| **Amar Opening** | 66 |
| **Slav Indian** | 65 |
| **Benko Gambit** | 63 |
| **Queen's Gambit** | 60 |
| **Ware Defense** | 56 |
| **Yusupov-Rubinstein System** | 50 |
| **Canard Opening** | 50 |
| **Bogo-Indian Defense** | 50 |
| **Gunderam Defense** | 47 |
| **King's Pawn Opening** | 47 |
| **Ware Opening** | 46 |
| **Amazon Attack** | 46 |
| **Paleface Attack** | 46 |
| **Polish Defense** | 40 |
| **Goldsmith Defense** | 39 |
| **Center Game Accepted** | 39 |
| **Lasker Simul Special** | 38 |
| **Benko Gambit Accepted** | 36 |
| **Richter-Veresov Attack** | 36 |
| **Blackmar-Diemer Gambit Accepted** | 35 |
| **Carr Defense** | 34 |
| **Portuguese Opening** | 33 |
| **Vienna Gambit** | 31 |
| **Neo-Grünfeld Defense** | 31 |
| **Tarrasch Defense** | 31 |
| **Kangaroo Defense** | 30 |
| **Pseudo Queen's Indian Defense** | 27 |
| **Mexican Defense** | 27 |
| **Czech Defense** | 24 |
| **Queen's Indian Accelerated** | 20 |
| **Catalan Opening** | 19 |
| **Valencia Opening** | 18 |
| **Pterodactyl Defense** | 17 |
| **Wade Defense** | 17 |
| **Danish Gambit Declined** | 15 |
| **Sodium Attack** | 15 |
| **Vienna Gambit, with Max Lange Defense** | 15 |
| **Benko Gambit Declined** | 12 |
| **Fried Fox Defense** | 9 |
| **Basque Opening** | 9 |
| **Montevideo Defense** | 9 |
| **Hippopotamus Defense** | 8 |
| **Global Opening** | 6 |
| **Irish Gambit** | 6 |
| **Lemming Defense** | 6 |
| **Australian Defense** | 6 |
| **Creepy Crawly Formation** | 5 |
| **Blackmar-Diemer Gambit Declined** | 3 |
| **Blumenfeld Countergambit Accepted** | 3 |
| **Döry Defense** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 33859 |
| **open_files_fluid** | 18460 |
| **symmetrical_center** | 17229 |
| **sicilian_structure** | 3571 |
| **endgame_pawn_skeleton** | 3424 |
| **kings_indian_structure** | 1704 |
| **french_caro_structure** | 1333 |
| **central_tension_dynamic** | 299 |
| **closed_center_chain** | 53 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_08.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_08_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `40,000`
- **Resume Command:** `mosaic experiment007 resume`
