# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_07`
**Execution Window:** `2026-10-08T14:10:47.274235+00:00` to `2026-10-08T14:14:16.518446+00:00`  
**Stream Offset:** Game `30,000` to `35,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **35,000** | Processed through streaming decompressor |
| **Valid Games** | **4,869** | **34,122** | Standard chess & minimum ply threshold |
| **Retained Positions** | **7,972** | **72,549** | Selected into curated high-info dataset |
| **Batch Runtime** | **209.24 s** | **2,036.4 s** | Wall-clock execution time |
| **Stream Throughput** | **23.9 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **38.1 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 4683 |
| **Queen's Pawn Game** | 3723 |
| **Scandinavian Defense** | 3212 |
| **French Defense** | 3169 |
| **Zukertort Opening** | 2793 |
| **English Opening** | 2545 |
| **King's Pawn Game** | 2294 |
| **Italian Game** | 2231 |
| **Indian Defense** | 2067 |
| **Ruy Lopez** | 1969 |
| **Philidor Defense** | 1925 |
| **Caro-Kann Defense** | 1912 |
| **Van't Kruijs Opening** | 1898 |
| **Horwitz Defense** | 1850 |
| **Queen's Gambit Declined** | 1758 |
| **Bishop's Opening** | 1703 |
| **Pirc Defense** | 1682 |
| **Hungarian Opening** | 1666 |
| **Modern Defense** | 1496 |
| **Benoni Defense** | 1424 |
| **Nimzo-Larsen Attack** | 1333 |
| **Scotch Game** | 1245 |
| **Alekhine Defense** | 1176 |
| **Nimzowitsch Defense** | 1141 |
| **Petrov's Defense** | 1111 |
| **Mieses Opening** | 1103 |
| **Owen Defense** | 1032 |
| **Center Game** | 986 |
| **Bird Opening** | 922 |
| **Slav Defense** | 915 |
| **Queen's Gambit Accepted** | 911 |
| **Vienna Game** | 874 |
| **Van Geet Opening** | 781 |
| **King's Gambit Declined** | 670 |
| **King's Gambit Accepted** | 627 |
| **King's Indian Defense** | 625 |
| **Four Knights Game** | 579 |
| **Englund Gambit** | 557 |
| **Dutch Defense** | 533 |
| **King's Indian Attack** | 524 |
| **English Defense** | 497 |
| **Old Indian Defense** | 450 |
| **Grob Opening** | 446 |
| **King's Knight Opening** | 433 |
| **Saragossa Opening** | 398 |
| **Three Knights Opening** | 394 |
| **Nimzo-Indian Defense** | 381 |
| **Polish Opening** | 308 |
| **Mikenas Defense** | 297 |
| **King's Gambit** | 284 |
| **Rat Defense** | 249 |
| **Blackmar-Diemer Gambit** | 240 |
| **Ponziani Opening** | 239 |
| **Englund Gambit Declined** | 218 |
| **Réti Opening** | 214 |
| **Barnes Opening** | 213 |
| **Trompowsky Attack** | 197 |
| **Danish Gambit Accepted** | 180 |
| **Elephant Gambit** | 178 |
| **St. George Defense** | 161 |
| **Grünfeld Defense** | 145 |
| **Torre Attack** | 141 |
| **Latvian Gambit** | 141 |
| **East Indian Defense** | 139 |
| **Kádas Opening** | 125 |
| **Semi-Slav Defense** | 125 |
| **Duras Gambit** | 119 |
| **Danish Gambit** | 101 |
| **Barnes Defense** | 99 |
| **Rapport-Jobava System** | 85 |
| **Queen's Indian Defense** | 75 |
| **Clemenz Opening** | 75 |
| **Borg Defense** | 73 |
| **Anderssen's Opening** | 69 |
| **London System** | 68 |
| **Lion Defense** | 66 |
| **Ware Defense** | 54 |
| **Slav Indian** | 53 |
| **Latvian Gambit Accepted** | 52 |
| **Benko Gambit** | 51 |
| **Queen's Gambit** | 51 |
| **Amar Opening** | 51 |
| **Yusupov-Rubinstein System** | 47 |
| **Gunderam Defense** | 47 |
| **Canard Opening** | 47 |
| **Ware Opening** | 43 |
| **Lasker Simul Special** | 38 |
| **Paleface Attack** | 36 |
| **Bogo-Indian Defense** | 36 |
| **King's Pawn Opening** | 35 |
| **Amazon Attack** | 33 |
| **Portuguese Opening** | 33 |
| **Center Game Accepted** | 33 |
| **Blackmar-Diemer Gambit Accepted** | 32 |
| **Polish Defense** | 31 |
| **Neo-Grünfeld Defense** | 31 |
| **Tarrasch Defense** | 31 |
| **Goldsmith Defense** | 30 |
| **Richter-Veresov Attack** | 30 |
| **Benko Gambit Accepted** | 27 |
| **Vienna Gambit** | 25 |
| **Carr Defense** | 25 |
| **Kangaroo Defense** | 24 |
| **Pseudo Queen's Indian Defense** | 23 |
| **Catalan Opening** | 19 |
| **Mexican Defense** | 18 |
| **Queen's Indian Accelerated** | 17 |
| **Pterodactyl Defense** | 17 |
| **Wade Defense** | 17 |
| **Czech Defense** | 15 |
| **Valencia Opening** | 15 |
| **Sodium Attack** | 15 |
| **Benko Gambit Declined** | 12 |
| **Vienna Gambit, with Max Lange Defense** | 12 |
| **Fried Fox Defense** | 9 |
| **Basque Opening** | 9 |
| **Montevideo Defense** | 9 |
| **Danish Gambit Declined** | 9 |
| **Hippopotamus Defense** | 8 |
| **Global Opening** | 6 |
| **Irish Gambit** | 6 |
| **Lemming Defense** | 6 |
| **Blackmar-Diemer Gambit Declined** | 3 |
| **Blumenfeld Countergambit Accepted** | 3 |
| **Australian Defense** | 3 |
| **Döry Defense** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 31208 |
| **open_files_fluid** | 16758 |
| **symmetrical_center** | 15541 |
| **sicilian_structure** | 3133 |
| **endgame_pawn_skeleton** | 2916 |
| **kings_indian_structure** | 1500 |
| **french_caro_structure** | 1175 |
| **central_tension_dynamic** | 267 |
| **closed_center_chain** | 50 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_07.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_07_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `35,000`
- **Resume Command:** `mosaic experiment007 resume`
