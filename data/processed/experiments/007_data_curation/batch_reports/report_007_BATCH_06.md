# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_06`
**Execution Window:** `2026-10-08T14:06:57.711712+00:00` to `2026-10-08T14:10:30.763782+00:00`  
**Stream Offset:** Game `25,000` to `30,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **30,000** | Processed through streaming decompressor |
| **Valid Games** | **4,858** | **29,253** | Standard chess & minimum ply threshold |
| **Retained Positions** | **8,329** | **64,577** | Selected into curated high-info dataset |
| **Batch Runtime** | **213.05 s** | **1,827.2 s** | Wall-clock execution time |
| **Stream Throughput** | **23.5 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **39.09 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 4330 |
| **Queen's Pawn Game** | 3453 |
| **French Defense** | 2970 |
| **Scandinavian Defense** | 2932 |
| **Zukertort Opening** | 2483 |
| **English Opening** | 2293 |
| **King's Pawn Game** | 2068 |
| **Italian Game** | 1992 |
| **Indian Defense** | 1887 |
| **Ruy Lopez** | 1755 |
| **Caro-Kann Defense** | 1717 |
| **Philidor Defense** | 1714 |
| **Van't Kruijs Opening** | 1683 |
| **Horwitz Defense** | 1668 |
| **Queen's Gambit Declined** | 1570 |
| **Bishop's Opening** | 1504 |
| **Hungarian Opening** | 1496 |
| **Pirc Defense** | 1468 |
| **Modern Defense** | 1361 |
| **Benoni Defense** | 1242 |
| **Nimzo-Larsen Attack** | 1192 |
| **Scotch Game** | 1041 |
| **Nimzowitsch Defense** | 1007 |
| **Alekhine Defense** | 994 |
| **Mieses Opening** | 988 |
| **Petrov's Defense** | 975 |
| **Owen Defense** | 956 |
| **Center Game** | 843 |
| **Bird Opening** | 813 |
| **Queen's Gambit Accepted** | 791 |
| **Vienna Game** | 768 |
| **Slav Defense** | 761 |
| **Van Geet Opening** | 673 |
| **King's Gambit Declined** | 589 |
| **King's Gambit Accepted** | 540 |
| **King's Indian Defense** | 540 |
| **Four Knights Game** | 487 |
| **Englund Gambit** | 476 |
| **Dutch Defense** | 461 |
| **English Defense** | 450 |
| **King's Indian Attack** | 448 |
| **Old Indian Defense** | 388 |
| **Grob Opening** | 378 |
| **King's Knight Opening** | 368 |
| **Three Knights Opening** | 346 |
| **Nimzo-Indian Defense** | 334 |
| **Saragossa Opening** | 328 |
| **Polish Opening** | 265 |
| **Mikenas Defense** | 261 |
| **King's Gambit** | 241 |
| **Rat Defense** | 207 |
| **Blackmar-Diemer Gambit** | 198 |
| **Barnes Opening** | 195 |
| **Englund Gambit Declined** | 195 |
| **Réti Opening** | 188 |
| **Ponziani Opening** | 186 |
| **Trompowsky Attack** | 168 |
| **St. George Defense** | 146 |
| **Elephant Gambit** | 145 |
| **Danish Gambit Accepted** | 142 |
| **East Indian Defense** | 121 |
| **Latvian Gambit** | 118 |
| **Grünfeld Defense** | 118 |
| **Torre Attack** | 117 |
| **Semi-Slav Defense** | 113 |
| **Kádas Opening** | 108 |
| **Duras Gambit** | 105 |
| **Danish Gambit** | 89 |
| **Barnes Defense** | 87 |
| **Queen's Indian Defense** | 69 |
| **Clemenz Opening** | 69 |
| **Borg Defense** | 64 |
| **Rapport-Jobava System** | 64 |
| **Lion Defense** | 57 |
| **Ware Defense** | 54 |
| **Anderssen's Opening** | 54 |
| **Benko Gambit** | 48 |
| **Queen's Gambit** | 48 |
| **London System** | 47 |
| **Yusupov-Rubinstein System** | 47 |
| **Latvian Gambit Accepted** | 46 |
| **Amar Opening** | 42 |
| **Slav Indian** | 41 |
| **Gunderam Defense** | 41 |
| **Lasker Simul Special** | 38 |
| **Ware Opening** | 37 |
| **Paleface Attack** | 33 |
| **Canard Opening** | 32 |
| **Polish Defense** | 31 |
| **Neo-Grünfeld Defense** | 31 |
| **Blackmar-Diemer Gambit Accepted** | 27 |
| **Goldsmith Defense** | 27 |
| **Benko Gambit Accepted** | 27 |
| **Richter-Veresov Attack** | 27 |
| **Portuguese Opening** | 27 |
| **Bogo-Indian Defense** | 27 |
| **Center Game Accepted** | 27 |
| **King's Pawn Opening** | 26 |
| **Vienna Gambit** | 25 |
| **Amazon Attack** | 24 |
| **Kangaroo Defense** | 24 |
| **Pseudo Queen's Indian Defense** | 23 |
| **Carr Defense** | 22 |
| **Catalan Opening** | 19 |
| **Mexican Defense** | 18 |
| **Tarrasch Defense** | 18 |
| **Queen's Indian Accelerated** | 17 |
| **Pterodactyl Defense** | 17 |
| **Czech Defense** | 15 |
| **Sodium Attack** | 15 |
| **Wade Defense** | 11 |
| **Fried Fox Defense** | 9 |
| **Basque Opening** | 9 |
| **Montevideo Defense** | 9 |
| **Valencia Opening** | 9 |
| **Benko Gambit Declined** | 9 |
| **Vienna Gambit, with Max Lange Defense** | 9 |
| **Danish Gambit Declined** | 6 |
| **Global Opening** | 6 |
| **Irish Gambit** | 6 |
| **Lemming Defense** | 6 |
| **Hippopotamus Defense** | 5 |
| **Blackmar-Diemer Gambit Declined** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 28203 |
| **open_files_fluid** | 14847 |
| **symmetrical_center** | 13856 |
| **sicilian_structure** | 2709 |
| **endgame_pawn_skeleton** | 2364 |
| **kings_indian_structure** | 1317 |
| **french_caro_structure** | 1002 |
| **central_tension_dynamic** | 234 |
| **closed_center_chain** | 44 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_06.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_06_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `30,000`
- **Resume Command:** `mosaic experiment007 resume`
