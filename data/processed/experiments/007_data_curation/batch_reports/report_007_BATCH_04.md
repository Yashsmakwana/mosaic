# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_04`
**Execution Window:** `2026-10-07T16:07:29.632154+00:00` to `2026-10-07T16:11:27.254762+00:00`  
**Stream Offset:** Game `15,000` to `20,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **20,000** | Processed through streaming decompressor |
| **Valid Games** | **4,890** | **19,524** | Standard chess & minimum ply threshold |
| **Retained Positions** | **10,195** | **47,123** | Selected into curated high-info dataset |
| **Batch Runtime** | **237.62 s** | **1,404.0 s** | Wall-clock execution time |
| **Stream Throughput** | **21.0 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **42.9 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 3561 |
| **Queen's Pawn Game** | 2823 |
| **French Defense** | 2362 |
| **Scandinavian Defense** | 2213 |
| **English Opening** | 1850 |
| **Zukertort Opening** | 1848 |
| **King's Pawn Game** | 1525 |
| **Italian Game** | 1452 |
| **Indian Defense** | 1414 |
| **Caro-Kann Defense** | 1260 |
| **Ruy Lopez** | 1241 |
| **Philidor Defense** | 1220 |
| **Horwitz Defense** | 1197 |
| **Queen's Gambit Declined** | 1187 |
| **Van't Kruijs Opening** | 1154 |
| **Hungarian Opening** | 1144 |
| **Bishop's Opening** | 1053 |
| **Modern Defense** | 1032 |
| **Pirc Defense** | 1012 |
| **Nimzo-Larsen Attack** | 898 |
| **Benoni Defense** | 835 |
| **Mieses Opening** | 793 |
| **Scotch Game** | 699 |
| **Nimzowitsch Defense** | 678 |
| **Alekhine Defense** | 676 |
| **Owen Defense** | 638 |
| **Petrov's Defense** | 622 |
| **Bird Opening** | 606 |
| **Center Game** | 560 |
| **Queen's Gambit Accepted** | 527 |
| **Slav Defense** | 521 |
| **Vienna Game** | 504 |
| **Van Geet Opening** | 495 |
| **King's Gambit Declined** | 383 |
| **King's Gambit Accepted** | 367 |
| **Englund Gambit** | 334 |
| **King's Indian Defense** | 333 |
| **Dutch Defense** | 318 |
| **Four Knights Game** | 312 |
| **English Defense** | 308 |
| **Grob Opening** | 291 |
| **King's Indian Attack** | 291 |
| **Old Indian Defense** | 255 |
| **King's Knight Opening** | 248 |
| **Nimzo-Indian Defense** | 238 |
| **Three Knights Opening** | 233 |
| **Saragossa Opening** | 226 |
| **Mikenas Defense** | 202 |
| **Polish Opening** | 171 |
| **Barnes Opening** | 154 |
| **King's Gambit** | 151 |
| **Rat Defense** | 144 |
| **Englund Gambit Declined** | 143 |
| **Blackmar-Diemer Gambit** | 126 |
| **Réti Opening** | 116 |
| **Ponziani Opening** | 115 |
| **St. George Defense** | 104 |
| **Trompowsky Attack** | 93 |
| **Elephant Gambit** | 87 |
| **Kádas Opening** | 81 |
| **Danish Gambit Accepted** | 81 |
| **Latvian Gambit** | 81 |
| **East Indian Defense** | 79 |
| **Duras Gambit** | 75 |
| **Grünfeld Defense** | 73 |
| **Semi-Slav Defense** | 65 |
| **Torre Attack** | 63 |
| **Barnes Defense** | 63 |
| **Danish Gambit** | 62 |
| **Borg Defense** | 52 |
| **Queen's Indian Defense** | 51 |
| **Anderssen's Opening** | 48 |
| **Rapport-Jobava System** | 40 |
| **Clemenz Opening** | 39 |
| **Ware Defense** | 39 |
| **Lion Defense** | 36 |
| **London System** | 35 |
| **Benko Gambit** | 33 |
| **Yusupov-Rubinstein System** | 32 |
| **Ware Opening** | 31 |
| **Gunderam Defense** | 29 |
| **Goldsmith Defense** | 27 |
| **Queen's Gambit** | 27 |
| **Richter-Veresov Attack** | 24 |
| **Slav Indian** | 24 |
| **Paleface Attack** | 24 |
| **Latvian Gambit Accepted** | 24 |
| **Pseudo Queen's Indian Defense** | 23 |
| **King's Pawn Opening** | 23 |
| **Vienna Gambit** | 22 |
| **Kangaroo Defense** | 21 |
| **Lasker Simul Special** | 21 |
| **Neo-Grünfeld Defense** | 21 |
| **Portuguese Opening** | 21 |
| **Amar Opening** | 21 |
| **Canard Opening** | 20 |
| **Amazon Attack** | 18 |
| **Polish Defense** | 18 |
| **Bogo-Indian Defense** | 18 |
| **Center Game Accepted** | 18 |
| **Blackmar-Diemer Gambit Accepted** | 17 |
| **Benko Gambit Accepted** | 15 |
| **Catalan Opening** | 13 |
| **Queen's Indian Accelerated** | 12 |
| **Tarrasch Defense** | 12 |
| **Montevideo Defense** | 9 |
| **Mexican Defense** | 9 |
| **Wade Defense** | 9 |
| **Czech Defense** | 9 |
| **Valencia Opening** | 9 |
| **Sodium Attack** | 9 |
| **Benko Gambit Declined** | 9 |
| **Carr Defense** | 7 |
| **Fried Fox Defense** | 6 |
| **Danish Gambit Declined** | 6 |
| **Vienna Gambit, with Max Lange Defense** | 6 |
| **Pterodactyl Defense** | 5 |
| **Hippopotamus Defense** | 5 |
| **Basque Opening** | 3 |
| **Global Opening** | 3 |
| **Irish Gambit** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 21515 |
| **open_files_fluid** | 10546 |
| **symmetrical_center** | 10014 |
| **sicilian_structure** | 1898 |
| **endgame_pawn_skeleton** | 1340 |
| **kings_indian_structure** | 905 |
| **french_caro_structure** | 717 |
| **central_tension_dynamic** | 152 |
| **closed_center_chain** | 35 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_04.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_04_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `20,000`
- **Resume Command:** `mosaic experiment007 resume`
