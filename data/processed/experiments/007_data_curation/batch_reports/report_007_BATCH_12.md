# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_12`
**Execution Window:** `2026-10-08T14:28:57.087885+00:00` to `2026-10-08T14:32:03.917559+00:00`  
**Stream Offset:** Game `55,000` to `60,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **60,000** | Processed through streaming decompressor |
| **Valid Games** | **4,874** | **58,438** | Standard chess & minimum ply threshold |
| **Retained Positions** | **5,932** | **105,226** | Selected into curated high-info dataset |
| **Batch Runtime** | **186.83 s** | **2,996.1 s** | Wall-clock execution time |
| **Stream Throughput** | **26.8 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **31.75 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 5793 |
| **Queen's Pawn Game** | 4706 |
| **French Defense** | 4043 |
| **Scandinavian Defense** | 3941 |
| **Zukertort Opening** | 3600 |
| **English Opening** | 3493 |
| **Italian Game** | 3197 |
| **King's Pawn Game** | 3138 |
| **Indian Defense** | 2923 |
| **Ruy Lopez** | 2895 |
| **Philidor Defense** | 2830 |
| **Caro-Kann Defense** | 2674 |
| **Horwitz Defense** | 2673 |
| **Van't Kruijs Opening** | 2595 |
| **Queen's Gambit Declined** | 2558 |
| **Bishop's Opening** | 2442 |
| **Pirc Defense** | 2312 |
| **Hungarian Opening** | 2276 |
| **Modern Defense** | 2160 |
| **Benoni Defense** | 2104 |
| **Nimzo-Larsen Attack** | 1993 |
| **Scotch Game** | 1939 |
| **Alekhine Defense** | 1873 |
| **Nimzowitsch Defense** | 1836 |
| **Petrov's Defense** | 1708 |
| **Owen Defense** | 1606 |
| **Center Game** | 1564 |
| **Mieses Opening** | 1554 |
| **Vienna Game** | 1432 |
| **Queen's Gambit Accepted** | 1429 |
| **Bird Opening** | 1422 |
| **Slav Defense** | 1347 |
| **Van Geet Opening** | 1255 |
| **King's Indian Defense** | 1056 |
| **King's Gambit Declined** | 1054 |
| **King's Gambit Accepted** | 1009 |
| **Englund Gambit** | 1008 |
| **Four Knights Game** | 986 |
| **English Defense** | 873 |
| **King's Indian Attack** | 814 |
| **Dutch Defense** | 780 |
| **Old Indian Defense** | 725 |
| **King's Knight Opening** | 708 |
| **Grob Opening** | 690 |
| **Three Knights Opening** | 672 |
| **Saragossa Opening** | 644 |
| **Nimzo-Indian Defense** | 639 |
| **Polish Opening** | 562 |
| **Mikenas Defense** | 545 |
| **King's Gambit** | 435 |
| **Blackmar-Diemer Gambit** | 414 |
| **Rat Defense** | 413 |
| **Ponziani Opening** | 397 |
| **Elephant Gambit** | 395 |
| **Réti Opening** | 380 |
| **Trompowsky Attack** | 349 |
| **Englund Gambit Declined** | 347 |
| **Danish Gambit Accepted** | 284 |
| **Barnes Opening** | 281 |
| **Kádas Opening** | 276 |
| **Grünfeld Defense** | 260 |
| **St. George Defense** | 244 |
| **Duras Gambit** | 226 |
| **Semi-Slav Defense** | 221 |
| **East Indian Defense** | 214 |
| **Latvian Gambit** | 203 |
| **Torre Attack** | 195 |
| **Danish Gambit** | 159 |
| **Rapport-Jobava System** | 154 |
| **Latvian Gambit Accepted** | 147 |
| **Barnes Defense** | 130 |
| **London System** | 124 |
| **Queen's Gambit** | 123 |
| **Clemenz Opening** | 117 |
| **Borg Defense** | 115 |
| **Anderssen's Opening** | 115 |
| **Amar Opening** | 110 |
| **Ware Opening** | 105 |
| **Queen's Indian Defense** | 101 |
| **Lion Defense** | 99 |
| **Slav Indian** | 98 |
| **Ware Defense** | 97 |
| **Benko Gambit** | 90 |
| **Yusupov-Rubinstein System** | 88 |
| **Goldsmith Defense** | 87 |
| **King's Pawn Opening** | 83 |
| **Carr Defense** | 83 |
| **Bogo-Indian Defense** | 73 |
| **Amazon Attack** | 70 |
| **Pseudo Queen's Indian Defense** | 69 |
| **Blackmar-Diemer Gambit Accepted** | 67 |
| **Polish Defense** | 65 |
| **Gunderam Defense** | 59 |
| **Benko Gambit Accepted** | 57 |
| **Canard Opening** | 56 |
| **Paleface Attack** | 49 |
| **Tarrasch Defense** | 49 |
| **Richter-Veresov Attack** | 48 |
| **Queen's Indian Accelerated** | 47 |
| **Lasker Simul Special** | 47 |
| **Kangaroo Defense** | 43 |
| **Vienna Gambit** | 43 |
| **Center Game Accepted** | 42 |
| **Pterodactyl Defense** | 40 |
| **Mexican Defense** | 36 |
| **Portuguese Opening** | 36 |
| **Czech Defense** | 36 |
| **Catalan Opening** | 35 |
| **Neo-Grünfeld Defense** | 31 |
| **Vienna Gambit, with Max Lange Defense** | 30 |
| **Wade Defense** | 29 |
| **Sodium Attack** | 27 |
| **Valencia Opening** | 26 |
| **Danish Gambit Declined** | 24 |
| **Benko Gambit Declined** | 24 |
| **Hippopotamus Defense** | 20 |
| **Basque Opening** | 18 |
| **Blackmar-Diemer Gambit Declined** | 18 |
| **Creepy Crawly Formation** | 14 |
| **Irish Gambit** | 11 |
| **Fried Fox Defense** | 9 |
| **Montevideo Defense** | 9 |
| **Lemming Defense** | 9 |
| **Australian Defense** | 9 |
| **Global Opening** | 6 |
| **Blumenfeld Countergambit Accepted** | 3 |
| **Döry Defense** | 3 |
| **Rubinstein Opening** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 42739 |
| **open_files_fluid** | 24333 |
| **symmetrical_center** | 22898 |
| **endgame_pawn_skeleton** | 5216 |
| **sicilian_structure** | 5179 |
| **kings_indian_structure** | 2413 |
| **french_caro_structure** | 1960 |
| **central_tension_dynamic** | 419 |
| **closed_center_chain** | 68 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_12.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_12_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `60,000`
- **Resume Command:** `mosaic experiment007 resume`
