# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_09`
**Execution Window:** `2026-10-08T14:18:17.642107+00:00` to `2026-10-08T14:21:31.340092+00:00`  
**Stream Offset:** Game `40,000` to `45,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **45,000** | Processed through streaming decompressor |
| **Valid Games** | **4,872** | **43,854** | Standard chess & minimum ply threshold |
| **Retained Positions** | **6,787** | **86,720** | Selected into curated high-info dataset |
| **Batch Runtime** | **193.70 s** | **2,432.3 s** | Wall-clock execution time |
| **Stream Throughput** | **25.8 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **35.04 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 5224 |
| **Queen's Pawn Game** | 4138 |
| **French Defense** | 3619 |
| **Scandinavian Defense** | 3567 |
| **Zukertort Opening** | 3181 |
| **English Opening** | 3024 |
| **King's Pawn Game** | 2652 |
| **Italian Game** | 2621 |
| **Indian Defense** | 2440 |
| **Ruy Lopez** | 2383 |
| **Philidor Defense** | 2298 |
| **Caro-Kann Defense** | 2262 |
| **Horwitz Defense** | 2226 |
| **Van't Kruijs Opening** | 2200 |
| **Queen's Gambit Declined** | 2113 |
| **Bishop's Opening** | 2052 |
| **Pirc Defense** | 1977 |
| **Hungarian Opening** | 1941 |
| **Modern Defense** | 1805 |
| **Benoni Defense** | 1730 |
| **Nimzo-Larsen Attack** | 1616 |
| **Scotch Game** | 1534 |
| **Alekhine Defense** | 1443 |
| **Nimzowitsch Defense** | 1421 |
| **Petrov's Defense** | 1350 |
| **Mieses Opening** | 1310 |
| **Owen Defense** | 1267 |
| **Center Game** | 1204 |
| **Queen's Gambit Accepted** | 1162 |
| **Slav Defense** | 1119 |
| **Bird Opening** | 1114 |
| **Vienna Game** | 1112 |
| **Van Geet Opening** | 968 |
| **King's Gambit Declined** | 846 |
| **King's Indian Defense** | 831 |
| **King's Gambit Accepted** | 797 |
| **Englund Gambit** | 760 |
| **Four Knights Game** | 740 |
| **King's Indian Attack** | 651 |
| **English Defense** | 644 |
| **Dutch Defense** | 635 |
| **Old Indian Defense** | 564 |
| **Grob Opening** | 562 |
| **King's Knight Opening** | 529 |
| **Saragossa Opening** | 513 |
| **Nimzo-Indian Defense** | 500 |
| **Three Knights Opening** | 488 |
| **Polish Opening** | 401 |
| **Mikenas Defense** | 390 |
| **King's Gambit** | 338 |
| **Rat Defense** | 326 |
| **Ponziani Opening** | 306 |
| **Blackmar-Diemer Gambit** | 294 |
| **Réti Opening** | 285 |
| **Englund Gambit Declined** | 272 |
| **Trompowsky Attack** | 257 |
| **Elephant Gambit** | 243 |
| **Barnes Opening** | 240 |
| **Danish Gambit Accepted** | 231 |
| **Grünfeld Defense** | 199 |
| **St. George Defense** | 194 |
| **East Indian Defense** | 180 |
| **Semi-Slav Defense** | 179 |
| **Kádas Opening** | 173 |
| **Latvian Gambit** | 164 |
| **Torre Attack** | 153 |
| **Duras Gambit** | 140 |
| **Danish Gambit** | 125 |
| **Barnes Defense** | 111 |
| **Rapport-Jobava System** | 110 |
| **London System** | 99 |
| **Anderssen's Opening** | 94 |
| **Queen's Indian Defense** | 91 |
| **Lion Defense** | 90 |
| **Latvian Gambit Accepted** | 85 |
| **Clemenz Opening** | 84 |
| **Borg Defense** | 82 |
| **Amar Opening** | 75 |
| **Slav Indian** | 71 |
| **Queen's Gambit** | 66 |
| **Ware Defense** | 65 |
| **King's Pawn Opening** | 65 |
| **Benko Gambit** | 63 |
| **Ware Opening** | 63 |
| **Yusupov-Rubinstein System** | 58 |
| **Bogo-Indian Defense** | 56 |
| **Goldsmith Defense** | 54 |
| **Amazon Attack** | 52 |
| **Canard Opening** | 50 |
| **Polish Defense** | 49 |
| **Gunderam Defense** | 47 |
| **Paleface Attack** | 46 |
| **Benko Gambit Accepted** | 45 |
| **Carr Defense** | 43 |
| **Blackmar-Diemer Gambit Accepted** | 42 |
| **Lasker Simul Special** | 41 |
| **Center Game Accepted** | 39 |
| **Richter-Veresov Attack** | 36 |
| **Kangaroo Defense** | 34 |
| **Vienna Gambit** | 34 |
| **Pseudo Queen's Indian Defense** | 33 |
| **Mexican Defense** | 33 |
| **Portuguese Opening** | 33 |
| **Neo-Grünfeld Defense** | 31 |
| **Tarrasch Defense** | 31 |
| **Czech Defense** | 27 |
| **Wade Defense** | 23 |
| **Catalan Opening** | 22 |
| **Queen's Indian Accelerated** | 20 |
| **Pterodactyl Defense** | 20 |
| **Valencia Opening** | 20 |
| **Sodium Attack** | 18 |
| **Benko Gambit Declined** | 18 |
| **Vienna Gambit, with Max Lange Defense** | 18 |
| **Danish Gambit Declined** | 15 |
| **Hippopotamus Defense** | 14 |
| **Creepy Crawly Formation** | 14 |
| **Fried Fox Defense** | 9 |
| **Basque Opening** | 9 |
| **Montevideo Defense** | 9 |
| **Irish Gambit** | 9 |
| **Global Opening** | 6 |
| **Blackmar-Diemer Gambit Declined** | 6 |
| **Lemming Defense** | 6 |
| **Australian Defense** | 6 |
| **Blumenfeld Countergambit Accepted** | 3 |
| **Döry Defense** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 36298 |
| **open_files_fluid** | 20089 |
| **symmetrical_center** | 18753 |
| **sicilian_structure** | 3957 |
| **endgame_pawn_skeleton** | 3884 |
| **kings_indian_structure** | 1859 |
| **french_caro_structure** | 1495 |
| **central_tension_dynamic** | 330 |
| **closed_center_chain** | 54 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_09.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_09_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `45,000`
- **Resume Command:** `mosaic experiment007 resume`
