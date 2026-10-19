# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_10`
**Execution Window:** `2026-10-08T14:21:53.198740+00:00` to `2026-10-08T14:25:05.166280+00:00`  
**Stream Offset:** Game `45,000` to `50,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **50,000** | Processed through streaming decompressor |
| **Valid Games** | **4,860** | **48,714** | Standard chess & minimum ply threshold |
| **Retained Positions** | **6,519** | **93,239** | Selected into curated high-info dataset |
| **Batch Runtime** | **191.97 s** | **2,624.2 s** | Wall-clock execution time |
| **Stream Throughput** | **26.0 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **33.96 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 5405 |
| **Queen's Pawn Game** | 4357 |
| **French Defense** | 3749 |
| **Scandinavian Defense** | 3710 |
| **Zukertort Opening** | 3351 |
| **English Opening** | 3230 |
| **King's Pawn Game** | 2833 |
| **Italian Game** | 2806 |
| **Indian Defense** | 2607 |
| **Ruy Lopez** | 2570 |
| **Philidor Defense** | 2494 |
| **Horwitz Defense** | 2402 |
| **Caro-Kann Defense** | 2381 |
| **Van't Kruijs Opening** | 2337 |
| **Queen's Gambit Declined** | 2286 |
| **Bishop's Opening** | 2187 |
| **Pirc Defense** | 2110 |
| **Hungarian Opening** | 2052 |
| **Modern Defense** | 1937 |
| **Benoni Defense** | 1855 |
| **Nimzo-Larsen Attack** | 1761 |
| **Scotch Game** | 1682 |
| **Nimzowitsch Defense** | 1576 |
| **Alekhine Defense** | 1562 |
| **Petrov's Defense** | 1438 |
| **Mieses Opening** | 1394 |
| **Owen Defense** | 1371 |
| **Center Game** | 1317 |
| **Queen's Gambit Accepted** | 1252 |
| **Bird Opening** | 1213 |
| **Vienna Game** | 1210 |
| **Slav Defense** | 1200 |
| **Van Geet Opening** | 1084 |
| **King's Indian Defense** | 928 |
| **King's Gambit Declined** | 920 |
| **King's Gambit Accepted** | 852 |
| **Englund Gambit** | 838 |
| **Four Knights Game** | 821 |
| **English Defense** | 738 |
| **King's Indian Attack** | 702 |
| **Dutch Defense** | 668 |
| **Old Indian Defense** | 609 |
| **King's Knight Opening** | 603 |
| **Grob Opening** | 600 |
| **Saragossa Opening** | 583 |
| **Nimzo-Indian Defense** | 561 |
| **Three Knights Opening** | 520 |
| **Polish Opening** | 485 |
| **Mikenas Defense** | 433 |
| **King's Gambit** | 378 |
| **Rat Defense** | 355 |
| **Ponziani Opening** | 340 |
| **Blackmar-Diemer Gambit** | 326 |
| **Réti Opening** | 323 |
| **Englund Gambit Declined** | 313 |
| **Elephant Gambit** | 292 |
| **Trompowsky Attack** | 286 |
| **Danish Gambit Accepted** | 258 |
| **Barnes Opening** | 256 |
| **Grünfeld Defense** | 223 |
| **Kádas Opening** | 221 |
| **St. George Defense** | 212 |
| **East Indian Defense** | 195 |
| **Semi-Slav Defense** | 192 |
| **Latvian Gambit** | 174 |
| **Torre Attack** | 171 |
| **Duras Gambit** | 163 |
| **Danish Gambit** | 137 |
| **Rapport-Jobava System** | 128 |
| **Barnes Defense** | 118 |
| **Latvian Gambit Accepted** | 115 |
| **London System** | 112 |
| **Anderssen's Opening** | 100 |
| **Queen's Indian Defense** | 98 |
| **Borg Defense** | 97 |
| **Queen's Gambit** | 96 |
| **Clemenz Opening** | 90 |
| **Lion Defense** | 90 |
| **Amar Opening** | 90 |
| **Ware Opening** | 84 |
| **Slav Indian** | 80 |
| **Ware Defense** | 74 |
| **Goldsmith Defense** | 69 |
| **King's Pawn Opening** | 68 |
| **Benko Gambit** | 66 |
| **Yusupov-Rubinstein System** | 64 |
| **Amazon Attack** | 61 |
| **Bogo-Indian Defense** | 61 |
| **Gunderam Defense** | 53 |
| **Canard Opening** | 53 |
| **Blackmar-Diemer Gambit Accepted** | 52 |
| **Carr Defense** | 52 |
| **Polish Defense** | 51 |
| **Benko Gambit Accepted** | 48 |
| **Paleface Attack** | 46 |
| **Tarrasch Defense** | 43 |
| **Richter-Veresov Attack** | 42 |
| **Lasker Simul Special** | 41 |
| **Pseudo Queen's Indian Defense** | 39 |
| **Center Game Accepted** | 39 |
| **Kangaroo Defense** | 37 |
| **Vienna Gambit** | 37 |
| **Mexican Defense** | 36 |
| **Portuguese Opening** | 33 |
| **Pterodactyl Defense** | 31 |
| **Neo-Grünfeld Defense** | 31 |
| **Czech Defense** | 30 |
| **Catalan Opening** | 29 |
| **Wade Defense** | 26 |
| **Valencia Opening** | 26 |
| **Queen's Indian Accelerated** | 23 |
| **Danish Gambit Declined** | 21 |
| **Sodium Attack** | 18 |
| **Benko Gambit Declined** | 18 |
| **Vienna Gambit, with Max Lange Defense** | 18 |
| **Basque Opening** | 15 |
| **Hippopotamus Defense** | 14 |
| **Creepy Crawly Formation** | 14 |
| **Blackmar-Diemer Gambit Declined** | 12 |
| **Fried Fox Defense** | 9 |
| **Montevideo Defense** | 9 |
| **Irish Gambit** | 9 |
| **Global Opening** | 6 |
| **Lemming Defense** | 6 |
| **Australian Defense** | 6 |
| **Blumenfeld Countergambit Accepted** | 3 |
| **Döry Defense** | 3 |
| **Rubinstein Opening** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 38638 |
| **open_files_fluid** | 21588 |
| **symmetrical_center** | 20196 |
| **sicilian_structure** | 4385 |
| **endgame_pawn_skeleton** | 4298 |
| **kings_indian_structure** | 2055 |
| **french_caro_structure** | 1657 |
| **central_tension_dynamic** | 363 |
| **closed_center_chain** | 58 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_10.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_10_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `50,000`
- **Resume Command:** `mosaic experiment007 resume`
