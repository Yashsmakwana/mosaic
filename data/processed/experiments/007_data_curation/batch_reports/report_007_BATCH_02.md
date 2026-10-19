# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_02`
**Execution Window:** `2026-10-07T15:58:57.203545+00:00` to `2026-10-07T16:02:57.417116+00:00`  
**Stream Offset:** Game `5,000` to `10,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **10,000** | Processed through streaming decompressor |
| **Valid Games** | **4,883** | **9,752** | Standard chess & minimum ply threshold |
| **Retained Positions** | **12,199** | **25,745** | Selected into curated high-info dataset |
| **Batch Runtime** | **240.21 s** | **914.5 s** | Wall-clock execution time |
| **Stream Throughput** | **20.8 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **50.78 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 2333 |
| **Queen's Pawn Game** | 1892 |
| **French Defense** | 1471 |
| **Scandinavian Defense** | 1203 |
| **Zukertort Opening** | 1074 |
| **English Opening** | 973 |
| **King's Pawn Game** | 871 |
| **Italian Game** | 807 |
| **Philidor Defense** | 712 |
| **Caro-Kann Defense** | 703 |
| **Indian Defense** | 698 |
| **Queen's Gambit Declined** | 648 |
| **Van't Kruijs Opening** | 625 |
| **Ruy Lopez** | 624 |
| **Bishop's Opening** | 606 |
| **Horwitz Defense** | 599 |
| **Hungarian Opening** | 596 |
| **Modern Defense** | 523 |
| **Pirc Defense** | 501 |
| **Mieses Opening** | 447 |
| **Nimzo-Larsen Attack** | 419 |
| **Scotch Game** | 393 |
| **Benoni Defense** | 370 |
| **Alekhine Defense** | 358 |
| **Owen Defense** | 339 |
| **Petrov's Defense** | 317 |
| **Nimzowitsch Defense** | 312 |
| **Bird Opening** | 302 |
| **Center Game** | 269 |
| **Queen's Gambit Accepted** | 264 |
| **Vienna Game** | 261 |
| **Van Geet Opening** | 230 |
| **Slav Defense** | 223 |
| **King's Gambit Accepted** | 196 |
| **King's Gambit Declined** | 187 |
| **Dutch Defense** | 184 |
| **Englund Gambit** | 173 |
| **King's Indian Defense** | 165 |
| **King's Indian Attack** | 163 |
| **English Defense** | 157 |
| **Grob Opening** | 156 |
| **Four Knights Game** | 153 |
| **Old Indian Defense** | 139 |
| **Saragossa Opening** | 129 |
| **Nimzo-Indian Defense** | 122 |
| **King's Knight Opening** | 110 |
| **Three Knights Opening** | 109 |
| **Barnes Opening** | 102 |
| **Mikenas Defense** | 88 |
| **King's Gambit** | 82 |
| **Rat Defense** | 72 |
| **Polish Opening** | 71 |
| **Blackmar-Diemer Gambit** | 58 |
| **St. George Defense** | 53 |
| **Trompowsky Attack** | 52 |
| **Barnes Defense** | 51 |
| **Elephant Gambit** | 51 |
| **Englund Gambit Declined** | 50 |
| **Réti Opening** | 50 |
| **Danish Gambit Accepted** | 43 |
| **Ponziani Opening** | 43 |
| **Queen's Indian Defense** | 42 |
| **Kádas Opening** | 40 |
| **Torre Attack** | 40 |
| **Latvian Gambit** | 38 |
| **East Indian Defense** | 38 |
| **Borg Defense** | 31 |
| **Semi-Slav Defense** | 30 |
| **Duras Gambit** | 30 |
| **Grünfeld Defense** | 27 |
| **Danish Gambit** | 26 |
| **Clemenz Opening** | 24 |
| **Anderssen's Opening** | 24 |
| **Vienna Gambit** | 22 |
| **Ware Opening** | 21 |
| **Lion Defense** | 21 |
| **Yusupov-Rubinstein System** | 20 |
| **Goldsmith Defense** | 18 |
| **London System** | 17 |
| **Rapport-Jobava System** | 16 |
| **Pseudo Queen's Indian Defense** | 15 |
| **Gunderam Defense** | 15 |
| **Queen's Gambit** | 15 |
| **Benko Gambit** | 12 |
| **Richter-Veresov Attack** | 12 |
| **Ware Defense** | 12 |
| **Amazon Attack** | 9 |
| **Polish Defense** | 9 |
| **Montevideo Defense** | 9 |
| **Mexican Defense** | 9 |
| **Queen's Indian Accelerated** | 9 |
| **Slav Indian** | 9 |
| **Paleface Attack** | 9 |
| **Portuguese Opening** | 9 |
| **Amar Opening** | 9 |
| **Latvian Gambit Accepted** | 9 |
| **Fried Fox Defense** | 6 |
| **Benko Gambit Accepted** | 6 |
| **Lasker Simul Special** | 6 |
| **Center Game Accepted** | 6 |
| **King's Pawn Opening** | 6 |
| **Sodium Attack** | 6 |
| **Pterodactyl Defense** | 5 |
| **Basque Opening** | 3 |
| **Blackmar-Diemer Gambit Accepted** | 3 |
| **Kangaroo Defense** | 3 |
| **Neo-Grünfeld Defense** | 3 |
| **Canard Opening** | 3 |
| **Wade Defense** | 3 |
| **Bogo-Indian Defense** | 3 |
| **Danish Gambit Declined** | 3 |
| **Czech Defense** | 3 |
| **Valencia Opening** | 3 |
| **Tarrasch Defense** | 3 |
| **Hippopotamus Defense** | 2 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 12739 |
| **symmetrical_center** | 5468 |
| **open_files_fluid** | 4991 |
| **sicilian_structure** | 1020 |
| **endgame_pawn_skeleton** | 517 |
| **kings_indian_structure** | 502 |
| **french_caro_structure** | 405 |
| **central_tension_dynamic** | 80 |
| **closed_center_chain** | 22 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_02.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_02_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `10,000`
- **Resume Command:** `mosaic experiment007 resume`
