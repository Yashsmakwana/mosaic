# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_01`
**Execution Window:** `2026-10-07T14:52:23.350410+00:00` to `2026-10-07T15:03:37.676676+00:00`  
**Stream Offset:** Game `0` to `5,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **5,000** | Processed through streaming decompressor |
| **Valid Games** | **4,869** | **4,869** | Standard chess & minimum ply threshold |
| **Retained Positions** | **13,545** | **13,546** | Selected into curated high-info dataset |
| **Batch Runtime** | **674.33 s** | **674.3 s** | Wall-clock execution time |
| **Stream Throughput** | **7.4 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **20.09 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 1381 |
| **Queen's Pawn Game** | 1084 |
| **French Defense** | 821 |
| **Scandinavian Defense** | 704 |
| **Zukertort Opening** | 546 |
| **English Opening** | 519 |
| **King's Pawn Game** | 443 |
| **Italian Game** | 424 |
| **Caro-Kann Defense** | 388 |
| **Indian Defense** | 353 |
| **Philidor Defense** | 349 |
| **Horwitz Defense** | 333 |
| **Bishop's Opening** | 319 |
| **Van't Kruijs Opening** | 312 |
| **Ruy Lopez** | 299 |
| **Queen's Gambit Declined** | 293 |
| **Hungarian Opening** | 293 |
| **Pirc Defense** | 272 |
| **Modern Defense** | 239 |
| **Mieses Opening** | 221 |
| **Nimzo-Larsen Attack** | 210 |
| **Scotch Game** | 207 |
| **Benoni Defense** | 201 |
| **Owen Defense** | 178 |
| **Alekhine Defense** | 171 |
| **Petrov's Defense** | 161 |
| **Bird Opening** | 161 |
| **Nimzowitsch Defense** | 160 |
| **Queen's Gambit Accepted** | 143 |
| **Center Game** | 130 |
| **Slav Defense** | 124 |
| **Vienna Game** | 112 |
| **King's Gambit Accepted** | 108 |
| **Van Geet Opening** | 98 |
| **Dutch Defense** | 92 |
| **Englund Gambit** | 87 |
| **Grob Opening** | 87 |
| **King's Indian Attack** | 84 |
| **Four Knights Game** | 83 |
| **King's Indian Defense** | 79 |
| **English Defense** | 78 |
| **Old Indian Defense** | 74 |
| **King's Gambit Declined** | 72 |
| **Saragossa Opening** | 71 |
| **Nimzo-Indian Defense** | 65 |
| **Barnes Opening** | 48 |
| **King's Gambit** | 47 |
| **Three Knights Opening** | 47 |
| **Rat Defense** | 45 |
| **King's Knight Opening** | 39 |
| **Trompowsky Attack** | 38 |
| **Réti Opening** | 35 |
| **Polish Opening** | 35 |
| **Blackmar-Diemer Gambit** | 33 |
| **St. George Defense** | 30 |
| **Queen's Indian Defense** | 30 |
| **Barnes Defense** | 27 |
| **Elephant Gambit** | 27 |
| **Kádas Opening** | 25 |
| **Torre Attack** | 25 |
| **Latvian Gambit** | 23 |
| **Mikenas Defense** | 23 |
| **Borg Defense** | 21 |
| **Ponziani Opening** | 21 |
| **Englund Gambit Declined** | 18 |
| **Duras Gambit** | 15 |
| **Ware Opening** | 15 |
| **East Indian Defense** | 15 |
| **Rapport-Jobava System** | 13 |
| **Semi-Slav Defense** | 12 |
| **Danish Gambit Accepted** | 12 |
| **Clemenz Opening** | 12 |
| **Ware Defense** | 12 |
| **Montevideo Defense** | 9 |
| **Grünfeld Defense** | 9 |
| **Vienna Gambit** | 9 |
| **Gunderam Defense** | 9 |
| **Queen's Gambit** | 9 |
| **Danish Gambit** | 8 |
| **Benko Gambit** | 6 |
| **Pseudo Queen's Indian Defense** | 6 |
| **Fried Fox Defense** | 6 |
| **Amazon Attack** | 6 |
| **Goldsmith Defense** | 6 |
| **Lion Defense** | 6 |
| **Queen's Indian Accelerated** | 6 |
| **Benko Gambit Accepted** | 6 |
| **Richter-Veresov Attack** | 6 |
| **London System** | 6 |
| **Lasker Simul Special** | 6 |
| **Slav Indian** | 6 |
| **Yusupov-Rubinstein System** | 6 |
| **Basque Opening** | 3 |
| **Blackmar-Diemer Gambit Accepted** | 3 |
| **Kangaroo Defense** | 3 |
| **Polish Defense** | 3 |
| **Mexican Defense** | 3 |
| **Pterodactyl Defense** | 3 |
| **Neo-Grünfeld Defense** | 3 |
| **Canard Opening** | 3 |
| **Paleface Attack** | 3 |
| **Anderssen's Opening** | 3 |
| **Wade Defense** | 3 |
| **Portuguese Opening** | 3 |
| **Amar Opening** | 3 |
| **Bogo-Indian Defense** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 6948 |
| **symmetrical_center** | 3054 |
| **open_files_fluid** | 2317 |
| **sicilian_structure** | 541 |
| **kings_indian_structure** | 274 |
| **french_caro_structure** | 197 |
| **endgame_pawn_skeleton** | 167 |
| **central_tension_dynamic** | 37 |
| **closed_center_chain** | 10 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_01.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_01_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `5,000`
- **Resume Command:** `mosaic experiment007 resume`
