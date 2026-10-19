# MOSAIC Experiment 007 — Batch Execution Report: `007_BATCH_05`
**Execution Window:** `2026-10-08T14:03:11.384369+00:00` to `2026-10-08T14:06:41.552775+00:00`  
**Stream Offset:** Game `20,000` to `25,000` (Games Scanned: `5,000`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **5,000** | **25,000** | Processed through streaming decompressor |
| **Valid Games** | **4,871** | **24,395** | Standard chess & minimum ply threshold |
| **Retained Positions** | **9,125** | **56,248** | Selected into curated high-info dataset |
| **Batch Runtime** | **210.17 s** | **1,614.1 s** | Wall-clock execution time |
| **Stream Throughput** | **23.8 games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **43.42 pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
| **Sicilian Defense** | 3981 |
| **Queen's Pawn Game** | 3184 |
| **French Defense** | 2648 |
| **Scandinavian Defense** | 2612 |
| **Zukertort Opening** | 2166 |
| **English Opening** | 2095 |
| **King's Pawn Game** | 1798 |
| **Italian Game** | 1741 |
| **Indian Defense** | 1661 |
| **Ruy Lopez** | 1505 |
| **Caro-Kann Defense** | 1492 |
| **Philidor Defense** | 1474 |
| **Van't Kruijs Opening** | 1442 |
| **Horwitz Defense** | 1422 |
| **Queen's Gambit Declined** | 1382 |
| **Hungarian Opening** | 1329 |
| **Bishop's Opening** | 1270 |
| **Pirc Defense** | 1237 |
| **Modern Defense** | 1221 |
| **Nimzo-Larsen Attack** | 1070 |
| **Benoni Defense** | 1054 |
| **Mieses Opening** | 894 |
| **Scotch Game** | 858 |
| **Nimzowitsch Defense** | 846 |
| **Alekhine Defense** | 843 |
| **Owen Defense** | 823 |
| **Petrov's Defense** | 820 |
| **Bird Opening** | 732 |
| **Center Game** | 710 |
| **Queen's Gambit Accepted** | 679 |
| **Slav Defense** | 674 |
| **Vienna Game** | 627 |
| **Van Geet Opening** | 612 |
| **King's Gambit Declined** | 507 |
| **King's Gambit Accepted** | 451 |
| **King's Indian Defense** | 425 |
| **Englund Gambit** | 405 |
| **Four Knights Game** | 401 |
| **English Defense** | 401 |
| **Dutch Defense** | 400 |
| **King's Indian Attack** | 369 |
| **Grob Opening** | 334 |
| **Old Indian Defense** | 322 |
| **King's Knight Opening** | 309 |
| **Nimzo-Indian Defense** | 301 |
| **Three Knights Opening** | 281 |
| **Saragossa Opening** | 280 |
| **Mikenas Defense** | 233 |
| **Polish Opening** | 224 |
| **King's Gambit** | 195 |
| **Rat Defense** | 183 |
| **Barnes Opening** | 174 |
| **Englund Gambit Declined** | 174 |
| **Blackmar-Diemer Gambit** | 170 |
| **Réti Opening** | 152 |
| **Ponziani Opening** | 140 |
| **Trompowsky Attack** | 123 |
| **St. George Defense** | 115 |
| **Danish Gambit Accepted** | 111 |
| **Elephant Gambit** | 105 |
| **East Indian Defense** | 100 |
| **Grünfeld Defense** | 97 |
| **Kádas Opening** | 96 |
| **Semi-Slav Defense** | 95 |
| **Latvian Gambit** | 94 |
| **Duras Gambit** | 90 |
| **Torre Attack** | 87 |
| **Danish Gambit** | 80 |
| **Barnes Defense** | 72 |
| **Queen's Indian Defense** | 54 |
| **Borg Defense** | 52 |
| **Rapport-Jobava System** | 52 |
| **Anderssen's Opening** | 48 |
| **London System** | 47 |
| **Clemenz Opening** | 45 |
| **Lion Defense** | 45 |
| **Ware Defense** | 42 |
| **Queen's Gambit** | 42 |
| **Benko Gambit** | 39 |
| **Gunderam Defense** | 38 |
| **Yusupov-Rubinstein System** | 35 |
| **Ware Opening** | 34 |
| **Amar Opening** | 33 |
| **Latvian Gambit Accepted** | 33 |
| **Paleface Attack** | 30 |
| **Slav Indian** | 29 |
| **Polish Defense** | 27 |
| **Goldsmith Defense** | 27 |
| **Richter-Veresov Attack** | 27 |
| **Canard Opening** | 26 |
| **Vienna Gambit** | 25 |
| **Kangaroo Defense** | 24 |
| **Lasker Simul Special** | 24 |
| **Neo-Grünfeld Defense** | 24 |
| **Portuguese Opening** | 24 |
| **Pseudo Queen's Indian Defense** | 23 |
| **King's Pawn Opening** | 23 |
| **Amazon Attack** | 21 |
| **Benko Gambit Accepted** | 21 |
| **Bogo-Indian Defense** | 21 |
| **Center Game Accepted** | 21 |
| **Carr Defense** | 19 |
| **Blackmar-Diemer Gambit Accepted** | 17 |
| **Tarrasch Defense** | 15 |
| **Queen's Indian Accelerated** | 14 |
| **Catalan Opening** | 13 |
| **Mexican Defense** | 12 |
| **Pterodactyl Defense** | 11 |
| **Montevideo Defense** | 9 |
| **Wade Defense** | 9 |
| **Czech Defense** | 9 |
| **Valencia Opening** | 9 |
| **Sodium Attack** | 9 |
| **Benko Gambit Declined** | 9 |
| **Fried Fox Defense** | 6 |
| **Danish Gambit Declined** | 6 |
| **Irish Gambit** | 6 |
| **Vienna Gambit, with Max Lange Defense** | 6 |
| **Hippopotamus Defense** | 5 |
| **Basque Opening** | 3 |
| **Global Opening** | 3 |
| **Blackmar-Diemer Gambit Declined** | 3 |

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
| **complex_flexible** | 25153 |
| **open_files_fluid** | 12825 |
| **symmetrical_center** | 11939 |
| **sicilian_structure** | 2269 |
| **endgame_pawn_skeleton** | 1858 |
| **kings_indian_structure** | 1110 |
| **french_caro_structure** | 859 |
| **central_tension_dynamic** | 195 |
| **closed_center_chain** | 39 |

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_007_BATCH_05.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/007_BATCH_05_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `25,000`
- **Resume Command:** `mosaic experiment007 resume`
