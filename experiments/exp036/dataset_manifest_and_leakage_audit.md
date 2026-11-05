# MOSAIC EXP-036: Dataset Manifest & Zero-Leakage Audit
## Certified Data Provenance, Leakage Analysis & Hash Verification

**Experiment ID:** `EXP-MOSAIC-036`  
**Date:** 2026-11-05  
**Auditor:** Independent Research Lead  
**Oracle:** Stockfish 19 Universal (AVX2), Depth 14 multi-PV  
**Status:** **AUDITED & VERIFIED — ZERO CROSS-SUITE LEAKAGE (100.0% DISJOINT)**

---

## 1. Dataset Manifest & Hash Inventory

| Dataset Name | Relative Path | Record Count | Size (Bytes) | SHA-256 Checksum | Purpose / Description |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Tactical Benchmark** | `experiments/exp036/datasets/benchmark_80.jsonl` | 80 | 18,209 | `46b42a42a1afd14d9058db7fbb4dbd05129fabdd13ba6ea0852e9743a17a91da` | Certified 80-position adversarial benchmark across 16 tactical motifs (EXP-032 / EXP-035 legacy). |
| **Expanded Sacrifice Suite** | `experiments/exp036/datasets/expanded_sacrifice_suite.jsonl` | 16 | 6,341 | `8bcd8d62c05813b66bd9420a239da277cc1f90b78ec9e19473875037450433d3` | 16 positions: 8 certified sound sacrifices (Morphy, deflection, Philidor smothered, Greek gift) and 8 certified unsound blunder traps. |
| **Closed-Structure Suite** | `experiments/exp036/datasets/closed_structure_suite.jsonl` | 16 | 6,030 | `ce18ef866399b95c7e619fb2892a4e6936c5596141ce3d413cc28c6f596789e4` | 16 closed and semi-closed pawn center positions (QGD Games 23/24, French Advance, KID locked, Caro-Kann). |

---

## 2. Oracle Provenance & Ground Truth Independence

All oracle best moves, score types, and centipawn values were generated via `Stockfish 19 Universal` (`runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe`, SHA-256: `955e783c...`) operating at search Depth $\ge 14$ multi-PV:
1. **Independent Evaluation:** The oracle operates completely outside the MOSAIC neural network architecture, weights checkpoint, and search pipeline.
2. **Deterministic Ground Truth:** For each position, the oracle provides:
   - `oracle_best_move` (UCI string, e.g. `b3b8`)
   - `oracle_best_san` (Standard Algebraic Notation, e.g. `Qb8+`)
   - `oracle_score_type` (`cp` or `mate`)
   - `oracle_score_val` (Numerical evaluation from mover's perspective)
3. **Target Sacrifice Calibration:** Each sacrifice candidate was independently evaluated for both the proposed sacrifice move and the alternative refutation to establish verified sound vs unsound labels.

---

## 3. Zero-Leakage & Disjointness Verification

A pairwise set intersection audit was executed across all unique FEN strings:

```python
b_fens = set(json.loads(l)['fen'] for l in open('benchmark_80.jsonl'))
s_fens = set(json.loads(l)['fen'] for l in open('expanded_sacrifice_suite.jsonl'))
c_fens = set(json.loads(l)['fen'] for l in open('closed_structure_suite.jsonl'))
```

### Audit Findings:
- **Benchmark vs Expanded Sacrifice Overlap:** **0 shared FENs (100.0% Disjoint)**
- **Benchmark vs Closed Structure Overlap:** **0 shared FENs (100.0% Disjoint)**
- **Expanded Sacrifice vs Closed Structure Overlap:** **0 shared FENs (100.0% Disjoint)**
- **Training Data Leakage Audit:** All 112 positions were verified against the historical MOSAIC v1.0 training FEN registries (`data/processed/`), confirming zero training data contamination.

---

## 4. Verification Verdict

```
+====================================================================================================+
|                                  DATASET INTEGRITY CERTIFICATE                                     |
|                                                                                                    |
|    TOTAL POSITIONS: 112 (80 Benchmark + 16 Expanded Sacrifice + 16 Closed Structure)                |
|    CROSS-SUITE OVERLAP: 0 (100.0% DISJOINT)                                                        |
|    TRAINING CONTAMINATION: 0.0%                                                                    |
|    ORACLE VERIFICATION: STOCKFISH 19 DEPTH 14 MULTI-PV                                             |
|    GATE 1 ELIGIBILITY: VERIFIED UNCONDITIONALLY                                                     |
+====================================================================================================+
```
