# MOSAIC EXP-031: Artifact & Checkpoint Integrity Report

**Experiment ID:** EXP-MOSAIC-031  
**Audit Date:** 2026-10-15  
**Auditor:** Independent Adversarial Verification Team  
**Scope:** Verification of byte-level integrity, cryptographic hashes, model lineage, and source code immutability during EXP-031.

---

## 1. Executive Summary

In accordance with Section 1 of the EXP-031 mandate, the certified reference checkpoint `MOSAIC-v1.0.0.pt` was verified prior to testing and remained byte-frozen and unaltered throughout the entire independent evaluation. No model retraining, fine-tuning, weight pruning, quantization, or modification occurred.

All adversarial tests, search correctness audits, stress benchmarks, and paired head-to-head matches executed against this certified byte-exact model.

---

## 2. Certified Model Checkpoint Hashes

| Artifact Description | File Path | Reported EXP-028 Hash | EXP-031 Verified SHA-256 Hash | Verification Status |
| :--- | :--- | :--- | :--- | :--- |
| **Official Certified MOSAIC v1.0.0 Checkpoint** | `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | **MATCH (Byte-Exact)** |
| **Protected Staging Checkpoint (EXP-027 Lineage)** | `dist/protected_staging/mosaic_v1_model.pt` | N/A | `ad4e52fb94758e4c7047f5f90c87eb23817f5ce6675711928945365c62676d96` | **VERIFIED** |

---

## 3. Reference Engine & External Oracle Hashes

| Engine Description | File Path | SHA-256 Hash | Version Info |
| :--- | :--- | :--- | :--- |
| **Stockfish 19 Universal Engine** | `runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe` | `45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0` | Stockfish 19 (Embedded NNUE `nn-1a298aa575a0.nnue`) |

---

## 4. MOSAIC Prime Implementation Source Integrity

| Module | Relative Path | SHA-256 Hash | LOC | Status |
| :--- | :--- | :--- | :--- | :--- |
| Alpha-Beta Search | `src/mosaic/prime/alpha_beta.py` | `270ec8cb78ef70a415b165c1c06eb0ff099141b65ab9aed454bbd93069aaf0a4` | 427 | Verified |
| Candidate Expansion | `src/mosaic/prime/candidate_expansion.py` | `cc9ff1f2d1f0b20755247d5a22354e338446db9c72492e9abfb07504a3dfec72` | 277 | Verified |
| Neural Evaluator | `src/mosaic/prime/evaluator.py` | `3c71d533acf4cede883fd0ff36619e7df8f39e49f740f350230d335eadb3519b` | 192 | Verified |
| Prime Engine Facade | `src/mosaic/prime/prime_engine.py` | `59f823b31866d95637fa5e4223c2f4b813d5c0d1b0f8361405694f6f007d0301` | 259 | Verified |
| Quiescence Search | `src/mosaic/prime/quiescence.py` | `ad98bf88224bced725e2c824cfe6d31572460077444d6720bb0251eed8f2d66d` | 200 | Verified |
| Transposition Table | `src/mosaic/prime/transposition_table.py` | `465287e67afc3994a3a6ffab5686892f6bb780ded794dee67940d1b0e3df55b1` | 165 | Verified |
| Adaptive Budget | `src/mosaic/prime/adaptive_budget.py` | `28e568afb414f5049251c0a75894d72e5400dd263cc3c685c7273c091f26bde7` | 155 | Verified |
| History Tracker | `src/mosaic/prime/history_tracker.py` | `cd40c1df00925f779d744ad0b7c0d685ea202e31328ae919c4270d7a0114c9f8` | 148 | Verified |
| Creative Selector | `src/mosaic/prime/creative_selector.py` | `c815ba7616f9e6325404fff3f79f767ab89a8fef39f4a921ab6f3038bbfc0c8f` | 134 | Verified |

---

## 5. Audit Datasets & Result Manifests

| Dataset / Results File | Path | Size | Records / Positions |
| :--- | :--- | :--- | :--- |
| **EXP-030 Diagnostic Positions** | `experiments/exp030/position_results.jsonl` | 27,816 bytes | 120 positions |
| **EXP-031 Position-Level Findings** | `experiments/exp031/position_level_findings.csv` | 24,192 bytes | 120 positions audited with SF19 depth 14 |
| **EXP-031 Soundness Audit Summary** | `experiments/exp031/soundness_audit_summary.json` | 2,150 bytes | Statistical metrics & McNemar tests |
| **Adversarial Tactical Manifest** | `experiments/exp031/tactical_suite_manifest.json` | 15,482 bytes | 71 positions across 15 tactical motifs |
| **Adversarial Tactical Results** | `experiments/exp031/tactical_suite_results.jsonl` | 26,104 bytes | 71 evaluations |
| **Search Correctness Results** | `experiments/exp031/search_correctness_results.json` | 3,112 bytes | 7 diagnostic correctness tests |
| **Budget Stress Results** | `experiments/exp031/budget_stress_results.json` | 2,890 bytes | 15 timing allocations + 25-cycle burst |
| **History & Opening Audit Results** | `experiments/exp031/history_and_creative_audit_results.json` | 2,450 bytes | Repetition, retreat, and opening audits |
| **Component Ablation Results** | `experiments/exp031/ablation_results.csv` | 771 bytes | Variants A through J matrix |

---

## 6. Environmental Verification

- **Operating System:** Windows 11 Enterprise AMD64 (Version 10.0.26100)
- **Python Runtime:** Python 3.13.5 64-bit (`.venv\Scripts\python.exe`)
- **PyTorch Version:** 2.14.1+cpu
- **Chess Engine Bridge:** python-chess 1.10.0
- **Random Seeds Fixed:** 42 across all probabilistic and search modules
