# MOSAIC Experiment 025 — Data Lineage & Provenance Certification Report

**Experiment ID:** `EXP-MOSAIC-025`  
**Date:** 2026-10-11  
**Audit Standard:** Zero Contamination, Group-Disjoint Provenance Isolation  
**Status:** **CERTIFIED PASS**

---

## 1. Benchmark Partition Architecture

| Partition | Positions | Source Substrate | Provenance & Exclusions | SHA-256 Hash |
| :--- | :---: | :--- | :--- | :--- |
| **Development (`exp025_dev`)** | 100 | `multi_source_curated` | Filtered: 0 training overlap, 0 sealed overlap | `3a3276b4e1e1e29e...` |
| **Validation (`exp025_val`)** | 100 | `multi_source_curated` | Filtered: 0 training overlap, 0 sealed overlap | `46399cbbe6456d67...` |
| **Sealed Test (`exp025_sealed`)** | 300 | Exp024 Clean Held-Out | Certified: 0 training overlap, preserved frozen | `43d18e6f04eae884...` |
| **Calibrated Historical** | 300 | Exp017 Benchmark | Preserved calibration track (tuning history noted) | `1bdd33129f9deae8...` |

---

## 2. Contamination & Cross-Overlap Matrix (Canonical 4-Field FEN)

- Dev $\cap$ Sealed: **0 / 100 (0.00%)**
- Val $\cap$ Sealed: **0 / 100 (0.00%)**
- Dev $\cap$ Val: **0 / 100 (0.00%)**
- Dev $\cap$ Historical Training (`tactical_train`): **0 / 100 (0.00%)**
- Val $\cap$ Historical Training (`tactical_train`): **0 / 100 (0.00%)**
- Sealed $\cap$ Historical Training (`tactical_train`): **0 / 300 (0.00%)**

**Audit Decision:** **`PASS`** (Gate A criteria strictly satisfied).
