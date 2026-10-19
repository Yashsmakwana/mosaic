# MOSAIC Experiment 025 — Reproduction Instructions

**Experiment ID:** EXP-MOSAIC-025  
**Topic:** Candidate Generation, Tactical Proposal Quality, and Sound-Move Coverage  
**Commit/Revision:** Working tree preserved in `D:\Projects\mosaic`  
**Python Environment:** Python 3.13.5 (`.venv\Scripts\python.exe`)  
**Hardware Baseline:** Intel Core i7-1255U, 16 GB RAM, NVIDIA MX550  

---

## 1. Prerequisites and Assets

Verify that the required model checkpoints and reference engine exist:

```powershell
# 1. Verify frozen baseline checkpoint (SoftMoE 1.94M parameters)
Test-Path data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt

# 2. Verify frozen search configuration
Test-Path data/processed/experiments/020_runtime_optimization/frozen_best_config.json

# 3. Verify Stockfish 19 Universal reference grader
Test-Path runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe
```

Expected SHA-256 Hashes:
- Baseline Checkpoint: `a8e1692996d11f6c44959ae8fba3d8a9df61aee348c5e62ba947da738f7c9e10`
- Search Config: `0fbb9d873130d2a450503046f4eb27a233633516560411ee8eeaa6efc7be515c`
- Stockfish: `45bc8e4938ea437341852086da3b3bb6a22f7fbff2581f1816fa4be0429712ef`

---

## 2. Benchmark Construction & Data Lineage Audit

To rebuild and audit the 4 certified benchmark partitions:

```powershell
.venv\Scripts\python scripts/build_exp025_benchmarks.py
```

This verifies zero 4-field FEN cross-overlap across:
- `experiments/exp025/data/exp025_dev_benchmark.jsonl` ($N = 100$)
- `experiments/exp025/data/exp025_val_benchmark.jsonl` ($N = 100$)
- `experiments/exp025/data/exp025_sealed_test_benchmark.jsonl` ($N = 300$)
- `experiments/exp025/data/exp025_calibrated_historical_benchmark.jsonl` ($N = 300$)

Audit output: `experiments/exp025/benchmark_manifest.json` and `experiments/exp025/data_lineage_report.md`.

---

## 3. Unit Test Verification

Verify candidate generator and search engine integrity:

```powershell
.venv\Scripts\python -m pytest tests/test_candidate_generator.py
```

Expected result: `48 passed in ~2.9s (100%)`.

---

## 4. Phase 4 — Candidate-Only Coverage Ablation

Execute candidate proposal generation across all generators (G0–G6) and budgets ($K \in \{3, 5, 8, 12, \text{uncapped}\}$):

```powershell
.venv\Scripts\python scripts/run_exp025_coverage_ablation.py
```

Generates:
- `experiments/exp025/candidate_coverage.jsonl`
- `experiments/exp025/coverage_summary.csv`
- `experiments/exp025/coverage_ablation_analysis.json`
- `experiments/exp025/data/stockfish_grade_cache.json`

---

## 5. Phase 5 & 6 — Full Search Evaluation & Failure Taxonomy

Execute Conditions A through J under fixed candidate budget ($K = 5$) and fixed search node budget ($N_{\max} = 30, Q_{\max} = 20$):

```powershell
.venv\Scripts\python scripts/run_exp025_search_suite.py
```

Generates:
- `experiments/exp025/per_position_results.jsonl`
- `experiments/exp025/ablation_results.csv`
- `experiments/exp025/latency_results.csv`
- `experiments/exp025/failure_taxonomy.csv`
- `experiments/exp025/statistical_analysis.json`
- `experiments/exp025/failure_examples.md`

All scripts run fully offline with zero external network or runtime engine dependency.
