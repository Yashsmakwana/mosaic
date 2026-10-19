# MOSAIC EXP-028 — Official Reproduction Instructions

This guide enables full, independent reproduction of all verification gates and metrics for **MOSAIC v1.0.0** from a clean repository state.

---

## 1. System Requirements & Environment

- **Operating System:** Windows 10/11 (AMD64) or Linux (x86_64)
- **Python Version:** Python 3.10+ (tested on Python 3.13.5)
- **Deep Learning Framework:** PyTorch 2.0+ (tested on PyTorch 2.14.1+cpu)
- **Repository Root:** `D:\Projects\mosaic`

---

## 2. Step-by-Step Reproduction Workflow

### Step 1: Checkpoint Cryptographic & Architecture Audit
Verify that the candidate checkpoint matches the exact release hash and loads cleanly into the 16-expert SoftMoE architecture:
```powershell
.venv\Scripts\python scripts/audit_exp028_checkpoint.py
```
- **Expected Hash:** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`
- **Expected Parameter Count:** 1,939,078 parameters
- **Output Artifacts:** `experiments/exp028/checkpoint_audit.json`, `experiments/exp028/checkpoint_audit.md`

### Step 2: Raw Results Reconciliation & Recomputation
Audit the 4,200 position records in `experiments/exp027/raw_results.jsonl` and recompute all aggregate metrics and statistical significance tests:
```powershell
.venv\Scripts\python scripts/audit_exp028_results.py
```
- **Expected Output:**
  - Sealed Test Sound Moves: 104/300 (34.67%)
  - Sealed Test Median CPL: 165.0 cp
  - McNemar $p$-value vs S3: 0.81366
- **Output Artifacts:** `experiments/exp028/reproduced_metrics.json`, `experiments/exp028/statistical_audit.json`, `experiments/exp028/results_audit.md`

### Step 3: Data Governance & Anti-Leakage Audit
Scan all 7 corpus sources and 4,196 contrastive pairs against the 600 reserved evaluation positions:
```powershell
.venv\Scripts\python scripts/audit_exp028_data_provenance.py
```
- **Expected Output:** 0 FEN leakage into Sealed Test or Historical benchmark.
- **Output Artifacts:** `experiments/exp028/data_provenance_audit.json`, `experiments/exp028/data_provenance_audit.md`

### Step 4: Functional & Edge-Case Verification Suite
Run the 6-suite clean-process functional test suite covering standard, tactical, defensive, terminal, and malformed inputs:
```powershell
.venv\Scripts\python scripts/test_exp028_functional.py
```
- **Expected Output:** 100% legal moves selected, 100% determinism ($T=0$), 0 unhandled crashes.
- **Output Artifacts:** `experiments/exp028/functional_test_results.json`, `experiments/exp028/functional_test_report.md`

### Step 5: CPU Runtime & Memory Profiling
Profile cold-start latency, memory working set, and latency percentiles across 300 test positions:
```powershell
.venv\Scripts\python scripts/benchmark_exp028_runtime.py
```
- **Expected Output:** Mean latency ~28.5 ms (< 100 ms SLA), Peak RSS ~267 MB.
- **Output Artifacts:** `experiments/exp028/runtime_metrics.json`, `experiments/exp028/runtime_report.md`

### Step 6: Live Chess-Quality Benchmark Regression
Execute the end-to-end model inference pipeline on all 600 benchmark positions:
```powershell
.venv\Scripts\python scripts/verify_exp028_chess_quality.py
```
- **Expected Output:** 100.0% agreement with archived EXP-027 selections on both Sealed Test (300/300) and Historical (300/300).
- **Output Artifacts:** `experiments/exp028/release_benchmark.json`, `experiments/exp028/release_benchmark.md`

---

## 3. Cryptographic Verification Manifest

To verify that local files match the certified audit:
```powershell
Get-FileHash -Algorithm SHA256 releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt
```
Expected Hash: `77F534CE016AAE7214ABE256BCBD77D6D35252C7FFBC6E34C7ECC3DFC8DEE96A`
