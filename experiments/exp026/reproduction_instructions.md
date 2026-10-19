# MOSAIC Experiment 026 — Reproduction Instructions

**Experiment ID:** EXP-MOSAIC-026  
**Environment:** Windows 11 / AMD64, Python 3.13.5  
**Core Dependencies:** PyTorch 2.14.1+cpu, python-chess 1.11.2, numpy 2.2.6  
**Repository:** `D:\Projects\mosaic`  

---

## 1. Prerequisites & Environment Verification

Verify the virtual environment and required assets before execution:

```powershell
# Activate local virtual environment
.venv\Scripts\Activate.ps1

# Verify Python version and installed packages
python -c "import chess, torch, numpy; print(f'python-chess: {chess.__version__}, PyTorch: {torch.__version__}, NumPy: {numpy.__version__}')"
```

Verify checksum of the frozen candidate pool manifest:

```powershell
Get-FileHash experiments\exp026\candidate_pool_manifest.jsonl -Algorithm SHA256
# Expected SHA-256: 3ada423637aaddc336491c3d926cd507e0fd5d85dbee1f5fbd308c8340a903ca
```

---

## 2. Step 1: Run Unit Tests

Execute the suite of unit tests verifying selection intelligence modules:

```powershell
.venv\Scripts\python -m unittest tests\test_selection_intelligence.py -v
```

Expected result: 6 tests pass in $< 0.5\text{ s}$.

---

## 3. Step 2: Regenerate / Verify Candidate Pool

If you need to re-verify candidate pool construction from scratch:

```powershell
.venv\Scripts\python scripts\build_exp026_candidate_pool.py
```

This verifies that:
- 500 positions from Master Generalization Pool (`dev: 100`, `val: 100`, `sealed_test: 300`) and 300 positions from Historical Pool are extracted.
- G1 forcing tactical expansion ($K = 5$) generates exactly 5 candidates per position.
- 100% of candidate moves are legal.

---

## 4. Step 3: Run Selector Parameter Tuning (Dev & Val Only)

To reproduce the optimal hyperparameter discovery on the development partition:

```powershell
.venv\Scripts\python scripts\tune_exp026_selectors.py
```

This updates/verifies `experiments/exp026/implementation_manifest.json`. Notice that the sealed test partition is strictly excluded from this script.

---

## 5. Step 4: Run Sealed Benchmark Evaluation Suite

Execute the full evaluation suite across the Sealed Test Benchmark ($N = 300$) and Calibrated Historical Benchmark ($N = 300$):

```powershell
.venv\Scripts\python scripts\run_exp026_evaluation.py
```

This executes:
1. S0 (Frozen Baseline Search)
2. S1 (Static Heuristic Ranker)
3. S2 (Improved Learned Ranker)
4. S3 (Confidence-Aware Ranker)
5. S4a (Ranking Only)
6. S4b (Ranking Frozen Search)
7. S4c (Ranking Bounded Minimax)
8. S5 (Diagnostic Oracle)

And produces all core statistical artifacts:
- `experiments/exp026/raw_results.jsonl`
- `experiments/exp026/condition_summary.csv`
- `experiments/exp026/latency_results.csv`
- `experiments/exp026/failure_taxonomy.csv`
- `experiments/exp026/statistical_analysis.json`
- `experiments/exp026/failure_examples.md`

---

## 6. Verification Checkpoints

Compare the generated `condition_summary.csv` to the official certified values:

| Condition | Benchmark | Sound Move % | Median CPL | Mate Blunder % | Mean Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **S0 (Baseline)** | Sealed Test | 31.67% | 547.0 cp | 35.00% | 100.84 ms |
| **S1 (Static)** | Sealed Test | 28.33% | 613.0 cp | 36.33% | 0.59 ms |
| **S2 (Learned)** | Sealed Test | 32.00% | 218.5 cp | 33.00% | 0.97 ms |
| **S3 (Confidence)**| Sealed Test | 34.67% | 179.5 cp | 30.67% | 1.06 ms |
| **S4c (Minimax)** | Sealed Test | 28.67% | 615.5 cp | 37.00% | 63.03 ms |
| **S5 (Oracle)** | Sealed Test | 79.67% | 0.0 cp | 2.33% | 0.11 ms |
