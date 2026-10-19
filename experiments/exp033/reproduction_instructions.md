# MOSAIC EXP-033: Complete Reproduction Instructions

**Experiment ID:** EXP-MOSAIC-033  
**Target:** MOSAIC Prime CRAI (Counterfactual, Risk-Constrained Adaptive Intelligence)  
**Date:** 2026-10-19  

---

## 1. Environment & Prerequisites

- **OS:** Windows 11 Enterprise (AMD64)
- **CPU:** Intel Core i7-1255U (CPU inference, 10 cores, 12 threads)
- **Python:** Python 3.13.5 (`.venv\Scripts\python.exe`)
- **Torch:** PyTorch 2.6.0 CPU
- **Certified Checkpoint:** `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`

### Verify Certified Checkpoint Integrity
```powershell
.venv\Scripts\python.exe -c "
import hashlib
p = open('releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt', 'rb').read()
h = hashlib.sha256(p).hexdigest()
expected = '77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a'
assert h == expected, f'Mismatch: {h}'
print('CHECKPOINT HASH VERIFIED BYTE-EXACT')
"
```

---

## 2. Step-by-Step Reproduction Sequence

### Step 1: Run Component Unit & Regression Tests
```powershell
.venv\Scripts\python.exe -m pytest tests/prime/
```
*Expected Result:* 16 passed in ~7.0s.

### Step 2: Run Risk Calibration & Preference Training Pipeline
```powershell
.venv\Scripts\python.exe experiments/exp033/training_pipeline.py
```
*Output Artifact:* `experiments/exp033/results/risk_calibration_weights.json`

### Step 3: Run Full Ablation Matrix (Arms A through J)
```powershell
.venv\Scripts\python.exe experiments/exp033/ablation_runner.py
```
*Output Artifacts:*
- `experiments/exp033/results/ablation_results.csv`
- `experiments/exp033/results/position_level_results.jsonl`
- `experiments/exp033/results/failure_attribution_results.jsonl`

### Step 4: Run Statistical Hypothesis Testing & Falsification
```powershell
.venv\Scripts\python.exe experiments/exp033/statistical_analysis.py
```
*Output Artifact:* `experiments/exp033/results/statistical_hypothesis_report.json`

### Step 5: Run Runtime & Computational Resource Profiling
```powershell
.venv\Scripts\python.exe experiments/exp033/scripts/measure_runtime.py
```
*Output Artifact:* `experiments/exp033/results/runtime_and_resources.json`
