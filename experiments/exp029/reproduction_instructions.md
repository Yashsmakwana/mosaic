# MOSAIC EXP-029 — Official Reproduction Instructions

This document provides exact, step-by-step instructions to reproduce the entire **EXP-029 Hybrid Teacher Stress Test** from a clean repository checkout.

---

## 1. System Requirements & Setup

- **Host Environment:** Windows 10/11 (AMD64) or Linux (x86_64)
- **Python Version:** Python 3.10+ (certified on Python 3.13.5 64-bit)
- **PyTorch Version:** PyTorch 2.0+ CPU backend (certified on PyTorch 2.14.1+cpu)
- **Repository Root:** `D:\Projects\mosaic`

---

## 2. Step-by-Step Reproduction Workflow

### Step 1: Preflight Teacher & Checkpoint Verification
Verify all engine binaries, neural weights, and frozen release checkpoint hashes:
```powershell
.venv\Scripts\python -c "import json; inv = json.load(open('experiments/exp029/teacher_inventory.json')); print('Certified Teachers:', list(inv['teachers'].keys())); print('Candidate:', inv['candidate']['name'], inv['candidate']['weights_sha256'])"
```
*Expected Candidate Hash:* `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`

### Step 2: Track A — Frozen Benchmark Reproduction
Reproduce the certified baseline metrics on Sealed Test ($N=300$) and Historical ($N=300$):
```powershell
.venv\Scripts\python scripts/run_exp029_track_a.py
```
*Expected Outputs:*
- Sealed Test Sound Move Rate: **34.67%** (104/300), Median CPL: 165.0 cp, Mate Blunders: 30.67% (92/300)
- Historical Sound Move Rate: **36.33%** (109/300), Median CPL: 485.5 cp, Mate Blunders: 30.00% (90/300)
- Artifact: `experiments/exp029/track_a_reproduction.json`

### Step 3: Track B — Generate & Execute Position Stress Suite
1. Build the validated 120-position stress-test manifest across 12 categories:
```powershell
.venv\Scripts\python scripts/build_exp029_stress_suite.py
```
- Artifact: `experiments/exp029/stress_test_manifest.jsonl`

2. Run the multi-teacher evaluation engine across all 5 teachers and MOSAIC v1.0.0:
```powershell
.venv\Scripts\python scripts/run_exp029_track_b.py
```
- Runtime: ~140–150 seconds on CPU.
- Artifact: `experiments/exp029/position_results.jsonl`

### Step 4: Track C — Direct Match Play Suite
Run the 12 color-balanced paired games against Stockfish 19, Dragon 3.3, and Lc0:
```powershell
.venv\Scripts\python scripts/run_exp029_track_c.py
```
- Runtime: ~40 seconds on CPU.
- Artifact: `experiments/exp029/game_results.pgn`

### Step 5: Synthesize Quantitative Statistics & Taxonomy
Run the analysis synthesizer to compute Wilson score intervals, teacher disagreement matrices, and failure attributions:
```powershell
.venv\Scripts\python scripts/analyze_exp029.py
```
- Artifacts:
  - `experiments/exp029/statistical_results.json`
  - `experiments/exp029/teacher_disagreement.csv`
  - `experiments/exp029/failure_taxonomy.csv`

---

## 3. Cryptographic Verification Manifest

To verify that local artifacts match certified records:
```powershell
Get-FileHash -Algorithm SHA256 releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt
Get-FileHash -Algorithm SHA256 experiments/exp029/position_results.jsonl
Get-FileHash -Algorithm SHA256 experiments/exp029/game_results.pgn
```
