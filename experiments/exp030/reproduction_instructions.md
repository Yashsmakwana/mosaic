# MOSAIC Prime (EXP-030) — Independent Reproduction Instructions

**Experiment ID:** EXP-MOSAIC-030  
**Release Target:** MOSAIC Prime v1.0.0  
**Status:** Preregistered Automated Reproduction Standard  
**Host Target:** Windows 11 AMD64 (100% CPU Standalone)  
**Date:** 2026-10-15  

---

## 1. Prerequisites & Environment

1. Windows 11 AMD64 (or Linux/macOS with CPU PyTorch).
2. Python 3.11+ (verified on Python 3.13.5).
3. Active virtual environment with required packages:
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
4. Certified model checkpoint present:
   - Path: `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`
   - Certified SHA-256: `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`

---

## 2. Checkpoint Verification (Gate A)

Verify the checkpoint hash bit-for-bit before running any search or benchmark:

```powershell
Get-FileHash -Algorithm SHA256 "releases\mosaic-v1.0.0\model\MOSAIC-v1.0.0.pt"
```

Expected output:
```
Algorithm       Hash                                                               Path
---------       ----                                                               ----
SHA256          77F534CE016AAE7214ABE256BCBD77D6D35252C7FFBC6E34C7ECC3DFCBDEE96A ...
```

---

## 3. Unit & Integration Test Suite Verification (Gates B, C, F)

Execute the full automated test suite to verify search components, transposition table, mate distance scoring, budget controller, and terminal state handling:

```powershell
.venv\Scripts\python.exe -m pytest tests\prime -v
```

Expected result:
- `tests\prime\test_search_components.py`: 6 passed
- `tests\prime\test_search_engine.py`: 4 passed
- 10 total passed, 0 failures.

---

## 4. Universal Chess Interface (UCI) Verification

Test the UCI protocol adapter via standard pipe interaction:

```powershell
@'
uci
isready
position startpos moves e2e4 g8f6 g1f3 f6e4 f1c4
go movetime 1000
quit
'@ | .venv\Scripts\python.exe integrations\uci\mosaic_prime_uci.py
```

Expected response:
```
id name MOSAIC Prime v1.0.0
id author MOSAIC Research Team (Antigravity & Open Source)
option name MinBudgetMs type spin default 1000 min 500 max 5000
option name MaxBudgetMs type spin default 10000 min 2000 max 30000
option name CreativeMode type combo default Balanced var Balanced var Competitive var Creative
uciok
readyok
info depth ... time ... score cp ... pv ...
bestmove e7e5
```

---

## 5. Human Playtest Simulation (Gates G & H)

Simulate interactive match play between a human player and MOSAIC Prime v1.0.0, verifying that the opening pathology (`3... Rg8`) and cyclic oscillations are eradicated:

```powershell
.venv\Scripts\python.exe integrations\uci\tests\simulate_prime_human_game.py
```

Outputs:
- Console move-by-move telemetry with depth, score in cp, and calculation time in ms.
- PGN saved to `integrations/uci/playtest_prime_game_001.pgn`.

---

## 6. Full Stress Suite Evaluation (Gates D, E, F, I, J)

Evaluate all 120 positions from the EXP-029 Hybrid Teacher Stress Suite:

```powershell
.venv\Scripts\python.exe experiments\exp030\scripts\evaluate_stress_suite.py
```

Generated Artifacts:
- `experiments/exp030/position_results.jsonl` (line-by-line move decisions, CPL, soundness)
- `experiments/exp030/statistical_results.json` (gate summaries and confidence metrics)
- `experiments/exp030/prime_decision_matrix.csv` (tabular position decisions)
