# MOSAIC EXP-032: Baseline Reproduction & Preflight Audit

**Experiment ID:** EXP-MOSAIC-032  
**Date:** 2026-10-19  
**Auditor/Engineer:** MOSAIC Remediation Team  
**Starting Candidate Target:** MOSAIC Prime v1.0.0 (`releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`)  
**SHA-256 Checkpoint:** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`  

---

## 1. Operating Environment Verification

- **Operating System:** Windows 11 Enterprise (Version 10.0.26100)
- **CPU:** Intel Core i7-1255U (10 cores, 12 threads)
- **Python Runtime:** Python 3.13.5 64-bit (`.venv\Scripts\python.exe`)
- **PyTorch:** 2.14.1+cpu
- **python-chess:** 1.11.2
- **External Oracle Engine:** Stockfish 19 (`runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe`)
- **Stockfish Binary SHA-256:** `45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0`

---

## 2. Checkpoint & Asset Integrity

| Component | Path | SHA-256 Hash | Status |
| :--- | :--- | :--- | :--- |
| **Certified v1.0.0 Model** | `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | **Verified Byte-Exact** |
| **Staging Checkpoint** | `dist/protected_staging/mosaic_v1_model.pt` | `ad4e52fb94758e4c7047f5f90c87eb23817f5ce6675711928945365c62676d96` | **Verified** |
| **Stockfish 19 Engine** | `runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe` | `45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0` | **Verified** |

---

## 3. Reproduction of Key EXP-031 Findings

### Finding 1: The Heuristic Soundness Flaw in EXP-030
Inspected `experiments/exp030/scripts/evaluate_stress_suite.py` lines 88–96:
```python
# From evaluate_stress_suite.py:
from mosaic.search.quiescence import compute_material_balance_centipawns
mat_diff = -compute_material_balance_centipawns(b_after)
cpl = max(0, int(-mat_diff)) if mat_diff < 0 else 20
is_sound = cpl <= 35 or move_uci in all_teachers
```
- **Root Cause Confirmed:** If a move did not match an external teacher, EXP-030 checked only 1-ply static material. If `mat_diff >= 0`, it arbitrarily set `cpl = 20` and `is_sound = True`.
- **Impact:** 73 of 120 positions (60.83%) were false-positively promoted.

### Finding 2: Recalculation of 43.33% vs 60.83% Soundness
Recalculated directly from raw records in `experiments/exp031/position_level_findings.csv`:
- Total audited positions: **120**
- Prime True Sound ($\le 35\text{ cp}$): **52 / 120 (43.33%)**
- Frozen v1.0.0 True Sound ($\le 35\text{ cp}$): **73 / 120 (60.83%)**
- Difference: **-17.50 percentage points** (Prime is worse than baseline under true ground truth).
- McNemar test: $p = 0.00107$.

### Finding 3: Candidate Omission of `Qc7!`
Evaluated on position `6k1/pp3ppp/8/3p1q2/3P4/8/PP3PPP/2Q3K1 w - - 0 20`:
- Move `Qc7` (`c1c7`) in $K=8$ candidate pool: **False**
- Move `Qc7` (`c1c7`) in $K=16$ candidate pool: **False**
- **Root Cause Confirmed:** `PrimeCandidateGenerator` sorts strictly by neural policy priors, checks, and captures. Quiet infiltration moves with low priors are starved from the search tree.

### Finding 4: Adaptive Budget Deadline Overruns
Inspected `experiments/exp031/budget_stress_results.json`:
- Overrun count: **7 / 15 (46.67%)**
- Worst overrun: **NAJDORF (3,500 ms target) ran for 4,433.8 ms (+933.8 ms, +26.7%)**
- 1,000 ms overruns: NAJDORF took 1,486.0 ms (+48.6%); GREEK_GIFT took 1,434.2 ms (+43.4%).
- **Root Cause Confirmed:** Quiescence search recursion lacks wall-clock deadline checks. Once entered, deep capture trees run to completion without interruption.
