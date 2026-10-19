# MOSAIC EXP-031: Complete Reproduction Instructions

**Experiment ID:** EXP-MOSAIC-031  
**Target:** MOSAIC Prime v1.0.0 Independent Adversarial Audit  
**Platform:** Windows 11 Enterprise (AMD64) / Python 3.13.5  

---

## 1. Prerequisites and Setup

1. **Clone repository and checkout EXP-031 workspace:**
   ```powershell
   cd D:\Projects\mosaic
   ```

2. **Activate Python Virtual Environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. **Verify Oracle Engine (Stockfish 19):**
   ```powershell
   Test-Path "runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe"
   ```

4. **Verify Certified Checkpoint Hash:**
   ```powershell
   Get-FileHash -Algorithm SHA256 "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt"
   # Expected: 77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a
   ```

---

## 2. Step-by-Step Reproduction Sequence

### Phase 2 & 3: Independent Soundness Audit (Falsifying the 95.83% Claim)
Evaluates all 120 positions from EXP-030 against Stockfish 19 at depth 14:
```powershell
.venv\Scripts\python.exe experiments/exp031/scripts/independent_soundness_audit.py
```
- **Generated Artifacts:**
  - `experiments/exp031/position_level_findings.csv`
  - `experiments/exp031/soundness_audit_summary.json`

### Phase 4: Severe Adversarial Tactical Suite (Falsifying the 0.00% Blunder Claim)
Generates the 71-position adversarial test suite across 15 tactical motifs and evaluates Prime:
```powershell
.venv\Scripts\python.exe experiments/exp031/scripts/build_tactical_adversarial_suite.py
.venv\Scripts\python.exe experiments/exp031/scripts/evaluate_tactical_suite.py
```
- **Generated Artifacts:**
  - `experiments/exp031/tactical_suite_manifest.json`
  - `experiments/exp031/tactical_suite_results.jsonl`
  - `experiments/exp031/tactical_suite_summary.json`

### Phase 5: Search & Internal Mechanics Correctness Audit
Audits score symmetry, stand-pat logic, transposition table bounds, and candidate coverage:
```powershell
.venv\Scripts\python.exe experiments/exp031/scripts/audit_search_internals.py
```
- **Generated Artifacts:**
  - `experiments/exp031/search_correctness_results.json`

### Phase 6: Adaptive Budget & Cancellation Stress
Tests timing allocations across 15 positions and verifies cancellation latency:
```powershell
.venv\Scripts\python.exe experiments/exp031/scripts/stress_budget_and_cancellation.py
```
- **Generated Artifacts:**
  - `experiments/exp031/budget_stress_results.json`

### Phase 7: History Awareness & Opening Line Audit
Audits draw acceptance, defensive retreat, and opening repertoire:
```powershell
.venv\Scripts\python.exe experiments/exp031/scripts/stress_history_and_creative.py
```
- **Generated Artifacts:**
  - `experiments/exp031/history_and_creative_audit_results.json`

### Phase 8: Controlled Component Ablation Study (Variants A-J)
Benchmarks the incremental value of each architectural component:
```powershell
.venv\Scripts\python.exe experiments/exp031/scripts/run_ablations.py
```
- **Generated Artifacts:**
  - `experiments/exp031/ablation_results.csv`

### Phase 9: Paired Head-to-Head Matches (MOSAIC Prime vs Frozen v1.0.0)
Executes 16 paired color-reversed games from 8 opening positions:
```powershell
.venv\Scripts\python.exe experiments/exp031/scripts/run_match_tests.py
```
- **Generated Artifacts:**
  - `experiments/exp031/match_results.csv`
  - `experiments/exp031/matches/prime_vs_v1_matches.pgn`

---

## 3. Verifying Results Against EXP-031 Conclusions

Run the verification check script to confirm all outputs exist and match reported findings:
```powershell
.venv\Scripts\python.exe -c "
import json
with open('experiments/exp031/soundness_audit_summary.json') as f:
    s = json.load(f)
print('True Soundness Rate:', s['prime_soundness_rate_35cp'])
print('V1 Soundness Rate:', s['v1_soundness_rate_35cp'])
print('Inflation Gap:', s['reported_vs_true_gap_percentage_points'])
"
```
