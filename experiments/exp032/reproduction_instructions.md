# MOSAIC EXP-032: Complete Reproduction Instructions

This document provides exact, deterministic commands to reproduce all findings, benchmarks, remediations, and verification artifacts for **MOSAIC EXP-032**.

---

## 1. Environment & Prerequisites

- **Operating System:** Windows 11 Enterprise (AMD64)
- **Processor:** Intel Core i7-1255U (CPU inference)
- **Python Virtual Environment:** `.venv\Scripts\python.exe` (Python 3.13.5)
- **Reference Oracle Engine:** Stockfish 19 at `runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe`

### Verify Certified Checkpoint Hash
```powershell
.venv\Scripts\python.exe -c "
import hashlib
from pathlib import Path

p = Path('releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt')
h = hashlib.sha256(p.read_bytes()).hexdigest()
expected = '77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a'
print(f'Computed SHA-256: {h}')
assert h == expected, 'Checkpoint hash mismatch!'
print('CHECKPOINT HASH VERIFIED BYTE-FOR-BYTE')
"
```

---

## 2. Phase-by-Phase Reproduction Commands

### Phase 2: Evaluation Integrity & Fallback Re-Scoring
Re-score the 120-position stress benchmark and 71-position tactical suite using Stockfish 19 Depth 14 without any heuristic fallbacks:
```powershell
.venv\Scripts\python.exe experiments/exp032/scripts/reference_evaluator.py
```
*Output Artifact:* `experiments/exp032/evaluation_integrity_results.json`

---

### Phase 4: Candidate Generator Coverage Verification
Verify that quiet strategic 7th/8th rank infiltrations (specifically `Qc7!` in `6k1/pp3ppp/8/3p1q2/3P4/8/PP3PPP/2Q3K1 w - - 0 20`) are retained in both $K=8$ and $K=16$:
```powershell
.venv\Scripts\python.exe experiments/exp032/scripts/test_candidate_coverage.py
```
*Output Artifact:* `experiments/exp032/candidate_coverage_results.json`

---

### Phase 3: Search Correctness & Transposition Table Unit Tests
Verify transposition table mate-ply normalization (`score ± ply`), bound semantics, Negamax symmetry, and checkmate execution:
```powershell
.venv\Scripts\python.exe experiments/exp032/scripts/test_search_correctness.py
```
*Output Artifact:* `experiments/exp032/search_correctness_results.json`

---

### Phase 5: Budget and Deadline Verification
Verify that all 15 standard queries complete within budget with 0 overruns and sub-50ms cancellation latency:
```powershell
.venv\Scripts\python.exe experiments/exp032/scripts/test_budget_stress.py
```
*Output Artifact:* `experiments/exp032/budget_stress_results.json`

---

### Phase 6: Neural Evaluator Calibration Ablation
Run the ablation matrix across neural weights (300 cp, 150 cp, 100 cp, 50 cp, 0 cp) on the 20 benchmark positions:
```powershell
.venv\Scripts\python.exe experiments/exp032/scripts/run_evaluator_ablation.py
```
*Output Artifacts:*
- `experiments/exp032/evaluator_ablation_results.csv`
- `experiments/exp032/evaluator_ablation_details.json`

---

### Phase 7: Fresh Held-Out Tactical Suite Evaluation
Build and evaluate the 80-position held-out tactical benchmark across 16 categories comparing Frozen v1.0.0 and Prime v1.1:
```powershell
.venv\Scripts\python.exe experiments/exp032/scripts/build_heldout_tactical_suite.py
.venv\Scripts\python.exe experiments/exp032/scripts/evaluate_heldout_tactical_suite.py
```
*Output Artifacts:*
- `experiments/exp032/tactical_suite_manifest.json`
- `experiments/exp032/tactical_suite_results.jsonl`
- `experiments/exp032/tactical_suite_summary.json`

---

### Phase 8: Paired Head-to-Head Match Play
Run 16 paired, color-reversed games between MOSAIC Prime v1.1 and Frozen MOSAIC v1.0.0 across 8 standard openings:
```powershell
.venv\Scripts\python.exe experiments/exp032/scripts/run_match_tests.py
```
*Output Artifacts:*
- `experiments/exp032/matches/paired_match_results.csv`
- `experiments/exp032/matches/prime_vs_v1_matches.pgn`
- `experiments/exp032/matches/game_001.pgn` ... `game_016.pgn`
- `experiments/exp032/match_summary.json`
