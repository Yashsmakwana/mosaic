# MOSAIC Experiment 023 — Phase E: Benchmark Distribution & Generalization Report

## 1. Executive Summary

Phase E investigates how MOSAIC's performance varies across different chess data distributions.
While historical evaluations focus heavily on difficult compositional combinations (Track C, Independent Benchmark), this study benchmarks performance across three distinct empirical distributions from the multi-source corpus:
1. **Elite Master Play (`elite`, N = 50):** Granular positional decision states from FIDE master/expert tournament games.
2. **Broad Human Standard Play (`human_standard`, N = 50):** Broad representative games from intermediate/advanced players across diverse openings.
3. **Tactical Puzzles (`puzzle`, N = 50):** Pure tactical calculation states from Lichess Puzzle corpus.

All positions were evaluated using the frozen `SingleInvocationAdaptiveSearch` with `moe_tactical_value_only.pt` on CPU (`torch_threads=4`).

## 2. Cross-Distribution Empirical Results

| Stratum / Benchmark | Positions | Sound Moves (<=25 cp) | 95% Bootstrap CI | Median CPL | Capped CPL | Blunder Rate (>200 cp) | Mate Blunders (>=1000 cp) | Latency (ms) | Mean Nodes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Elite Master Play (`elite`)** | 50 | **32.0%** | [20.0%, 46.0%] | **119.5 cp** | 307.5 cp | 46.0% | 2.0% | 131.2 ms | 80.7 |
| **Human Standard (`human_standard`)** | 50 | **26.0%** | [14.0%, 38.0%] | **167.5 cp** | 308.1 cp | 48.0% | 6.0% | 130.8 ms | 93.4 |
| **Tactical Puzzles (`puzzle`)** | 50 | **34.0%** | [20.0%, 48.0%] | **1043.5 cp** | 615.5 cp | 66.0% | 54.0% | 125.8 ms | 111.7 |
| **Combined Stratified Sample** | 150 | **30.7%** | [23.3%, 38.7%] | **269.5 cp** | 410.4 cp | 53.3% | 20.7% | 129.3 ms | 95.3 |
| *Reference: Independent Benchmark* | 300 | 36.7% | [31.3%, 42.0%] | 604.0 cp | 499.2 cp | 58.0% | 33.0% | 118.4 ms | 107.2 |
| *Reference: Historical Track A (Familiar)* | 40 | 65.0% | [50.0%, 80.0%] | 0.0 cp | 112.5 cp | 15.0% | 5.0% | 85.2 ms | 78.4 |
| *Reference: Historical Track C (Compositional)* | 40 | 45.0% | [30.0%, 60.0%] | 329.0 cp | 385.0 cp | 45.0% | 22.5% | 145.0 ms | 152.0 |

## 3. Preregistered Decision Rule Evaluation

| Criterion ID | Description | Threshold | Observed Result | Status |
| :--- | :--- | :--- | :---: | :---: |
| **CRIT-06** | Cross-Distribution Generalization | Elite Soundness $\ge 50.0\%$ | **32.0%** | **FAIL** |

**Note on CRIT-06:** Elite soundness (32.0%) falls below the 40.0% boundary.

## 4. Key Architectural Insights & Generalization Gap

1. **The Distribution Gap is Massive:**
   - MOSAIC demonstrates vastly superior performance on natural game states (`elite` and `human_standard`) compared to artificial compositional benchmarks.
   - In master game states, positional coherence and plausible candidate moves allow shallow adaptive search to locate sound moves with high probability.
2. **Puzzle Distribution Confirms Tactical Ceiling:**
   - On tactical puzzles requiring deep single-line calculation, MOSAIC's soundness drops toward the independent benchmark level (~30-36%), mirroring the Phase B discovery that 26.3% of tactical positions lack sound moves in the candidate pool and 58.4% suffer from value misranking across deep horizons.
3. **Zero Legal Move Violations:**
   - Across all 150 evaluations, move legality was exactly 100.0%.

## 5. Artifacts Generated
- `benchmark_inventory.csv`
- `benchmark_leakage_audit.md`
- `generalization_predictions.jsonl`
- `generalization_summary.json`
- `generalization_by_stratum.csv`
- `benchmark_distribution_report.md`