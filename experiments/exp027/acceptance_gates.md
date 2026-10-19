# MOSAIC Experiment 027 — Preregistered Acceptance Gates Scorecard

**Experiment ID:** EXP-MOSAIC-027  
**Status:** Preregistered & Frozen  
**Governing Protocols:** `[[RULE-CLOSED-LOOP-WRITEBACK-01]]`, `[[RULE-AGENT-OPTIMAL-GRAPH-01]]`  

---

## 1. Acceptance Gates Scorecard

Evaluation is conducted on the **Sealed Test Benchmark ($N = 300$)** with paired comparisons against the frozen baseline ($C_0 / S_3$).

| Gate ID | Gate Name | Preregistered Criterion | Metric & Threshold | Target Partition |
| :---: | :--- | :--- | :--- | :---: |
| **Gate A** | **Provenance & Integrity** | All training examples trace to recorded sources; manifests reconcile | 100% manifest match, 0 corrupted records, SHA-256 verified | Entire Corpus |
| **Gate B** | **Leakage Prevention** | Zero sealed evaluation labels or oracle outcomes enter training/tuning | 0 overlap with Sealed Test ($N=300$) and Historical ($N=300$) FENs | Training Data |
| **Gate C** | **Reproducibility** | Frozen baseline reproduces EXP-026 results within $\pm 0.5\%$ abs | $|\text{Sound}(C_0) - 34.67\%| \le 0.5\%$ abs on Sealed Test | Sealed Test |
| **Gate D** | **Primary Soundness** | Candidate model improves end-to-end sound move selection rate | $\Delta \text{Sound} \ge +3.0\%$ abs with 95% paired bootstrap CI excluding 0.0% ($p < 0.05$) | Sealed Test |
| **Gate E** | **Tactical Safety** | Severe blunder and mate blunder rates do not regress | Mate blunder rate $\le 32.0\%$ abs ($\le +1.33\%$ margin vs $C_0$) | Sealed Test |
| **Gate F** | **Strategic Preservation** | Quiet-position soundness does not regress by $> 3.0\%$ abs | $\text{Sound}_{\text{quiet}}(C^*) \ge 21.0\%$ (baseline $C_0$ was 24.0%) | Sealed Test ($N=50$) |
| **Gate G** | **Runtime & Compute** | Meets laptop CPU latency ceiling and memory budgets | Mean latency $\le 85.0\text{ ms}$; P95 $\le 160.0\text{ ms}$; RAM $\le 500\text{ MB}$ | Sealed Test |
| **Gate H** | **Statistical Integrity**| All headline results regenerated from saved raw per-position records | 100% reproducible via `scripts/statistical_analysis.py` | Sealed Test |
| **Gate I** | **Data Utilization** | Report exact proportion of eligible corpus processed and used | Inventory reconciled in `data_inventory.json` | Training Corpus |
| **Gate J** | **Checkpoint Integrity** | Weights, configs, manifests, dependencies frozen and recoverable | `MOSAIC-v1-candidate-exp027.pt` SHA-256 verified | Production Candidate |
| **Gate K** | **MOSAIC Alignment** | Model preserves engagement challenge and strategic playability | Capped CPL $\le 450\text{ cp}$; Median CPL $\le 200\text{ cp}$ | Sealed Test |

---

## 2. Verdict Decision Rules

- **`GO — V1 Candidate Ready`:** Passes all Gates A through K. Demonstrates statistically verified soundness improvement ($\ge +3.0\%$ abs, $p < 0.05$) under fair compute without safety or quiet regressions. Checkpoint is frozen for EXP-028 release verification.
- **`CONDITIONAL GO — Experimental Candidate`:** Produces a validated checkpoint that achieves operational superiority (e.g. blunder reduction, lower CPL, faster throughput, or directional gain), but Gate D fails formal significance ($p \ge 0.05$) or secondary criteria remain explicitly bounded.
- **`NO-GO — Objective Not Met`:** Model fails critical soundness, safety (blunder surge), or latency criteria.
- **`INCONCLUSIVE — Evidence Insufficient`:** Data corruption, failure to reproduce baseline, or unresolvable evaluation artifacts.
