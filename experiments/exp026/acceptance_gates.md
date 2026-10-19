# MOSAIC Experiment 026 — Preregistered Acceptance Gates

**Experiment ID:** EXP-MOSAIC-026  
**Status:** Preregistered & Frozen  
**Governed By:** `[[RULE-CLOSED-LOOP-WRITEBACK-01]]`, `[[RULE-AGENT-OPTIMAL-GRAPH-01]]`  

---

## 1. Decision Gates Scorecard

The experiment's outcome will be evaluated against ten explicit, preregistered criteria. Gates are evaluated on the **Sealed Test Benchmark ($N = 300$)** and must be strictly adhered to:

| Gate ID | Gate Name | Preregistered Criterion | Statistical Formulation & Threshold | Target Benchmark |
| :---: | :--- | :--- | :--- | :---: |
| **Gate A** | **Integrity** | Identical candidate pools, 100% legal moves, zero partition leakage | SHA-256 match on `candidate_pool_manifest.jsonl`, Illegal moves = 0, FEN cross-overlap = 0 | Sealed Test |
| **Gate B** | **Reproducibility** | S0 baseline reproduces Exp025 baseline within tolerance | $|\text{Sound}(S_0) - 31.67\%| \le 0.5\%$ abs on Sealed Test with identical candidates | Sealed Test |
| **Gate C** | **Primary Improvement** | Non-oracle selector improves sound move selection by $\ge +3.0\%$ abs | $\Delta \text{Sound}(S^*) \ge +3.0\%$ abs with 95% paired bootstrap CI excluding 0.0% ($p < 0.05$) | Sealed Test |
| **Gate D** | **Soundness Safety** | Severe blunder and mate blunder rates do not regress | $\Delta \text{Mate Blunder} \le +2.0\%$ abs vs $S_0$ (non-inferiority margin) | Sealed Test |
| **Gate E** | **Quiet Preservation** | Soundness on quiet strategic positions does not regress | $\text{Sound}_{\text{quiet}}(S^*) \ge \text{Sound}_{\text{quiet}}(S_0) - 3.0\%$ abs ($\ge 19.0\%$) | Sealed Test ($N=50$) |
| **Gate F** | **Compute Constraint** | Chosen selector meets laptop CPU latency ceiling | Mean search latency $\le 85.0\text{ ms}$ on laptop CPU; P95 $\le 160.0\text{ ms}$ | Sealed Test |
| **Gate G** | **Zero Leakage** | Complete separation of training, validation, and sealed test data | No sealed labels, FENs, or oracle scores used in tuning or training | All Partitions |
| **Gate H** | **Attribution Rigor** | Full 5-class failure decomposition documented | 100% of unsound moves attributed to Classes 1–5 | Sealed Test |
| **Gate I** | **Statistical Integrity**| All claims backed by paired bootstrap CIs and exact McNemar tests | Reproducible via `scripts/statistical_analysis.py` | Sealed Test |
| **Gate J** | **Deployment Relevance**| Simplest selector chosen based on Pareto efficiency | Latency-quality Pareto curve documented | Sealed Test |

---

## 2. Verdict Decision Rules

- **`GO`:** Passes Gates A through J. Demonstrates statistically verified improvement ($\ge +3.0\%$ abs) under fair compute without safety or quiet regressions.
- **`CONDITIONAL GO`:** Improves soundness ($\ge +2.0\%$ abs), but compute budget or secondary guardrail requires minor bounded adjustments.
- **`NO-GO`:** Fails Gate C (no statistically significant soundness gain) or violates Gate D, E, or F.
- **`INCONCLUSIVE`:** Data corruption, failure to reproduce baseline, or unresolvable evaluation artifacts.
