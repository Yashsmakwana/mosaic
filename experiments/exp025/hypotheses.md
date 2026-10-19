# MOSAIC Experiment 025 — Preregistered Hypotheses & Evaluation Protocol

**Experiment ID:** `EXP-MOSAIC-025`  
**Phase:** Phase 1 (Formal Hypothesis Preregistration & Evaluation Invariants)  
**Date:** 2026-10-11  
**Status:** FROZEN BEFORE SELECTION OF FINAL GENERATOR AND SECTOR ABLATION  
**Operating Directory:** `experiments/exp025/`  

---

## 1. Executive Protocol & Operating Invariants

1. **Preregistration Freezing:** All hypotheses, primary and secondary endpoints, statistical tests, significance thresholds, confidence interval methods, and pass/fail gates defined herein are frozen prior to running the sealed test benchmark.
2. **Three-Tier Dataset Split Protocol:**
   - **Development Partition ($N = 100$):** Used for iterative algorithm prototyping and heuristic refinement of generators G1–G4.
   - **Validation Partition ($N = 100$):** Used for tuning combination thresholds, candidate budget allocation, and selecting the optimal combination generator G5.
   - **Sealed Test Partition ($N = 300$):** A strictly unexposed, clean held-out evaluation dataset with zero training FEN overlap, evaluated only once all generator algorithms and parameters are permanently frozen.
3. **Non-Negotiable Falsifiability:** Experiment 025 is explicitly designed to permit rejection of the hypothesis that candidate generation improvements translate into end-to-end decision quality gains. A generator that increases coverage by flooding the candidate set with noisy moves may degrade move ranking and fail Gate C.
4. **Offline Reference Invariant:** External chess engines (Stockfish 19 Universal) operate exclusively as offline labelers and reference graders. Zero engine processes are invoked during MOSAIC runtime search.

---

## 2. Preregistered Hypotheses (H1 through H6)

### Hypothesis H1 — Candidate Coverage Bottleneck
> **Statement:** A substantial fraction ($\ge 25.0\%$) of baseline failures ($CPL > 25\text{ cp}$) are caused by the candidate pool containing zero sound moves. A selector cannot choose a sound move that its generator never proposes.
- **Primary Endpoint:** Proportion of baseline failure positions where the candidate pool contains zero sound moves ($CPL > 25\text{ cp}$).
- **Secondary Endpoints:** Total candidate pool size, count of sound moves in candidate pool.
- **Benchmark:** Sealed Test Partition ($N = 300$).
- **Baseline:** Existing generator G0 (Top-3 policy prior + up to 3 forcing checks/captures).
- **Statistical Test:** Binomial proportion with 95% Wilson score confidence interval.
- **Practical Significance Threshold:** $\ge 25.0\%$ of all failures have zero sound candidates in G0.
- **Falsification Condition:** Fewer than 15.0% of failures exhibit zero sound candidates.

---

### Hypothesis H2 — Tactical Proposal Quality
> **Statement:** Targeted proposal of defensive and forcing alternatives improves the probability that at least one sound candidate exists in the proposal pool by at least +5.0% absolute over G0.
- **Proposal Modules Under Test:**
  - **G1 (Tactical Forcing):** Legal checks, captures, promotions, and forcing recaptures without arbitrary 3-move truncation.
  - **G2 (Defensive Response):** Addressing immediate opponent mate threats, hanging pieces, check evasions, and defensive interpositions.
  - **G3 (Quiet Tactical):** Non-checking, non-capturing moves defending threatened pieces, creating escape squares, or preparing tactical counters.
  - **G4 (Strategic Quiet):** Pawn breaks, king-safety improvements, and key piece repositioning in quiet/balanced positions.
  - **G5 (Combined Generator):** Validated ensemble of G1–G4 modules.
- **Primary Endpoint:** Candidate coverage rate (proportion of positions with $\ge 1$ candidate with $CPL \le 25\text{ cp}$).
- **Secondary Endpoints:** Coverage@K ($K \in \{3, 5, 8, 12\}$), Oracle-in-set rate (proportion containing the reference-best move).
- **Benchmark:** Sealed Test Partition ($N = 300$).
- **Statistical Test:** Paired McNemar test on discordant coverage outcomes; 10,000-resample paired bootstrap 95% confidence interval for $\Delta \text{Coverage}$.
- **Practical Significance Threshold:** Paired $\Delta \text{Coverage} \ge +5.0\%$ absolute over G0, with the 95% bootstrap CI strictly $> 0.0\%$.
- **Falsification Condition:** $\Delta \text{Coverage} < +3.0\%$ or 95% CI includes zero.

---

### Hypothesis H3 — Selection Conditional on Coverage
> **Statement:** When a sound candidate exists in the candidate set, the existing frozen selector (`cfg_mosaic_v1_frozen` with `moe_tactical_value_only.pt`) fails to select it in $\ge 30.0\%$ of positions, isolating the magnitude of the ranking/search gap relative to the generation gap.
- **Primary Endpoint:** Selector success rate conditional on coverage:
  $$P(\text{Selected Sound} \mid \text{At least 1 Sound Candidate Exists})$$
- **Secondary Endpoints:** Selection regret (centipawn gap between best available candidate and selected candidate).
- **Benchmark:** Positions in Sealed Test Partition where $\ge 1$ sound candidate exists.
- **Statistical Test:** Empirical conditional probability with Wilson score interval.
- **Practical Significance Threshold:** Conditional success rate $< 70.0\%$ (meaning $\ge 30.0\%$ of positions with sound candidates suffer misranking).

---

### Hypothesis H4 — Compute-Normalized Improvement
> **Statement:** Improvements in candidate coverage and move soundness survive fair comparison under both a fixed candidate budget (Regime 1) and a fixed compute/node budget (Regime 2).
- **Regime 1 (Fixed Candidate Budget):**
  - Candidate count capped at identical $K = 5$ across all generators.
  - Candidate ordering rules held identical.
  - Primary Metric: Coverage@5 and End-to-End Soundness@5.
- **Regime 2 (Fixed Compute Budget):**
  - Search node ceiling capped at $N_{\max} = 30$, $Q_{\max} = 20$.
  - Evaluation of latency distribution (mean, p50, p90, p95).
- **Statistical Test:** Paired bootstrap test on move soundness under fixed budget; paired t-test on latency.
- **Practical Significance Threshold:** $\Delta \text{Sound Moves} \ge +2.0\%$ under fixed candidate budget $K = 5$; Mean latency $\le 85.0\text{ ms}$.
- **Falsification Condition:** $\Delta \text{Sound Moves} \le 0.0\%$ when candidate count is matched to baseline.

---

### Hypothesis H5 — Generalization
> **Statement:** Coverage and decision quality improvements hold on previously unseen positions across diverse tactical, defensive, and strategic strata, not merely on familiar puzzle benchmarks.
- **Primary Endpoint:** Sound-move rate across 5 distinct strata (unseen compositional puzzles, tactical sacrifices, forcing lines, quiet strategic, elite human play).
- **Secondary Endpoints:** Historical benchmark comparison ($N = 300$).
- **Statistical Test:** Stratified paired bootstrap confidence intervals.
- **Practical Significance Threshold:** Positive coverage lift across at least 4 of 5 strata.
- **Falsification Condition:** Lift restricted exclusively to sharp tactical puzzles with zero transfer to other strata.

---

### Hypothesis H6 — Quiet-Position Preservation
> **Statement:** Candidate generation interventions do not degrade move quality on quiet strategic positions ($N = 50$).
- **Primary Endpoint:** Sound move rate on the quiet strategic stratum.
- **Secondary Endpoints:** Median CPL and blunder rate on quiet positions.
- **Baseline:** Baseline G0 sound move rate on quiet positions ($24.0\%$).
- **Guardrail Threshold:** Sound move rate on quiet positions must not regress by more than 3.0 percentage points absolute ($\text{Sound}_{\text{quiet}} \ge 21.0\%$).
- **Falsification Condition:** Drop of $> 3.0\%$ on quiet positions (reproducing the quiet regression failure seen in Exp024 value distillation).

---

## 3. Preregistered Decision Gate Scorecard

| Gate ID | Gate Name | Preregistered Requirement | Statistical Rule |
| :--- | :--- | :--- | :--- |
| **Gate A** | **Data Integrity** | Zero overlap with training/validation data; sealed partition held uninspected until frozen | Exact FEN cross-audit match = 0 |
| **Gate B** | **Candidate Coverage Lift** | Candidate coverage lift $\Delta \ge +5.0\%$ absolute over G0 | 95% paired bootstrap CI excludes 0.0% |
| **Gate C** | **End-to-End Quality Guardrails** | 1. End-to-end sound move rate must not regress by $> 2.0\%$ abs.<br/>2. Median CPL must not worsen by $> 25\text{ cp}$.<br/>3. Mate blunders must not increase by $> 2.0\%$ abs.<br/>4. Quiet strategic soundness must not regress by $> 3.0\%$ abs. | Paired bootstrap 95% CIs on all 4 quality metrics |
| **Gate D** | **Compute Efficiency** | At least one validated generator outperforms baseline under fixed candidate budget $K = 5$ | $\Delta \text{Sound@5} > 0.0\%$ |
| **Gate E** | **Reproducibility** | Full reproduction of baseline and all generator ablations from saved manifests | 100% deterministic reproduction |
| **Gate F** | **Honest Attribution** | Complete separation of generator-only, selector-only, and diagnostic oracle conditions | Zero leaking of oracle labels into deployable generators |

---

## 4. Final Verdict Mapping
- **`GO`:** Passes Gates A, B, C, D, E, F. Demonstrates verified coverage and decision quality gain under fair compute.
- **`CONDITIONAL GO`:** Coverage improves ($\ge +5\%$), but compute budget or one secondary guardrail requires further optimization.
- **`NO-GO`:** Fails Gate B (coverage lift $< 5\%$) or violates Gate C quality guardrails (negative transfer / ranking collapse).
- **`INCONCLUSIVE`:** Sample size or reference reliability insufficient to establish statistical bounds.
