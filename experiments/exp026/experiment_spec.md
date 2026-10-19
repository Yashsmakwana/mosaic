# MOSAIC Experiment 026 — Experiment Specification
## Selection Intelligence Under a Frozen Candidate Pool

**Experiment ID:** EXP-MOSAIC-026  
**Status:** Preregistered & Frozen  
**Primary Objective:** Determine which selection mechanism most reliably chooses sound moves from an identical candidate pool (frozen G1 forcing generator at $K = 5$), under a fixed compute budget, without leaking oracle information into the deployed policy.  
**Target Hardware:** Dell Inspiron 7420 (Intel Core i7-1255U CPU, 16 GB RAM, 100% CPU inference).  

---

## 1. Research Hypotheses

- **H1 — Baseline Ranking Limitation:** The current SoftMoE selector leaves measurable soundness unrealized when sound candidates are available.
  - *Operational Test:* Measure the conditional selection rate of S0 on positions with at least one sound candidate.
  - *Falsification Condition:* S0 conditional selection rate exceeds $85.0\%$.
- **H2 — Ranking Improvement:** A better ranking policy improves end-to-end sound-move selection over the frozen EXP-025 S0 selector from the identical candidate pool.
  - *Operational Test:* Paired difference in sound-move selection rate $\Delta \text{Sound} \ge +3.0\%$ abs on Sealed Test ($p < 0.05$).
  - *Falsification Condition:* $\Delta \text{Sound} \le 0.0\%$ for all non-oracle rankers.
- **H3 — Search Contribution:** Additional bounded search improves selection beyond ranking alone, when total compute is controlled ($\le 85\text{ ms}$).
  - *Operational Test:* Paired comparison of S4b/S4c (Ranking + Search) vs S4a (Ranking only).
  - *Falsification Condition:* Search adds no statistically significant soundness gain over pure ranking under identical candidate pools.
- **H4 — Calibration & Risk Mitigation:** Explicit uncertainty or confidence-aware selection reduces severe blunders without degrading overall soundness.
  - *Operational Test:* Reduction in mate blunders ($\Delta \text{Mate} \le -2.0\%$ abs) without regressing sound move rate by $> 1.0\%$ abs.
- **H5 — Position Dependence & Stratified Generalization:** Different selectors perform differently across tactical, defensive, quiet strategic, and forcing positions.
  - *Operational Test:* Stratified evaluation across the 5 benchmark strata.

---

## 2. Frozen Candidate Pool Architecture

To guarantee strict isolation and fair comparison, all candidate moves are generated **ONCE** and persisted in:
`experiments/exp026/candidate_pool_manifest.jsonl` (SHA-256: `3ada423637aaddc336491c3d926cd507e0fd5d85dbee1f5fbd308c8340a903ca`).

### Freezing Rules:
1. Every selector receives the exact list of candidate moves in identical order.
2. No selector may generate, replace, expand, or reorder the candidate pool before receiving it.
3. Every candidate move is verified legal under standard chess rules before scoring.
4. Candidate ordering preserves provenance metadata without leaking ground-truth labels.

---

## 3. Selector Conditions Matrix

| Selector ID | Name | Architecture / Mechanism | Description & Target Purpose |
| :---: | :--- | :--- | :--- |
| **S0** | **Frozen Baseline** | SoftMoE + Bounded Search | Frozen Exp025 baseline search (`cfg_mosaic_v1_frozen`: depth 2, beam 3, branch 2, qsearch 4). |
| **S1** | **Static Heuristic Ranker** | Deterministic Feature Scorer | Transparent chess heuristic ranking (MVV-LVA, piece safety, king safety, tactical defense, SEE proxy) with 0 neural forward passes. |
| **S2** | **Improved Learned Ranker** | Contrastive SoftMoE Scorer | Fine-grained candidate ranking head trained on group-disjoint tactical datasets to score candidate moves directly. |
| **S3** | **Confidence-Aware Ranker** | Uncertainty-Gated Selection | Candidate value dispersion $\sigma_{\text{cand}}$ and top-2 margin gating: falls back to conservative heuristic ranker when neural confidence is low. |
| **S4a** | **Ranking Only (0 Search)** | Pure 1-Ply Policy Evaluation | Evaluates candidate moves purely at Ply 0 with 0 search plies to isolate the value of search vs ranking. |
| **S4b** | **Ranking + Frozen Search** | Best Ranker + Baseline Search | Best learned ranker integrated into baseline bounded tree search (depth 2, branch 2, qsearch 4). |
| **S4c** | **Ranking + Bounded Minimax**| Best Ranker + Tactical Minimax | Best learned ranker with tactical branch expansion (depth 2, branch 3, qsearch 4) bounded by 85 ms latency. |
| **S5** | **Diagnostic Oracle** | Stockfish 19 Universal (d=12) | Offline reference engine ranking (Diagnostic ceiling only; strictly isolated from deployed policy). |

---

## 4. Evaluation Horizon & Standardized Metrics

### Primary Endpoints:
1. **End-to-End Sound-Move Selection Rate:** Proportion of all evaluated positions ($N = 300$) where selected move achieves $\text{CPL} \le 25.0\text{ cp}$.
2. **Conditional Sound-Move Selection Rate:** Proportion of positions with at least one sound candidate where selected move achieves $\text{CPL} \le 25.0\text{ cp}$.

### Secondary Endpoints:
- **Median Centipawn Loss (cp)**
- **Capped Centipawn Loss (cp, capped at 1000 cp)**
- **Blunder Rate (% with $\text{CPL} > 200\text{ cp}$)**
- **Mate Blunder Rate (% with $\text{CPL} \ge 1000\text{ cp}$)**
- **Quiet Strategic Soundness (% sound moves on quiet positions $N = 50$)**
- **Hardware Latency:** Mean, p50, p90, p95, max latency in ms on laptop CPU.
- **Search Nodes:** Mean total nodes and quiescence nodes per move.

---

## 5. Five-Class Failure Taxonomy

For every position where the selected move is unsound ($\text{CPL} > 25.0\text{ cp}$), the error is assigned to one mutually exclusive category:
1. **Class 1 (Generation Limit):** The frozen candidate pool contains zero sound moves ($\forall m \in \mathcal{C}, \text{CPL}(m) > 25\text{ cp}$).
2. **Class 2 (Pure Ranking Failure):** At least one sound move exists in $\mathcal{C}$, but the selector ranks an unsound move above all sound moves without search intervention.
3. **Class 3 (Search Horizon / Cutoff Failure):** Bounded search evaluates the candidates, but shallow horizon truncation or quiescence cutoffs cause an unsound continuation to score higher.
4. **Class 4 (Evaluation Anomaly / Indeterminate):** Ambiguous score boundary or reference depth artifact.
5. **Class 5 (Selector-Induced Severe Blunder):** The selector picks a move resulting in catastrophic loss ($\text{CPL} > 200$) or forced mate ($\text{CPL} \ge 1000$).
