# MOSAIC Experiment 024 — Preregistration Document

**Experiment ID:** EXP-024-DEEP-TACTICAL-VALUE-DISTILLATION  
**Phase:** Phase 2 (Formal Preregistration & Evaluation Invariants)  
**Date:** 2026-10-10  
**Status:** FROZEN BEFORE FINAL TEST EVALUATION  
**Operating Directory:** `experiments/exp024_deep_tactical_value_distillation/`

---

## 1. Executive Protocol & Operating Rules

1. **Preregistration Freezing:** All hypotheses, primary and secondary endpoints, statistical tests, significance thresholds, confidence interval methods, and pass/fail gates defined herein are frozen prior to model training, candidate ranking, search ablations, and final held-out test evaluations.
2. **Dual-Benchmark Protocol (Phase 1 Audit Condition):**
   - **Track 1: Calibrated Compositional Benchmark ($N = 300$):** The historical benchmark from Experiments 017–023 (`independent_benchmark_positions.jsonl`), preserved for historical comparability.
   - **Track 2: Clean Held-Out Generalization Benchmark ($N = 300$):** A strictly unexposed evaluation dataset partitioned in Phase 3 from `multi_source_curated_positions.jsonl`, guaranteed to have zero overlap with any training, validation, calibration, or historical benchmark positions.
3. **Non-Negotiable Null Falsifiability:** Experiment 024 is explicitly designed to permit rejection of the hypothesis that deep teacher targets improve the student model.

---

## 2. Preregistered Hypotheses (H1 through H8)

### Hypothesis H1 — Deep Value Supervision
> **Statement:** Training the value head with deeper multi-ply reference targets improves held-out move quality over the baseline value model `moe_tactical_value_only.pt`.
- **Primary Endpoint:** Sound-move rate ($CPL \le 25\text{ cp}$) under frozen single-invocation search (`cfg_mosaic_v1_frozen`).
- **Secondary Endpoints:** Median CPL (cp), Capped CPL ($\le 1000\text{ cp}$), Blunder rate ($> 200\text{ cp}$), Mate-blunder rate ($\ge 1000\text{ cp}$).
- **Benchmark & Sample Size:** Clean Held-Out Generalization Benchmark ($N = 300$).
- **Baseline:** Frozen baseline value model (`moe_tactical_value_only.pt`) with frozen search (`cfg_mosaic_v1_frozen`).
- **Treatment:** Deep-distilled value model (`moe_tactical_deep_value.pt`) with identical candidate pool and search configuration.
- **Statistical Test:** Paired McNemar test on sound-move discordant pairs; paired Wilcoxon signed-rank test on CPL.
- **Confidence Interval Method:** 95% paired bootstrap confidence interval (10,000 resamples, position-clustered).
- **Practical Significance Threshold:** $\Delta \text{Sound Move Rate} \ge +3.00$ percentage points, with lower 95% CI bound $> 0.0\%$.
- **Falsification Condition:** Lower bound of 95% bootstrap CI for $\Delta \text{Sound Move Rate} \le 0.0\%$, or median CPL does not decrease.

---

### Hypothesis H2 — Compositional Transfer
> **Statement:** Deep tactical value supervision improves move quality on previously unseen tactical combinations, not merely familiar tactical motifs.
- **Primary Endpoint:** Sound-move rate on the clean compositional puzzle subset ($N = 200$).
- **Secondary Endpoints:** Median CPL (cp) on multi-motif combinations; paired accuracy on counterfactual position pairs.
- **Benchmark & Sample Size:** Compositional subset of Clean Held-Out Benchmark ($N = 200$).
- **Baseline:** Baseline value model (`moe_tactical_value_only.pt`).
- **Treatment:** Deep-distilled value model (`moe_tactical_deep_value.pt`).
- **Statistical Test:** Paired McNemar test; paired permutation test.
- **Confidence Interval Method:** 95% paired bootstrap confidence interval.
- **Practical Significance Threshold:** $\Delta \text{Sound Moves} \ge +3.00$ percentage points on unseen combinations.
- **Falsification Condition:** Sound move improvement on unseen combinations is statistically indistinguishable from zero ($p \ge 0.05$ or 95% CI crosses 0.0%).

---

### Hypothesis H3 — Quiet-Position Preservation
> **Statement:** Improvements on tactical positions do not cause unacceptable degradation on quiet strategic positions.
- **Primary Endpoint:** Sound-move rate and Median CPL on quiet strategic positions ($N = 50$).
- **Secondary Endpoints:** Rate of strategic blunders ($CPL > 150\text{ cp}$) in quiet positions.
- **Benchmark & Sample Size:** Quiet strategic stratum of Clean Held-Out Benchmark ($N = 50$).
- **Baseline:** Baseline value model (`moe_tactical_value_only.pt`).
- **Treatment:** Deep-distilled value model (`moe_tactical_deep_value.pt`).
- **Statistical Test:** One-sided non-inferiority test on sound-move rate with margin $\delta = -3.00\%$.
- **Confidence Interval Method:** 95% bootstrap confidence interval on paired difference.
- **Practical Significance Threshold:** Non-inferiority margin: $\Delta \text{Sound Move Rate} \ge -3.00\%$; Median CPL increase $\le 25\text{ cp}$.
- **Falsification Condition:** Lower bound of 95% CI for quiet sound-move delta $< -3.00\%$, or quiet median CPL worsens by $> 50\text{ cp}$.

---

### Hypothesis H4 — Candidate-Ranking Limitation
> **Statement:** Given an identical candidate pool, the improved value model ranks sound candidates more effectively than the baseline value model.
- **Primary Endpoint:** Candidate-ranking regret: $CPL(\text{selected move}) - CPL(\text{best available candidate in pool})$.
- **Secondary Endpoints:** Sound-move selection rate among positions where at least one sound candidate exists in the pool.
- **Benchmark & Sample Size:** Clean Held-Out Benchmark ($N = 300$).
- **Baseline:** Baseline value model ranking.
- **Treatment:** Deep-distilled value model ranking.
- **Statistical Test:** Paired Wilcoxon signed-rank test on candidate-ranking regret.
- **Confidence Interval Method:** 95% bootstrap confidence interval.
- **Practical Significance Threshold:** Mean candidate-ranking regret reduction $\ge 25\text{ cp}$.
- **Falsification Condition:** Paired candidate-ranking regret difference is $\le 0\text{ cp}$ or 95% CI includes zero.

---

### Hypothesis H5 — Candidate-Generation Limitation
> **Statement:** A substantial portion of tactical failures remain attributable to positions where the candidate pool contains no sound move ($CPL > 25\text{ cp}$). Value-model improvements alone cannot solve these cases.
- **Primary Endpoint:** Proportion of failure cases ($CPL > 25\text{ cp}$) that coincide with zero sound candidates in the candidate pool.
- **Secondary Endpoints:** Sound-candidate coverage gap between native expanded pool and full legal move generation.
- **Benchmark & Sample Size:** Clean Held-Out Benchmark ($N = 300$).
- **Baseline:** Native candidate generator (Top-3 policy prior + forcing checks/captures).
- **Diagnostic Treatment:** Generation oracle (all legal moves evaluated by reference engine).
- **Statistical Test:** Binomial proportion test with Wilson score interval.
- **Practical Significance Threshold:** $\ge 20.0\%$ of all failures have zero sound candidates in the root pool.
- **Falsification Condition:** Fewer than 10.0% of failures exhibit zero sound candidates in the pool.

---

### Hypothesis H6 — Efficient Deployment (Equal & Bounded Compute)
> **Statement:** Any move quality improvement remains positive under an equal-compute or explicitly latency-bounded CPU evaluation.
- **Primary Endpoint:** Sound-move rate under equal node budget ($N_{max} = 30$, $Q_{max} = 20$) and latency $\le 75.0\text{ ms}$.
- **Secondary Endpoints:** Mean latency (ms), p95 latency (ms), neural forward pass count.
- **Benchmark & Sample Size:** Clean Held-Out Benchmark ($N = 300$) on laptop CPU.
- **Baseline:** Baseline value model with `cfg_mosaic_v1_frozen`.
- **Treatment:** Deep-distilled value model with `cfg_mosaic_v1_frozen`.
- **Statistical Test:** Paired t-test on latency; paired McNemar test on quality.
- **Practical Significance Threshold:** Mean latency $\le 75.0\text{ ms}$; p95 latency $\le 150.0\text{ ms}$; $\Delta \text{Sound Moves} > 0.0\%$.
- **Falsification Condition:** Mean latency $> 75.0\text{ ms}$, or quality gain evaporates under equal search nodes.

---

### Hypothesis H7 — Policy-Target Hypothesis
> **Statement:** Training a policy component on deeper teacher targets may improve candidate ordering or candidate coverage, but must be evaluated separately from value distillation.
- **Primary Endpoint:** Top-3 and Top-5 candidate sound-move coverage.
- **Secondary Endpoints:** Policy cross-entropy loss, Top-1 accuracy.
- **Benchmark & Sample Size:** Clean Held-Out Benchmark ($N = 300$).
- **Baseline:** Frozen base policy (`moe_soft.pt`).
- **Treatment:** Policy trained on tactical teacher moves (`moe_tactical_policy.pt`).
- **Statistical Test:** Paired McNemar test on coverage discordant pairs.
- **Practical Significance Threshold:** $\Delta \text{Top-5 Coverage} \ge +5.00$ percentage points.
- **Falsification Condition:** Candidate coverage improvement $\le +1.00\%$ or policy training causes negative transfer to quiet positions.

---

### Hypothesis H8 — Engagement Relevance Invariant
> **Statement:** Improvements in tactical soundness and compositional reasoning are necessary technical intermediate outcomes, but they do NOT constitute empirical proof of human player engagement.
- **Invariant Rule:** No claim of "improved human engagement" or "more entertaining chess" is permitted in Experiment 024 without human subjective evaluation trials.

---

## 3. Preregistered Decision Gates

| Gate ID | Gate Name | Required Pass Criteria | Falsification / Failure Action |
| :--- | :--- | :--- | :--- |
| **Gate A** | **Data Integrity** | Provenance auditable; clean held-out benchmark has 0 training FEN overlap; metrics reconciled. | **FAIL:** Prohibit confirmatory claims; exploratory only. |
| **Gate B** | **Candidate Coverage** | Coverage computed with explicit denominators; exact-best vs sound candidate distinguished. | **FAIL:** Prohibit claims of solving candidate generation. |
| **Gate C** | **Value Distillation** | Paired $\Delta \text{Sound Moves} > 0$ on clean held-out benchmark; 95% CI $> 0$; no quiet regression. | **FAIL:** Reject Hypothesis H1; retain baseline model. |
| **Gate D** | **Compositional Transfer** | Sound-move improvement on unseen combinations subset ($N=200$); paired CI $> 0$. | **FAIL:** Reject Hypothesis H2 (tactical overfitting). |
| **Gate E** | **Runtime Compliance** | Laptop CPU mean latency $\le 75\text{ ms}$; p95 latency $\le 150\text{ ms}$; zero runtime engine calls. | **FAIL:** Mark NOT DEPLOYABLE on target CPU. |
| **Gate F** | **Causal Attribution** | Candidate expansion isolated from value model; ranking oracle clearly designated as upper bound. | **FAIL:** Prohibit conflating search and neural gains. |
| **Gate G** | **Reproducibility** | Full pipeline executable from frozen configs and manifests; checkpoint SHA-256 verified. | **FAIL:** Mark result uncertified / non-reproducible. |
| **Gate H** | **Engagement Claims** | No claim of enhanced human engagement without dedicated player trials. | **FAIL:** Formal scientific retraction of claim. |

---

## 4. Preregistered Model Architecture & Training Protocol

- **Architecture:** `SoftMoEMosaicModel` (18 board planes, 4,544 move vocabulary, 3 residual blocks, 256 hidden dim, 4 experts, soft-gated).
- **Frozen Modules:** Backbone convolutional blocks, MoE gating routers, and policy head parameters are FROZEN during value distillation.
- **Trainable Modules:** Value head (`model.value_head`, 16,513 parameters).
- **Optimizer:** AdamW ($lr = 1\times 10^{-3}$, weight decay $= 1\times 10^{-4}$).
- **Batch Size:** 32.
- **Epoch Budget:** 5 epochs.
- **Seeds:** Seed 42 (primary), Seed 137, Seed 2024.
- **Stopping Criterion:** Minimum validation loss on `exp024_tactical_val.jsonl`.
- **Target Formulations:**
  1. `Variant 0 (Baseline)`: Frozen `moe_tactical_value_only.pt` (Exp 018 value head).
  2. `Variant 1 (Deep Scalar Value)`: Value head trained on Stockfish Depth-18 scalar evaluations.
  3. `Variant 2 (Multi-Ply Tactical Value)`: Value head trained on multi-ply continuation outcomes (root score + post-solution move score discount).
  4. `Variant 3 (Disagreement / Uncertainty-Aware Value)`: Value head trained on cross-engine agreement weighting.
