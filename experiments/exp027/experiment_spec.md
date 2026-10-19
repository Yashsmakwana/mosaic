# MOSAIC Experiment 027 — Experiment Specification
## Full-Corpus Tactical Contrastive Learning & v1 Checkpoint

**Experiment ID:** EXP-MOSAIC-027  
**Status:** Preregistered & Frozen  
**Target Hardware:** Dell Inspiron 7420 (Intel Core i7-1255U CPU, 16 GB RAM, 100% CPU inference).  
**Governing Rule:** `[[RULE-CLOSED-LOOP-WRITEBACK-01]]`, `[[RULE-AGENT-OPTIMAL-GRAPH-01]]`  

---

## 1. Research Objectives & Hypotheses

The primary research objective is to determine whether **tactical contrastive margin learning** directly resolves the value-head ranking bottleneck identified in Experiments 025 and 026.

### Preregistered Hypotheses:

- **H1 — Tactical Contrastive Discrimination:**
  Optimizing a pairwise margin objective ($L_{\text{contrast}} = \max(0, \gamma - (v(s_{\text{sound}}) - v(s_{\text{blunder}})))$) on child candidate states significantly reduces tactical value misranking, lifting end-to-end sound move selection by $\ge +3.0\%$ absolute over the frozen baseline on the Sealed Test Benchmark with $p < 0.05$.
- **H2 — Blunder Suppression:**
  Enforcing tactical separability directly reduces severe blunder rates ($\text{CPL} > 200\text{ cp}$) and mate blunder rates ($\text{CPL} \ge 1000\text{ cp}$) by $\ge 4.0\%$ absolute without degrading positional scoring.
- **H3 — Confidence-Weighted Robustness:**
  Weighting contrastive pairs by label confidence ($w_p \in [0.85, 1.0]$) prevents label noise from distorting quiet positional evaluations compared to unweighted contrastive loss.
- **H4 — Strategic & Quiet Preservation:**
  Tactical contrastive training preserves quiet strategic move soundness ($\ge 19.0\%$ on quiet stratum, within $3.0\%$ abs of baseline).
- **H5 — Inference Latency & Compute Invariance:**
  Value head fine-tuning preserves standalone 1-ply multi-signal ranking latency ($\le 2.0\text{ ms}$ mean, $\le 5.0\text{ ms}$ P95), easily satisfying the $\le 85.0\text{ ms}$ laptop CPU ceiling.

---

## 2. Mathematical Loss Formulations

For position $s$ with legal moves, child state $s' = s + m$ has turn flipped. Under the negamax convention, root perspective value is:
$$v_{\text{root}}(m) = -v_\theta(s + m)$$

### Loss Variants:

1. **T0 — Baseline Regression Loss:**
   $$L_0 = \frac{1}{B} \sum_{i=1}^B \text{SmoothL1}\big(v_\theta(s_i), y_i\big)$$
2. **T1 — Contrastive Auxiliary Loss:**
   $$L_{\text{contrast}} = \frac{1}{P} \sum_{p=1}^P \max\Big(0, \gamma - \big(v_{\text{root}}(m_{\text{sound}}) - v_{\text{root}}(m_{\text{blunder}})\big)\Big)$$
   $$L_1 = L_0 + \lambda_c L_{\text{contrast}}$$
   where margin $\gamma \in [0.15, 0.30]$ and $\lambda_c \in [0.25, 0.75]$.
3. **T2 — Confidence-Weighted Contrastive Loss:**
   $$L_{\text{conf\_contrast}} = \frac{\sum_{p=1}^P w_p \max\Big(0, \gamma - \big(v_{\text{root}}(m_{\text{sound}}) - v_{\text{root}}(m_{\text{blunder}})\big)\Big)}{\sum_{p=1}^P w_p}$$
   $$L_2 = L_0 + \lambda_c L_{\text{conf\_contrast}}$$
4. **T3 — Combined Multi-Objective Loss:**
   $$L_3 = L_0 + \lambda_c L_{\text{conf\_contrast}} + \lambda_b L_{\text{policy\_ce}}$$
   where $L_{\text{policy\_ce}} = -\log \pi_\theta(m_{\text{sound}} | s)$ reinforces policy prior alignment.

---

## 3. Preregistered Experimental Conditions

All conditions operate under the **frozen EXP-025 G1 candidate pool** ($K = 5$) and the **EXP-026 $S_3$ Confidence-Aware Ranker** (with $S_0$ baseline search comparator):

- **C0 — Frozen Baseline:** Production candidate `moe_tactical_value_only.pt` (SHA-256: `a8e16929...`).
- **C1 — Existing Loss Retraining (T0):** Identical SoftMoE architecture trained strictly on teacher values without contrastive objective.
- **C2 — Contrastive Auxiliary Loss (T1):** Trained with contrastive margin loss ($\gamma = 0.25, \lambda_c = 0.5$).
- **C3 — Confidence-Weighted Contrastive Loss (T2):** Trained with confidence-weighted contrastive margin loss.
- **C4 — Combined Multi-Objective Loss (T3):** Trained with combined value, confidence-weighted contrastive, and policy alignment objectives.
- **C5 — Diagnostic Offline Oracle:** Stockfish 19 Universal (depth 12) offline reference upper bound.

---

## 4. Evaluation Horizon & Success Criteria

### Primary Endpoints:
1. **End-to-End Sound-Move Selection Rate:** Proportion of positions ($N = 300$) where selected move achieves $\text{CPL} \le 25.0\text{ cp}$.
2. **Conditional Sound-Move Selection Rate:** Proportion of positions with $\ge 1$ sound candidate where selected move achieves $\text{CPL} \le 25.0\text{ cp}$.

### Secondary Endpoints:
- **Median Centipawn Loss (cp)** and **Capped CPL (capped at 1000 cp)**.
- **Mate-Blunder Rate (% with $\text{CPL} \ge 1000\text{ cp}$)**.
- **Severe Blunder Rate (% with $\text{CPL} > 200\text{ cp}$)**.
- **Quiet-Position Soundness (% sound on $N = 50$ quiet positions)**.
- **Hardware Latency (mean, p50, p95 in ms)**.
- **5-Class Failure Taxonomy Attribution (Classes 1–5)**.
