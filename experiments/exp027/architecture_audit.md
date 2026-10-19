# MOSAIC Experiment 027 — Architecture, Systems & Preflight Audit

**Experiment ID:** EXP-MOSAIC-027  
**Date:** 2026-10-11  
**Repository:** `D:\Projects\mosaic`  
**Knowledge Vault:** `D:\Projects\AGY_Knowledge_Vault`  
**Auditor:** Antigravity Research Agent  
**Governing Rule:** `[[RULE-CLOSED-LOOP-WRITEBACK-01]]`, `[[RULE-AGENT-OPTIMAL-GRAPH-01]]`  

---

## 1. Executive Preflight Summary

This audit establishes the empirical baseline, architecture parameters, dataset lineage, and failure attribution preceding MOSAIC Experiment 027 (Full-Corpus Tactical Contrastive Learning & v1 Checkpoint).

### Verified Empirical Baselines (from EXP-025 & EXP-026 Audited Records):
1. **Candidate Coverage Solved by G1 Forcing Expansion:**
   - Sound candidate coverage at budget $K = 5$: **79.67% (239/300)** on the Sealed Test Benchmark.
   - Zero-sound positions in pool reduced to **20.33% (61/300)**.
2. **The Selection Gap Confirmed:**
   - Diagnostic Oracle ($S_5$): **79.67% (239/300)** sound-move selection.
   - Frozen Baseline Search ($S_0$): **31.67% (95/300)** sound-move selection.
   - Net Unrealized Selection Headroom: **48.00% absolute**.
3. **EXP-026 Selection Intelligence Outcomes:**
   - Primary Condition $S_3$ (Confidence-Aware Ranker): **34.67% (104/300)** sound moves (+3.00% abs vs $S_0$).
   - 95% Paired Bootstrap Confidence Interval: **$[-3.00\%, +9.00\%]$**, exact McNemar **$p = 0.39644$** ($b = 49, c = 40$).
   - Failed Gate C significance ($p < 0.05$ required); official verdict was **`NO-GO` on headline soundness**.
   - Delivered a **98.9% latency collapse** (100.84 ms -> 1.06 ms mean; P95 1.97 ms), reduced median CPL from **547.0 cp** to **179.5 cp**, and lowered mate blunders from **35.00%** to **30.67%**.
4. **Search Depth Regression Pathology:**
   - Minimax search expanded to depth 2 with branch $k = 3$ ($S_{4c}$) worsened soundness to **28.67%** ($p = 0.0265$).
   - Proved that tree search depth acts as an error amplifier on noisy compact neural leaf values.

---

## 2. Model Architecture & Checkpoint Lineage

### 2.1 Model Topology: `SoftMoEMosaicModel`
- **Total Parameters:** 1,939,078 (~1.94M parameters).
- **Trainable Parameters:** 1,939,078 (100%).
- **Active Parameters per Forward Pass:** 1,939,078 (all 4 experts soft-weighted).
- **Input Representation:** 18-plane binary bitboard tensor `(B, 18, 8, 8)`:
  - Planes 0–5: Friendly pieces (P, N, B, R, Q, K).
  - Planes 6–11: Opponent pieces (P, N, B, R, Q, K).
  - Plane 12: Active turn (1.0 for White, 0.0 for Black).
  - Planes 13–16: Castling rights (White K/Q, Black K/Q).
  - Plane 17: En passant target square presence.
- **Backbone:**
  - `conv_in`: 18 -> 64 channels (3x3 conv + BatchNorm + ReLU).
  - 3 Residual Blocks: 64 channels each.
  - `conv_out`: 64 -> 32 channels (1x1 conv + BatchNorm + ReLU).
  - Projection: Dense projection `32 * 8 * 8 (2048)` -> `hidden_dim (256)` with LayerNorm.
- **Soft Mixture-of-Experts (MoE) Layer:**
  - 4 parallel internal `ExpertBlock` MLPs (`256 -> 256 -> 256`).
  - Gating Router: Linear projection `256 -> 4`, normalized via `softmax`.
  - Expert representation combined via dense convex combination $z_{\text{combined}} = z + \sum_{i=1}^4 w_i E_i(z)$.
- **Output Heads:**
  - `policy_head`: MLP (`256 -> 128 -> 4,544`) producing raw logits over the universal move vocabulary.
  - `value_head`: MLP (`256 -> 64 -> 1`) with `Tanh` activation outputting normalized position value in $[-1.0, 1.0]$.
  - `challenge_head`: MLP (`256 -> 64 -> 1`) with `Sigmoid` activation outputting defensive narrowness in $[0.0, 1.0]$.

### 2.2 Checkpoint Lineage & Cryptographic Hashes

| Checkpoint Name | File Location | File Size (Bytes) | SHA-256 Digest | Origin / Role |
| :--- | :--- | :---: | :--- | :--- |
| **`moe_tactical_value_only.pt`** | `data/processed/experiments/018_transposition_tactical/checkpoints/` | 7,789,229 | `a8e1692967d6e83021a43e92131c5391af544fc22f5b20d8ac621c8a9fcb01f9` | Current production baseline model (Exp 018 value distillation) |
| **`moe_soft.pt`** | `data/processed/experiments/011_dense_vs_moe/checkpoints/` | 7,789,701 | `5f70232cdf5f28b5941ad5813cdff0de4247afecdddec2378d6939a8488b17f5` | Base untrained SoftMoE checkpoint from Exp 011 |
| **`moe_value_deep_scalar_seed_2024.pt`** | `experiments/exp024_deep_tactical_value_distillation/checkpoints/` | 7,789,933 | `2183497cc9a3b4bbcf37f5abe5ec94f3788909b3c4fc6c921a7f3b9ff78e95a7` | Exp 024 scalar value model (seed 2024) |
| **`moe_value_multi_ply_seed_2024.pt`** | `experiments/exp024_deep_tactical_value_distillation/checkpoints/` | 7,789,757 | `c308b2ac114ca0a1046b3d2e962b5cb3d0ed3cfe648ce51b4bdd1c1c2ab1c1d8` | Exp 024 multi-ply value model (seed 2024) |

---

## 3. Training Pipeline & Loss Formulations

### 3.1 Historical Objectives (Experiments 011, 018, 024)
- **EXP-011 Multi-Teacher Distillation:**
  $$L = w_{\text{sf}} L_{\text{ce}}(\pi, y_{\text{sf}}) + w_{\text{val}} \text{SmoothL1}(v, y_{\text{eval}}) + \sum_{t} w_t L_{\text{ce}}(\pi, y_t)$$
  Trained on scalar root values $y \in [-1, 1]$.
- **EXP-018 Tactical Distillation:**
  Decoupled policy and value training on 2,202 tactical puzzle states. Frozen backbone; value head fine-tuned with MSE loss:
  $$L_{\text{MSE}} = \frac{1}{B} \sum_{i=1}^B (v_\theta(s_i) - y_{\text{eval}, i})^2$$
- **EXP-024 Deep & Multi-Ply Value Distillation:**
  Fine-tuned value head on Stockfish depth-15 evaluations and 2-ply continuation averages. Falsified hypothesis H1: deep targets alone yielded no statistically significant improvement in move selection (+0.0% to -1.67% delta).

### 3.2 Fundamental Diagnostic: Why Scalar Regression Fails on Tactical Selection
In candidate selection, the ranker compares child states $s'_m$:
$$\text{Score}(m) = -v_\theta(s + m)$$
Under standard MSE regression ($L_{\text{MSE}} = (v(s) - y)^2$):
1. A sound tactical move $m_1$ might have true value $+1.5$ ($y_1 = +0.85$ normalized) and predicted value $+0.65$ ($\text{error} = 0.20$).
2. A tactical blunder $m_2$ might have true value $-4.0$ ($y_2 = -0.99$ normalized) and predicted value $+0.70$ ($\text{error} = 1.69$).
3. The model misranks $m_2$ above $m_1$ ($0.70 > 0.65$), picking a catastrophic blunder!
4. MSE penalizes the absolute prediction error of $m_2$, but does not explicitly enforce the pairwise margin between $m_1$ and $m_2$!
5. **EXP-027 Solution:** A direct **Tactical Contrastive Margin Loss** ($L_{\text{contrast}} = \max(0, \gamma - (v(s_{\text{sound}}) - v(s_{\text{blunder}})))$).

---

## 4. Hardware Environment & Runtime Constraints

- **Host Machine:** Dell Inspiron 7420.
- **CPU:** Intel Core i7-1255U (10 cores, 12 threads: 2 P-cores, 8 E-cores).
- **RAM:** 16.0 GB DDR4.
- **Operating System:** Windows 11 Home / AMD64.
- **Python Runtime:** Python 3.13.5 in `.venv` (`D:\Projects\mosaic\.venv\Scripts\python.exe`).
- **Framework Versions:** PyTorch 2.14.1+cpu, python-chess 1.11.2, numpy 2.2.6.
- **Inference Constraints:** 100% standalone CPU inference (zero GPU, zero external engine subprocesses, zero network calls).
- **Inference Latency Ceiling:** Mean latency $\le 85.0\text{ ms}$, P95 $\le 160.0\text{ ms}$ (Under $S_3$, current latency is $\approx 1.06\text{ ms}$).

---

## 5. Anti-Leakage Protocol & Benchmark Integrity

### Certified Partition Boundaries:
- **Master Generalization Pool (500 positions):**
  - Development Partition ($N = 100$): Used exclusively for hyperparameter discovery and margin tuning.
  - Validation Partition ($N = 100$): Used exclusively for checkpoint selection and early stopping.
  - Sealed Test Benchmark ($N = 300$): Strictly untouched, evaluated exactly once per condition.
- **Calibrated Historical Benchmark ($N = 300$):** Separate independent historical benchmark.
- **Strict Invariant:** Zero training examples may match any 4-field canonical FEN in the Sealed Test Benchmark ($N = 300$) or Calibrated Historical Benchmark ($N = 300$).
