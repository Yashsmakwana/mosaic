# MOSAIC Experiment 012: Compositional Generalization & Novel Pattern Discovery
**Execution Timestamp:** 2026-10-09T12:31:59Z  
**Total Runtime:** `155.43 s`  
**Empirical Verdict:** **`NO-GO / INCONCLUSIVE`**  

---

## 1. Executive Summary & Audit of Experiment 011

> [!IMPORTANT]
> ### Empirical Recommendation: `NO-GO / INCONCLUSIVE`
> **Rationale:** No reproducible improvement in compositional generalization or counterfactual discrimination over dense baseline.

### Experiment 011 Baseline Audit & Dead Expert Diagnosis
- **Observed Dispatch Frequency in Exp 011:** `[0.5, 0.5, 0.0, 0.0]`
- **Root Cause:** Deterministic Top-2 selection with Kaiming uniform initialization caused Experts 0 and 1 to win all initial routing slots. Unselected Experts 2 and 3 received zero task gradients. The Switch-Transformer loss L_bal = E * sum(f_e * P_e) evaluates to zero gradient when f_e = 0, leaving Experts 2 and 3 unvisited throughout training.
- **Verified Baseline:** Experiment 011 checkpoints reproduced with 100% legal moves and zero engine dependencies.

---

## 2. Multi-Track Benchmark Results Across Architectures

Evaluated strictly under standalone CPU inference (zero engines, zero network, zero cache) on $N = 160$ verified positions across all four evaluation tracks.

| Model Architecture | Track A CPL (Familiar) | Track B CPL (Novel) | Track C CPL (Compositional) | Track D CPL (Counterfactual) | Overall Mean CPL | Overall Sound % | Track D Pair Accuracy % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Primary (SF Only)** | `41.62 cp` | `286.02 cp` | `426.57 cp` | `71.55 cp` | **`206.44 cp`** | `11.25%` | **`10.0%`** |
| **Dense Multi-Teacher** | `55.9 cp` | `48.4 cp` | `650.88 cp` | `362.9 cp` | **`279.52 cp`** | `10.0%` | **`10.0%`** |
| **MOSAIC-MoE (Sparse Baseline)** | `60.1 cp` | `274.68 cp` | `640.8 cp` | `301.85 cp` | **`319.36 cp`** | `11.88%` | **`20.0%`** |
| **MOSAIC-MoE (Soft-Gated)** | `53.75 cp` | `47.2 cp` | `412.95 cp` | `45.52 cp` | **`139.86 cp`** | `13.75%` | **`25.0%`** |
| **MOSAIC-MoE (Balanced Exploration)** | `53.42 cp` | `48.75 cp` | `523.45 cp` | `83.35 cp` | **`177.24 cp`** | `13.12%` | **`15.0%`** |

---

## 3. Generalization Breakdown by Track

| Model Architecture | Novelty Gap (B - A) | Compositional Success (Track C Sound %) | Refuted Move Avoidance (Track D) | Guided vs Unguided $\Delta$ CPL |
| :--- | :---: | :---: | :---: | :---: |
| **Dense Primary (SF Only)** | `+244.4 cp` | `2.5%` | `95.0%` | `+188.41 cp` |
| **Dense Multi-Teacher** | `+-7.5 cp` | `5.0%` | `95.0%` | `+261.41 cp` |
| **MOSAIC-MoE (Sparse Baseline)** | `+214.58 cp` | `0.0%` | `95.0%` | `+301.44 cp` |
| **MOSAIC-MoE (Soft-Gated)** | `+-6.55 cp` | `5.0%` | `90.0%` | `+122.23 cp` |
| **MOSAIC-MoE (Balanced Exploration)** | `+-4.67 cp` | `2.5%` | `95.0%` | `+159.58 cp` |

---

## 4. Confidence & Uncertainty Calibration

| Model Architecture | Track A Policy Entropy | Track B Policy Entropy | Track C Policy Entropy | Track D Policy Entropy | Mean Confidence |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense Primary (SF Only)** | `3.213` | `2.794` | `3.213` | `2.788` | `0.1415` |
| **Dense Multi-Teacher** | `3.111` | `2.723` | `3.133` | `2.721` | `0.1521` |
| **MOSAIC-MoE (Sparse Baseline)** | `3.196` | `2.727` | `3.124` | `2.681` | `0.1293` |
| **MOSAIC-MoE (Soft-Gated)** | `3.44` | `2.983` | `3.397` | `2.872` | `0.0663` |
| **MOSAIC-MoE (Balanced Exploration)** | `3.386` | `2.935` | `3.356` | `2.851` | `0.0873` |

---

## 5. Systematic Expert Ablation & Specialization Analysis

### Expert Ablation: MOSAIC-MoE (Sparse Baseline)
| Ablated Expert | Ablated CPL | $\Delta$ CPL | Ablated Sound % | $\Delta$ Sound % |
| :---: | :---: | :---: | :---: | :---: |
| Expert 0 | `258.58 cp` | `+-60.78 cp` | `10.62%` | `-1.26%` |
| Expert 1 | `190.63 cp` | `+-128.73 cp` | `11.88%` | `0.0%` |
| Expert 2 | `319.36 cp` | `+0.0 cp` | `11.88%` | `0.0%` |
| Expert 3 | `319.36 cp` | `+0.0 cp` | `11.88%` | `0.0%` |

### Expert Ablation: MOSAIC-MoE (Soft-Gated)
| Ablated Expert | Ablated CPL | $\Delta$ CPL | Ablated Sound % | $\Delta$ Sound % |
| :---: | :---: | :---: | :---: | :---: |
| Expert 0 | `138.97 cp` | `+-0.89 cp` | `15.0%` | `1.25%` |
| Expert 1 | `139.86 cp` | `+0.0 cp` | `13.75%` | `0.0%` |
| Expert 2 | `139.86 cp` | `+0.0 cp` | `13.75%` | `0.0%` |
| Expert 3 | `139.86 cp` | `+0.0 cp` | `13.75%` | `0.0%` |

### Expert Ablation: MOSAIC-MoE (Balanced Exploration)
| Ablated Expert | Ablated CPL | $\Delta$ CPL | Ablated Sound % | $\Delta$ Sound % |
| :---: | :---: | :---: | :---: | :---: |
| Expert 0 | `156.93 cp` | `+-20.31 cp` | `12.5%` | `-0.62%` |
| Expert 1 | `177.24 cp` | `+0.0 cp` | `13.12%` | `0.0%` |
| Expert 2 | `173.71 cp` | `+-3.53 cp` | `11.25%` | `-1.87%` |
| Expert 3 | `177.24 cp` | `+0.0 cp` | `13.12%` | `0.0%` |
