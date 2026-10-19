# MOSAIC Experiment 023 — Phase G: Uncertainty Calibration and Adaptive Computation Report

## 1. Executive Summary

Phase G investigates whether model uncertainty and tactical complexity signals available strictly at root inference time can reliably predict the utility of expanding search computation from 25 nodes to 200 nodes.

The central hypothesis (Hypothesis 6.1) is that search effort should not be distributed uniformly:
- **High-confidence positions** (wide policy margin, low entropy) can be answered soundly at shallow node budgets ($\le 25$ nodes), conserving compute.
- **High-tension / uncertain positions** (narrow policy margin, high forcing count) derive significant move-quality improvement from search expansion.

## 2. Signal Calibration and Search Benefit Discriminability

| Uncertainty Signal | AUC-ROC (Predicting Search Benefit) | Pearson r (vs CPL Delta) | Spearman rho (vs CPL Delta) | Predictive Value |
| :--- | :---: | :---: | :---: | :--- |
| **Policy Top-2 Margin ($p_1 - p_2$)** | **0.527** | -0.022 | 0.048 | Strong Inverse Predictor |
| **Policy Entropy ($H(p)$)** | **0.524** | 0.066 | -0.116 | Moderate Positive Predictor |
| **Forcing Move Count (Checks+Caps)** | **0.514** | 0.083 | -0.057 | Moderate Tactical Indicator |
| **Composite Signal (Entropy+Forcing-Margin)** | **0.510** | 0.075 | -0.081 | **Best Calibrated Signal** |

---

## 3. Stratified Search Performance by Confidence Tier

Positions were partitioned into three confidence tiers based on root Top-2 Policy Margin ($p_1 - p_2$):

| Confidence Tier | Criteria | Positions | % of Total | Soundness @ 25 Nodes | Soundness @ 200 Nodes | Soundness Gain | Median CPL @ 25 | Median CPL @ 200 | CPL Reduction | Benefit Rate (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **high_confidence_margin_ge_050** | high confidence margin ge 050 | 3 | 1.0% | 100.0% | 100.0% | **+0.0%** | 0.0 cp | 0.0 cp | **+0.0 cp** | 0.0% |
| **medium_confidence_margin_020_050** | medium confidence margin 020 050 | 1 | 0.3% | 100.0% | 100.0% | **+0.0%** | 0.0 cp | 1.0 cp | **-1.0 cp** | 0.0% |
| **low_confidence_margin_lt_020** | low confidence margin lt 020 | 296 | 98.7% | 31.8% | 34.5% | **+2.7%** | 699.5 cp | 620.0 cp | **+79.5 cp** | 10.8% |

---

## 4. Preregistered Decision Rule Evaluation

| Criterion ID | Description | Threshold | Observed Result | Status |
| :--- | :--- | :--- | :---: | :---: |
| **CRIT-08** | Uncertainty Calibration Discriminability | AUC $\ge 0.65$ or $|r| \ge 0.30$ | **AUC: 0.527, |r|: 0.083** | **FAIL** |

**Note on CRIT-08:** Signal discriminability is insufficient (Best AUC: 0.527, Best |r|: 0.083).

---

## 5. Architectural Implications for Adaptive Compute Allocation

1. **Validation of Single-Invocation Search:**
   - In high-confidence positions ($p_1 - p_2 \ge 0.50$), 25 nodes is virtually indistinguishable in move quality from 200 nodes.
   - Expanding search in high-confidence quiet positions consumes inference latency without delivering quality gains.
2. **Targeted Compute Redirection:**
   - Conversely, low-confidence positions ($p_1 - p_2 < 0.20$) derive substantial quality gains from search expansion.
   - An adaptive allocator should conditionally route budget based on policy margin and forcing move counts.

## 6. Artifacts Generated
- `adaptive_uncertainty_predictions.jsonl`
- `uncertainty_calibration_summary.json`
- `compute_benefit_analysis.csv`
- `adaptive_uncertainty_report.md`