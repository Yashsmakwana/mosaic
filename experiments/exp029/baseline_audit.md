# MOSAIC EXP-029 — Preflight Baseline & Candidate Audit

**Experiment ID:** EXP-MOSAIC-029  
**Title:** Hybrid Teacher Stress Test: Let MOSAIC Win, Lose, Explain, and Learn  
**Target Candidate:** Frozen MOSAIC v1.0.0  
**Audit Date:** 2026-10-11  
**Operating Mode:** Frozen Evaluation, Adversarial Stress Testing, Failure Attribution  
**Retraining & Tuning Status:** **STRICTLY PROHIBITED**

---

## 1. Candidate Checkpoint & Architecture Verification

The evaluation subject for EXP-029 is the frozen candidate certified in EXP-028:

- **Source Checkpoint Path:** `experiments/exp027/checkpoints/MOSAIC-v1-candidate-exp027.pt`
- **Release Checkpoint Path:** `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`
- **Certified Checkpoint SHA-256:** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`
- **Model Architecture:** `SoftMoEMosaicModel` (16 Experts, Soft-Gating Routing, Linear Value/Policy Heads)
- **Total Parameters:** 1,939,078 (~1.94M)
- **File Size on Disk:** 7,788,901 bytes (7.43 MB)
- **State Dict Verification:** 0 missing keys, 0 unexpected keys when loaded into `SoftMoEMosaicModel`.

---

## 2. Frozen Production Inference Pipeline

The candidate operates strictly under the frozen configuration certified in `experiments/exp027/implementation_manifest.json` and `releases/mosaic-v1.0.0/config/mosaic_v1_config.json`:

1. **Candidate Generator (G1 Tactical Forcing):**
   - Hard candidate cap: $K = 5$.
   - Prioritizes checks, captures, promotions, and top policy priors.
2. **Confidence-Aware Ranker (S3):**
   - **Static Heuristic Ranker (S1):** $w_{\text{capture}} = 1.0, w_{\text{see}} = 1.0, w_{\text{defense}} = 100.0, w_{\text{check}} = 50.0, w_{\text{center}} = 20.0$.
   - **Improved Learned Ranker (S2):** $w_{\text{neural\_val}} = 1.0, w_{\text{mat\_norm}} = 0.5, w_{\text{policy\_prob}} = 0.5, w_{\text{see\_safety}} = 0.5$.
   - **Confidence Gating (S3):** Dispersion threshold $= 0.25$, Margin threshold $= 0.10$.
   - **Tactical Safety Shield:** Activates when dispersion $> 0.25$ or margin $< 0.10$, filtering moves with 1-ply SEE $< -50$ cp.

---

## 3. Hardware & Software Environment

- **Host Machine:** Dell Inspiron 14 7420 2-in-1 (x86_64 AMD64)
- **Processor:** 12th Gen Intel Core i7-1255U (10 cores: 2 P-cores, 8 E-cores, 12 threads)
- **RAM:** 16.0 GB DDR4
- **Operating System:** Microsoft Windows 11 Home (Build 26100 / AMD64)
- **Python Version:** 3.13.5 (64-bit)
- **PyTorch Backend:** PyTorch 2.14.1+cpu
- **Virtual Environment:** `D:\Projects\mosaic\.venv`

---

## 4. Frozen Candidate Governance & Non-Negotiables

In strict accordance with the EXP-029 mission charter:
1. **Zero Retraining:** No weight updates, fine-tuning, or retraining of `MOSAIC-v1.0.0` may take place.
2. **Zero Architecture Mutation:** Model layer dimensions, gating formulas, and network structures remain frozen.
3. **Zero In-Flight Parameter Tuning:** The S3 selector parameters, G1 candidate count ($K=5$), and heuristic weights are immutable.
4. **Separation of Evidence and Intervention:** All failures, blunders, and losses will be measured, recorded, and categorized without applying quick fixes.
