# MOSAIC v1.0.0 Model Card

## Model Details
- **Model Name:** MOSAIC v1.0.0
- **Version:** 1.0.0
- **Architecture:** Soft Mixture of Experts (SoftMoE) with 16 Experts, Soft-Gating Routing, and Linear Value/Policy Heads
- **Parameters:** 1,939,078 (~1.94M)
- **Model File:** `model/MOSAIC-v1.0.0.pt`
- **File Size:** 7,788,901 bytes (7.43 MB)
- **SHA-256 Checksum:** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`
- **Training Pipeline:** Multi-Objective Contrastive Learning (T3: Smooth L1 Value Regression + Confidence-Weighted Contrastive Margin + Policy Cross-Entropy)
- **License:** Open Research / MIT Compatible (Built from CC0 Lichess puzzles & public games)

---

## Intended Use
- **Primary Domain:** Responsive, stylized chess play for human interaction on CPU hardware.
- **Hardware Targets:** Standard laptop/desktop CPU (single thread, 28 ms mean latency) and future edge devices (ESP32-S3).
- **Out of Scope:** High-stakes tournament play, engine rating maximization, or automated puzzle grading without deep search.

---

## Verified Benchmark Performance

| Benchmark | Total Positions | Sound Moves ($\le 25$ cp) | Median CPL | Mate Blunder Rate | Exact Best Move | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sealed Test** | 300 | 34.67% (104/300) | 165.0 cp | 30.67% (92/300) | 26.67% (80/300) | 28.5 ms |
| **Calibrated Historical** | 300 | 36.33% (109/300) | 485.5 cp | 30.00% (90/300) | 33.33% (100/300) | 28.4 ms |

---

## Critical Safety & Tactical Limitations
- **0-Ply Horizon Blindness:** In sharp tactical positions, additive material and SEE weights can cause the agent to prefer capturing a minor piece over preventing a forced mate. Mate-blunder rate is 30.67%.
- **Candidate Pool Constraint:** In 16.7% of positions, the candidate generator fails to propose any sound move.
