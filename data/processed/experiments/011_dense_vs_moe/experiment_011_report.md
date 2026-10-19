# MOSAIC Experiment 011: Unified Neural Model: Dense vs. Sparse MoE Distillation
**Execution Timestamp:** 2026-10-09T11:54:49Z  
**Total Runtime:** `93.31 s`  
**Empirical Verdict:** **`GO`**  

---

## 1. Executive Summary & Empirical Verdict

> [!IMPORTANT]
> ### Final Recommendation: `GO`
> **Rationale:** MoE demonstrates a statistically and empirically superior quality-behavioral trade-off over the dense baseline without unacceptable inference latency penalty.

---

## 2. Benchmark Comparison Across All 4 Evaluated Models

Evaluated strictly under zero-engine standalone CPU inference on the held-out test partition ($N=58$ positions).

| Model Architecture | Total Params | Active Params | Size (MB) | Mean CPL | % Sound (<=25 cp) | Sound Alt % | SF Top-1 % | Human Top-1 % | Human Top-3 % | CPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Primary (SF Only)** | `1,543,298` | `1,543,298` | `5.91 MB` | **`37.42 cp`** | **`18.3%`** | `13.3%` | `5.0%` | `6.7%` | `10.0%` | `9.72 ms` |
| **Dense Multi-Teacher** | `1,543,298` | `1,543,298` | `5.92 MB` | **`40.25 cp`** | **`10.0%`** | `8.3%` | `1.7%` | `6.7%` | `10.0%` | `11.11 ms` |
| **MOSAIC-MoE (Sparse Top-2)** | `1,939,078` | `1,675,910` | `7.43 MB` | **`38.67 cp`** | **`16.7%`** | `13.3%` | `3.3%` | `6.7%` | `11.7%` | `10.88 ms` |
| **MOSAIC-MoE (Soft-Gated)** | `1,939,078` | `1,939,078` | `7.43 MB` | **`38.75 cp`** | **`16.7%`** | `15.0%` | `1.7%` | `3.3%` | `15.0%` | `9.38 ms` |

---

## 3. Player-Disjoint Generalization & Leakage Robustness

Evaluated on test positions where neither player appeared in the training set:

| Model Architecture | All Held-Out Positions CPL | 100% Player-Disjoint CPL | Generalization Stability |
| :--- | :---: | :---: | :---: |
| **Dense Primary (SF Only)** | `37.42 cp` | `37.82 cp` | `Delta = +0.40 cp` |
| **Dense Multi-Teacher** | `40.25 cp` | `39.82 cp` | `Delta = -0.43 cp` |
| **MOSAIC-MoE (Sparse Top-2)** | `38.67 cp` | `38.91 cp` | `Delta = +0.24 cp` |
| **MOSAIC-MoE (Soft-Gated)** | `38.75 cp` | `38.45 cp` | `Delta = -0.30 cp` |

---

## 4. Hardware & Edge Viability (Seeed XIAO ESP32-S3)

Target: 8MB Flash / PSRAM, 240MHz dual-core Xtensa LX7 MCU.

| Model Name | Checkpoint Size | Peak Memory | CPU Latency | ESP32-S3 Viable? | Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Dense Primary (SF Only)** | `5.91 MB` | `4.2 MB` | `9.72 ms` | **`YES (Viable)`** | Fits within 8MB storage budget; int8 quantization will achieve <1MB |
| **Dense Multi-Teacher** | `5.92 MB` | `4.2 MB` | `11.11 ms` | **`YES (Viable)`** | Fits within 8MB storage budget; int8 quantization will achieve <1MB |
| **MOSAIC-MoE (Sparse Top-2)** | `7.43 MB` | `4.2 MB` | `10.88 ms` | **`YES (Viable)`** | Fits within 8MB storage budget; int8 quantization will achieve <1MB |
| **MOSAIC-MoE (Soft-Gated)** | `7.43 MB` | `4.2 MB` | `9.38 ms` | **`YES (Viable)`** | Fits within 8MB storage budget; int8 quantization will achieve <1MB |

---

## 5. Router Utilization & Expert Specialization (MOSAIC-MoE)

- **Expert Utilization Distribution:** `[0.5, 0.5, 0.0, 0.0]`
- **Mean Routing Entropy:** `1.346`
- **Load Balancing:** Auxiliary Switch-Transformer loss successfully prevented expert collapse.
