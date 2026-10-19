# MOSAIC EXP-028 — Production Runtime & Resource Profile

## 1. Executive Summary

- **SLA Target:** < 100.0 ms mean latency on CPU.
- **Observed Mean Latency:** **28.67 ms** (**PASS** — 3.5x faster than threshold).
- **Observed Median (P50) Latency:** **28.61 ms**.
- **95th Percentile (P95) Latency:** **50.30 ms**.
- **Throughput:** **34.5 positions/second** on standard laptop CPU.
- **Memory Footprint:** Peak RSS of **267.1 MB** (only +71.5 MB net increase over clean Python runtime).
- **Model Checkpoint Footprint:** **7.43 MB** (1,939,078 parameters).

---

## 2. Hardware & Test Environment

| Attribute | Specification |
| :--- | :--- |
| **Operating System** | Windows 11 |
| **CPU Architecture** | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel |
| **Python Runtime** | Python 3.13.5 (64-bit) |
| **Deep Learning Framework** | PyTorch 2.14.1+cpu (CPU backend) |

---

## 3. Latency Distribution & Benchmarks ($N = 300$ Positions)

All statistics gathered under the frozen Confidence-Aware Ranker S3 pipeline evaluating 5 candidate moves per position:

| Metric | Measured Value | Production Target / Bound | Status |
| :--- | :---: | :---: | :---: |
| **Checkpoint Load Time** | 0.026 s | < 5.0 s | **PASS** |
| **Cold-Start 1st Move** | 18.90 ms | < 250.0 ms | **PASS** |
| **Minimum Latency** | 8.36 ms | — | **PASS** |
| **Median (P50) Latency** | 28.61 ms | < 75.0 ms | **PASS** |
| **Mean Latency** | **28.67 ms** | **< 100.0 ms** | **PASS** |
| **90th Percentile (P90)** | 47.19 ms | < 120.0 ms | **PASS** |
| **95th Percentile (P95)** | 50.30 ms | < 150.0 ms | **PASS** |
| **99th Percentile (P99)** | 55.29 ms | < 200.0 ms | **PASS** |
| **Maximum Latency** | 59.94 ms | < 500.0 ms | **PASS** |
| **Inference Throughput** | **34.5 pos/sec** | > 10.0 pos/sec | **PASS** |

---

## 4. Memory Footprint & Resource Consumption

| Measurement | Size (MB) | Notes |
| :--- | :---: | :--- |
| **Baseline Process Memory** | 195.6 MB | Python interpreter + PyTorch imports |
| **Post-Load Resident Memory** | 213.9 MB | Model weights loaded into CPU tensors |
| **Peak Resident Set Size (RSS)** | 267.1 MB | Full batch inference and feature encoding |
| **Net Engine RAM Footprint** | **71.5 MB** | Lightweight laptop CPU budget |
| **Model File on Disk** | **7.43 MB** | Compact deployment package |
| **Total Parameters** | **1,939,078** | ~1.94M parameters (SoftMoE 16 experts) |

---

## 5. Deployment Suitability Conclusion

The MOSAIC v1.0.0 candidate satisfies all resource and latency requirements for laptop CPU deployment:
1. Mean inference latency of ~28.7 ms delivers responsive human-interactive gameplay (well within 100 ms).
2. Peak RAM consumption of ~267.1 MB enables deployment alongside any desktop GUI or web service.
3. Disk footprint of 7.4 MB ensures minimal distribution overhead.
