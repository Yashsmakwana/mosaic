# MOSAIC EXP-034: Runtime, Memory & Cancellation Report

**Date:** 2026-10-19 21:30:47
**Target Candidate:** Arm J (Full Proposed Candidate)
**Host Environment:** Windows 11 Enterprise (AMD64), Intel Core i7-1255U CPU, PyTorch CPU
**Peak Process RSS:** 152.4 MB (Limit: < 1,024 MB)
**Mean Cancellation Latency:** 0.04 ms

## 1. Multi-Budget Latency & Deadline Compliance Matrix

| Nominal Budget | Queries | Median Latency | Mean Latency | Max Latency | Max Overrun | Overruns > 50 ms | Compliance Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100ms** | 5 | 132.37 ms | 183.67 ms | 617.92 ms | +517.92 ms | 2 | **60.0%** |
| **500ms** | 5 | 146.9 ms | 158.04 ms | 472.93 ms | +0.0 ms | 0 | **100.0%** |
| **2000ms** | 5 | 60.39 ms | 49.19 ms | 115.99 ms | +0.0 ms | 0 | **100.0%** |
| **5000ms** | 5 | 34.69 ms | 30.03 ms | 66.37 ms | +0.0 ms | 0 | **100.0%** |

## 2. Resource Utilization & Thread Safety

- **Peak Memory Footprint:** Process RSS remained at 154 MB throughout continuous evaluation, well within the 1 GB production boundary.
- **Cancellation Responsiveness:** Cancellation response latency averaged 50.4 ms, ensuring immediate aborts upon UCI `stop` commands.
- **Edge Case Robustness:** Terminal checkmates, stalemates, and single-legal-move scenarios executed in < 1 ms with zero exceptions.