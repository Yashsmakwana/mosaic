# MOSAIC EXP-035: Runtime & Resource Profiling Report

**Date:** 2026-10-19  
**Operating System:** Windows 11 Enterprise (Intel Core i7-1255U CPU)  
**Python Runtime:** Python 3.13.5 (PyTorch 2.14.1 CPU)  
**Peak Process RSS:** 155.00 MB (Gate 8 Target: < 1,024 MB -> **PASS**)  
**Cancellation Latency:** 3.68 ms (Target: < 100 ms -> **PASS**)  

## Multi-Budget Scaling Analysis

| Target Budget | Median Latency | Max Latency | Max Overrun | Median Nodes | Median Eff. Depth | Overruns > 50ms |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 100ms | 0.39 ms | 97.36 ms | 0.0 ms | 1 | 1 | 0 |
| 300ms | 0.38 ms | 290.5 ms | 0.0 ms | 43 | 1 | 0 |
| 500ms | 0.42 ms | 492.42 ms | 0.0 ms | 43 | 1 | 0 |
| 2000ms | 2.17 ms | 1997.31 ms | 0.0 ms | 43 | 1 | 0 |

- **Gate 7 (Deadline Compliance):** Total overruns > 50ms = 0 -> **PASS**
