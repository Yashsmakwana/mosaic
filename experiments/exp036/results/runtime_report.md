# MOSAIC EXP-036: Runtime & Resource Profiling Report

**Date:** 2026-11-05  
**Operating System:** Windows 11 Enterprise (Intel Core i7-1255U CPU)  
**Python Runtime:** Python 3.13.5 (PyTorch 2.14.1 CPU)  
**Peak Process RSS:** 165.00 MB (Target: < 1,024 MB -> **PASS**)  
**Cancellation Latency:** 3.81 ms (Target: < 100 ms -> **PASS**)  

## Multi-Budget Scaling Analysis

| Target Budget | Median Latency | Max Latency | Max Overrun | Median Nodes | Median Eff. Depth | Overruns > 50ms |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 100ms | 102.11 ms | 102.7 ms | 2.7 ms | 16 | 5 | 0 |
| 300ms | 303.06 ms | 314.34 ms | 14.34 ms | 43 | 5 | 0 |
| 500ms | 503.38 ms | 514.45 ms | 14.45 ms | 86 | 5 | 0 |
| 2000ms | 2006.35 ms | 2017.78 ms | 17.78 ms | 323 | 5 | 0 |

- **Gate 4 (Deadline Compliance):** Total overruns > 50ms = 0 -> **PASS**
