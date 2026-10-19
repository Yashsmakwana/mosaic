# MOSAIC Prime (EXP-030) — Preregistered Acceptance Gates

**Experiment ID:** EXP-MOSAIC-030  
**Release Target:** MOSAIC Prime v1.0.0  
**Date:** 2026-10-15  
**Evaluation Standard:** Strict Empirical Verification (Missing Evidence = `NOT VERIFIED`)  

---

## Preregistered Acceptance Gate Specifications

| Gate ID | Dimension | Mandatory Verification Standard & Metric Target | Baseline (Frozen v1.0.0) | Target (MOSAIC Prime) |
|---|---|---|:---:|:---:|
| **Gate A** | **Baseline Integrity** | Checkpoint SHA-256 matches certified manifest exactly; 0 byte modifications to v1 release files or historical records (`exp024` to `exp029.1`). | `77f534ce...` verified | Exact Match Preserved |
| **Gate B** | **Correct Chess Behavior** | 100.0% legal move selection across all benchmark positions; correct terminal handling (stalemate/checkmate emits `bestmove (none)`); full FIDE rules support. | 100.0% Legal | **100.0% Legal (0 violations)** |
| **Gate C** | **Search Correctness** | Alpha-beta search exhibits strictly monotonically non-decreasing search depth across completed iterations; correct Negamax score perspective; transposition table probe/store validated; mate-distance scoring functional; immediate cancellation on `stop`. | None (0-ply leaf) | **Alpha-Beta + TT + Mate-distance Verified** |
| **Gate D** | **Tactical Reliability** | Mate-blunder rate on tactical stress suite ($N=120$) drops below 10.0%; severe blunder rate ($\text{CPL} > 300\text{ cp}$) drops below 15.0%. | 30.67% Mate Blunders | **$< 10.0\%$ Mate Blunders ($< 15.0\%$ Severe)** |
| **Gate E** | **Playing Quality** | Top-1 sound-move selection rate on benchmark positions rises from ~34.7% (Sealed) / 49.2% (Stress) to $\ge 60.0\%$; median centipawn loss maintains $\le 25.0\text{ cp}$. | 34.67% / 49.17% | **$\ge 60.0\%$ Sound Moves ($\le 25\text{ cp}$ CPL)** |
| **Gate F** | **Time Budget Compliance** | Actual per-move computation for non-terminal positions strictly respects minimum 1,000 ms and maximum 10,000 ms policy; deadline overrun rate $\le 2.0\%$; graceful exit on `stop`. | 24.92 ms (instant) | **$1,000\text{ ms} \le t \le 10,000\text{ ms}$ ($\le 2\%$ overruns)** |
| **Gate G** | **Behavioral Improvement** | Repetition frequency in quiet positions: 0 cyclic piece oscillations $\ge 4$ plies; history awareness penalizes unproductive shuffles while respecting fortress defense. | 16-ply rook shuffle (`G04`) | **0 Cyclic Oscillations $\ge 4$ plies** |
| **Gate H** | **Human Experience & Diversity** | Controlled behavioral diversity produces alternative sound moves ($\le 30\text{ cp}$ loss from top) without blundering; human playtest match records completed game with 0 unprovoked blunders. | Unnatural `3... Rg8` | **Purposeful, Non-repetitive Play** |
| **Gate I** | **Resource Footprint** | Standalone CPU-first execution on Windows laptop; zero external engine calls during inference; peak process memory RSS $\le 500\text{ MB}$. | 267 MB RSS | **$\le 500\text{ MB}$ RSS (100% CPU Standalone)** |
| **Gate J** | **Reproducibility** | Full automated reproduction suite; deterministic random seeds; structured test result JSON and runtime report committed to repository. | Fully Reproducible | **100% Bit-for-bit Automated Reproduction** |

---

## Evaluation Protocol & Failure Rules

1. Any gate failing its numeric threshold will be classified as `FAIL` or `RESTRICTED`.
2. No gate may be waived or marked `PASS` without direct assertion logs from executed scripts.
3. If deeper search degrades playing quality due to neural value noise, the failure must be explicitly diagnosed rather than hidden behind depth limits.
