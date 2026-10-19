# MOSAIC Prime (EXP-030) — Preflight Baseline & Resource Audit

**Experiment ID:** EXP-MOSAIC-030  
**Date:** 2026-10-15  
**Auditor:** Antigravity Autonomous Research Assistant  
**Status:** Certified & Preregistered  

---

## 1. Cryptographic Checkpoint Verification

Both release representations of the frozen MOSAIC v1.0.0 candidate were verified byte-for-byte against published cryptographic manifests:

| Artifact | Location | Certified SHA-256 | Audit Status | Size (Bytes) |
|---|---|---|:---:|---:|
| **Release Candidate Checkpoint** | `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | **VERIFIED (100% Match)** | 7,788,901 |
| **Standalone TorchScript Model** | `dist/protected_staging/mosaic_v1_model.pt` | `ad4e52fb94758e4c7047f5f90c87eb23817f5ce6675711928945365c62676d96` | **VERIFIED (100% Match)** | 7,858,871 |
| **Release Engine Config** | `releases/mosaic-v1.0.0/config/mosaic_v1_config.json` | `1c272db1e6462443d8df91a109f53f28dce91ff99351832d2ee5ae41801566ef` | **VERIFIED (100% Match)** | 1,235 |

**Invariant Confirmation:** The certified v1.0.0 checkpoint and all historical experiment records (`exp024` through `exp029.1`) are preserved strictly read-only. All MOSAIC Prime implementations reside in separate isolated directories (`src/mosaic/prime/` and `experiments/exp030/`).

---

## 2. Host Environment & Compute Specifications

- **Operating System:** Windows 11 (AMD64)
- **CPU:** Intel Core i7-1255U (10 physical cores: 2 P-cores, 8 E-cores / 12 logical threads)
- **Memory (RAM):** 16.0 GB physical RAM (~9.2 GB available for inference and search)
- **Python Virtual Environment:** `D:\Projects\mosaic\.venv\Scripts\python.exe` (Python 3.13.5)
- **Core Libraries:** PyTorch `2.14.1+cpu` (CPU-first inference, CUDA disabled)
- **Chess Engine Libraries:** `python-chess 1.10.0`, `numpy 2.2.3`

---

## 3. Audit of Historical Findings (EXP-025 to EXP-029.1)

A rigorous synthesis of prior experimental records identifies the exact causal drivers of v1.0.0's limitations:

1. **EXP-025 (Candidate Generation Bottleneck):**
   - Established that moving from G0 to G1 (tactical forcing expansion) surged sound coverage from 55.67% to 79.67%.
   - Identified the *Selection Gap*: even with oracle candidate coverage (93.0%), final selection achieved only 32.00% under 0-ply leaf ranking.
2. **EXP-026 (Selection Intelligence & Minimax Collapse):**
   - Discovered that expanding naive minimax search to depth 2 with branch $k=3$ ($S_{4c}$) *statistically significantly degraded soundness* from 31.67% to 28.67% ($p = 0.0265$).
   - *Causal Explanation:* Minimax tree search acted as an error amplifier on raw, uncalibrated compact neural leaf values without a quiescence or tactical safety shield.
3. **EXP-027 (Tactical Contrastive Margin Learning):**
   - Candidate model C4_S3 delivered the lowest median centipawn loss in MOSAIC history (165.0 cp Sealed Test), but hit a representational plateau (34.67% top-1 sound move selection).
4. **EXP-028 (Release Verification):**
   - Officially released MOSAIC v1.0.0 under `CONDITIONAL GO (Claims Restricted)` due to a 30.67% mate-blunder rate caused by 0-ply material greedy traps overriding mate signals.
5. **EXP-029 (Hybrid Teacher Stress Test & Failure Attribution):**
   - Evaluated 120 positions against 5 teachers (Stockfish 19, Lc0, Maia 3, Otter, Dragon 3.3).
   - **The 83.6% Finding:** Exactly 51 out of 61 diagnostic failures were caused by `GENERATION_FAILURE` (the G1 $K=5$ hard cap pruned quiet retreats and king prophylactic moves). SoftMoE value ranking accounted for only 13.1% of failures.
   - **The 1-Ply SEE Mate Blindspot:** Direct mate-in-1 blunders occurred when greedy captures unpinned opponent mating lines (e.g., `15... Nxe4 16. Qxf7#`).
   - **Quiet Shuffling Pathology:** In closed positions, MOSAIC fell into cyclic 16-move rook shuffles (`Rg8 - Rh8 - Rg8 - Rh8`) due to zero repetition aversion.
6. **EXP-029.1 (UCI Integration & Playtest Enablement):**
   - Integrated with BanksiaGUI on Windows.
   - 40-ply interactive playtest match confirmed that the model plays quickly (~30 ms), but immediately exhibited the `3... Rg8` edge-rook policy bias on move 3.

---

## 4. Diagnosis of the Three User-Reported Playtest Problems

| User Playtest Observation | Underlying Technical Mechanism | Proven Architectural Solution for Prime |
|---|---|---|
| **1. Repetitive behavior** | Zero move-history awareness; policy priors favor edge rooks in closed positions; no penalty for 2-fold/3-fold repetition. | **History-Aware Tracker & Dynamic Oscillation Aversion:** Detect repeated piece cycles and apply contempt penalties to unproductive oscillations while preserving legitimate fortress defense. |
| **2. Unfair-feeling tactical mistakes** | 0-ply evaluation horizon; 1-ply SEE shield checks only the target square and misses departure-square unpins or king mate threats. | **Iterative-Deepening Alpha-Beta + Tactical Quiescence:** 1–10 second search budget evaluates opponent replies, check evasions, and forcing checks up to 6–8 plies deep. |
| **3. Inconsistent playing strength** | Hard $K=5$ candidate cap starves quiet defensive moves; value head is uncalibrated across sharp versus quiet positions. | **Adaptive Candidate Expansion & Calibrated Dynamic Compute:** Expand candidate pool (G5 ensemble, adaptive $K \ge 8$); allocate 5–10s on sharp positions and 1–2s on clear moves. |

---

## 5. Available Offline Teachers & Resources Inventory

| Engine / Teacher | Version / Details | Path / Location | Operational Status |
|---|---|---|:---:|
| **Stockfish 19 Universal** | Deep NNUE Minimax, Depth 10-12 | `runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe` | **VERIFIED** |
| **Stockfish 15.1** | Bundled with BanksiaGUI | `D:\Programs\BanksiaGUI\BanksiaGui-0.58-win64\bsg-engines\stockfish_15.1_x64_bmi2.exe` | **VERIFIED** |
| **Leela Chess Zero (Lc0)** | v0.32.1 CPU DNNL + Net 791556 (18.6 MB) | `runtime/engines/lc0_cpu/lc0.exe` | **VERIFIED** |
| **Maia 3** | 79M Parameter Human Transformer | `Assets/archive/maia3-79m.pt` | **VERIFIED** |
| **Otter Chess** | 15.3M ResNet-Attention Policy | `Assets/archive/step_995000.safetensors` | **VERIFIED** |
| **Komodo Dragon 3.3** | Commercial Hybrid NNUE | `runtime/engines/dragon_3.3/dragon-windows-x86-64.exe` | **VERIFIED** |
| **BanksiaGUI** | v0.58 64-bit Desktop GUI | `D:\Programs\BanksiaGUI\BanksiaGui-0.58-win64\BanksiaGUI.exe` | **VERIFIED** |
