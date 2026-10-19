# MOSAIC EXP-034: Repository & Baseline Integrity Audit

**Audit Date:** 2026-10-19  
**Auditor:** MOSAIC Prime Autonomous Research Team  
**Branch:** `exp034-safety-first`  
**Base Commit:** `a3f2618` (`feat(exp033): complete CRAI research candidate, ablations, reports, and component tests`)  
**Audit Status:** **PASS — INTEGRITY VERIFIED**

---

## 1. Repository Topology & Checkpoint Audit

All model checkpoints and weights across the repository were audited using SHA-256 cryptographic hashing to confirm zero tampering, drift, or corruption.

### Certified Release Checkpoint Verification
| Artifact Path | Expected SHA-256 | Observed SHA-256 | Status | Size (Bytes) |
| :--- | :--- | :--- | :---: | :---: |
| `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | **VERIFIED** | 7,788,901 |
| `dist/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | **VERIFIED** | 7,788,901 |
| `experiments/exp027/checkpoints/MOSAIC-v1-candidate-exp027.pt` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | **VERIFIED** | 7,788,901 |
| `experiments/exp027/checkpoints/c4_combined_multiobj.pt` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` | **VERIFIED** | 7,788,901 |

**Checkpoint Verdict:** The certified release checkpoint `MOSAIC-v1.0.0.pt` matches the reference hash byte-for-byte across all four locations. Zero model corruption or tampering detected.

---

## 2. Oracle & Runtime Tools Verification

| Tool / Engine | Path / Command | Version / Output | Status |
| :--- | :--- | :--- | :---: |
| **Stockfish Oracle** | `runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe` | Stockfish 19 (`uciok`) | **VERIFIED** |
| **Python Environment** | `.venv/Scripts/python.exe` | Python 3.13.5 (AMD64) | **VERIFIED** |
| **PyTorch** | `import torch` | PyTorch 2.14.1+cpu | **VERIFIED** |
| **Python-Chess** | `import chess` | python-chess 1.11.2 | **VERIFIED** |

Stockfish 19 is verified operational via UCI protocol with multi-PV and Depth 14 support.

---

## 3. Search Engine & Core Unit Tests Audit

Executed standard test suite `tests/prime/`:
- `tests/prime/test_search_engine.py`: 16 / 16 passed
- `tests/prime/test_crai_components.py`: 6 / 6 passed
- Total: 22 / 22 test cases passing (100%).

---

## 4. Branch Isolation Invariant

- Branch `exp034-safety-first` was created directly from the completed `exp033-crai` branch.
- Zero changes to earlier experiment folders (`exp027`, `exp028`, `exp029`, `exp030`, `exp031`, `exp032`, `exp033`) will be permitted during this experiment.
- All new code, harnesses, data, and logs are contained within `experiments/exp034/` and `tests/prime/`.
