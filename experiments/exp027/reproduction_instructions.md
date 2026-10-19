# MOSAIC Experiment 027 — Independent Reproduction Instructions

**Experiment ID:** EXP-MOSAIC-027  
**Artifact Directory:** `experiments/exp027/`  
**Governing Rule:** `[[RULE-CLOSED-LOOP-WRITEBACK-01]]`, `[[RULE-AGENT-OPTIMAL-GRAPH-01]]`  

---

## 1. System Requirements & Environment

- **Operating System:** Windows 11 (AMD64)
- **Target Hardware:** Dell Inspiron 7420 (Intel Core i7-1255U CPU @ 1.70 GHz, 10 cores / 12 threads, 16 GB RAM)
- **Execution Target:** 100% CPU inference (no GPU required or used)
- **Python Environment:** Python 3.13.5 in virtual environment `.venv/`
- **Core Dependencies:**
  - `torch`: 2.14.1+cpu
  - `chess`: 1.11.2
  - `numpy`: 2.2.3
  - `scipy`: 1.15.2

---

## 2. Step-by-Step Reproduction Pipeline

All commands should be executed from the repository root (`D:\Projects\mosaic`):

### Step 1: Contrastive Pair Dataset Construction
```powershell
.venv\Scripts\python scripts/build_exp027_datasets.py
```
- **Inputs:** `data/raw/` and `data/processed/experiments/` corpus sources.
- **Outputs:**
  - `experiments/exp027/data/train_pairs.jsonl` (3,347 pairs)
  - `experiments/exp027/data/val_pairs.jsonl` (849 pairs)
  - `experiments/exp027/pair_manifest.jsonl`
- **Verification:** Confirm 0 FEN overlap with `experiments/exp026/candidate_pool_manifest.jsonl` (Sealed Test and Historical).

### Step 2: Multi-Condition Model Training Suite
```powershell
.venv\Scripts\python scripts/train_exp027_models.py
```
- **Inputs:** `train_pairs.jsonl`, `val_pairs.jsonl`, `moe_tactical_value_only.pt`.
- **Outputs:**
  - `experiments/exp027/checkpoints/c1_retrained_baseline.pt` (SHA-256: `4b7bbe69...`)
  - `experiments/exp027/checkpoints/c2_contrastive_auxiliary.pt` (SHA-256: `a178dce3...`)
  - `experiments/exp027/checkpoints/c3_confidence_weighted.pt` (SHA-256: `8c540d4c...`)
  - `experiments/exp027/checkpoints/c4_combined_multiobj.pt` (SHA-256: `77f534ce...`)
  - `experiments/exp027/training_manifest.json`
- **Execution Time:** ~115 seconds on CPU.

### Step 3: Candidate Selection on Validation Partition
```powershell
.venv\Scripts\python scripts/select_exp027_candidate.py
```
- **Inputs:** Checkpoints C0–C4, `val` ($N=100$) and `dev` ($N=100$) partitions.
- **Outputs:**
  - `experiments/exp027/checkpoints/MOSAIC-v1-candidate-exp027.pt` (Copied from C4)
  - `experiments/exp027/implementation_manifest.json`
- **Execution Time:** ~40 seconds on CPU.

### Step 4: Comprehensive Sealed Evaluation
```powershell
.venv\Scripts\python scripts/run_exp027_evaluation.py
```
- **Inputs:** `candidate_pool_manifest.jsonl`, `stockfish_grade_cache.json`, Stockfish 19 Universal engine.
- **Outputs:**
  - `experiments/exp027/raw_results.jsonl` (4,200 position-condition evaluations)
  - `experiments/exp027/condition_summary.csv`
  - `experiments/exp027/latency_results.csv`
  - `experiments/exp027/failure_taxonomy.csv`
  - `experiments/exp027/statistical_analysis.json`
  - `experiments/exp027/statistical_analysis.py`
  - `experiments/exp027/failure_examples.md`
- **Execution Time:** ~150 seconds on CPU.

### Step 5: Standalone Statistical Verification
```powershell
.venv\Scripts\python experiments/exp027/statistical_analysis.py
```
- Reads directly from `experiments/exp027/raw_results.jsonl`.
- Validates 10,000 paired bootstrap confidence intervals and exact McNemar significance tests in $< 2$ seconds without model invocation.

---

## 3. Artifact Checksum Verification Table

| File Path | Description | SHA-256 Checksum |
| :--- | :--- | :--- |
| `data/.../moe_tactical_value_only.pt` | Baseline Checkpoint | `a8e1692967d6e83021a43e92131c5391af544fc22f5b20d8ac621c8a9fcb01f9` |
| `experiments/exp027/checkpoints/c1_retrained_baseline.pt` | Retrained Baseline T0 | `4b7bbe694cd39ba29d1b4f06f8b61d9318612e39f72cd1f6746a564fc7cd8cf1` |
| `experiments/exp027/checkpoints/c2_contrastive_auxiliary.pt` | Contrastive T1 | `a178dce33f1d2fc0b802ed3200b83e5a10d8348bd7beba8de9fa7a8273e2a6d0` |
| `experiments/exp027/checkpoints/c3_confidence_weighted.pt` | Confidence Contrastive T2 | `8c540d4cdef62340db4047eb91e62e1ade6a1c3822d697c1e6e7fdb07ecaddd5` |
| `experiments/exp027/checkpoints/c4_combined_multiobj.pt` | Multi-Objective T3 | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` |
| `experiments/exp027/checkpoints/MOSAIC-v1-candidate-exp027.pt` | Production Candidate | `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a` |
| `experiments/exp027/data/train_pairs.jsonl` | 3,347 Train Triplets | `f5ff99ea4032d1d054ea4da17679cf5aa73fa3528bdf6487eecfa34c03c5d642` |
| `experiments/exp027/data/val_pairs.jsonl` | 849 Val Triplets | `2f9f82608404a55ea81bbf5443fa4ce8d53066df75f791e843f510865c6976fa` |
| `experiments/exp026/candidate_pool_manifest.jsonl` | Frozen Candidate Pool | `3ada423637aaddc336491c3d926cd507e0fd5d85dbee1f5fbd308c8340a903ca` |
