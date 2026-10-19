# MOSAIC Repository & Evidence Audit

**Experiment ID:** EXP-023-FAILURE-ATTRIBUTION  
**Date:** 2026-10-10  
**Repository Anchor:** `D:\Projects\mosaic`  
**Knowledge Vault:** `D:\Projects\AGY_Knowledge_Vault`

---

## 1. System Architecture & Component Mapping

### A. Search & Decision System (`src/mosaic/search/`)
| Component File | Primary Class / Functions | Description & Role |
| :--- | :--- | :--- |
| `incremental_search.py` | `IncrementalSearchTree`, `SingleInvocationAdaptiveSearch`, `IncrementalAdaptiveSearch` | Persistent search tree preserving root candidates, Ply 1 expansions, Ply 2 minimax leaves, and quiescence results across expansions. Eliminates repeated tree traversals. |
| `profiler.py` | `SearchProfiler` | Microsecond-precision timing telemetry decomposing search latency across 8 components (neural forward, eval cache, move gen, board ops, candidate sort, quiescence, controller, search overhead). |
| `adaptive_search.py` | `AdaptiveTacticalSearch`, `AdaptiveSearchController` | Multi-tier adaptive search controller (25 -> 50 -> 100 -> 200 -> 400 nodes) driven by root entropy and tactical tension signals. |
| `scaling_search.py` | `BudgetController`, `ScalingTacticalSearch` | Deterministic node-budget and wall-clock budget ladder execution engine. |
| `tactical_search.py` | `TacticalBoundedSearch` | Bounded minimax beam search integrating forcing check/capture candidate expansion and tactical leaf evaluation. |
| `quiescence.py` | `QuiescenceSearch` | Depth-limited checks-and-captures tactical quiescence search with MVV-LVA move ordering, stand-pat beta cutoff, delta pruning, and repetition detection. |
| `transposition_table.py` | `TranspositionTable` | In-memory 64-bit Polyglot Zobrist hashing table storing EXACT, LOWERBOUND, and UPPERBOUND entries with depth eligibility. |
| `reranker.py` | `CandidateReranker` | Value-model candidate reranking over top-k policy priors. |
| `evaluator_leaf.py` | `BatchedNeuralLeafEvaluator` | Batched PyTorch neural forward evaluation over legal chess positions with side-to-move normalization. |

### B. Neural Models & Encoders (`src/mosaic/models/`)
| Component File | Classes | Architecture & Dimensions |
| :--- | :--- | :--- |
| `neural_model.py` | `SoftMoEMosaicModel`, `SparseMoEMosaicModel`, `DenseMosaicModel` | 1.94M parameter Mixture-of-Experts with 4 expert heads (Tactical, Positional, Endgame, Human) gated by softmax or top-k routing. |
| `board_encoder.py` | `BoardTensorEncoder` | 18-plane board representation (12 piece planes, active turn, 4 castling flags, en passant square) encoded in 0.027 ms on CPU. |
| `universal_vocabulary.py` | `UniversalMoveVocabulary` | 4,544-element universal move mapping covering 100% legal UCI moves and promotion types. |

### C. Engine Wrappers & Offline Evaluators (`src/mosaic/engines/`)
| Engine | Wrapper File | Binary Path | Usage Constraint |
| :--- | :--- | :--- | :--- |
| **Stockfish 19 Universal** | `stockfish.py` | `runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe` | Strictly offline reference grading, candidate generation oracle, and depth stability testing. Zero inference consultation. |
| **Komodo Dragon 3.3** | `dragon.py` | `runtime/engines/dragon/dragon-3.3-64bit-avx2.exe` | Offline specialist evaluation (Exp 009a). |

---

## 2. Model Checkpoints Inventory

| Checkpoint Name | File Path | File Size | Originating Experiment | Architectural Variant |
| :--- | :--- | :---: | :---: | :--- |
| `moe_tactical_value_only.pt` | `data/processed/experiments/018_transposition_tactical/checkpoints/` | 7.79 MB | Exp 018 | SoftMoE with value head trained on 2,202 tactical positions. **Frozen best reference model.** |
| `dense_primary.pt` | `data/processed/experiments/011_dense_vs_moe/checkpoints/` | 6.20 MB | Exp 011 | Dense primary network trained on Stockfish distillation. |
| `dense_multiteacher.pt` | `data/processed/experiments/011_dense_vs_moe/checkpoints/` | 6.20 MB | Exp 011 | Dense multi-teacher network trained on 5 heterogeneous engines. |
| `moe_balanced.pt` | `data/processed/experiments/012_compositional_generalization/checkpoints/` | 7.79 MB | Exp 012 | SoftMoE with exploration noise to eliminate dead experts. |

---

## 3. Benchmark Datasets Inventory

| Benchmark Name | File Path | Count ($N$) | Content Description |
| :--- | :--- | :---: | :--- |
| **Independent Compositional Benchmark** | `data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl` | 300 | 140 multi-motif combinations, 40 quiet tactical moves, 40 sharp forcing lines, 40 sacrifice refutations, 40 counterfactual positions (20 pairs). Zero overlap with historical data. |
| **Historical Compositional Benchmark** | `data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl` | 160 | Track A Familiar (40), Track B Novel (40), Track C Compositional (40), Track D Counterfactual (40). |
| **Multi-Source Curated Dataset** | `data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl` | 145,631 | 105,226 Human Standard, 22,717 Elite Master, 13,824 Tactical Puzzles, 3,864 Opening Theoretical. |
| **Dragon Dry-Run Sample** | `data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl` | 300 | Stratified sample across 4 sources, 4 game phases, and 9 pawn archetypes. |
| **Tactical Distillation Dataset** | `data/processed/experiments/018_transposition_tactical/distillation_dataset.jsonl` | 2,202 | Group-disjoint tactical positions (500 sacrifices, 501 combinations, 401 quiet moves, 400 forcing lines, 400 forks/pins). |
| **Offline Evaluation Cache** | `data/processed/experiments/022_incremental_search/offline_eval_cache.json` | 1,307 keys | Precomputed Stockfish depth 12 evaluations with configuration-aware hash keys. |

---

## 4. Hardware & Runtime Environment Verification

- **Operating System:** Windows 11 Home (Build 22631 / 24H2 compatible)
- **Host CPU:** Intel Core i7-1255U (2 Performance cores, 8 Efficient cores, 12 logical threads, base 1.7 GHz, turbo up to 4.7 GHz)
- **Host RAM:** 16.0 GB DDR4
- **Python Runtime:** Python 3.13.5 64-bit inside virtual environment `D:\Projects\mosaic\.venv`
- **Core Libraries:**
  - PyTorch 2.14.1+cpu (configured with `torch.set_num_threads(4)`)
  - python-chess 1.11.2 (native bitboard representation)
  - NumPy 2.2.3
- **Inference Invariant:** 100% standalone CPU execution. Zero chess engine processes, zero external IPC, zero cache lookups during search. Stockfish is restricted strictly to offline reference analysis and diagnostic oracle evaluation.
