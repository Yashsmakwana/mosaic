# MOSAIC System Architecture

## Overview

MOSAIC (**M**ulti-Perspective **O**rchestration for **S**ynthetic **A**rtificial **I**ntelligence in **C**hess) is an experimental observatory designed to capture and synthesize diverse perspectives on chess positions.

```text
+-------------------------------------------------------------------------+
|                              DATA INGESTION                             |
|  PGN Archives (GM games, historic matches, tactical brilliancies)       |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                            POSITION SAMPLER                             |
|  Extracts positions, plies, moves, and clock/history context             |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
|                      SPECIALIST ENGINES OBSERVATORY                     |
|                                                                         |
|  [Stockfish]   Deep tactical calculation & alpha-beta evaluation        |
|  [Lc0]         Positional intuition, policy priors & MCTS WDL           |
|  [Maia]        Human move predictions across rating tiers               |
|  [Otter]       Time-aware, history-conditioned human behavioral model   |
+-------------------------------------------------------------------------+
                    |                                 |
                    v (Independent Mode)              v (Sequential Mode)
+---------------------------------------+   +-----------------------------+
|        Independent Aggregation        |   |   24 Permutations (4!)      |
|  All 4 engines evaluate raw position  |   |   Ordered chaining where    |
|  simultaneously; preserve divergence  |   |   model N receives models   |
+---------------------------------------+   |   1..(N-1) structured views |
                    |                       +-----------------------------+
                    +-------------------+-----------------+
                                        |
                                        v
+-------------------------------------------------------------------------+
|                           OBJECTIVE DISAGREEMENT                        |
|  Quantifies candidate move divergence, top-N Jaccard overlap, eval delta |
+-------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------+
|                            LLM META-EVALUATOR                           |
|  Gemini 3.8 Flash (High Thinking) or configured provider                 |
|  Evaluates 10 research dimensions (engagement, tension, novelty, etc.)  |
+-------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------+
|                           DATASET VALIDATION                            |
|  Validates against annotation_schema.json; enforces complete provenance  |
+-------------------------------------------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------+
|                           PROCESSED DATASET                             |
|  Versioned JSONL records ready for future MOSAIC model training         |
+-------------------------------------------------------------------------+
```

## Component Boundaries

1. **Board Layer (`mosaic.board`)**: Clean abstraction on `python-chess`. Responsible for parsing, board representation, legal move generation, and calculating objective, game-theoretic features (captures, checks, material count, branching factor).
2. **Engines Layer (`mosaic.engines`)**: Unified UCI and neural model adapters implementing the `ChessEngine` contract. Standardizes output into `EngineAnalysisResult` while preserving raw engine output.
3. **Analysis Layer (`mosaic.analysis`)**: Coordinates independent multi-engine runs, generates all 24 sequential permutations, and calculates disagreement metrics without score flattening.
4. **Meta-Evaluator Layer (`mosaic.meta`)**: Formulates structured prompts, manages communication with frontier LLM backends (or deterministic test mocks), and parses output into typed Pydantic models.
5. **Dataset Layer (`mosaic.dataset`)**: Manages the ingestion pipeline, intermediate storage, JSON Schema validation, and export to training archives.
6. **Utility Layer (`mosaic.utils`)**: Centralized hashing, structured logging, and configuration loading.
