# MOSAIC Dataset Design & Data Provenance

## Multi-Layer Storage Paradigm

To guarantee that research hypotheses can be tested and revised without re-running expensive engine searches or LLM calls, MOSAIC partitions data into three distinct stages:

```text
data/
├── raw/
│   ├── pgn/                  # Original, unaltered PGN files
│   └── engine_outputs/       # Raw engine JSON outputs (exact UCI/MCTS logs)
├── interim/
│   ├── positions/            # Extracted board states with game context
│   └── annotations/          # Multi-engine combined records & disagreement
└── processed/
    └── training/             # Validated dataset records ready for ML models
```

### 1. Raw Layer
- **PGN Archives**: Unmodified chess games from GM events, correspondence archives, or historical matches.
- **Engine Outputs**: The exact raw responses emitted by Stockfish (info strings), Lc0 (WDL, Q-values), Maia (move probabilities), and Otter (time/history conditioned logits).

### 2. Interim Layer
- **Positions**: Board state snapshots containing FEN, ply count, halfmove clock, move history, and remaining clock times.
- **Annotations**: Combined multi-perspective records uniting individual engine results with objective disagreement metrics.

### 3. Processed Layer
- **Training Examples**: Completely validated records matching `data/schemas/annotation_schema.json` containing:
  - Game identification & ply
  - Full board state & move history
  - Specialist outputs
  - 10-dimensional LLM meta-evaluations
  - Immutable provenance metadata

---

## Provenance Specification

Every record in the processed dataset answers: *"Where did this label come from?"*

The `provenance` block must contain:
1. `source_game`: ID and filename of the originating PGN.
2. `dataset_version`: Version string of the active MOSAIC dataset release.
3. `engine_versions`: Specific version/commit/release of each specialist engine used.
4. `engine_settings`: Exact search parameters (depth, nodes, threads, hash, temperature).
5. `prompt_version`: Version of the prompt used to query the LLM meta-evaluator.
6. `permutation`: The specific permutation ordering if sequential analysis was applied.
7. `created_at`: ISO 8601 timestamp of record synthesis.
