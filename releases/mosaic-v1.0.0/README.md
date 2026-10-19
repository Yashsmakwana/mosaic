# MOSAIC v1.0.0 — Multi-Perspective Chess Intelligence

MOSAIC v1.0.0 is an ultra-lightweight, 1.94M-parameter SoftMoE chess intelligence designed for human-interactive play and low-resource environments.

## Quickstart

```python
import chess
from releases.mosaic_v1_0_0.src.mosaic_v1_engine import MosaicEngine

# 1. Initialize engine
engine = MosaicEngine.load_default()

# 2. Select move from position
board = chess.Board()
result = engine.select_move(board)

print(f"Move: {result['move_uci']} ({result['san']}) in {result['latency_ms']} ms")
```

## Key Properties
- **Inference Latency:** 28.5 ms mean on laptop CPU.
- **Model Footprint:** 7.4 MB on disk, ~71 MB net RAM.
- **Median Loss:** 165.0 centipawns on sealed benchmark.
- **Legal Guarantee:** 100% legal moves.

## Status & Disclaimers
This release is certified under **CONDITIONAL GO (Claims Restricted)**. It is an expressive style-conditioned candidate ranker, not a tactical engine. See `model/model_card.md` for known limitations.
