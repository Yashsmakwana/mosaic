# MOSAIC: Multi-Perspective Chess Intelligence

MOSAIC is an experimental chess-AI research project with an objective that departs from conventional engines: investigating whether an AI can produce **engaging, meaningful, unpredictable-but-coherent chess games** rather than optimizing exclusively for winning.

```text
GM / high-quality chess games
        ↓
multiple chess specialists
        ├── Stockfish (Tactical precision & deep alpha-beta search)
        ├── Lc0 (Positional intuition & Monte Carlo Tree Search)
        ├── Maia (Human-like move prediction across rating tiers)
        └── Otter (Time-aware, history-conditioned human behavioral model)
        ↓
multi-perspective annotations
        ↓
LLM meta-evaluator (Gemini 3.8 Flash / configurable)
        ↓
MOSAIC flagship model (future phase)
        ↓
knowledge distillation (future phase)
        ↓
MOSAIC-Edge (XIAO ESP32-S3) (future phase)
```

> **Current Phase: Research Infrastructure Observatory**
> This repository houses the reproducible research platform for generating, analyzing, and studying the multi-perspective dataset required to train future models.

---

## Key Research Principles

1. **Hypothesis-Neutral Storage**: We do *not* prematurely define interestingness (e.g. high branching factor, rare moves, or high Stockfish disagreement). Raw evidence is preserved so that these hypotheses can be empirically tested.
2. **Raw vs Derived Separation**: Raw engine outputs, derived board features, and LLM meta-evaluations are strictly partitioned. Raw data is immutable.
3. **Disagreement Preservation**: Disagreement between diverse chess specialists is treated as core signal rather than noise to be averaged out.
4. **4! Permutation Experimentation**: Full support for both independent multi-engine analysis and sequential meta-analysis permutations ($4! = 24$ permutations) where downstream specialists receive upstream structured analyses.
5. **Rigorous Data Provenance**: Every annotation traces its source game, position, move, engine configurations, prompt version, LLM model version, permutation, and timestamp.

---

## Directory Architecture

```text
mosaic/
├── configs/               # Declarative experiment, engine, dataset, and meta-evaluator YAMLs
├── data/
│   ├── raw/               # Unmodified PGNs and raw engine outputs
│   ├── interim/           # Extracted positions and intermediate annotations
│   ├── processed/         # Validated training datasets
│   └── schemas/           # Strict JSON schemas (annotation_schema.json)
├── engines/               # Local engine binaries, weights, and model files
├── src/mosaic/            # Core library (board, engines, analysis, meta, dataset, utils)
├── scripts/               # Standalone pipeline stage scripts
├── tests/                 # Comprehensive test suite (pytest)
├── experiments/           # Versioned, isolated experiment directories
├── notebooks/             # Exploratory research notebooks
└── docs/                  # Architectural records, research questions, decision log
```

---

## Quickstart

### 1. Installation

Requires Python 3.12+.

```bash
# Clone the repository
git clone https://github.com/mosaic-chess/mosaic.git
cd mosaic

# Set up virtual environment and install dependencies
uv venv
source .venv/bin/activate  # Or on Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

### 2. Environment Verification

```bash
mosaic env-check
# Or: python scripts/check_environment.py
```

### 3. End-to-End Pipeline Smoke Test

Run the full pipeline on a minimal 3-position sample:

```bash
mosaic experiment run 000_bootstrap
```

---

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Research Questions](docs/research_questions.md)
- [Dataset Design & Schema](docs/dataset_design.md)
- [Research Decisions Log](docs/decisions.md)
