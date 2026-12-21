# MOSAIC: Multi-Perspective Chess Intelligence

MOSAIC is an experimental chess-AI research repository exploring whether a lightweight AI can produce **engaging, meaningful, sound chess** by combining multi-perspective chess specialists (Stockfish, Lc0, Maia, Otter, Komodo Dragon), neural distillation, bounded adaptive search, and adversarial verification.

```text
High-quality & human chess datasets
        ↓
multi-perspective chess specialists
        ├── Stockfish (tactical precision & alpha-beta search)
        ├── Lc0 (positional intuition & MCTS)
        ├── Maia-3 (rating-conditioned human move prediction)
        └── Otter (time-aware, history-conditioned behavioral model)
        ↓
curation, counterfactuals & specialist disagreement preservation
        ↓
distilled SoftMoE model (MOSAIC v1.0.0 — 1.94M params, CPU inference)
        ↓
MOSAIC Prime (adaptive search, volatility gating, deadline integrity, UCI)
```

---

## Current Research Status

- **Frozen Release — MOSAIC v1.0.0** ([releases/mosaic-v1.0.0/](releases/mosaic-v1.0.0/README.md)): 1.94M-parameter SoftMoE model (`7.4 MB` on disk, `28.5 ms` mean laptop CPU latency, `165.0 cp` median loss on sealed benchmark, 100% legal moves). Status: **CONDITIONAL GO (Claims Restricted)** — expressive style-conditioned candidate ranker, not a strong tactical engine.
- **Latest Branch — EXP-036 (`main` / `exp036-volatility-gating`)** ([final_research_report.md](experiments/exp036/final_research_report.md)): Tactical volatility gating, universal monotonic deadline manager, and Tier-2 sacrifice-drop correction.
  - **7 / 9 acceptance gates PASS** (Gates 1, 2, 3, 4, 5, 7, 9).
  - **2 / 9 FAIL** (Gate 6 closed-structure soundness: `31.25%` vs `60.0%` threshold; Gate 8 match play: `52.08%` score with 1 mate loss in Game 21).
  - Search node overhead converted to a **12.04% reduction** (`1,900` vs `2,160` nodes) and deadline overruns `> 350 ms` reduced from `17.5%` to **`0.0%`** (max `328.6 ms` on a `300 ms` CPU budget).

### Branch Lineage

| Branch | Scope |
| :--- | :--- |
| `main` / `exp036-volatility-gating` | Latest state: volatility gating, deadline integrity & positional coordination (EXP-036) |
| `exp035-sacrifice-search` | Deeper selective search & sacrifice-aware verification (EXP-035) |
| `exp034-safety-first` | Safety-first quality-diversity & sequential attribution (EXP-034) |
| `exp033-crai` | Counterfactual risk-constrained adaptive intelligence (EXP-033) |
| `master` | Frozen MOSAIC Prime v1.1 post-EXP-032 baseline |

---

## Repository Structure

```text
mosaic/
├── .github/workflows/     # Continuous integration (syntax & unit tests)
├── configs/               # Declarative YAML configs (project, engines, dataset, experiments)
├── data/
│   ├── raw/               # Sample PGNs and raw engine outputs (bulk archives gitignored)
│   ├── interim/           # Extracted positions and intermediate annotations
│   ├── processed/         # Experiment 001–023 summaries, reports & small datasets
│   └── schemas/           # Strict JSON schema (annotation_schema.json)
├── docs/                  # Architecture, dataset design, decisions, plans & archived prompts
├── engines/               # Engine documentation & setup READMEs (binaries gitignored)
├── experiments/           # Isolated experiment dirs (000_bootstrap, exp024–exp036)
├── integrations/uci/      # Universal Chess Interface (UCI) adapters, playtest guides & tests
├── notebooks/             # Exploratory analysis notebooks (keep outputs cleared)
├── releases/              # Frozen MOSAIC v1.0.0 release metadata, API & release zip
├── scripts/               # Categorized standalone scripts (see scripts/README.md)
│   ├── audits/            # Verification, audits, profiling & runtime benchmarks
│   ├── builders/          # Dataset, benchmark & candidate-pool builders
│   ├── experiments/       # Experiment runners (001–029)
│   ├── pipeline/          # Environment checks, PGN import & general CLI helpers
│   ├── release/           # Release & protected package builders
│   └── training/          # Model training, tuning & candidate selection
├── src/mosaic/            # Core Python library (adaptive, board, curation, engines, neural, prime, search, ...)
└── tests/                 # Unit & integration test suite (pytest)
```

> **Local-only artifacts excluded from Git** (kept lightweight for GitHub): `Assets/` (large Lichess archives, Maia-3 & Otter weights), `runtime/` (extracted Stockfish/Lc0 binaries & upstream repos), `data/cache/` (specialist & Otter evaluation caches), `*.pt` / `*.safetensors` weights, `007`/`008` bulk JSONL datasets & checkpoints, `experiments/exp025/candidate_coverage.jsonl`, `*.log`, `scratch/`, and `dist/`.

---

## Quickstart

### 1. Installation

Requires **Python 3.12+**.

```bash
git clone https://github.com/Yashsmakwana/mosaic.git
cd mosaic

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev]"
# Optional extras:
# pip install -e ".[ml,curation,analysis]"
# pip install -e ".[all]"
```

### 2. Environment Check & Configuration

Copy `.env.example` to `.env` if configuring external engine paths or API keys:

```bash
python scripts/pipeline/check_environment.py
# Or: mosaic env-check
```

### 3. Run Tests

```bash
# Core unit tests (works on a fresh clone without local Assets/runtime/cache/weights)
pytest --ignore=tests/test_real_models.py \
  --ignore=tests/test_compositional_tracks.py \
  --ignore=tests/test_experiment_007_batching.py \
  --ignore=tests/test_experiment_008_smoke.py \
  --ignore=tests/test_experiment_009a_dragon_smoke.py \
  --ignore=tests/test_experiment_010_smoke.py \
  --ignore=tests/test_routing_dataset_preparer.py \
  --ignore=tests/prime/test_crai_components.py \
  --ignore=tests/prime/test_exp034_safety_first.py \
  --ignore=tests/prime/test_exp035_deeper_search.py \
  --ignore=tests/prime/test_exp036_volatility_gating.py \
  --ignore=tests/prime/test_search_engine.py
```

Tests that depend on local engine binaries, raw archives (`Assets/`), or specialist caches (`data/cache/`) run locally when those assets are provisioned (see `engines/*/README.md`).

### 4. Play via UCI Desktop GUI

See [integrations/uci/README.md](integrations/uci/README.md) and [integrations/uci/human_playtest_guide.md](integrations/uci/human_playtest_guide.md) to launch `mosaic_prime_uci.bat` or `mosaic_uci.bat` in BanksiaGUI, Arena, or Cutechess (requires the standalone TorchScript binary `mosaic_v1_model.pt` from `releases/mosaic-v1.0.0.zip` or local `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt`).

---

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Dataset Design & Schema](docs/dataset_design.md)
- [Research Decisions Log](docs/decisions.md)
- [Research Questions](docs/research_questions.md)
- [Scripts Index & Migration Map](scripts/README.md)
- [Experiments Protocol](experiments/README.md)
- [Contributing Guide](CONTRIBUTING.md)

## License

MIT — see [LICENSE](LICENSE).
