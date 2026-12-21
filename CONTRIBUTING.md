# Contributing to MOSAIC

## Development Setup

1. Create a Python 3.12+ virtual environment and install dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
   Install `.[ml,curation,analysis]` as needed for model training, dataset curation, or tabular analysis.
2. Copy `.env.example` to `.env` for local engine paths or API keys. Never commit `.env`, credentials, or machine-specific paths.

## Code & Repo Hygiene

- **Keep Git lean:** Do not commit engine binaries, model weights (`*.pt`, `*.safetensors`, `*.pb.gz`), raw archives (`Assets/`), extracted repos (`runtime/`), generated caches (`data/cache/`), logs (`*.log`), or large dataset dumps (`> 10 MB`).
- **Use relative paths:** Resolve project paths relative to `Path(__file__).resolve()` or config files rather than hardcoded drive letters.
- **Experiment isolation:** Do not mutate frozen experiment directories (`experiments/exp0XX/`) or checksummed release files (`releases/`, `integrations/uci/CHECKSUMS.sha256`). Record new runs in a new versioned directory following [experiments/README.md](experiments/README.md).
- **Script placement:** Add new standalone scripts to the appropriate subfolder under `scripts/` (`experiments/`, `audits/`, `builders/`, `pipeline/`, `training/`, or `release/`).

## Verification

Before opening a pull request:
- Compile-check core code: `python -m compileall src`
- Run unit tests (no local assets required): see the `pytest` command in [README.md](README.md#3-run-tests).
