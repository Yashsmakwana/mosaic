# MOSAIC Scripts Directory

All standalone scripts are organized by function into six subdirectories:

| Directory | Count | Purpose |
| :--- | :---: | :--- |
| [`experiments/`](experiments/) | 33 | Experiment runners (`run_001` through `run_exp029_*`) |
| [`audits/`](audits/) | 26 | Post-run audits, claim verification, profiling, and runtime benchmarks |
| [`builders/`](builders/) | 10 | Benchmark builders, dataset assemblers, and game/position extractors |
| [`pipeline/`](pipeline/) | 9 | General environment checks, PGN import, validation, and CLI wrappers |
| [`training/`](training/) | 5 | Neural model training, hyperparameter tuning, and candidate selection |
| [`release/`](release/) | 3 | Release bundle and protected package zip builders |

### Running Scripts

Run scripts from the repository root with the virtual environment active:

```bash
python scripts/pipeline/check_environment.py
python scripts/experiments/run_005_engagement_policy_selector.py --smoke
```

Scripts that manipulate `sys.path` resolve the repository root dynamically via `Path(__file__).resolve().parents[2]`.

### Historical Path Note

Frozen reports and reproduction notes under `experiments/exp024`–`exp029` (and `data/processed/experiments/`) were captured before this directory reorganization and still mention the former flat paths (`scripts/<name>.py`). Locate any referenced script in the matching category subfolder above.
