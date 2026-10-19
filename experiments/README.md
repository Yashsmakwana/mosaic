# MOSAIC Experiments Directory

Every scientific experiment conducted in MOSAIC is recorded in an isolated, versioned directory adhering to the standard:

```text
experiments/
└── <experiment_id>_<short_slug>/
    ├── config.yaml          # Snapshot of all configuration files used in the run
    ├── metadata.json        # Run metadata (git commit, host, timestamp, seed, versions)
    ├── logs/                # Full runtime logs
    ├── raw_outputs/         # Captured engine outputs
    ├── annotations/         # Intermediate generated annotations
    └── results/             # Final evaluated records and summary reports
```

### Reproducibility Protocol
1. **Never mutate an existing experiment directory**: If an experiment is repeated with new parameters, create a new versioned folder (e.g. `002_...`).
2. **Snapshot configs**: Always freeze configuration files at the start of the experiment.
3. **Record system environment**: Record Python version, package hashes, engine versions, and seeds.
