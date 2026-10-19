# MOSAIC Experiment 024 — Deep Tactical Value Distillation, Data-Lineage Certification, and Compositional Generalization

## Mission & Central Research Hypothesis

MOSAIC Experiment 024 tests the central research hypothesis:
> MOSAIC's remaining tactical and compositional failures may be reduced by improving value estimation across multi-ply tactical consequences, provided candidate generation, reference reliability, data independence, and inference compute are controlled separately.

This hypothesis is **unproven** and is subject to rigorous empirical falsification gates.

## Directory Structure

```text
experiments/exp024_deep_tactical_value_distillation/
├── README.md                                     # Experiment overview and protocol roadmap
├── exp024_reproducibility_manifest.json          # Environment, hashes, seeds, baseline configuration
├── exp024_preregistration.md                     # Preregistered hypotheses H1–H8 and pass/fail gates
├── exp024_data_lineage_audit.md                  # Comprehensive Phase 1 integrity and provenance audit
├── exp024_overlap_matrix.csv                     # 6-field and 4-field pairwise FEN overlap matrix
├── exp024_candidate_coverage_reconciliation.csv  # Reconciled candidate coverage statistics
├── exp024_reference_reliability.csv              # Engine reference stability, subgroup CIs, label flips
├── exp024_metric_validation.json                 # Recomputed metric definitions and validations
├── exp024_dataset_manifest.json                  # Clean teacher dataset and evaluation splits manifest
├── exp024_teacher_protocol.json                  # Engine offline supervision protocol specification
├── exp024_training_config.json                   # Multi-seed value distillation training configuration
├── exp024_training_metrics.csv                   # Per-epoch loss curves and validation metrics
├── exp024_ablation_results.csv                   # Search and candidate expansion ablation table
├── exp024_position_results.csv                   # Per-position predictions across all test configurations
├── exp024_paired_statistics.json                 # Bootstrap CIs, paired differences, and tests
├── exp024_latency_results.csv                    # CPU inference latency percentiles (mean, p50, p90, p95)
├── exp024_failure_attribution.csv                # Re-estimated causal failure breakdown
└── exp024_final_report.md                        # Final research verdict, answers to 14 questions, synthesis
```

## Immutable Historical Baselines
- Frozen Search Configuration: `cfg_mosaic_v1_frozen` (`0fbb9d8783cd...`)
- Frozen Value Model Baseline: `moe_tactical_value_only.pt` (`a8e1692967d6...`)
- Backbone & Policy Initialization: `moe_soft.pt` (`5f70232cdf5f...`)
