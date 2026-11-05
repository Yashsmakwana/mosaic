import hashlib
import json
from pathlib import Path

files = [
    "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt",
    "experiments/exp035/exp034_discrepancy_and_reproducibility_audit.md",
    "experiments/exp035/EXP035_EXPERIMENT_SPEC.md",
    "experiments/exp035/mathematical_and_implementation_spec.md",
    "experiments/exp035/nmp_lmr_correctness_audit.md",
    "experiments/exp035/dataset_manifest_and_leakage_audit.md",
    "experiments/exp035/datasets/sacrifice_suite.jsonl",
    "experiments/exp035/arm_definitions_and_hashes.json",
    "experiments/exp035/mosaic_deeper_search_engine.py",
    "experiments/exp035/evaluation_harness_exp035.py",
    "experiments/exp035/ablation_runner_exp035.py",
    "experiments/exp035/results/position_level_results.jsonl",
    "experiments/exp035/results/ablation_results.csv",
    "experiments/exp035/match_play_runner_exp035.py",
    "experiments/exp035/results/match_play_results.json",
    "experiments/exp035/results/match_play_pgns.pgn",
    "experiments/exp035/results/match_play_report.md",
    "experiments/exp035/statistical_analysis_exp035.py",
    "experiments/exp035/results/statistical_report.json",
    "experiments/exp035/runtime_profiler_exp035.py",
    "experiments/exp035/results/runtime_profiling.json",
    "experiments/exp035/results/runtime_report.md",
    "experiments/exp035/adversarial_stress_runner_exp035.py",
    "experiments/exp035/results/adversarial_failure_catalogue.json",
    "experiments/exp035/results/adversarial_failure_report.md",
    "tests/prime/test_exp035_deeper_search.py",
    "experiments/exp035/final_research_report.md",
]

ckpt_p = Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")
manifest = {
    "experiment_id": "EXP-MOSAIC-035",
    "generated_at": "2026-10-19T22:45:00Z",
    "model_checkpoint": {
        "path": "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt",
        "sha256": hashlib.sha256(ckpt_p.read_bytes()).hexdigest(),
        "status": "FROZEN_CERTIFIED_EXACT",
    },
    "artifacts": {},
}

for fp in files[1:]:
    p = Path(fp)
    if p.exists():
        manifest["artifacts"][fp] = {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "size_bytes": p.stat().st_size,
        }

out_p = Path("experiments/exp035/checkpoint_and_artifact_manifest.json")
out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Wrote manifest with {len(manifest['artifacts'])} artifacts to {out_p}")
