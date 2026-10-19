"""Recomputes Experiment 017 summary JSON and report directly from predictions."""

import json
from pathlib import Path
from mosaic.search.experiment_017_runner import (
    Experiment017Config,
    Experiment017Runner,
)

def main():
    cfg = Experiment017Config()
    runner = Experiment017Runner(cfg)

    # Load predictions
    hist_preds_path = cfg.output_dir / "predictions_historical.jsonl"
    indep_preds_path = cfg.output_dir / "predictions_independent.jsonl"
    hist_cf_path = cfg.historical_counterfactual_path
    indep_cf_path = cfg.independent_counterfactual_path

    with open(hist_cf_path, "r", encoding="utf-8") as f:
        hist_cf = json.load(f)
    with open(indep_cf_path, "r", encoding="utf-8") as f:
        indep_cf = json.load(f)

    hist_recs = [json.loads(l) for l in open(hist_preds_path, "r", encoding="utf-8") if l.strip()]
    indep_recs = [json.loads(l) for l in open(indep_preds_path, "r", encoding="utf-8") if l.strip()]

    from mosaic.search.experiment_017_runner import compute_robust_metrics, audit_counterfactuals

    def build_summary(recs, cf_pairs):
        by_cfg = {}
        for r in recs:
            by_cfg.setdefault(r["config_id"], []).append(r)
        res = {}
        for cfg_id, cfg_list in by_cfg.items():
            ov = compute_robust_metrics(cfg_list).to_dict()
            by_trk = {}
            for trk in sorted(list(set(r["track_id"] for r in cfg_list))):
                trk_list = [r for r in cfg_list if r["track_id"] == trk]
                by_trk[trk] = compute_robust_metrics(trk_list).to_dict()
            cf_audit = audit_counterfactuals(cfg_list, cf_pairs)
            res[cfg_id] = {
                "config_id": cfg_id,
                "overall": ov,
                "tracks": by_trk,
                "counterfactual_audit": cf_audit,
            }
        return res

    hist_summaries = build_summary(hist_recs, hist_cf)
    indep_summaries = build_summary(indep_recs, indep_cf)

    verdict_dict = runner._evaluate_preregistered_verdict(hist_summaries, indep_summaries)

    summary_file = cfg.output_dir / "experiment_017_summary.json"
    with open(summary_file, "r", encoding="utf-8") as f:
        summary_payload = json.load(f)

    summary_payload["decision_verdict"] = verdict_dict
    summary_payload["historical_benchmark_summary"] = hist_summaries
    summary_payload["independent_benchmark_summary"] = indep_summaries

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    runner._generate_report(summary_payload, hist_summaries, indep_summaries, verdict_dict)
    print(f"Recomputed Experiment 017 summary and report successfully with verdict: {verdict_dict['verdict']}")

if __name__ == "__main__":
    main()
