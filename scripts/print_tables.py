import json

with open("data/processed/experiments/018_transposition_tactical/experiment_018_summary.json", "r", encoding="utf-8") as f:
    s = json.load(f)

for name, key in [("INDEPENDENT BENCHMARK (N = 300)", "independent_benchmark_summary"), ("HISTORICAL BENCHMARK (N = 160)", "historical_benchmark_summary")]:
    print(f"=== {name} ===")
    bench = s[key]
    print(f"{'Config':<36} | {'Latency':<7} | {'MedCPL':<7} | {'CapCPL':<7} | {'Sound%':<6} | {'Blund%':<6} | {'Mate%':<6} | {'TTHits':<6} | {'TTCut':<6} | {'ChkExt':<6} | {'CF_Acc':<6}")
    print("-" * 125)
    for cid, d in bench.items():
        ov = d["overall"]
        cf = d["counterfactual_audit"]
        print(f"{cid:<36} | {ov['mean_latency_ms']:>7.1f} | {ov['median_cpl']:>7.1f} | {ov['capped_cpl_1000']:>7.1f} | {ov['sound_moves_pct']:>6.1f} | {ov['blunder_rate_200_pct']:>6.1f} | {ov['mate_blunder_rate_1000_pct']:>6.1f} | {ov['mean_tt_hits']:>6.1f} | {ov['mean_tt_cutoffs']:>6.1f} | {ov['mean_check_extensions']:>6.1f} | {cf['pair_accuracy_pct']:>6.1f}")
    print()
