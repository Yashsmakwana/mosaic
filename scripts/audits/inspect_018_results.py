import json

with open("data/processed/experiments/018_transposition_tactical/experiment_018_summary.json", "r", encoding="utf-8") as f:
    s = json.load(f)

print("=== INDEPENDENT BENCHMARK (N = 300) ===")
indep = s["independent_benchmark_summary"]
print(f"{'Config':<35} | {'Latency':<7} | {'MedCPL':<7} | {'CapCPL':<7} | {'Sound%':<6} | {'Blund%':<6} | {'Mate%':<6} | {'TTHits':<6} | {'TTCut':<6} | {'ChkExt':<6} | {'CF_Acc':<6}")
print("-" * 125)
for cid, d in indep.items():
    ov = d["overall"]
    cf = d["counterfactual_audit"]
    print(f"{cid:<35} | {ov['mean_latency_ms']:>7.1f} | {ov['median_cpl']:>7.1f} | {ov['capped_cpl_1000']:>7.1f} | {ov['sound_moves_pct']:>6.1f} | {ov['blunder_rate_200_pct']:>6.1f} | {ov['mate_blunder_rate_1000_pct']:>6.1f} | {ov['mean_tt_hits']:>6.1f} | {ov['mean_tt_cutoffs']:>6.1f} | {ov['mean_check_extensions']:>6.1f} | {cf['pair_accuracy_pct']:>6.1f}")

print("\n=== HISTORICAL BENCHMARK (N = 160) ===")
hist = s["historical_benchmark_summary"]
print(f"{'Config':<35} | {'Latency':<7} | {'MedCPL':<7} | {'CapCPL':<7} | {'Sound%':<6} | {'Blund%':<6} | {'Mate%':<6} | {'TTHits':<6} | {'TTCut':<6} | {'ChkExt':<6} | {'CF_Acc':<6}")
print("-" * 125)
for cid, d in hist.items():
    ov = d["overall"]
    cf = d["counterfactual_audit"]
    print(f"{cid:<35} | {ov['mean_latency_ms']:>7.1f} | {ov['median_cpl']:>7.1f} | {ov['capped_cpl_1000']:>7.1f} | {ov['sound_moves_pct']:>6.1f} | {ov['blunder_rate_200_pct']:>6.1f} | {ov['mate_blunder_rate_1000_pct']:>6.1f} | {ov['mean_tt_hits']:>6.1f} | {ov['mean_tt_cutoffs']:>6.1f} | {ov['mean_check_extensions']:>6.1f} | {cf['pair_accuracy_pct']:>6.1f}")

print("\n=== INDEPENDENT CATEGORY BREAKDOWN FOR SELECTIVE TT+EXT & DISTILLED ===")
configs_to_check = ["cfg_base_sel_controller", "cfg_sel_controller_tt_check_ext", "cfg_distilled_value_base_search", "cfg_distilled_policy_base_search"]
cats = list(indep["cfg_base_sel_controller"]["categories"].keys())
for cat in cats:
    print(f"\n--- Category: {cat} ---")
    for cid in configs_to_check:
        cdata = indep[cid]["categories"][cat]
        print(f"  {cid:<35} | N={cdata['num_positions']:<3} | Lat={cdata['mean_latency_ms']:>6.1f}ms | MedCPL={cdata['median_cpl']:>6.1f} | CapCPL={cdata['capped_cpl_1000']:>6.1f} | Sound={cdata['sound_moves_pct']:>5.1f}% | Mate={cdata['mate_blunder_rate_1000_pct']:>5.1f}%")
