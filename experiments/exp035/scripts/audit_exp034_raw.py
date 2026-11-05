import json
from collections import defaultdict

# 1. Audit position-level results
with open('experiments/exp034/results/position_level_results.jsonl', 'r') as f:
    records = [json.loads(line) for line in f]

print(f'Total position records: {len(records)}')
arms = defaultdict(list)
for r in records:
    arms[r['arm_id']].append(r)

print('--- Tactical Errors by Arm ---')
for arm in sorted(arms.keys()):
    recs = arms[arm]
    n = len(recs)
    sound = sum(1 for r in recs if r['is_sound_35cp'])
    mate_blunders = sum(1 for r in recs if r['is_mate_blunder'])
    severe = sum(1 for r in recs if r['is_severe_blunder'])
    m1_exec = sum(1 for r in recs if r['is_mate_in_1_executed'])
    nodes = sum(r['nodes'] for r in recs)
    print(f"{arm}: Sound={sound}/{n} ({sound/n*100:.1f}%), MateBlunders={mate_blunders}, Severe={severe}, Mate1Exec={m1_exec}/10, Nodes={nodes}")

# 2. Audit sequential attribution game analysis
with open('experiments/exp034/results/game_level_analysis.json', 'r') as f:
    game_data = json.load(f)
print('\n--- Sequential Attribution Regimes ---')
for reg, stats in game_data['regime_summaries'].items():
    print(f"{reg}: games={stats['games_count']}, plies={stats['total_plies']}, blunders={stats['total_blunders']}, nodes={stats['total_nodes']}, mean_nodes={stats['mean_nodes_per_game']}")

# 3. Audit match play results
with open('experiments/exp034/results/match_play_results.json', 'r') as f:
    match_data = json.load(f)
print('\n--- Match Play Results ---')
for label, stats in match_data['matchups'].items():
    print(f"{label}: score={stats['cand_score']}/{stats['total_games']} ({stats['cand_score_pct']}%), blunders cand={stats['cand_blunders']}, opp={stats['opp_blunders']}")
