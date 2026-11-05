import sys
sys.path.insert(0, ".")
import json
import chess
from experiments.exp035.mosaic_deeper_search_engine import MosaicDeeperSearchEngine
from mosaic.search.selection_intelligence import fast_see_proxy

suite = [json.loads(line) for line in open('experiments/exp035/datasets/sacrifice_suite.jsonl')]
eng = MosaicDeeperSearchEngine(arm_id='Arm_I')

print("CURRENT SACRIFICE VERIFICATION TEST:")
for s in suite:
    b = chess.Board(s['fen'])
    m = chess.Move.from_uci(s['target_sacrifice_move'])
    see = fast_see_proxy(b, m)
    iss, state, val = eng._verify_tactical_sacrifice(b, m, see)
    match = (iss == s['is_sound_sacrifice'])
    print(f"{s['id']}: Target={s['target_sacrifice_move']} -> is_sound={iss}, state={state}, val={val:.1f} (Expected: {s['is_sound_sacrifice']}) Match: {match}")
