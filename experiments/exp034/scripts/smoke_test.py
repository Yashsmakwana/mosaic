import sys
sys.path.insert(0, ".")
import chess
from experiments.exp034.crai_safety_first_engine import MosaicSafetyFirstEngine

board = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5")
arms = ["Arm_A", "Arm_B", "Arm_C", "Arm_D", "Arm_E", "Arm_F", "Arm_G", "Arm_H", "Arm_I", "Arm_J"]

print("Testing smoke move selection for all 10 arms...")
for arm in arms:
    engine = MosaicSafetyFirstEngine(arm_id=arm, min_budget_ms=100.0)
    res = engine.select_move(board)
    print(f"{arm}: move={res['move_uci']} nodes={res['nodes_searched']} time={res['latency_ms']}ms score={res['score_cp']}")
print("All 10 arms completed smoke test successfully!")
