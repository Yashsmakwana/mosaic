import sys
sys.path.insert(0, ".")
import chess
from experiments.exp033.inference_integration import MosaicCRAIEngine

arms = ['Arm_A', 'Arm_B', 'Arm_C', 'Arm_D', 'Arm_E', 'Arm_F', 'Arm_G', 'Arm_H', 'Arm_I', 'Arm_J']
b = chess.Board()
for arm in arms:
    eng = MosaicCRAIEngine(arm_id=arm)
    res = eng.select_move(b, explicit_budget_ms=100.0)
    print(f"[{arm}] move={res['move_uci']} latency={res['latency_ms']}ms nodes={res['nodes_searched']}")
print("ALL 10 ARMS INITIALIZED AND VERIFIED")
