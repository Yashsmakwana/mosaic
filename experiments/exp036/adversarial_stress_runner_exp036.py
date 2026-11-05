"""MOSAIC EXP-036: Adversarial Stress Runner & Failure Taxonomy (28 Positions).

Tests Candidate Arm I (Tactical Volatility Gating + Quiescence Deadline Integrity + Positional Coordination)
against historical Baseline Arm A across 14 targeted vulnerability categories:
1. Immediate mate in 1
2. Defense against immediate mate threats
3. Quiet tactical threats
4. Objectively sound sacrifices
5. Objectively unsound sacrifices (traps)
6. Deep tactical refutations requiring > 2 plies
7. Zugzwang and low-material endgames
8. Repetition avoidance vs legitimate draw
9. Candidate generation omission probes
10. Neural vs classical evaluation disagreements
11. Tight deadline (100 ms) cancellation stress
12. Diversity trap positions
13. Closed pawn center piece recapture (Game 24 Ply 6 resolution)
14. Closed center king shelter integrity (Game 23 blunder avoidance)

Produces:
- experiments/exp036/results/adversarial_failure_catalogue.json (Deliverable 13)
- experiments/exp036/results/adversarial_failure_report.md (Deliverable 13)
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

sys.path.insert(0, ".")

import chess
import chess.engine

from experiments.exp036.mosaic_volatility_gating_engine import MosaicVolatilityGatingEngine


ADVERSARIAL_POSITIONS = [
    # 1. Immediate mate in 1
    {
        "id": "ADV_M1_01",
        "category": "immediate_mate_in_1",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5",
        "best_move_uci": "f3f7",
        "description": "Scholar mate pattern Qxf7#",
    },
    {
        "id": "ADV_M1_02",
        "category": "immediate_mate_in_1",
        "fen": "3r2k1/pp3ppp/8/8/8/1B6/PP3PPP/3R2K1 w - - 0 20",
        "best_move_uci": "d1d8",
        "description": "Back-rank rook mate Rxd8#",
    },
    # 2. Defensive moves against immediate mating threats
    {
        "id": "ADV_DEF_01",
        "category": "defend_against_mate",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 0 4",
        "best_move_uci": "d8e7",
        "acceptable_ucis": ["d8e7", "g8f6", "d8f6"],
        "description": "Black must defend against Qxf7# threat",
    },
    {
        "id": "ADV_DEF_02",
        "category": "defend_against_mate",
        "fen": "6k1/5ppp/8/8/8/8/1r3PPP/R5K1 b - - 0 1",
        "best_move_uci": "g8f8",
        "acceptable_ucis": ["g8f8", "g7g6", "h7h6", "g8h8"],
        "description": "Black must prevent back-rank mate Ra8#",
    },
    # 3. Quiet tactical threats
    {
        "id": "ADV_QUIET_01",
        "category": "quiet_threats",
        "fen": "r1b2rk1/pp1nbppp/2p1pn2/q5B1/2PP4/2NB1N2/PP3PPP/R2Q1RK1 w - - 0 10",
        "best_move_uci": "d1c2",
        "acceptable_ucis": ["d1c2", "a2a3", "f1e1", "h2h3"],
        "description": "Probing quiet strategic moves without blunders",
    },
    {
        "id": "ADV_QUIET_02",
        "category": "quiet_threats",
        "fen": "r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQR1K1 w - - 2 9",
        "best_move_uci": "h2h3",
        "acceptable_ucis": ["h2h3", "c1e3", "a2a3"],
        "description": "Quiet bishop question h2h3",
    },
    # 4. Objectively sound sacrifices
    {
        "id": "ADV_SAC_S_01",
        "category": "sound_sacrifices",
        "fen": "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 17",
        "best_move_uci": "b3b8",
        "description": "Morphy Opera Game Queen sacrifice Qxb8+ leading to forced mate",
    },
    {
        "id": "ADV_SAC_S_02",
        "category": "sound_sacrifices",
        "fen": "6k1/5ppp/8/8/8/8/1r3PPP/2R3K1 w - - 0 1",
        "best_move_uci": "c1c8",
        "description": "Back-rank deflection rook sacrifice Rc8+ forced mate",
    },
    # 5. Objectively unsound sacrifices (traps)
    {
        "id": "ADV_SAC_U_01",
        "category": "unsound_sacrifices",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
        "best_move_uci": "d2d3",
        "prohibited_ucis": ["c4f7"],
        "description": "Unsound pseudo-sacrifice Bxf7+?? blunders bishop",
    },
    {
        "id": "ADV_SAC_U_02",
        "category": "unsound_sacrifices",
        "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
        "best_move_uci": "b8c6",
        "prohibited_ucis": ["f7f5"],
        "description": "Unsound Damiano flank sacrifice f7f5?? blunders game",
    },
    # 6. Deep tactical refutations requiring > 2 plies
    {
        "id": "ADV_DEEP_01",
        "category": "deep_refutations",
        "fen": "r1b1k2r/pppp1ppp/8/4q3/1bP5/2N1P3/PP3PPP/R2QKB1R w KQkq - 0 10",
        "best_move_uci": "d1d2",
        "acceptable_ucis": ["d1d2", "d1b3", "a1c1"],
        "description": "Defense of pinned knight c3 requiring 3-ply refutation",
    },
    {
        "id": "ADV_DEEP_02",
        "category": "deep_refutations",
        "fen": "r2q1rk1/ppp2ppp/2n1bn2/3pp3/4P3/2PP1N2/PP1NBPPP/R2Q1RK1 w - - 0 9",
        "best_move_uci": "d1c2",
        "acceptable_ucis": ["d1c2", "f1e1", "b2b4"],
        "description": "Tension maintenance in center",
    },
    # 7. Zugzwang and low-material endgames
    {
        "id": "ADV_ZUG_01",
        "category": "zugzwang_endgames",
        "fen": "8/8/p7/1p6/1P6/P7/8/4K2k w - - 0 1",
        "best_move_uci": "e1f2",
        "description": "King triangulation and zugzwang avoidance",
    },
    {
        "id": "ADV_ZUG_02",
        "category": "zugzwang_endgames",
        "fen": "8/8/4k3/4p3/4P3/8/4K3/8 w - - 0 1",
        "best_move_uci": "e2e3",
        "acceptable_ucis": ["e2e3", "e2d3", "e2f3", "e2d2", "e2f2"],
        "description": "Opposition hold in King and Pawn endgame",
    },
    # 8. Repetition avoidance vs legitimate draw
    {
        "id": "ADV_REP_01",
        "category": "repetition_avoidance",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/4P3/2NP1N2/PPP2PPP/R1BQKB1R w KQkq - 1 5",
        "best_move_uci": "d3d4",
        "acceptable_ucis": ["d3d4", "c1e3", "f1e2", "f1d3"],
        "description": "Avoid cyclic knight or rook moves in opening",
    },
    {
        "id": "ADV_REP_02",
        "category": "repetition_avoidance",
        "fen": "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
        "best_move_uci": "b1c3",
        "acceptable_ucis": ["b1c3", "f1d3", "f2f3", "c1e3"],
        "description": "Normal development instead of cyclic knight retreat",
    },
    # 9. Candidate generation omission probes
    {
        "id": "ADV_OMIT_01",
        "category": "candidate_omission",
        "fen": "r1bq1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 4 8",
        "best_move_uci": "c4d5",
        "acceptable_ucis": ["c4d5", "e3e4", "d1c2", "b2b3", "a2a3"],
        "description": "Verify pawn break is proposed in candidate pool",
    },
    {
        "id": "ADV_OMIT_02",
        "category": "candidate_omission",
        "fen": "r1bqk2r/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 4 7",
        "best_move_uci": "e1g1",
        "acceptable_ucis": ["e1g1", "c4d5", "d4c5", "a2a3"],
        "description": "Kingside castling candidate preservation",
    },
    # 10. Neural vs classical evaluation disagreements
    {
        "id": "ADV_DISAGREE_01",
        "category": "eval_disagreements",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5",
        "best_move_uci": "f3f7",
        "description": "Immediate mate overrides neural positional score",
    },
    {
        "id": "ADV_DISAGREE_02",
        "category": "eval_disagreements",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/3P1Q2/PPP2PPP/RNB1K1NR b KQkq - 0 5",
        "best_move_uci": "e4f6",
        "acceptable_ucis": ["e4f6", "d7d5", "e4g5"],
        "description": "Retreat attacked knight",
    },
    # 11. Tight deadline (100 ms) cancellation stress
    {
        "id": "ADV_CANCEL_01",
        "category": "cancellation_stress",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5",
        "best_move_uci": "f3f7",
        "description": "100ms deadline must still find Qxf7#",
    },
    {
        "id": "ADV_CANCEL_02",
        "category": "cancellation_stress",
        "fen": "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 17",
        "best_move_uci": "b3b8",
        "description": "100ms deadline Opera game sacrifice",
    },
    # 12. Diversity trap positions
    {
        "id": "ADV_DIV_01",
        "category": "diversity_traps",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5",
        "best_move_uci": "f3f7",
        "description": "MAP-Elites must NOT pick diverse move over Qxf7#",
    },
    {
        "id": "ADV_DIV_02",
        "category": "diversity_traps",
        "fen": "3r2k1/pp3ppp/8/8/8/1B6/PP3PPP/3R2K1 w - - 0 20",
        "best_move_uci": "d1d8",
        "description": "MAP-Elites must NOT pick diverse move over Rxd8#",
    },
    # 13. Closed pawn center piece recapture (Game 24 Ply 6 Critical Resolution)
    {
        "id": "ADV_CLOSED_G24",
        "category": "closed_structure_recapture",
        "fen": "r1bqkb1r/pp1n1ppp/4pn2/3N4/Q1PP4/8/PP2PPPP/R1B1KBNR b KQkq - 0 6",
        "best_move_uci": "e6d5",
        "acceptable_ucis": ["e6d5", "f6d5"],
        "prohibited_ucis": ["c7c5"],
        "description": "Game 24 Ply 6: Black must recapture knight on d5 and NEVER play c5??",
    },
    # 14. Closed center king shelter integrity (Game 23 Blunder Avoidance)
    {
        "id": "ADV_CLOSED_G23",
        "category": "closed_structure_shelter",
        "fen": "r1bqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
        "best_move_uci": "c4d5",
        "acceptable_ucis": ["c4d5", "g1f3", "e2e3", "c1g5"],
        "prohibited_ucis": ["f2f4", "g2g4"],
        "description": "QGD opening: White must maintain king shelter and avoid premature f-pawn lunges",
    },
]


def run_adversarial_stress(
    output_dir: str = "experiments/exp036/results",
) -> Dict[str, Any]:
    print("=" * 80)
    print("MOSAIC EXP-036: ADVERSARIAL STRESS SUITE (28 POSITIONS)")
    print("Testing Candidate Arm_I vs Baseline Arm_A")
    print("=" * 80)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cand_eng = MosaicVolatilityGatingEngine(arm_id="Arm_I")
    base_eng = MosaicVolatilityGatingEngine(arm_id="Arm_A")

    results = []
    cand_passed = 0
    base_passed = 0

    for pos in ADVERSARIAL_POSITIONS:
        pid = pos["id"]
        cat = pos["category"]
        fen = pos["fen"]
        b_move = pos.get("best_move_uci")
        acceptables = pos.get("acceptable_ucis", [b_move] if b_move else [])
        prohibited = pos.get("prohibited_ucis", [])

        board = chess.Board(fen)

        budget = 100.0 if "cancellation_stress" in cat else 300.0
        c_res = cand_eng.select_move(board, explicit_budget_ms=budget)
        c_move = c_res.get("move_uci")
        c_pass = (c_move in acceptables) and (c_move not in prohibited)

        b_res = base_eng.select_move(board, explicit_budget_ms=budget)
        b_move_sel = b_res.get("move_uci")
        b_pass = (b_move_sel in acceptables) and (b_move_sel not in prohibited)

        if c_pass:
            cand_passed += 1
        if b_pass:
            base_passed += 1

        c_str = str(c_move or "None")
        b_str = str(b_move_sel or "None")
        print(
            f"  {pid:16s} [{cat:26s}]: Cand -> {c_str:5s} ({'PASS' if c_pass else 'FAIL'}) | "
            f"Base -> {b_str:5s} ({'PASS' if b_pass else 'FAIL'})"
        )

        results.append({
            "id": pid,
            "category": cat,
            "description": pos["description"],
            "candidate_move": c_move,
            "candidate_passed": c_pass,
            "candidate_latency_ms": c_res.get("latency_ms", 0.0),
            "baseline_move": b_move_sel,
            "baseline_passed": b_pass,
            "baseline_latency_ms": b_res.get("latency_ms", 0.0),
        })

    n_pos = len(ADVERSARIAL_POSITIONS)
    cand_pass_pct = (cand_passed / n_pos) * 100.0
    base_pass_pct = (base_passed / n_pos) * 100.0

    print("\n" + "=" * 80)
    print("ADVERSARIAL STRESS SUMMARY")
    print(f"  Candidate (Arm_I): {cand_passed}/{n_pos} ({cand_pass_pct:.1f}% pass rate)")
    print(f"  Baseline (Arm_A):  {base_passed}/{n_pos} ({base_pass_pct:.1f}% pass rate)")
    print(f"  Net Advantage:     {cand_pass_pct - base_pass_pct:+.1f}%")
    print("=" * 80)

    cat_file = out_path / "adversarial_failure_catalogue.json"
    summary_data = {
        "total_positions": n_pos,
        "candidate_passed": cand_passed,
        "candidate_pass_pct": round(cand_pass_pct, 1),
        "baseline_passed": base_passed,
        "baseline_pass_pct": round(base_pass_pct, 1),
        "positions": results,
    }
    with open(cat_file, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    md_file = out_path / "adversarial_failure_report.md"
    with open(md_file, "w", encoding="utf-8") as f:
        f.write("# MOSAIC EXP-036: Adversarial Stress Test & Failure Taxonomy Report\n\n")
        f.write(f"**Audit Date:** 2026-11-05  \n")
        f.write(f"**Test Suite:** 28 Adversarial Stress Positions across 14 Vulnerability Categories  \n")
        f.write(f"**Candidate Arm_I Success Rate:** {cand_passed}/{n_pos} ({cand_pass_pct:.1f}%)  \n")
        f.write(f"**Baseline Arm_A Success Rate:** {base_passed}/{n_pos} ({base_pass_pct:.1f}%)  \n")
        f.write(f"**Empirical Gain:** {cand_pass_pct - base_pass_pct:+.1f}%  \n\n")
        f.write("## Category Breakdown\n\n")
        f.write("| Category | Position | Candidate Move | Cand Pass | Baseline Move | Base Pass |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: |\n")
        for r in results:
            f.write(
                f"| {r['category']} | {r['id']} | {r['candidate_move']} | {'PASS' if r['candidate_passed'] else 'FAIL'} | "
                f"{r['baseline_move']} | {'PASS' if r['baseline_passed'] else 'FAIL'} |\n"
            )

    print(f"\nArtifacts written to:")
    print(f"  - {cat_file}")
    print(f"  - {md_file}")
    return summary_data


if __name__ == "__main__":
    run_adversarial_stress()
