import sys
import time
from pathlib import Path
import chess

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main():
    protected_dir = PROJECT_ROOT / "dist" / "protected_staging"
    release_dir = PROJECT_ROOT / "releases" / "mosaic-v1.0.0"

    print("=== Testing Protected Staging Engine ===")
    sys.path.insert(0, str(protected_dir))
    import mosaic_engine as pe
    t0 = time.perf_counter()
    eng_p = pe.MosaicEngine.load_default(protected_dir)
    t_load_p = (time.perf_counter() - t0) * 1000.0

    b = chess.Board()
    res_p = eng_p.select_move(b)
    print(f"Protected Staging: load={t_load_p:.1f}ms, move={res_p['move_uci']}, latency={res_p['latency_ms']:.1f}ms")

    print("\n=== Testing Official Release Engine ===")
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(release_dir / "src"))
    import mosaic_v1_engine as re
    t0 = time.perf_counter()
    eng_r = re.MosaicEngine.load_default(release_dir)
    t_load_r = (time.perf_counter() - t0) * 1000.0

    res_r = eng_r.select_move(b)
    print(f"Release Layout:    load={t_load_r:.1f}ms, move={res_r['move_uci']}, latency={res_r['latency_ms']:.1f}ms")

    assert res_p['move_uci'] == res_r['move_uci'], f"Move mismatch: {res_p['move_uci']} vs {res_r['move_uci']}"
    print("\n[SUCCESS] Both engines produce identical move:", res_p['move_uci'])

if __name__ == "__main__":
    main()
