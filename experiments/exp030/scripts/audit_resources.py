"""Resource, Dataset, Engine, and Checkpoint Inventory for MOSAIC Prime (EXP-030)."""

import hashlib
import json
import os
from pathlib import Path
import platform
import torch

ROOT = Path(r"D:\Projects\mosaic")

def get_hash(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return "MISSING"
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    report = {
        "hardware": {
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "processor": platform.processor(),
            "cpu_cores": os.cpu_count(),
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "checkpoints": {},
        "datasets": {},
        "engines": {},
        "human_playtest": {},
    }

    # 1. Checkpoints
    c1 = ROOT / "releases" / "mosaic-v1.0.0" / "model" / "MOSAIC-v1.0.0.pt"
    c2 = ROOT / "dist" / "protected_staging" / "mosaic_v1_model.pt"
    report["checkpoints"]["release_v1_pt"] = {
        "path": str(c1),
        "exists": c1.exists(),
        "sha256": get_hash(c1),
        "size_bytes": c1.stat().st_size if c1.exists() else 0,
    }
    report["checkpoints"]["protected_staging_pt"] = {
        "path": str(c2),
        "exists": c2.exists(),
        "sha256": get_hash(c2),
        "size_bytes": c2.stat().st_size if c2.exists() else 0,
    }

    # 2. Datasets
    data_dir = ROOT / "data"
    if data_dir.exists():
        for item in data_dir.iterdir():
            report["datasets"][item.name] = {
                "is_dir": item.is_dir(),
                "size_bytes": sum(f.stat().st_size for f in item.rglob('*') if f.is_file()) if item.is_dir() else item.stat().st_size
            }

    # 3. Engines in exp029 teacher inventory
    exp029_teachers = ROOT / "experiments" / "exp029" / "teacher_inventory.json"
    if exp029_teachers.exists():
        with open(exp029_teachers, "r", encoding="utf-8") as f:
            t_data = json.load(f)
        report["engines"]["exp029_inventory"] = t_data

    # Check BanksiaGUI engines
    bgui_sf = Path(r"D:\Programs\BanksiaGUI\BanksiaGui-0.58-win64\bsg-engines\stockfish_15.1_x64_bmi2.exe")
    report["engines"]["banksia_stockfish"] = {
        "path": str(bgui_sf),
        "exists": bgui_sf.exists(),
        "sha256": get_hash(bgui_sf) if bgui_sf.exists() else "MISSING",
    }

    # 4. Human playtest PGN
    pgn_path = ROOT / "integrations" / "uci" / "playtest_game_001.pgn"
    if pgn_path.exists():
        report["human_playtest"]["playtest_game_001"] = {
            "path": str(pgn_path),
            "sha256": get_hash(pgn_path),
            "size_bytes": pgn_path.stat().st_size,
        }

    out_file = ROOT / "experiments" / "exp030" / "baseline_resource_inventory.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Inventory completed and written to: {out_file}")
    print("\n--- Key Checkpoints ---")
    for k, v in report["checkpoints"].items():
        print(f"  {k}: sha256={v['sha256']} (size={v['size_bytes']:,} bytes)")
    print("\n--- Engines Available ---")
    print(f"  BanksiaGUI Stockfish 15.1: {report['engines']['banksia_stockfish']['exists']}")
    if "exp029_inventory" in report["engines"]:
        for t in report["engines"]["exp029_inventory"].get("teachers", {}).values():
            p = ROOT / t.get('binary_path', t.get('weights_path', ''))
            print(f"  Teacher {t.get('display_name')}: exists={p.exists()}")

if __name__ == "__main__":
    main()
