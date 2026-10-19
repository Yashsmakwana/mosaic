"""MOSAIC Experiment 028 — Release Zip Distribution Builder.

Builds a self-contained, turnkey zip package for sharing MOSAIC v1.0.0:
Outputs:
- D:/Projects/mosaic/mosaic-v1.0.0.zip
- D:/Projects/mosaic/releases/mosaic-v1.0.0.zip
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def create_zip():
    print("Beginning MOSAIC v1.0.0 Zip Package Creation...")
    project_root = Path("D:/Projects/mosaic")
    staging_dir = project_root / "dist" / "mosaic-v1.0.0"

    # Clean staging directory if it exists
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy core mosaic library from src/mosaic/
    src_mosaic = project_root / "src" / "mosaic"
    dst_mosaic = staging_dir / "mosaic"
    shutil.copytree(src_mosaic, dst_mosaic, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    print(f"Copied core library to {dst_mosaic}")

    # 2. Copy model weights and model card
    model_dir = staging_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    src_weights = project_root / "releases" / "mosaic-v1.0.0" / "model" / "MOSAIC-v1.0.0.pt"
    dst_weights = model_dir / "MOSAIC-v1.0.0.pt"
    shutil.copy2(src_weights, dst_weights)

    src_card = project_root / "releases" / "mosaic-v1.0.0" / "model" / "model_card.md"
    dst_card = model_dir / "model_card.md"
    shutil.copy2(src_card, dst_card)
    print("Copied model weights and card.")

    # Verify model hash
    expected_hash = "77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a"
    actual_hash = sha256_file(dst_weights)
    assert actual_hash == expected_hash, f"Hash mismatch: {actual_hash} != {expected_hash}"

    # 3. Copy config
    cfg_dir = staging_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    src_cfg = project_root / "releases" / "mosaic-v1.0.0" / "config" / "mosaic_v1_config.json"
    dst_cfg = cfg_dir / "mosaic_v1_config.json"
    shutil.copy2(src_cfg, dst_cfg)
    print("Copied configuration.")

    # 4. Copy Engine API
    api_dir = staging_dir / "api"
    api_dir.mkdir(parents=True, exist_ok=True)
    src_api = project_root / "releases" / "mosaic-v1.0.0" / "src" / "mosaic_v1_engine.py"
    dst_api = api_dir / "mosaic_v1_engine.py"
    shutil.copy2(src_api, dst_api)
    print("Copied engine API.")

    # 5. Copy reports from experiments/exp028/
    reports_dir = staging_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_files = [
        "final_report.md",
        "acceptance_gates.md",
        "decision_record.md",
        "limitations.md",
        "release_benchmark.md",
        "reproduction_instructions.md",
        "runtime_report.md",
    ]
    for rf in report_files:
        src_rf = project_root / "experiments" / "exp028" / rf
        if src_rf.exists():
            shutil.copy2(src_rf, reports_dir / rf)
    print("Copied verification reports.")

    # 6. Write requirements.txt
    req_content = """# MOSAIC v1.0.0 Runtime Requirements
chess>=1.11.0
torch>=2.0.0
numpy>=1.24.0
pydantic>=2.0.0
pyyaml>=6.0.0
"""
    with open(staging_dir / "requirements.txt", "w", encoding="utf-8") as f:
        f.write(req_content)

    # 7. Write run_demo.py
    demo_code = '''"""MOSAIC v1.0.0 — Quickstart Interactive Demo.

Run this script to test the model on chess positions out of the box:
    python run_demo.py
"""

import sys
from pathlib import Path

# Add local package root to path so mosaic and api are importable
package_root = Path(__file__).resolve().parent
sys.path.insert(0, str(package_root))
sys.path.insert(0, str(package_root / "api"))

import chess
from mosaic_v1_engine import MosaicEngine


def main():
    print("=" * 65)
    print("MOSAIC v1.0.0 — Multi-Perspective Chess Intelligence")
    print("Release Status: CONDITIONAL GO (Claims Restricted)")
    print("=" * 65)

    print("\\nLoading MOSAIC v1.0.0 engine from local weights...")
    engine = MosaicEngine.load_default(base_dir=package_root)
    print("Engine loaded successfully!")

    # Test 1: Starting Position
    print("\\n--- Test 1: Starting Opening Position ---")
    board = chess.Board()
    print("FEN:", board.fen())
    res1 = engine.select_move(board)
    print(f"Selected Move: {res1['move_uci']} ({res1['san']})")
    print(f"Inference Latency: {res1['latency_ms']:.2f} ms")
    print(f"Candidate Moves: {res1['candidates_evaluated']}")
    print(f"Candidate Scores: {res1['candidate_scores']}")

    # Test 2: Tactical Position
    print("\\n--- Test 2: Tactical Middlegame Position ---")
    tactical_fen = "r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
    board2 = chess.Board(tactical_fen)
    print("FEN:", tactical_fen)
    res2 = engine.select_move(board2)
    print(f"Selected Move: {res2['move_uci']} ({res2['san']})")
    print(f"Inference Latency: {res2['latency_ms']:.2f} ms")
    print(f"Candidate Moves: {res2['candidates_evaluated']}")

    print("\\n" + "=" * 65)
    print("Demo completed successfully! MOSAIC v1.0.0 is operational.")
    print("See README.md and reports/ for full documentation.")
    print("=" * 65)


if __name__ == "__main__":
    main()
'''
    with open(staging_dir / "run_demo.py", "w", encoding="utf-8") as f:
        f.write(demo_code)
    print("Created run_demo.py.")

    # 8. Write distribution README.md
    dist_readme = f"""# MOSAIC v1.0.0 — Multi-Perspective Chess Intelligence

MOSAIC v1.0.0 is an ultra-lightweight, 1.94M-parameter Soft Mixture of Experts (SoftMoE) chess agent designed for strategic expression, responsive interactive play, and low-compute execution.

## 🚀 Quickstart (1-Click Run)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Requires Python 3.10+ and standard PyTorch CPU backend).*

### 2. Run the Demo
```bash
python run_demo.py
```

### 3. Use in Python
```python
import sys
import chess
from api.mosaic_v1_engine import MosaicEngine

engine = MosaicEngine.load_default()
board = chess.Board()
result = engine.select_move(board)

print(f"Move: {{result['move_uci']}} ({{result['san']}}) in {{result['latency_ms']}} ms")
```

---

## 📊 Key Properties & Benchmarks

| Metric | Measured Value | Notes |
| :--- | :---: | :--- |
| **Model Size** | **7.43 MB** | 1,939,078 parameters (SoftMoE 16 experts) |
| **Inference Latency** | **28.5 ms** | Measured on standard laptop CPU |
| **RAM Footprint** | **~267 MB** | Only +71.5 MB net over base Python runtime |
| **Median Loss** | **165.0 cp** | Lowest median centipawn loss in MOSAIC history |
| **Sound-Move Rate** | **34.67%** | Top-1 moves achieving $\le 25$ cp against Stockfish 19 Universal |
| **Exact Best Match** | **26.67%** | Exact match to Stockfish depth-12 optimal choice |
| **Legality Guarantee** | **100%** | Zero illegal moves produced across all test suites |

---

## ⚠️ Important Disclaimers & Safety Limitations

This release is certified under **`CONDITIONAL GO — CANDIDATE VALID, RELEASE CLAIMS RESTRICTED`**.
- **0-Ply Horizon Blindness:** In sharp tactical positions, additive material balance ($w_{{mat}}=0.5$) can cause the agent to capture a piece while walking into a mate threat. The mate-blunder rate is **30.67%**.
- **Candidate Pool Constraint:** In 16.7% of positions, the candidate generator fails to propose any sound move.
- **Intended Use:** Designed for engaging, human-like interactive chess and low-resource edge targets. It is **not** intended for tournament engine rating maximization or tactical puzzle grading without deep search.

See `reports/limitations.md` and `reports/final_report.md` for complete technical details.

---

## 🔒 Cryptographic Checksums

Model Checkpoint: `model/MOSAIC-v1.0.0.pt`  
SHA-256: `{actual_hash}`
"""
    with open(staging_dir / "README.md", "w", encoding="utf-8") as f:
        f.write(dist_readme)
    print("Created distribution README.md.")

    # 9. Generate distribution CHECKSUMS.sha256
    checksum_lines = []
    for root, _, files in os.walk(staging_dir):
        for file in sorted(files):
            fp = Path(root) / file
            if fp.name == "CHECKSUMS.sha256":
                continue
            rel_path = fp.relative_to(staging_dir).as_posix()
            f_hash = sha256_file(fp)
            checksum_lines.append(f"{f_hash}  {rel_path}")

    with open(staging_dir / "CHECKSUMS.sha256", "w", encoding="utf-8") as f:
        f.write("\n".join(checksum_lines) + "\n")
    print("Generated CHECKSUMS.sha256.")

    # 10. Assemble Zip Archives
    zip_paths = [
        project_root / "mosaic-v1.0.0.zip",
        project_root / "releases" / "mosaic-v1.0.0.zip",
    ]

    for zp in zip_paths:
        if zp.exists():
            zp.unlink()
        print(f"Creating zip archive at {zp}...")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for root, _, files in os.walk(staging_dir):
                for file in files:
                    fp = Path(root) / file
                    arcname = Path("mosaic-v1.0.0") / fp.relative_to(staging_dir)
                    zf.write(fp, arcname=str(arcname))

        sz_mb = zp.stat().st_size / (1024 * 1024)
        z_hash = sha256_file(zp)
        print(f"Created {zp} ({sz_mb:.2f} MB, SHA-256: {z_hash})")

    print("\nZip packaging completed successfully!")
    return zip_paths[0]


if __name__ == "__main__":
    create_zip()
