import hashlib
import json
from pathlib import Path

def generate_manifest():
    root = Path(".").resolve()
    exp_dir = Path("experiments/exp033").resolve()
    manifest = {}

    for p in sorted(exp_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in str(p) and not p.name.startswith("."):
            rel = str(p.relative_to(root)).replace("\\", "/")
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sz = p.stat().st_size
            manifest[rel] = {"sha256": h, "size_bytes": sz}

    ckpt = (root / "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt").resolve()
    if ckpt.exists():
        manifest["releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt"] = {
            "sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            "size_bytes": ckpt.stat().st_size,
        }

    out_file = root / "experiments/exp033/checkpoint_and_artifact_manifest.json"
    out_file.write_text(json.dumps(manifest, indent=2))
    print(f"Generated manifest with {len(manifest)} artifacts: {out_file}")

if __name__ == "__main__":
    generate_manifest()
