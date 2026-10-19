"""Extracts and sets up local engine runtimes from Assets/ into runtime/."""

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "Assets"
RUNTIME_DIR = ROOT / "runtime"


def setup_stockfish() -> Path:
    sf_zip = ASSETS_DIR / "stockfish-windows-x86-64-universal.zip"
    target_dir = RUNTIME_DIR / "engines" / "stockfish"
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Extracting Stockfish from {sf_zip.name}...")
    with zipfile.ZipFile(sf_zip, "r") as z:
        z.extractall(target_dir)

    # Locate executable
    for ext in target_dir.rglob("*.exe"):
        if "stockfish" in ext.name.lower():
            print(f"[+] Stockfish executable ready: {ext}")
            return ext
    raise FileNotFoundError("Stockfish executable not found after extraction")


def setup_lc0() -> Path:
    lc0_cuda_zip = ASSETS_DIR / "lc0-v0.32.1-windows-gpu-nvidia-cuda12.zip"
    target_dir = RUNTIME_DIR / "engines" / "lc0"
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Extracting Lc0 (CUDA 12) from {lc0_cuda_zip.name}...")
    with zipfile.ZipFile(lc0_cuda_zip, "r") as z:
        z.extractall(target_dir)

    # Setup networks directory and link BT4 network without duplicating 335MB
    networks_dir = target_dir / "networks"
    networks_dir.mkdir(parents=True, exist_ok=True)
    bt4_src = ASSETS_DIR / "BT4-1024x15x32h-swa-6147500.pb.gz"
    bt4_dest = networks_dir / "BT4-1024x15x32h-swa-6147500.pb.gz"

    if bt4_src.exists() and not bt4_dest.exists():
        try:
            os.link(bt4_src, bt4_dest)
            print(f"[+] Hard-linked BT4 network to {bt4_dest}")
        except Exception:
            try:
                os.symlink(bt4_src, bt4_dest)
                print(f"[+] Symlinked BT4 network to {bt4_dest}")
            except Exception:
                # If neither link succeeds, just point to bt4_src
                print(f"[!] Using direct path to {bt4_src}")

    # Also extract CPU build into lc0_cpu for diagnostic fallback if needed
    lc0_cpu_zip = ASSETS_DIR / "lc0-v0.32.1-windows-cpu-dnnl.zip"
    if lc0_cpu_zip.exists():
        cpu_dir = RUNTIME_DIR / "engines" / "lc0_cpu"
        cpu_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(lc0_cpu_zip, "r") as z:
            z.extractall(cpu_dir)
        print(f"[+] Extracted diagnostic Lc0 CPU build to {cpu_dir}")

    exe = target_dir / "lc0.exe"
    if exe.exists():
        print(f"[+] Lc0 executable ready: {exe}")
        return exe
    raise FileNotFoundError("lc0.exe not found after extraction")


def main() -> None:
    print("=" * 60)
    print("        MOSAIC RUNTIME ASSETS SETUP")
    print("=" * 60)
    setup_stockfish()
    setup_lc0()
    print("\n[SUCCESS] Runtime engine assets setup complete.")


if __name__ == "__main__":
    main()
