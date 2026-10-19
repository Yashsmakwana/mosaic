#!/usr/bin/env python3
"""Script to verify runtime tools, engine binaries, weights, and API credentials."""

import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mosaic.cli import env_check

if __name__ == "__main__":
    env_check()
