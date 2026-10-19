#!/usr/bin/env python3
"""Script to extract positions from raw PGN files into interim storage."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mosaic.cli import generate_positions

if __name__ == "__main__":
    generate_positions.main(sys.argv[1:])
