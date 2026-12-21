#!/usr/bin/env python3
"""Script to run multi-engine analysis across extracted positions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mosaic.cli import analyze

if __name__ == "__main__":
    analyze.main(sys.argv[1:])
