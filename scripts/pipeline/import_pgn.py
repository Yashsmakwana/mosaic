#!/usr/bin/env python3
"""Script to import a PGN file into the raw archive."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import click
from mosaic.cli import import_pgn

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/pipeline/import_pgn.py <path_to_pgn>")
        sys.exit(1)
    import_pgn.main(sys.argv[1:])
