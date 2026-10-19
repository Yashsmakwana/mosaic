#!/usr/bin/env python3
"""Script to validate processed dataset files against the official JSON schema."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mosaic.cli import validate_dataset

if __name__ == "__main__":
    validate_dataset.main(sys.argv[1:])
