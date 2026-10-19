#!/usr/bin/env python3
"""Script to run the LLM meta-evaluator across interim engine annotations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mosaic.cli import meta_evaluate

if __name__ == "__main__":
    meta_evaluate.main(sys.argv[1:])
