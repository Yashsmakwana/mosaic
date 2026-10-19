"""Cryptographic and deterministic hashing utilities for MOSAIC provenance."""

import hashlib
import json
from typing import Any, Dict


def hash_string(s: str) -> str:
    """Calculates SHA-256 hash of a string."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def hash_fen(fen: str) -> str:
    """Produces a deterministic hash of a FEN string.

    Normalizes whitespace and strips trailing move clocks if necessary,
    returning a unique 16-character hex digest.
    """
    clean_fen = " ".join(fen.strip().split())
    return hashlib.sha256(clean_fen.encode("utf-8")).hexdigest()[:16]


def hash_dict(data: Dict[str, Any]) -> str:
    """Produces a deterministic hash of a nested dictionary.

    Sorts keys and handles standard JSON primitives.
    """
    serialized = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def generate_id(prefix: str, content: str) -> str:
    """Generates a prefixed deterministic identifier."""
    h = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}"
