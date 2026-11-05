"""
MOSAIC EXP-036 Dataset Manifest and Zero-Leakage Audit
Audits SHA-256 hashes, position counts, and FEN uniqueness across:
1. benchmark_80.jsonl
2. expanded_sacrifice_suite.jsonl
3. closed_structure_suite.jsonl
"""

import json
import hashlib
from pathlib import Path

WORKSPACE_ROOT = Path("D:/Projects/mosaic")
DATASETS_DIR = WORKSPACE_ROOT / "experiments/exp036/datasets"

suites = {
    "benchmark_80.jsonl": DATASETS_DIR / "benchmark_80.jsonl",
    "expanded_sacrifice_suite.jsonl": DATASETS_DIR / "expanded_sacrifice_suite.jsonl",
    "closed_structure_suite.jsonl": DATASETS_DIR / "closed_structure_suite.jsonl"
}

print("=" * 80)
print("EXP-036 DATASET INTEGRITY & ZERO-LEAKAGE AUDIT")
print("=" * 80)

fens_by_suite = {}
suite_hashes = {}

for sname, spath in suites.items():
    assert spath.exists(), f"File missing: {spath}"
    raw = spath.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    suite_hashes[sname] = (h, len(raw))
    
    records = [json.loads(line) for line in spath.read_text(encoding="utf-8").splitlines() if line.strip()]
    fens = [r["fen"] for r in records]
    
    # Internal duplicate check
    assert len(fens) == len(set(fens)), f"Duplicate FENs within {sname}!"
    fens_by_suite[sname] = set(fens)
    print(f"Suite: {sname:<30} | Records: {len(records):<3} | SHA256: {h[:16]}... | Bytes: {len(raw)}")

# Cross-suite leakage check
print("\nCross-Suite FEN Overlap / Leakage Check:")
snames = list(suites.keys())
no_leakage = True
for i in range(len(snames)):
    for j in range(i + 1, len(snames)):
        s1, s2 = snames[i], snames[j]
        overlap = fens_by_suite[s1].intersection(fens_by_suite[s2])
        if overlap:
            print(f"  [FAIL] Overlap between {s1} and {s2}: {len(overlap)} FENs: {overlap}")
            no_leakage = False
        else:
            print(f"  [PASS] Zero overlap between {s1} and {s2} (0 shared FENs)")

if no_leakage:
    print("\n[VERIFIED] All datasets are 100% disjoint with zero cross-contamination.")
