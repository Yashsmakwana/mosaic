# MOSAIC Experiment 023 — Candidate Coverage Report

## Executive Summary

Phase B directly answers the central question of MOSAIC's tactical failure attribution:
**When MOSAIC makes an objectively poor move, was a sufficiently strong alternative available in its candidate set?**

### Key Findings:
- **Native Candidate Pool Coverage:** A sound move ($CPL \le 25\text{ cp}$) is present in MOSAIC's native candidate pool (Top-3 policy + forcing expansions) in **72.7% of positions** (69.7% exact best move coverage).
- **Policy Prior Top-5 Coverage:** The raw policy prior alone contains a sound move in **23.0% of positions**, whereas Top-1 policy coverage is only **7.3%**.
- **Forcing Expansion Contribution:** Forcing check and capture expansion adds **+57.3% sound move coverage** beyond the top-3 prior, confirming its vital role in tactical puzzle discovery.
- **Candidate Generation Ceiling:** In **26.3% of independent positions**, MOSAIC's candidate pool contains **zero sound moves**, establishing a hard ceiling that cannot be overcome by tree search or value reranking without candidate generator improvements.

---

## Candidate Coverage by Candidate Set Size

| Candidate Set Definition | Sound Move Coverage (%) | Exact Best Move Coverage (%) |
| :--- | :---: | :---: |
| Top-1 Policy (Greedy Argmax) | 7.3% | 7.3% |
| Top-2 Policy Prior | 12.7% | — |
| Top-3 Policy Prior | 15.3% | — |
| Top-5 Policy Prior | 23.0% | — |
| Top-10 Policy Prior | 34.3% | — |
| Forcing Moves Only (Checks + Captures) | 57.3% | — |
| **Native Expanded Candidate Pool (Top-3 + Forcing)** | **72.7%** | **69.7%** |

---

## Tolerance Spectrum on Native Candidate Pool

| Tolerance Threshold | Description | Positions Satisfying (%) |
| :--- | :--- | :---: |
| $CPL = 0\text{ cp}$ | Exact reference engine best move present | 70.7% |
| $CPL \le 25\text{ cp}$ | Preregistered sound move present | 73.7% |
| $CPL \le 50\text{ cp}$ | Playable alternative present | 74.3% |
| $CPL \le 100\text{ cp}$ | Minor inaccuracy threshold | 75.3% |
| $CPL > 25\text{ cp}$ | **Generation Failure (Zero sound moves in pool)** | **26.3%** |

---

## Breakdown by Tactical Category

| Category | Positions ($N$) | Native Pool Coverage (%) | Top-5 Policy Coverage (%) | Median Best CPL (cp) |
| :--- | :---: | :---: | :---: | :---: |
| puzzle_independent | 260 | 71.2% | 19.2% | 0.0 |
| counterfactual_pair | 40 | 82.5% | 47.5% | 0.0 |