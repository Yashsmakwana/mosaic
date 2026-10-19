# MOSAIC EXP-028 — Official Release Decision Record

**Document ID:** ADR-MOSAIC-028-V1-RELEASE  
**Date:** 2026-10-11  
**Status:** ACCEPTED (CONDITIONAL GO)  
**Release Target:** MOSAIC v1.0.0  
**Candidate Checkpoint:** `MOSAIC-v1-candidate-exp027.pt`  
**Verified SHA-256:** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`

---

## 1. Context and Problem Statement

Following 27 experimental cycles (EXP-001 through EXP-027), the MOSAIC research program reached its release certification milestone. The objective of MOSAIC is not to replicate conventional brute-force chess engines (such as Stockfish), but to produce a lightweight, expressive, and tactically grounded chess intelligence capable of engaging human play under severe resource constraints (laptop CPU inference and future microcontroller targets).

EXP-027 trained candidate `MOSAIC-v1-candidate-exp027.pt` using a multi-objective tactical contrastive loss ($T3$) combining smooth L1 value regression, confidence-weighted contrastive margin separation, and policy cross-entropy.

The purpose of EXP-028 is to execute an independent release verification audit to certify whether this candidate is fit for official release as **MOSAIC v1.0.0**, or whether the release should be blocked or restricted.

---

## 2. Decision

The certification committee hereby authorizes the release of **MOSAIC v1.0.0** under the status:

**`CONDITIONAL GO — CANDIDATE VALID, RELEASE CLAIMS RESTRICTED`**

### Release Authorization Conditions:
1. **Candidate Weights Frozen:** Checkpoint `MOSAIC-v1-candidate-exp027.pt` is officially ratified and copied to `releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt` without retraining or parameter alteration.
2. **Restricted Claims Boundary:**
   - **Allowed Claims:**
     - Lowest median centipawn loss in MOSAIC history: **165.0 cp** on pristine Sealed Test ($N = 300$) and **485.5 cp** on Calibrated Historical ($N = 300$).
     - Responsive laptop CPU inference: **28.5 ms mean latency** (P50: 28.6 ms, P95: 50.3 ms), well below the 100 ms SLA.
     - Ultra-compact footprint: **7.43 MB** disk size, **1,939,078 parameters**, and **267.1 MB** peak process RSS (+71.5 MB net over base Python runtime).
     - 100% legal move guarantee and deterministic execution ($T=0$).
     - Effective candidate generation and multi-signal confidence ranking: Sound candidate coverage of **79.67%** in G1 pool and **26.67%** exact match to Stockfish best move.
   - **Prohibited Claims:**
     - Claiming that contrastive training produced a statistically significant lift in top-1 sound-move rate over the frozen S3 heuristic baseline ($\Delta = +0.00\%$, $p = 0.81366$, 95% CI $[-2.67\%, +2.67\%]$).
     - Claiming tactical invulnerability or master-level engine strength (mate-blunder rate is 30.67% due to 0-ply ranker horizons).

---

## 3. Evaluation of Alternatives

| Option Considered | Decision | Rationale |
| :--- | :--- | :--- |
| **Option A: Unconditional GO** | **REJECTED** | Unconditional GO would imply that all gates passed without caveat. Gate D failed formal statistical significance ($\Delta = 0.00\%$), and Gate H revealed a 30.67% mate-blunder rate. Releasing without claim restrictions would violate scientific integrity. |
| **Option B: CONDITIONAL GO** | **ACCEPTED** | The model achieves the core architectural objectives of MOSAIC: fast inference (28 ms), compact footprint (7.4 MB), record-low median CPL (165 cp), 100% legal play, and clean reproducibility. Restricting claims honestly conveys its true performance envelope. |
| **Option C: NO-GO (Block Release)** | **REJECTED** | The candidate suffers no code defects, zero data corruption, zero benchmark leakage, and 100% functional reliability. Blocking release would ignore substantial Pareto improvements over the S0 search baseline (382 cp lower median CPL, 3.5x lower latency). |

---

## 4. Consequences and Governance

### Positive Consequences:
- Provides a stable, versioned, immutable baseline (`v1.0.0`) for all future research and embedded microcontroller porting.
- Establishes a permanent benchmark and data-provenance standard in the AGY Knowledge Vault.
- Delivers a clean, pip-installable or standalone module `MosaicEngine` for external chess GUIs.

### Negative / Limiting Consequences:
- Users and developers must be cautioned that MOSAIC v1.0.0 will occasionally hang tactical pieces or overlook mate threats in sharp tactical positions where material captures are available.
- Applications requiring tournament-grade tactical play must run MOSAIC alongside an external tactical verification filter or deeper minimax search (deferred to MOSAIC v2).

---

## 5. Formal Release Sign-Off

- **Lead Auditor & Scribe:** Antigravity Research Engine
- **Repository Root:** `D:\Projects\mosaic`
- **Knowledge Vault:** `D:\Projects\AGY_Knowledge_Vault`
- **Target Distribution:** `releases/mosaic-v1.0.0/`
- **Status:** **RELEASE AUTHORIZED (CONDITIONAL GO)**
