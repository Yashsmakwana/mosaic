# MOSAIC Experiment 027 — Data Governance, Lineage & Eligibility Policy

**Experiment ID:** EXP-MOSAIC-027  
**Date:** 2026-10-11  
**Status:** Certified & Active  
**Governing Rule:** `[[RULE-CLOSED-LOOP-WRITEBACK-01]]`, `[[RULE-AGENT-OPTIMAL-GRAPH-01]]`  

---

## 1. Principles of Data Governance

MOSAIC EXP-027 operates under a strict data governance framework to ensure data diversity, architectural integrity, and absolute zero test-set leakage.

### Core Rules:
1. **Zero-Leakage Invariant:** Under no circumstances may any position matching a canonical 4-field FEN from the Sealed Test Benchmark ($N = 300$) or Calibrated Historical Benchmark ($N = 300$) enter training, validation tuning, threshold optimization, or feature selection.
2. **Provenance Distinction:** Every data record must explicitly record its origin (`source_type`):
   - `human_standard`: Real human game moves reflecting human behavioral priors.
   - `elite`: Grandmaster tournament play ($Elo \ge 2500$).
   - `puzzle`: Curated tactical problems with unique forcing solutions.
   - `engine_evaluated`: Supervised positions with explicit Stockfish centipawn evaluations.
3. **No False Equivalence:** A human-played move is never treated as proof of tactical soundness. Engine evaluations are treated as reference signals with explicit depth and confidence metadata, not infallible absolute truth.
4. **Reproducibility & Manifest Locking:** Every dataset, partition, and pair manifest is serialized with cryptographic hashes (SHA-256) and record counts before model training begins.

---

## 2. Partition Topology & Eligibility Matrix

| Partition Identifier | Sample Size ($N$) | Allowed Usage | Leakage Restriction | Source File |
| :--- | :---: | :--- | :--- | :--- |
| **Tactical Training Corpus** | 2,160 positions | Model training (backbone/value heads) | Zero overlap with Sealed Test & Historical | `experiments/exp027/data/train_tactical.jsonl` |
| **Tactical Validation Corpus**| 540 positions | Loss tracking, early stopping | Zero overlap with Sealed Test & Historical | `experiments/exp027/data/val_tactical.jsonl` |
| **Development Benchmark** | 100 positions | Hyperparameter search, margin $\gamma$ tuning | Disjoint from training and sealed test | `experiments/exp025/data/exp025_dev_benchmark.jsonl` |
| **Validation Benchmark** | 100 positions | Selector tuning, confidence threshold gating | Disjoint from training and sealed test | `experiments/exp025/data/exp025_val_benchmark.jsonl` |
| **Sealed Test Benchmark** | 300 positions | Single final evaluation of frozen checkpoint | **Strictly Forbidden from Training** | `experiments/exp025/data/exp025_sealed_test_benchmark.jsonl` |
| **Calibrated Historical** | 300 positions | Historical comparison and drift check | **Strictly Forbidden from Training** | `experiments/exp025/data/exp025_calibrated_historical_benchmark.jsonl` |

---

## 3. Contrastive Pair Construction Protocol

For a position $s$, a tactical contrastive pair is a triplet $(s, m_{\text{sound}}, m_{\text{blunder}})$ satisfying:
1. $m_{\text{sound}} \in \text{Legal}(s)$ and $m_{\text{blunder}} \in \text{Legal}(s)$ with $m_{\text{sound}} \neq m_{\text{blunder}}$.
2. $\text{CPL}(m_{\text{sound}}) \le 25.0\text{ cp}$ (or verified tactical puzzle solution).
3. $\text{CPL}(m_{\text{blunder}}) \ge 200.0\text{ cp}$ (or verified blunder with $\Delta\text{CPL} \ge 175.0\text{ cp}$).
4. Turn consistency: Child evaluations are transformed into root negamax perspective:
   $$v_{\text{root}}(m) = -v_\theta(s + m)$$
5. The pair must record confidence score $w_p \in [0.0, 1.0]$ based on evaluation depth and margin.

---

## 4. Exclusion Registry

Any candidate position meeting any of the following criteria is quarantined and excluded from training:
- Canonical 4-field FEN matches any of the 600 reserved benchmark positions.
- Invalid FEN or terminal board position (`is_game_over() == True`).
- Ambiguous puzzle solution (multiple conflicting best moves within 25 cp margin).
- Insufficient candidate move count ($< 2$ legal moves available).
