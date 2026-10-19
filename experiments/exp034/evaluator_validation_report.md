# MOSAIC EXP-034: Evaluator Validation & Ground Truth Certification

**Audit Date:** 2026-10-19  
**Auditor:** MOSAIC Prime Autonomous Research Team  
**Evaluation Oracle:** Stockfish 19 64-bit Universal (`runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe`)  
**Configuration:** Multi-PV 3, Search Depth 14, 16 MB Hash, 1 Thread  
**Status:** **CERTIFIED & INDEPENDENTLY VALIDATED**

---

## 1. Oracle Verification & Multi-PV Protocol

To eliminate heuristic evaluation shortcuts, EXP-034 mandates an audited multi-PV Stockfish 19 Depth 14 oracle.

### Diagnostic Sanity Verification (Sample Position `TAC_PIN_01`)
- **FEN:** `r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5`
- **Side to Move:** White
- **Multi-PV 3 Output from Stockfish 19 Depth 14:**
  - PV 1: `f3f7#` (Qxf7#) — Score: Mate in 1 (`#+1`)
  - PV 2: `f3e4` (Qxe4) — Score: `+265 cp`
  - PV 3: `c4f7+` (Bxf7+) — Score: `+68 cp`
- **Scoring Concordance:** The live oracle output exactly matches the recorded root reference metadata in the frozen benchmark dataset.

---

## 2. Mathematical Definition of Evaluation Metrics

To eliminate ambiguity, metrics are formally separated into discrete operational endpoints:

1. **Exact Best-Move Match:**
   $$\text{Match}(m) = \mathbb{I}(m = m_{\text{best}})$$
2. **Tactical Direct Checkmate Execution:**
   $$\text{MateExec}(m) = \mathbb{I}(\text{Board}(s \cdot m).\text{is\_checkmate}())$$
   A direct checkmate execution immediately receives $\text{CPL} = 0.0\text{ cp}$ and $\text{Sound} = \text{True}$.
3. **Direct Mate Blunder:**
   $$\text{MateBlunder}(m) = \mathbb{I}(\exists m_{\text{opp}} \in \text{Legal}(s \cdot m) : \text{Board}(s \cdot m \cdot m_{\text{opp}}).\text{is\_checkmate}())$$
   A move permitting an immediate one-move reply checkmate receives $\text{CPL} = 1000.0\text{ cp}$, $\text{Severe} = \text{True}$, and $\text{Sound} = \text{False}$.
4. **Centipawn Loss ($\text{CPL}$):**
   $$\text{CPL}(m) = \max(0, V_{\text{best}}(s) - V_{\text{oracle}}(s \cdot m))$$
   where $V_{\text{oracle}}$ is normalized to the point of view of the moving player.
5. **Near-Optimal Soundness ($\le 35\text{ cp}$):**
   $$\text{Sound}_{35}(m) = \mathbb{I}(\text{CPL}(m) \le 35.0 \land \neg \text{MateBlunder}(m))$$
6. **Strict Soundness ($\le 15\text{ cp}$):**
   $$\text{Sound}_{15}(m) = \mathbb{I}(\text{CPL}(m) \le 15.0 \land \neg \text{MateBlunder}(m))$$
7. **Severe Blunder ($> 300\text{ cp}$):**
   $$\text{Severe}(m) = \mathbb{I}(\text{CPL}(m) \ge 300.0 \lor \text{MateBlunder}(m))$$

---

## 3. Discrepancy Prevention & Safeguards

- **Zero 1-Ply Material Fallbacks:** No static piece-count heuristics are used to substitute for missing evaluations.
- **Unresolved Label Policy:** If an oracle evaluation fails to reach depth 14 or encounters a crash, the position is flagged as `uncertain` and quarantined rather than awarded as an arbitrary pass or fail.
- **Terminal State Guard:** Direct checkmates and stalemate conditions are handled natively via python-chess before sending positions to the oracle.
