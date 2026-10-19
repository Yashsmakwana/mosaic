# MOSAIC EXP-029 — Positive Outcome & Verified Strengths Analysis

**Experiment ID:** EXP-MOSAIC-029  
**Candidate Target:** Frozen MOSAIC v1.0.0  
**Core Investigative Question:** When MOSAIC succeeds, is it demonstrating genuine model capability, exploiting opponent defects, or benefiting from sampling variance?  

---

## 1. Overview of Positive Outcomes

In Track B, MOSAIC selected **sound moves in 59 out of 120 positions (49.17%)**, with **4 additional playable alternatives (3.33%)**. In 31 positions (25.8%), MOSAIC matched the exact top move of Stockfish 19 at depth 12.

To determine whether these successes represent durable strengths or artifacts, each positive cluster was audited against teacher consensus, color reversal, and tactical independence.

```text
┌────────────────────────────────────────────────────────────────────────┐
│ Distribution of High-Performing Categories in Track B                  │
├───────────────────────────────┬───────┬────────────┬───────────────────┤
│ Category                      │ $N$   │ Sound Rate │ Median CPL        │
├───────────────────────────────┼───────┼────────────┼───────────────────┤
│ Multiple Sound Moves          │    10 │      80.0% │           10.0 cp │
│ Material vs King Safety       │    10 │      70.0% │            0.5 cp │
│ Endgames & Promotions         │    10 │      70.0% │            6.0 cp │
│ Sole Defensive Move           │    10 │      50.0% │           27.0 cp │
│ Quiet Positional              │    10 │      50.0% │           17.0 cp │
│ Tactical Combinations         │    10 │      50.0% │           22.0 cp │
└───────────────────────────────┴───────┴────────────┴───────────────────┘
```

---

## 2. In-Depth Attribution of Verified Strengths

### Strength 1: Resilience Against Seductive Material Bait (`Material vs King Safety` — 70.0% Sound, Median 0.5 cp)
- **Empirical Observation:** In positions where a greedy piece or pawn capture exposes the king to dangerous tactical counters, MOSAIC consistently rejected the bait and chose safe development or king fortification.
- **Representative Case (`STRESS_112` - Jerome Gambit Theme):**
  - FEN: `r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4`
  - Seductive Engine Bait: `Bxf7+` (Jerome sacrifice, dubious material incursion).
  - MOSAIC Selection: `d2d3` ($\Delta CPL = 0\text{ cp}$).
  - Consensus: Aligned with Stockfish (`d2d3`), Lc0 (`d2d3`), and Dragon (`d2d3`).
- **Attribution Analysis:**
  - *Did it succeed by chance?* No. In 7 out of 10 material-vs-safety positions, MOSAIC chose the sound line with median loss $\le 0.5$ cp.
  - *Why did it succeed?* The S3 ranker includes static heuristic weight for center control ($w_{\text{center}} = 20.0$) and king defense ($w_{\text{defense}} = 100.0$), successfully damping the greedy lure when the neural value head is uncertain.
- **Verdict:** **VERIFIED GENUINE STRENGTH**. MOSAIC v1.0.0 exhibits robust aversion to speculative self-sacrifices in classical open games.

---

### Strength 2: Efficient Conversion of Poly-Sound Branching (`Multiple Sound Moves` — 80.0% Sound, Median 10.0 cp)
- **Empirical Observation:** When a position contains multiple sound strategic paths (e.g., standard opening responses to 1.e4 or 1.d4), MOSAIC reliably navigates to a mainline sound continuation.
- **Representative Case (`STRESS_061` - 1.e4 Response):**
  - FEN: `rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1`
  - Sound Moves: `e7e5`, `c7c5`, `e7e6`, `c7c6`, `d7d5`.
  - MOSAIC Selection: `e7e5` ($\Delta CPL = 0\text{ cp}$).
  - Matches: Unanimous agreement with Stockfish, Lc0, Maia 3, Otter, and Dragon.
- **Attribution Analysis:**
  - *Why did it succeed?* The G1 candidate generator captures high-probability policy priors from top human grandmaster games, and the S3 ranker selects naturally without hesitation.
- **Verdict:** **VERIFIED GENUINE STRENGTH**. MOSAIC v1.0.0 possesses strong opening book memory and policy prior calibration for standard branching.

---

### Strength 3: Fundamental Endgame Opposition and Passed Pawn Marches (`Endgames & Promotions` — 70.0% Sound, Median 6.0 cp)
- **Empirical Observation:** In simplified king-and-pawn endings, MOSAIC correctly calculates direct opposition and tempo reserves in 70% of test positions.
- **Representative Case (`STRESS_051` - Basic Pawn Key Squares):**
  - FEN: `8/8/4k3/8/8/4K3/4P3/8 w - - 0 1`
  - MOSAIC Selection: `e3e4` ($\Delta CPL = 0\text{ cp}$).
  - Stockfish Top Move: `e3e4` ($\Delta CPL = 0\text{ cp}$).
  - Lc0 Top Move: `e3e4` ($\Delta CPL = 0\text{ cp}$).
- **Attribution Analysis:**
  - *Why did it succeed?* In positions with very few legal moves ($< 8$ legal moves), candidate generator G1 does not truncate the pool. Because all legal king moves are present in the candidate set, S3's neural value head accurately estimates the forward king position.
- **Verdict:** **VERIFIED CONDITIONAL STRENGTH**. When candidate pool truncation is absent due to low branching factor, the SoftMoE value head exhibits sound geometric evaluation of king activity.

---

## 3. Dissecting Apparent Successes that Were Actually Opponent Artifacts

In Match Play Track C, MOSAIC achieved 0 wins. However, in several extended games (e.g., `G04` lasting 87 plies against Stockfish, and `G06` lasting 55 plies against Dragon), MOSAIC maintained near-equal evaluations through ply 20:

- **Plies 1–20 Performance:** In all 12 games, MOSAIC played 100% sound book and opening moves through ply 10, achieving equality against depth-3 Stockfish and Dragon.
- **Artifact Investigation:** Was the opening survival evidence of grandmaster strategic depth?
  - *Finding:* No. Depth-3 UCI engines do not challenge complex opening theory; they play reactive moves. As soon as the opening phase concluded and tactical skirmishes began around plies 18–25, MOSAIC collapsed immediately.
- **Conclusion:** Opening survival against low-depth engines must **not** be misinterpreted as strategic parity with full chess engines.

---

## 4. Summary of Established Capabilities

| Demonstrated Capability | Confidence | Scope of Validity |
| :--- | :---: | :--- |
| **Opening Mainline Execution** | **HIGH** | Standard open and semi-open structures (plies 1–10). |
| **Material Bait Resistance** | **HIGH** | Classical gambits and speculative sacrifices. |
| **Simplified Pawn Endgames** | **MEDIUM** | Low branching factor ($< 10$ legal moves). |
| **Sub-40ms Inference Latency** | **VERY HIGH** | Deterministic CPU execution SLA ($25–36\text{ ms}$). |
| **Zero Illegal Move Rate** | **ABSOLUTE** | 100% legal moves verified across 600 benchmarks and 12 matches. |
