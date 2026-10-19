# MOSAIC v1.0.0 UCI Integration: Known Limitations & Behavioral Boundaries

This document formalizes the known protocol, architectural, and behavioral boundaries of the **MOSAIC v1.0.0** candidate under UCI execution.

---

## 1. Architectural & Search Boundaries

### 1.1 Truthful Fixed Depth Reporting (`depth 1`)
- **Limitation:** MOSAIC is an ultra-lightweight (1.94M parameter) SoftMoE policy-value leaf evaluator with a $K=5$ candidate generator. It does **not** perform recursive minimax alpha-beta tree search.
- **Protocol Impact:** The UCI adapter truthfully reports `info depth 1 seldepth 1` and nodes evaluated equal to the candidate pool size (typically 3–5).
- **GUI Behavior:** If a GUI requests `go depth 10` or `go movetime 10000`, the engine does not artificially stall or invent deep search statistics; it computes the move within ~30 ms and returns `bestmove`.

### 1.2 Time Control Agnosticism
- **Limitation:** MOSAIC does not dynamically allocate clock time based on `wtime`, `btime`, or `movestogo`.
- **Reason:** Every move takes a near-constant ~25–35 ms on CPU. Implementing artificial delays would degrade interactive responsiveness without improving chess play quality.

### 1.3 Unsupported UCI Commands
- **MultiPV:** Not supported (MOSAIC evaluates its candidate pool and selects top-1).
- **Pondering:** Supported syntactically (does not crash), but does not run continuous background tree search during opponent time.
- **Hash / Transposition Table:** MOSAIC runs purely feedforward without a persistent hash table.

---

## 2. Empirical Chess Playing Limitations (Certified in EXP-028 & EXP-029)

### 2.1 Candidate Pool Starvation (83.6% Bottleneck)
- **Observed Behavior:** The G1 Tactical Forcing candidate generator hard-caps candidate proposals to $K=5$. In complex positions requiring quiet defensive retreats or prophylactic king moves, sound moves may be pruned prior to neural ranking.

### 2.2 1-Ply SEE Checkmate Blindspot
- **Observed Behavior:** MOSAIC uses a 1-ply Static Exchange Evaluation (SEE) shield. Greedy captures that unpin or vacate an opponent mating line (e.g. `... Nxe4` allowing `Qxf7#`) pass the shield because the move itself gains material.

### 2.3 Repetition Oscillations in Quiet Positions
- **Observed Behavior:** In closed positions devoid of forcing tactics, MOSAIC possesses no internal repetition history memory. It may fall into cyclic rook or piece oscillations (e.g. `Rg8 - Rh8`) if the opponent does not force action.

### 2.4 Endgame Knowledge
- **Observed Behavior:** While basic promotions and king activity are playable, complex theoretical tablebase endgames (e.g. Philidor/Lucena rook endgames) are evaluated purely through compact neural weights without Syzygy tablebases.

---

## 3. Compatibility & GUI Notes

- **BanksiaGUI:** 100% compatible. Recommended registration via `mosaic_uci.bat`.
- **Arena / Cutechess / Scid vs PC:** 100% compatible. Ensure the working directory is set to `D:\Projects\mosaic\integrations\uci\`.
- **Windows Shell:** Using `mosaic_uci.bat` ensures the isolated `.venv` Python interpreter is invoked without depending on system PATH.
