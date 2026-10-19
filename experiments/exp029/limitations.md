# MOSAIC EXP-029 — Threats to Validity, Epistemic Bounds & Limitations

**Experiment ID:** EXP-MOSAIC-029  
**Candidate Target:** Frozen MOSAIC v1.0.0  
**Status:** Certified Methodological Assessment  

---

## 1. Threats to Internal Validity

### 1.1 Match Play Depth Calibration
- **Threat:** In Track C, opponent engines (Stockfish 19, Komodo Dragon 3.3) were calibrated to depth 3, and Lc0 was calibrated to nodes 30, to match MOSAIC's sub-40ms CPU inference time budget.
- **Impact:** While this equalized move latency, depth-3 engines exhibit unique low-depth tactical artifacts (e.g., reactive moves, susceptibility to shallow opening traps).
- **Epistemic Bound:** The 0-12 match result establishes that MOSAIC collapses against search-based adversaries under tactical complications, but cannot be used to estimate an official FIDE or ELO rating against full tournament engines.

### 1.2 Candidate Pool Truncation in Diagnostic Ground Truth
- **Threat:** When testing whether a move was sound, Stockfish multi-PV at depth 10 was used as the primary centipawn loss oracle.
- **Impact:** In deeply theoretical openings or closed endgames, depth-10 evaluations can fluctuate by 10–25 centipawns compared to depth-30 or tablebase evaluations.
- **Mitigation:** The consensus protocol used a conservative $25\text{ cp}$ threshold for soundness and cross-checked moves against Lc0 and Komodo Dragon to avoid single-engine evaluation anomalies.

---

## 2. Threats to External Validity

### 2.1 Sample Size Constraints ($N=120$ Stress Positions, $N=12$ Games)
- **Threat:** While Track A reproduced 600 benchmark positions, the multi-teacher Track B stress test was bounded to 120 curated positions (10 per category), and Track C to 12 match games.
- **Uncertainty Interval:** The 95% Wilson confidence interval for Track B sound move rate is $[40.39\%, 58.00\%]$.
- **Epistemic Bound:** Claims regarding category-level soundness (e.g., 80% in multiple sound moves vs 30% in hanging pieces) are based on $N=10$ per stratum and represent diagnostic indicators rather than broad population estimates.

### 2.2 Lack of Direct Human Study
- **Threat:** Track E evaluates human alignment using Maia 3 (79M) agreement (17.5%) and Otter Chess agreement (24.2%).
- **Epistemic Bound:** Agreement with a neural model trained on human Lichess games is an indirect proxy for human behavior. In strict accordance with the EXP-029 charter, **no claims of human engagement, fun, or aesthetic superiority are made** without empirical human subject trials.

---

## 3. Epistemic Separation: Correlation vs Causation

- **Verified Causal Claim:** Candidate generator G1 truncation caused 83.6% of Track B failures. This is causally verified because inspecting G1's candidate pool proves that the sound move was absent from the input passed to the ranker.
- **Verified Causal Claim:** Single-ply SEE shield caused the match checkmate blunders. This is causally verified because the SEE calculation returned $+100$ while the actual board state allowed mate-in-1.
- **Correlational Observation:** The SoftMoE value head's preference for aggressive piece play correlates with Komodo Dragon's move distribution (29.2% agreement), but whether this arises from shared feature representations or training distribution overlap remains an open hypothesis.

---

## 4. Hardware and Runtime Boundaries

- All experiments were conducted on a single host machine: Intel Core i7-1255U (10 cores, 12 threads), 16GB RAM, Windows 11 AMD64, PyTorch CPU backend.
- Future deployment to Seeed XIAO ESP32-S3 was deliberately deferred, as memory footprint ($7.4\text{ MB}$) and working set ($260\text{ MB}$) currently exceed ESP32-S3 SRAM constraints.
