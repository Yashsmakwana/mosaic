# MOSAIC EXP-029 — Teacher Evaluation & Calibration Protocol

**Experiment ID:** EXP-MOSAIC-029  
**Candidate Under Evaluation:** Frozen MOSAIC v1.0.0 (`77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`)  
**Scope:** Multi-perspective stress testing across 5 diverse chess evaluation paradigms  

---

## 1. Teacher Panel Roles & Operating Configurations

### T1 — Stockfish 19 Universal
- **Paradigm:** Deep Alpha-Beta Minimax with Classical Piece-Square/King Safety heuristics and Massive NNUE Evaluation.
- **Role:** Hard tactical and positional verification oracle. Used to expose missed tactical shots, calculate multi-ply refutations, and compute centipawn loss ($CPL$).
- **Search Budget:** Fixed `depth = 12` (or `time = 1.0s` in deep analysis).
- **Output Metrics:** Best move (`pv[0]`), evaluation in centipawns or mate score (`score.cp` / `score.mate`), principal variation.
- **Known Biases:** Optimizes exclusively for theoretical game outcome; dislikes human-intuitive speculative attacks that have deep, computer-only refutations.

### T2 — Leela Chess Zero (Lc0 v0.32.1 CPU DNNL)
- **Paradigm:** Monte Carlo Tree Search (MCTS) guided by deep neural policy and value heads (network `791556.pb.gz`).
- **Role:** Deep neural positional authority. Evaluates win/draw/loss probability distributions and strategic piece harmony rather than brute-force tree pruning.
- **Search Budget:** Fixed `nodes = 100` on CPU DNNL backend.
- **Output Metrics:** MCTS preferred move, Q-value (centipawn equivalent), policy prior distribution.
- **Known Biases:** May undervalue sharp single-line tactical shots if tree visit count is low; excels in closed maneuvering and long-term piece sacrifices.

### T3 — Maia 3 (79M Transformer)
- **Paradigm:** Pure Human Behavioral Transformer trained on millions of Lichess human games across rating tiers.
- **Role:** Human-move alignment benchmark. Used to measure whether MOSAIC plays natural, intuitive moves that human players choose.
- **Inference Budget:** Zero-search greedy/argmax direct forward pass on PyTorch CPU backend.
- **Context:** Elo rating conditioning: `self_elo = 1900`, `oppo_elo = 1900`, board history buffer = 8 positions.
- **Known Biases:** Learns human cognitive biases, including typical human tactical blunders and time-trouble panics; not a chess-strength oracle.

### T4 — Otter Chess (15.3M ResNet-Attention)
- **Paradigm:** Compact hybrid CNN-Attention policy model trained on high-level human blitz games.
- **Role:** Independent compact neural policy perspective. Represents modern lightweight policy distillation.
- **Inference Budget:** Zero-search direct forward pass on PyTorch CPU backend.
- **Context:** Active Elo bucket = 10 (2000+ rating), time control bucket = 4 (blitz/rapid).
- **Known Biases:** Favors aggressive, active piece play typical of blitz chess; compact capacity means complex multi-piece defenses can be missed.

### T5 — Komodo Dragon 3.3
- **Paradigm:** Commercial Grandmaster-tuned hybrid Alpha-Beta/MCTS engine with NNUE evaluation.
- **Role:** Adversarial match opponent and independent positional judge. Dragon is renowned for aggressive piece activity and human-style dynamic piece play.
- **Search Budget:** Fixed `depth = 10` in analysis, calibrated 5s/game or 30s/game in match play.
- **Output Metrics:** Best move, score in cp, dynamic positional evaluation.
- **Known Biases:** Proprietary search heuristics tuned for practical tournament play rather than pure mathematical verification.

---

## 2. Calibrated Status & Consensus Taxonomy

In accordance with Section 7 of the EXP-029 charter, naive majority voting is strictly prohibited. Every move evaluated in the stress test is categorized into one of six calibrated states based on empirical Stockfish and multi-teacher analysis:

| Status | Exact Definition | Operational Criteria |
| :--- | :--- | :--- |
| **`SOUND`** | Move does not lose significant evaluation compared to the optimal line. | Stockfish $\Delta CPL \le 25\text{ cp}$ at depth 12. |
| **`BEST_SUPPORTED`** | The objectively highest-ranking move identified by the teacher panel. | Stockfish top move ($\Delta CPL = 0\text{ cp}$) supported by at least one other teacher (Lc0 or Dragon). |
| **`PLAYABLE_ALTERNATIVE`** | Viable strategic move that preserves dynamic equality or advantage, though not top-1 engine choice. | $25\text{ cp} < \Delta CPL \le 75\text{ cp}$, and endorsed by Maia3, Otter, or Lc0 as top-2 candidate. |
| **`DUBIOUS`** | Move concedes a noticeable positional or material deficit. | $75\text{ cp} < \Delta CPL \le 300\text{ cp}$. |
| **`TACTICALLY_REFUTED`** | Move blunders decisive material or allows a forced checkmate. | $\Delta CPL > 300\text{ cp}$ or allows forced mate in $\le 5$ plies. |
| **`UNRESOLVED`** | Teachers sharply disagree and tactical depth is insufficient to prove refutation. | Disagreement $> 200\text{ cp}$ between engines without forced tactical resolution within 12 plies. |

---

## 3. Teacher Independence & Epistemic Boundaries

1. **NNUE vs Alpha-Zero:** Stockfish and Dragon both use Alpha-Beta with NNUE, but differ fundamentally in search pruning, search extensions, and eval feature architectures.
2. **Transformer vs Search:** Maia 3 and Otter use zero-search policy projections, capturing pattern recognition without tactical lookahead.
3. **MCTS vs Minimax:** Lc0 uses pure tree search guided by policy priors and value heads, yielding completely distinct move valuations in quiet positions compared to Alpha-Beta.
4. **Epistemic Rule:** An agreement between Stockfish and Dragon is an *Alpha-Beta consensus*. An agreement between Stockfish and Lc0 is a *Deep Chess consensus*. An agreement between MOSAIC and Maia 3 is a *Human-Intuitive alignment*.

---

## 4. Hardware and Inference SLA

All evaluations run on the verified host CPU environment:
- Processor: 12th Gen Intel Core i7-1255U (10 cores, 12 threads)
- Threads per engine: 2 threads allocated for UCI engines to avoid thread contention and thermal throttling.
- Max latency per position per teacher: $\le 1.5\text{ seconds}$.
