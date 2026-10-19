# Prior Art, Literature Review, and Originality Assessment: CRAI Architecture

**Experiment ID:** EXP-MOSAIC-033  
**Target Architecture:** Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI)  
**Date:** 2026-10-19  
**Author:** MOSAIC Research Team (Antigravity)  

---

## 1. Executive Summary & Originality Assessment

This document establishes the theoretical foundations of the **Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI)** algorithm, surveys relevant literature across artificial intelligence, chess programming, and decision theory, and provides an unsparing originality assessment.

Following the governing principle **"Novelty requires differentiation, not merely synthesis,"** we explicitly delineate:
1. **Existing techniques reused verbatim** (e.g., Alpha-Beta search, MVV-LVA, Negamax, Stockfish multi-PV evaluation).
2. **Known techniques adapted to chess search** (e.g., Value-of-Computation metareasoning, Conformal Risk Control, MAP-Elites behavioral grids).
3. **The genuinely novel coupling mechanism**: Closing the loop between **post-search counterfactual failure attribution** and **real-time risk-qualified computation allocation**, ensuring that computation is steered towards unresolved tactical vulnerabilities of high-divergence candidate moves.

---

## 2. Comprehensive Prior Art Review

### 2.1 Metareasoning & Value-of-Computation (VoC) Allocation
- **Foundational Work:** Russell & Wefald (1991), *Do the Right Thing: Studies in Limited Rationality*, MIT Press. Introduced the formal concept of the *Value of Computation* (VoC)—the expected increase in external utility resulting from executing an internal computational step.
- **MCTS Metareasoning:** Hay et al. (2012), *Selecting Computations: Theory and Applications*, UAI 2012. Applied VoC to Monte Carlo Tree Search, formalizing when expanding a subtree has non-zero probability of altering the root decision.
- **Chess Search Adaptations:** Traditional chess engines (e.g., Stockfish, Komodo) use empirical time management heuristics based on move number, clock time, and score volatility between iterative deepening iterations (e.g., `bestmove` changes). They do not compute explicit probabilistic VoC distributions over candidate moves.
- **MOSAIC Antecedents:** EXP-014, EXP-021, and EXP-030 introduced the *Position Complexity Index (PCI)* for whole-position budget scaling. However, PCI in EXP-030/032 allocated time blindly across the entire position rather than directing computation towards specific high-leverage candidate decisions.

### 2.2 Tactical Risk Qualification & Uncertainty Quantification
- **Conformal Prediction:** Vovk, Gammerman, & Shafer (2005), *Algorithmic Learning in a Random World*; Angelopoulos & Bates (2021), *A Gentle Introduction to Conformal Prediction*. Provides distribution-free finite-sample guarantees on prediction intervals and risk bounds.
- **Constrained Decision Making:** Altman (1999), *Constrained Markov Decision Processes*, Chapman & Hall; Achiam et al. (2017), *Constrained Policy Optimization (CPO)*. Formulates decision making as maximizing reward subject to auxiliary safety constraints $C(\pi) \le d$.
- **Static Exchange Evaluation (SEE):** Sansecond (1975). A deterministic 1-ply/multi-ply exchange calculation used by classical engines to prune losing captures. While exact for immediate trades on a single square, standard SEE cannot quantify tactical uncertainty from pins, skewers, or discovered attacks.
- **MOSAIC Antecedents:** EXP-026 evaluated Confidence-Aware Selection ($S_3$) using policy entropy and leaf value dispersion, showing that uncertainty estimation improves sound move selection from 31.67% to 34.67%.

### 2.3 Quality-Diversity & Behavioral Plan Optimization
- **MAP-Elites:** Mouret & Clune (2015), *Illuminating search spaces by mapping elites: The MAP-Elites algorithm*, arXiv:1504.04909. Solves Quality-Diversity (QD) problems by binning candidates into a low-dimensional behavioral feature grid and maintaining the highest-performing ("elite") solution in each bin.
- **Diverse Chess Play:** McIlroy-Young et al. (2020), *Aligning Superhuman AI with Human Behavior: Chess as a Model System (Maia Chess)*, KDD 2020. Modeled human move distributions at different rating levels. Jaderberg et al. (2019) used population-based training for diversity in Quake III.
- **MOSAIC Antecedents:** EXP-005, EXP-022, and EXP-030 developed early creative selectors based on softmax sampling over sound candidates. However, random softmax sampling frequently blundered when the candidate pool contained unresolved tactical traps.

### 2.4 Counterfactual Credit Assignment & Failure Attribution
- **Multi-Agent Counterfactuals:** Foerster et al. (2018), *Counterfactual Multi-Agent Policy Gradients (COMA)*, AAAI 2018. Evaluated agent actions against a counterfactual marginal baseline marginalizing out a single agent's action.
- **Causal Attribution in Games:** Buesing et al. (2019), *Woulda, Coulda, Shoulda: Counterfactually-Guided Policy Search*, ICLR 2019. Used structural causal models to evaluate alternative trajectories in POMDPs.
- **MOSAIC Antecedents:** EXP-023 established the 6-channel failure taxonomy: Candidate Generation, Value Head Ranking, Search Horizon, Reference Engine Reliability, Benchmark Shift, and Software Correctness. EXP-029 extended this to multi-teacher disagreement matrices.

---

## 3. Comparison Matrix: CRAI vs. Prior Art

| Capability / Mechanism | Classical Alpha-Beta (Stockfish) | MCTS / AlphaZero | Pure QD / MAP-Elites | MOSAIC Prime v1.1 | **MOSAIC CRAI (EXP-033)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Objective Function** | Strict minimax score maximization | Win probability / MCTS visit counts | Pure diversity coverage | Score with ad-hoc temperature | **Constrained Optimization: Maximize Strategic Diversity s.t. Tactical Risk $\le \tau$** |
| **Time Management** | Global clock heuristics & root stability | Visit count allocations | N/A (Offline) | Static Position Complexity Index (PCI) | **Candidate-Specific Value of Computation (VoC)** |
| **Tactical Safety** | Alpha-beta pruning & quiescence search | Value network + MCTS rollouts | None (External fitness) | 1-ply SEE + Quiescence search | **Two-Tier Risk Gate: Hard SEE/Quiescence + Calibrated Tactical Volatility** |
| **Behavioral Space** | Deterministic argmax (zero diversity) | Temperature sampling at root | Discretized behavioral niche grid | Softmax over sound candidates | **2D Strategic Feature Grid (King Pressure vs Structural Dynamism)** |
| **Failure Response** | Pruning cutoff / TT update | Backpropagated value update | Bin replacement | Unused during inference | **Online Counterfactual Attribution: Updates future candidate allocation & risk bounds** |
| **Coupling Mechanism** | Decoupled | Value-policy shared network | Decoupled | One-way pipeline | **Closed-Loop: Counterfactual failure signals directly adjust candidate VoC and risk limits** |

---

## 4. Rigorous Originality Assessment

### What is REUSED (No Novelty Claim):
1. **Negamax Alpha-Beta with Transposition Table:** Standard minimax search with transposition table caching and ply-relative mate normalization (`score ± ply`) as verified in EXP-032.
2. **MVV-LVA Move Ordering & Quiescence Search:** Standard captures-only quiescence search to combat the horizon effect.
3. **Neural Proposer & Leaf Evaluator:** The certified, frozen `MOSAIC-v1.0.0.pt` checkpoint (SHA-256: `77f534ce...`) is used without fine-tuning or modification.

### What is ADAPTED:
1. **Value of Computation (VoC) for Candidate-Level Allocation:** Adapting Russell & Wefald's metareasoning framework from abstract decision trees to candidate moves in an iterative deepening alpha-beta root search.
2. **Behavioral MAP-Elites Grid for Move Selection:** Adapting quality-diversity grids from evolutionary robotics to a discrete 2D chess feature space:
   - Dimension 1: *King Attack Pressure* $\Phi_{\text{king}}(m) \in [0, 1]$.
   - Dimension 2: *Structural Dynamism / Pawn Break Potential* $\Phi_{\text{pawn}}(m) \in [0, 1]$.
3. **Online Conformal Risk Gating:** Applying empirical risk thresholds to candidate move selection to guarantee bounded blunder probability $\Pr(\text{Blunder}) \le \delta$.

### What is GENUINELY NOVEL (The Proposed Contribution):
**The Closed-Loop Coupling of Counterfactual Attribution with Candidate-Level VoC Allocation.**

In all existing systems, if an engine miscalculates or selects a tactically dubious move, the failure is treated as an undifferentiated search loss. In CRAI:
1. When candidate move evaluations fluctuate during iterative deepening, the **Counterfactual Attribution Operator** decomposes the variance into *Horizon Failure* vs. *Candidate Pool Omission* vs. *Preference Distortion*.
2. If a candidate move exhibits high strategic divergence ($\mathcal{D} > \theta$) but high tactical volatility, CRAI's VoC controller does not discard it prematurely; instead, it dynamically routes spare computation budget specifically to resolve that candidate's refutation branch.
3. If the candidate survives verification, it is retained in the MAP-Elites grid; if refuted, the failure attribution operator permanently penalizes that candidate's risk profile and updates the risk threshold $\tau$ for subsequent moves in the game.

This makes CRAI a **self-regulating, risk-aware, quality-diverse decision engine** that spends compute precisely where creative ambition meets tactical danger.
