# CRAI: Mathematical Formulation & Optimization Specification

**Experiment ID:** EXP-MOSAIC-033  
**Architecture:** Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI)  
**Date:** 2026-10-19  

---

## 1. Formal Problem Statement

Let $s \in \mathcal{S}$ denote a chess state, and $\mathcal{L}(s)$ denote the set of all legal moves in $s$.  
In standard chess engines, move selection is formulated as a pure score-maximization problem:
$$m^* = \arg\max_{m \in \mathcal{L}(s)} V(s \cdot m)$$
where $V$ is a static heuristic or minimax search evaluation.

In MOSAIC Prime, the goal is not to maximize dry engine evaluation or introduce unconstrained randomness. Rather, the objective is to **maximize strategic interestingness and behavioral diversity subject to measurable tactical reliability and bounded computation**:

$$\begin{aligned}
\max_{m \in \mathcal{C}(s)} \quad & \mathcal{S}(m \mid s) = V(s \cdot m) + \gamma \, \mathcal{D}(m \mid s) \\
\text{subject to} \quad & \mathcal{R}(m \mid s) \le \tau_{\text{risk}} \\
& V(s \cdot m) \ge V_{\max}(s) - \Delta_{\text{soundness}} \\
& T(s) \le B_{\text{wallclock}}(s)
\end{aligned}$$

where:
- $\mathcal{C}(s) \subseteq \mathcal{L}(s)$ is the expanded candidate pool.
- $V(s \cdot m)$ is the minimax search evaluation in centipawns.
- $\mathcal{D}(m \mid s)$ is the strategic plan divergence score.
- $\mathcal{R}(m \mid s) \in [0, 1]$ is the calibrated tactical risk score.
- $\tau_{\text{risk}} \in (0, 1]$ is the dynamic risk threshold.
- $\Delta_{\text{soundness}} = 35.0\text{ cp}$ is the ground-truth sound move tolerance.
- $T(s)$ is the total elapsed calculation time.
- $B_{\text{wallclock}}(s)$ is the hard allocated wall-clock budget.

---

## 2. Component Mathematical Formulations

### 2.1 Candidate Expansion Operator
Let $\pi_\theta(m \mid s)$ denote the frozen neural policy prior from `MOSAIC-v1.0.0.pt`. The candidate pool $\mathcal{C}(s)$ is generated via:
$$\mathcal{C}(s) = \text{TopK}\big(\pi_\theta(\cdot \mid s), K_{\text{prior}}\big) \cup \mathcal{F}_{\text{checks}}(s) \cup \mathcal{F}_{\text{captures}}(s) \cup \mathcal{I}_{\text{rank78}}(s)$$
where:
- $K_{\text{prior}} = 8$ by default ($K \le 16$ if total legal moves $\le 20$).
- $\mathcal{F}_{\text{checks}}(s)$ are all legal checking moves.
- $\mathcal{F}_{\text{captures}}(s)$ are all legal captures with Static Exchange Evaluation $\text{SEE}(s, m) \ge -200\text{ cp}$.
- $\mathcal{I}_{\text{rank78}}(s)$ are major-piece (rook/queen) 7th/8th rank infiltrations (remediating DEF-04 from EXP-032).

### 2.2 Two-Tier Tactical Risk Qualification
The tactical risk estimator $\mathcal{R}(m \mid s) \in [0, 1]$ is defined hierarchically:

#### Tier 1: Deterministic Tactical Prohibitions (Hard Risk)
$$\mathcal{R}_{\text{hard}}(m \mid s) = \begin{cases}
1.0 & \text{if } \text{SEE}(s, m) \le -300\text{ cp and } \neg \text{IsMatingAttack}(s, m) \\
1.0 & \text{if } V_{\text{QS}}(s \cdot m) \le -\text{MATE\_THRESHOLD} \\
0.0 & \text{otherwise}
\end{cases}$$

#### Tier 2: Calibrated Tactical Volatility (Soft Risk)
Let $V_{\text{static}}(s \cdot m)$ be the 0-ply evaluation and $V_{\text{search}}(s \cdot m, d)$ be the search evaluation at depth $d$. Tactical volatility is measured by:
$$\Delta_{\text{drop}}(m) = \max\big(0, V_{\text{static}}(s \cdot m) - V_{\text{search}}(s \cdot m, d)\big)$$
$$\sigma_{\text{eval}}^2(m) = \frac{1}{|D|} \sum_{d \in D} \big(V_{\text{search}}(s \cdot m, d) - \bar{V}(m)\big)^2$$

The soft risk is the logistic sigmoid of normalized volatility and search variance:
$$\mathcal{R}_{\text{soft}}(m \mid s) = \frac{1}{1 + \exp\left(-\frac{\Delta_{\text{drop}}(m) + \kappa \, \sigma_{\text{eval}}(m) - \mu_{\text{calib}}}{\sigma_{\text{calib}}}\right)}$$
Total risk is the conservative supremum:
$$\mathcal{R}(m \mid s) = \max\big(\mathcal{R}_{\text{hard}}(m \mid s), \mathcal{R}_{\text{soft}}(m \mid s)\big)$$

### 2.3 Value of Computation (VoC) Metareasoning
Let $B(s) \in [B_{\min}, B_{\max}]$ be the global time budget. Rather than allocating time uniformly or by arbitrary heuristic, CRAI computes the **Expected Value of Computation** for each candidate $m_i \in \mathcal{C}(s)$:

$$\text{VoC}(m_i) = \Pr\big(\text{Flip}(m_i)\big) \cdot \mathbb{E}\big[|\Delta V(m_i)|\big] \cdot \big(1 + \eta \, \mathcal{R}_{\text{soft}}(m_i)\big)$$

Where the decision flip probability is modeled as Gaussian overlap with the current root leader $m^* = \arg\max_j V(m_j)$:
$$\Pr\big(\text{Flip}(m_i)\big) = \Phi\left( - \frac{V(m^*) - V(m_i)}{\sqrt{\sigma_i^2 + \sigma_*^2 + \epsilon}} \right)$$
where $\Phi(\cdot)$ is the standard normal cumulative distribution function.

The individual candidate search budget $t(m_i)$ is allocated proportionally:
$$t(m_i) = t_{\text{base}} + \big(B(s) - |\mathcal{C}| t_{\text{base}}\big) \cdot \frac{\text{VoC}(m_i)}{\sum_{j=1}^{|\mathcal{C}|} \text{VoC}(m_j)}$$

### 2.4 2D Behavioral MAP-Elites Grid for Strategic Diversity
To prevent repetitive play without blundering, CRAI defines a 2D behavioral descriptor $\mathbf{b}(m \mid s) = (\phi_{\text{king}}(m), \phi_{\text{pawn}}(m)) \in [0, 1]^2$:

1. **King Attack Pressure $\phi_{\text{king}}(m)$:**
   $$\phi_{\text{king}}(m) = \frac{1}{1 + \exp\big(-0.5 \cdot (\text{KingZoneAttacks}(s \cdot m) - 3)\big)}$$
2. **Pawn Structure Dynamism $\phi_{\text{pawn}}(m)$:**
   $$\phi_{\text{pawn}}(m) = \frac{\text{PassedPawns}(s \cdot m) + 0.5 \cdot \text{PawnLevers}(s \cdot m)}{\max(1, \text{TotalPawns}(s \cdot m))}$$

The $[0, 1]^2$ space is partitioned into a $4 \times 4$ grid (16 behavioral niches: Quiet Positional, King Assault, Central Breakthrough, Flank Expansion, etc.).  
Each cell $c_{i,j}$ maintains its **Elite Candidate**:
$$m^*_{i, j} = \arg\max_{m \in c_{i, j}, \, \mathcal{R}(m) \le \tau_{\text{risk}}} \left[ V(m) - \lambda \mathcal{R}(m) \right]$$

---

## 3. The Novel Closed-Loop Coupling Mechanism

The core theoretical contribution of CRAI is the **Counterfactual Attribution Feedback Loop**.

```
                   +-------------------------------------------------+
                   |           Parent State s (FEN)                  |
                   +-------------------------------------------------+
                                           |
                                           v
                   +-------------------------------------------------+
                   |     Adaptive Candidate Generator C(s)           |
                   |   (Priors + Forcing + Major Infiltrations)      |
                   +-------------------------------------------------+
                                           |
                                           v
                   +-------------------------------------------------+
                   |      Tactical Risk Gate R(m) <= tau             |
                   |      (Hard SEE/QS + Soft Volatility)            |
                   +-------------------------------------------------+
                                           |
                     +---------------------+---------------------+
                     |                                           |
                     v                                           v
+------------------------------------------+  +------------------------------------------+
|  Value-of-Computation Allocator t(m_i)  |  |    2D MAP-Elites Behavioral Selection    |
|   (Flip Probability * Volatility)        |  |  (King Pressure vs Structural Dynamism)  |
+------------------------------------------+  +------------------------------------------+
                     |                                           |
                     +---------------------+---------------------+
                                           |
                                           v
                   +-------------------------------------------------+
                   |     Iterative Deepening Search & Quiescence     |
                   +-------------------------------------------------+
                                           |
                                           v
                   +-------------------------------------------------+
                   |   Counterfactual Failure Attribution A(m)       |
                   |      [A_gen, A_search, A_risk, A_pref]          |
                   +-------------------------------------------------+
                                           |
            +------------------------------+------------------------------+
            |                              |                              |
            v                              v                              v
[Update Expansion Priors]       [Route Verification VoC]       [Dynamically Adapt tau]
```

### Mathematical Attribution Operator $\mathcal{A}(m)$
When a candidate move $m$ undergoes search and experiences a sharp score drop ($\Delta V(m) \ge 100\text{ cp}$):

$$\mathcal{A}(m) = \begin{pmatrix} a_{\text{gen}} \\ a_{\text{search}} \\ a_{\text{risk}} \\ a_{\text{pref}} \end{pmatrix} \in \{0, 1\}^4$$

1. **Generation Failure ($a_{\text{gen}} = 1$):** If the refuting opponent response $r^* \notin \mathcal{C}(s \cdot m)$.  
   **Feedback Rule:** Expand candidate generation threshold $K \leftarrow \min(30, K + 4)$ and activate quiet response generation.
2. **Search Horizon Failure ($a_{\text{search}} = 1$):** If the refutation requires $\ge 2$ plies of quiet maneuvering beyond quiescence.  
   **Feedback Rule:** Dynamically boost search allocation factor $\eta$ for candidates sharing the tactical feature signature.
3. **Risk Gating Failure ($a_{\text{risk}} = 1$):** If move $m$ had an initial soft risk score $\mathcal{R}_{\text{soft}}(m) \in [0.25, \tau_{\text{risk}}]$ and was allowed into search.  
   **Feedback Rule:** Tighten dynamic risk threshold:
   $$\tau_{\text{risk}} \leftarrow \max(0.15, \tau_{\text{risk}} \cdot 0.85)$$
4. **Preference Overreach ($a_{\text{pref}} = 1$):** If a high-diversity move in a distant MAP-Elites cell was selected, but had a latent tactical defect.  
   **Feedback Rule:** Apply adaptive shrinkage to diversity weight:
   $$\gamma \leftarrow \gamma \cdot \exp\left(-\frac{\Delta_{\text{CPL}}}{200}\right)$$

---

## 4. Invariance & Convergence Guarantees

1. **Legal Move Invariant:** $\forall s, m^* \in \mathcal{L}(s)$.
2. **Tactical Soundness Lower Bound:** If $\mathcal{C}(s) \cap \{m \mid \Delta \text{CPL}(m) \le \Delta_{\text{soundness}}\} \neq \emptyset$, the selection operator is guaranteed to return a move with $\mathcal{R}(m) \le \tau_{\text{risk}}$. If no candidate passes the risk threshold, the selector strictly falls back to the minimum-risk root move $\arg\min_m \mathcal{R}(m)$.
3. **Hard Real-Time Deadline Compliance:** The search allocator satisfies $\sum_{i} t(m_i) \le B_{\text{wallclock}}(s)$, and node polling every 8 iterations guarantees termination within $35\text{ ms}$ of deadline expiry.
