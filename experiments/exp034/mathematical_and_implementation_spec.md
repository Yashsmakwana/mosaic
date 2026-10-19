# MOSAIC EXP-034: Mathematical & Architectural Specification
## Safety-First Quality-Diversity, Selective Search, and Sequential Game Attribution

**Document ID:** SPEC-EXP034-01  
**Date:** 2026-10-19  
**Status:** **ACTIVE IMPLEMENTATION SPECIFICATION**

---

## 1. Mathematical Formulation

Let $s \in \mathcal{S}$ denote a valid chess state and $\mathcal{M}(s)$ the set of legal moves.

### 1.1 Candidate Proposal Set $\mathcal{C}(s)$
Candidate proposals are generated via the frozen SoftMoE neural model augmented with tactical filters:
$$\mathcal{C}(s) = \text{TopK}\left(\pi_{\theta}(\cdot \mid s), K\right) \cup \mathcal{F}_{\text{checks}}(s) \cup \mathcal{F}_{\text{captures}}(s) \cup \mathcal{I}_{\text{rank78}}(s)$$
where $K \in [8, 16]$, $\mathcal{F}_{\text{checks}}$ includes all legal checks, $\mathcal{F}_{\text{captures}}$ includes all non-losing captures ($\text{SEE} \ge -200\text{ cp}$), and $\mathcal{I}_{\text{rank78}}$ captures 7th/8th rank major piece infiltrations.

---

### 1.2 Two-Tier Tactical Risk Gate $\mathcal{R}(m \mid s)$

The risk gate classifies each move $m \in \mathcal{C}(s)$ into a qualification verdict:
$$\mathcal{Q}(m \mid s) = \begin{cases} 0 & \text{if } \text{Tier1Fail}(m \mid s) \lor \text{Tier2Fail}(m \mid s) \\ 1 & \text{otherwise} \end{cases}$$

#### Tier 1: Deterministic Hard Checks
- **Direct Opponent Mate in 1:** If $\exists m_{\text{opp}} \in \text{Legal}(s \cdot m)$ such that $\text{Board}(s \cdot m \cdot m_{\text{opp}}).\text{is\_checkmate}() \implies \text{REJECT}$.
- **Severe Static Material Collapse:** If $\text{SEE}(s, m) \le -300\text{ cp}$ and $m$ does not deliver checkmate $\implies \text{REJECT}$.
- **Illegal Move Guard:** Invariant $\forall m \in \mathcal{C}(s), m \in \text{Legal}(s)$.

#### Tier 2: Calibrated Statistical Risk Estimation
For moves surviving Tier 1, a logistic risk score estimates the probability of post-move evaluation collapse:
$$P_{\text{risk}}(m \mid s) = \sigma\left(\frac{\Delta_{\text{drop}}(m) - \mu_{\text{calib}}}{\sigma_{\text{calib}}}\right)$$
where:
- $\Delta_{\text{drop}}(m) = \max\left(0, V_{\max}(s) - V(s \cdot m)\right)$
- $\mu_{\text{calib}} = 50.0\text{ cp}$, $\sigma_{\text{calib}} = 40.0\text{ cp}$
- Qualification threshold: $P_{\text{risk}}(m \mid s) \le \tau_{\text{risk}}$, with default $\tau_{\text{risk}} = 0.50$ (and $\tau_{\text{risk}} = 0.35$ in Arm J conservative mode).

---

### 1.3 Quality-Diverse Selection (2D Behavioral MAP-Elites)

Moves in the qualified set $\mathcal{C}_{\text{qualified}}(s) = \{m \in \mathcal{C}(s) : \mathcal{Q}(m \mid s) = 1\}$ are mapped to a 2D behavioral descriptor space $\mathbf{b}(m) = (\phi_{\text{king}}(m), \phi_{\text{pawn}}(m)) \in [0, 3] \times [0, 3]$:

1. **King Attack Intensity $\phi_{\text{king}}(m)$:**
   $$\phi_{\text{king}}(m) = \min\left(3, \left\lfloor 2.0 \cdot \mathbb{I}(\text{check}) + 1.0 \cdot \text{KingRingAttacks}(m) \right\rfloor\right)$$
2. **Pawn Structure Dynamism $\phi_{\text{pawn}}(m)$:**
   $$\phi_{\text{pawn}}(m) = \min\left(3, \left\lfloor 2.0 \cdot \mathbb{I}(\text{pawn}) + 2.0 \cdot \mathbb{I}(\text{break}) + 1.0 \cdot \mathbb{I}(\text{capture}) \right\rfloor\right)$$

#### Cyclic Repetition Penalty
To eradicate repetitive piece shuffling, each candidate is penalized if it repeats a recent board state or moves a piece back to its previous square:
$$\text{Pen}_{\text{rep}}(m \mid \mathcal{H}) = \begin{cases} 250.0\text{ cp} & \text{if } s \cdot m \in \mathcal{H}_{\text{states}} \lor \text{IsCyclicOscillation}(m, \mathcal{H}_{\text{moves}}) \\ 0.0 & \text{otherwise} \end{cases}$$

#### Diversity-Augmented Selection Objective
$$m^* = \arg\max_{m \in \mathcal{C}_{\text{qualified}}(s)} \left[ V(s \cdot m) + \gamma \, \mathcal{D}(m \mid \text{Grid}) - \text{Pen}_{\text{rep}}(m \mid \mathcal{H}) \right]$$
subject to $V(s \cdot m) \ge V_{\max}(s) - 35.0\text{ cp}$. Diversity weight $\gamma = 25.0\text{ cp}$.

---

### 1.4 Selective Search Extensions: NMP & LMR

To maximize search efficiency per unit CPU time, two selective search extensions are integrated into the alpha-beta search:

#### 1. Null Move Pruning (NMP)
- **Applicability Condition:** Current depth $d \ge 2$, not in check, not in zugzwang danger (moving side has at least one minor piece or major piece).
- **Reduction Factor:** $R = 2$.
- **Mechanism:** Make null move (switch turn), search at depth $d - 1 - R = d - 3$. If the resulting score $\ge \beta$, prune the subtree and return $\beta$ (fail-high).

#### 2. Late Move Reductions (LMR)
- **Applicability Condition:** Move index in ordered moves $i \ge 3$, depth $d \ge 2$, move is neither a capture, promotion, check, nor escaping check.
- **Reduction Factor:** $R = 1$.
- **Mechanism:** Search move $i$ at depth $d - 1 - R = d - 2$. If the return score exceeds $\alpha$, re-search at full depth $d - 1$.

---

### 1.5 Sequential Attribution Operator Across Games

Unlike static single-position attribution, sequential attribution maintains a persistent state vector across consecutive moves in a match:
$$\mathbf{\Theta}_t = \left(K_t, \tau_{\text{risk}, t}, \eta_t, \gamma_t\right)$$

#### Decision Record Logging
At each move $t$, log the tuple:
$$\mathcal{D}_t = \left(s_t, \mathcal{C}_t, m_t, V(m_t), \text{Tier1Pass}, P_{\text{risk}}(m_t), \text{budget}_t, \text{depth}_t\right)$$

#### Post-Game Credit Assignment & Online Updates
After game termination (or after horizon $H = 4$ plies), evaluate whether move $m_t$ led to a tactical blunder (loss of $\ge 300\text{ cp}$ or opponent checkmate):
$$\mathcal{A}(m_t) = \begin{cases}
\text{GenFailure} & \text{if best move } m^* \notin \mathcal{C}_t \\
\text{RiskFailure} & \text{if } P_{\text{risk}}(m_t) > 0.40 \text{ but was accepted} \\
\text{SearchFailure} & \text{if evaluated score deviated from depth-14 oracle by } > 200\text{ cp} \\
\text{Success} & \text{if position preserved soundness and outcome was favorable}
\end{cases}$$

#### Sequential Update Rules:
- If $\text{GenFailure}$: $K_{t+1} \leftarrow \min(16, K_t + 2)$.
- If $\text{RiskFailure}$: $\tau_{\text{risk}, t+1} \leftarrow \max(0.25, \tau_{\text{risk}, t} - 0.05)$.
- If $\text{SearchFailure}$: $\eta_{t+1} \leftarrow \min(1.5, \eta_t + 0.1)$.
- On $\text{Success}$: Decays toward default values: $\mathbf{\Theta}_{t+1} \leftarrow 0.95 \mathbf{\Theta}_t + 0.05 \mathbf{\Theta}_{\text{default}}$.
