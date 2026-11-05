# MOSAIC EXP-036: NMP & LMR Volatility Gating Specification
## Search Efficiency Optimization & Pruning Boundary Verification

**Experiment ID:** `EXP-MOSAIC-036`  
**Date:** 2026-11-05  
**Governing Rule:** [[RULE-AGENT-OPTIMAL-GRAPH-01]], [[RULE-CLOSED-LOOP-WRITEBACK-01]]  
**Target:** Elimination of the 8.69% Search Node Overhead from EXP-035  
**Status:** **GATING SPECIFICATION CERTIFIED**

---

## 1. Problem Statement: The Shallow-Tree Pruning Overhead

In EXP-035, Hypothesis H4 preregistered that Null Move Pruning ($R=2$) and Late Move Reductions ($R=1$) would reduce search nodes by $\ge 25.0\%$. Instead, the empirical audit revealed:
- Arm B (Ordinary Depth 4 without pruning): **1,761 nodes** (22.0 nodes/mv)
- Arm G (Depth 4 with unconditional NMP & LMR): **1,914 nodes** (23.9 nodes/mv)
- **Net Result:** An **8.69% node overhead**!

### Causal Mechanism of the Overhead:
1. **Narrow Root Candidate Pools ($K=8$):**
   In chess engines searching deep trees ($d \ge 8, b \approx 30$), pruning eliminates hundreds of thousands of branches. But on shallow trees ($d=4, K=8$), evaluating a null-move search branch at depth $d - 1 - R = 1$ costs ~4-8 nodes. If the null-move fails low (position is not overwhelmingly winning), the null move yields **zero** cutoffs while adding node overhead.
2. **LMR Fail-High Re-Searches:**
   When a quiet candidate move is reduced by $R=1$, if the reduced search exceeds $\alpha$ ($v \ge \alpha$), the engine must re-search the move at full depth $d-1$. In tactical positions with sharp tactics, late moves frequently fail high, triggering re-searches and doubling the search cost!

---

## 2. Gating Architecture: Tactical Volatility Gating

Pruning is beneficial if and only if:
1. The search depth is deep enough that exponential savings exceed null-move / re-search overhead ($d \ge 5$).
2. The subtree has sufficient branching complexity ($N_{\text{subtree}} > 50$).
3. The position is quiet and positional, rather than tactically volatile ($V_{\text{tactical}} \le 0.40$).

### 2.1 The Volatility Filter Equation
For any internal node $s$:
$$V_{\text{tactical}}(s) = 0.35 f_{\text{forcing}}(s) + 0.30 I_{\text{check}}(s) + 0.20 \phi_{\text{king}}(s) + 0.15 \Sigma_{\text{see}}(s)$$

Where:
- $f_{\text{forcing}}(s) \in [0, 1]$: Ratio of checks and captures to total legal moves.
- $I_{\text{check}}(s) \in \{0, 1\}$: $1.0$ if the side to move is in check.
- $\phi_{\text{king}}(s) \in [0, 1]$: Opponent pieces attacking squares in the king's 3x3 ring.
- $\Sigma_{\text{see}}(s) \in [0, 1]$: Maximum negative Static Exchange Evaluation among legal moves.

### 2.2 Decision Matrix for Pruning Activation

| Condition | Unconditional (EXP-035) | Volatility-Gated (EXP-036) | Justification |
| :--- | :---: | :---: | :--- |
| **Depth $d < 5$** | Enabled if $d \ge 3$ | **DISABLED** | Shallow subtrees suffer net node overhead from null-move branching. |
| **Subtree Nodes $N \le 50$** | Ignored | **DISABLED** | Small subtrees do not benefit from reduction; re-searches dominate. |
| **In Check ($I_{\text{check}} = 1$)** | Disabled | **DISABLED** | Standard chess engine invariant: null move is illegal in check. |
| **Tactical Volatility $V > 0.40$** | Enabled | **DISABLED** | Sharp positions have high tactical threat density; LMR causes fail-high re-searches. |
| **Zugzwang Danger** | Disabled | **DISABLED** | If side to move has only King and Pawns, null move causes zugzwang pathology. |
| **Quiet Position ($V \le 0.40, d \ge 5$)** | Enabled | **ENABLED** | In quiet positions, NMP yields early $\beta$-cutoffs without false cutoffs. |

---

## 3. Algorithmic Invariants & Verification Tests

1. **Re-Search Invariant:** Whenever an LMR search at depth $d - 1 - R$ returns $v \ge \beta$ or $v > \alpha$, a full-depth re-search at depth $d - 1$ is mandatory.
2. **Quiescence Pruning Prohibition:** Neither NMP nor LMR is ever permitted inside the quiescence search recursion.
3. **Emergency Pool Exemption:** When candidate expansion escalates to $K=24$, all pruning is disabled to ensure exhaustive tactical resolution.
