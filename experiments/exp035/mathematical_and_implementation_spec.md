# MOSAIC EXP-035: Mathematical & Implementation Specification
## Deeper Search, Sacrifice-Aware Verification & Selective Pruning

**Document ID:** SPEC-EXP035-01  
**Date:** 2026-10-19  
**Status:** **ACTIVE IMPLEMENTATION SPECIFICATION**

---

## 1. Formal Taxonomy of Tactical Risk States

The fundamental defect identified in EXP-034's risk gate was the conflation of a negative static exchange evaluation ($\text{SEE} \le -300\text{ cp}$) with a guaranteed tactical refutation.

EXP-035 formally separates candidate moves into four mutually exclusive epistemic states:

$$\mathcal{T}(m \mid s) \in \{\text{VERIFIED\_REFUTATION}, \text{VERIFIED\_SAFETY}, \text{UNRESOLVED\_RISK}, \text{SOUND\_SACRIFICE}\}$$

1. **State 1 — Verified Tactical Refutation ($\text{VERIFIED\_REFUTATION}$):**
   A concrete opponent line exists within the verification search horizon ($d \le 4$) that demonstrates decisive material loss ($\ge 300\text{ cp}$) or an unstoppable mating sequence.
   $\implies \text{Action: Strict Rejection } (\mathcal{Q}(m \mid s) = 0)$.
2. **State 2 — Verified Tactical Safety ($\text{VERIFIED\_SAFETY}$):**
   The candidate exhibits non-negative static exchange evaluation ($\text{SEE} \ge -100\text{ cp}$), no opponent mate in 1, and no evaluation collapse across all checked replies.
   $\implies \text{Action: Qualified } (\mathcal{Q}(m \mid s) = 1)$.
3. **State 3 — Sound Tactical Sacrifice ($\text{SOUND\_SACRIFICE}$):**
   The candidate exhibits $\text{SEE} \le -200\text{ cp}$, but verification search proves that within 2–4 plies, the moving side delivers forced checkmate or recovers equivalent/superior material.
   $\implies \text{Action: Qualified with Tactical Priority } (\mathcal{Q}(m \mid s) = 1, \text{Override Hard Risk})$.
4. **State 4 — Unresolved Tactical Risk ($\text{UNRESOLVED\_RISK}$):**
   The candidate exhibits $\text{SEE} < -200\text{ cp}$ and attacking compensation is plausible, but available computation was exhausted before establishing refutation or recovery.
   $\implies \text{Action: Conservative Demotion } (\text{Qualified only if no State 2/3 candidates exist})$.

---

## 2. Bounded Escalation Policy for Sacrifice Verification

Let $m \in \mathcal{C}(s)$ be a candidate move with $\text{SEE}(s, m) \le -200\text{ cp}$.

### 2.1 Escalation Trigger Condition
A candidate is triggered for deeper sacrifice verification iff:
$$\text{Trigger}(m) = (\text{SEE}(s, m) \le -200.0) \land \left( \mathbb{I}(\text{gives\_check}(m)) \lor \mathbb{I}(\text{is\_capture}(m)) \lor \text{KingRingAttacks}(m) \ge 2 \right)$$

### 2.2 Verification Procedure $\mathcal{V}(s, m, \text{budget}_{\text{esc}})$
1. Push $m$ on $s$.
2. If $s \cdot m$ is immediate checkmate: return $\text{SOUND\_SACRIFICE}$ with score $\text{MATE\_SCORE} - 1$.
3. For all legal opponent replies $r \in \text{Legal}(s \cdot m)$:
   - If opponent has immediate checkmate reply: return $\text{VERIFIED\_REFUTATION}$.
   - Search White replies up to depth 3 with quiescence search.
   - If for all opponent replies $r$, White has a winning continuation (mate or material gain $\ge \text{loss} - 50\text{ cp}$):
     return $\text{SOUND\_SACRIFICE}$.
4. If opponent has an escape line refuting the attack: return $\text{VERIFIED\_REFUTATION}$.
5. If search budget expires before all lines are resolved: return $\text{UNRESOLVED\_RISK}$.

---

## 3. Deeper Selective Alpha-Beta Search (Depths 4–6)

### 3.1 Transposition Table Invariant with Ply Normalization
At any node at distance $p$ from root, transposition table scores must normalize mate values:
$$\text{StoreScore}(v, p) = \begin{cases} v + p & \text{if } v \ge \text{MATE\_THRESHOLD} \\ v - p & \text{if } v \le -\text{MATE\_THRESHOLD} \\ v & \text{otherwise} \end{cases}$$
$$\text{RetrieveScore}(v_{\text{tt}}, p) = \begin{cases} v_{\text{tt}} - p & \text{if } v_{\text{tt}} \ge \text{MATE\_THRESHOLD} \\ v_{\text{tt}} + p & \text{if } v_{\text{tt}} \le -\text{MATE\_THRESHOLD} \\ v_{\text{tt}} & \text{otherwise} \end{cases}$$

### 3.2 Null Move Pruning (NMP)
- **Applicability:** Depth $d \ge 3$, not in check, not in zugzwang danger (side to move has at least one minor piece or major piece).
- **Reduction Factor:** $R = 2$.
- **Algorithm:**
  $$\text{Pass turn} \implies v_{\text{null}} = -\text{AlphaBeta}(s_{\text{null}}, d - 1 - R, -\beta, -\beta + 1)$$
  $$\text{If } v_{\text{null}} \ge \beta \implies \text{return } \beta \quad (\text{Fail-High Cutoff})$$

### 3.3 Late Move Reductions (LMR)
- **Applicability:** Move index $i \ge 3$ in ordered candidate list, depth $d \ge 3$, move is quiet (neither check, capture, promotion, nor escaping check).
- **Reduction Factor:** $R = 1$.
- **Algorithm:**
  $$\text{Search reduced:} \quad v = -\text{AlphaBeta}(s \cdot m_i, d - 1 - R, -\alpha - 1, -\alpha)$$
  $$\text{If } v > \alpha \implies \text{Re-search at full depth:} \quad v = -\text{AlphaBeta}(s \cdot m_i, d - 1, -\beta, -\alpha)$$

---

## 4. Emergency Candidate Expansion Guard

To prevent silent blunders when all candidates in $\mathcal{C}(s)$ are initially rejected:
```python
if not qualified_candidates:
    # Trigger emergency candidate expansion
    expanded_pool = candidate_generator.generate(board, target_k=24)
    qualified_candidates = [m for m in expanded_pool if not has_opponent_mate(board, m)]
    if not qualified_candidates:
        # True forced loss / inescapable mate: pick least negative SEE
        qualified_candidates = [min(expanded_pool, key=lambda m: (has_mate(m), -see(m)))]
```
This guarantees that the engine exhausts all legal moves before conceding a tactical loss.
