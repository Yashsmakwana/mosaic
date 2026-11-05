# MOSAIC EXP-036: Mathematical & Algorithmic Implementation Specification
## Tactical Volatility Gating, Quiescence Deadline Integrity & Positional Coordination

**Experiment ID:** `EXP-MOSAIC-036`  
**Date:** 2026-11-05  
**Governing Baseline:** EXP-035 Candidate Checkpoint (`MOSAIC-v1.0.0.pt`, SHA-256: `77f534ce...`)  
**Status:** **MATHEMATICAL SPECIFICATION CERTIFIED**

---

## 1. Universal Hard-Deadline & Cancellation Contract

To enforce the 300 ms operational budget as a hard ceiling, all recursive search and evaluation routines are governed by a monotonic `UniversalDeadlineManager`.

### 1.1 Monotonic Deadline Equations
Let $t_0 = \text{time.perf\_counter}()$ be the invocation timestamp and $B \in \mathbb{R}^+$ be the allocated budget in milliseconds (e.g. $B = 300\text{ ms}$).
The hard deadline timestamp $T_{\text{deadline}}$ is:
$$T_{\text{deadline}} = t_0 + \frac{B}{1000.0}$$
At any computational step $k$:
$$\Delta_{\text{remaining}}(t_k) = (T_{\text{deadline}} - t_k) \times 1000.0\text{ ms}$$
The search is immediately canceled if:
$$\text{IsExpired}(t_k) \iff t_k \ge T_{\text{deadline}}$$

### 1.2 Multi-Tier Cancellation Checkpoints
1. **Pre-Search Qualification Guard:**
   Before initiating per-candidate evaluation for move $m \in \mathcal{C}(s)$:
   $$\text{If } \Delta_{\text{remaining}}(t) < 0.45 \cdot B \implies \text{Break pre-search loop, assign heuristic prior}$$
2. **Quiescence Cancellation Checkpoint:**
   Inside `quiescence_search(board, \alpha, \beta, \text{depth})`:
   Every $N_{\text{check}} = 8$ visited nodes:
   $$\text{If } \text{IsExpired}(t) \implies \text{return } (\text{StandPat}, \text{nodes}, \text{interrupted}=\text{True})$$
3. **Alpha-Beta Iterative Deepening Invariant:**
   - Let $\text{Result}(d)$ be the root move and score from completed iteration $d$.
   - If iteration $d+1$ is interrupted mid-search:
     $$\text{SelectedMove} \leftarrow \text{Result}(d).\text{best\_move}$$
   - Partial search scores are **never** committed to the Transposition Table as exact (`FLAG_EXACT`).

---

## 2. Tactical Volatility Gating (NMP & LMR)

In EXP-035, unconditional Null Move Pruning ($R=2$) and Late Move Reductions ($R=1$) produced an **8.69% node overhead** on shallow trees because null-move branching and full-depth re-searches on fail-high cost more than the pruned nodes saved.

EXP-036 implements conditional gating: pruning is activated if and only if the search tree is sufficiently deep and the position is tactically quiescent.

### 2.1 The Tactical Volatility Index $V_{\text{tactical}}(s)$
Let $s$ be the position. The volatility index $V_{\text{tactical}}(s) \in [0, 1]$ is computed as:
$$V_{\text{tactical}}(s) = 0.35 f_{\text{forcing}}(s) + 0.30 I_{\text{check}}(s) + 0.20 \phi_{\text{king}}(s) + 0.15 \Sigma_{\text{see}}(s)$$
Where:
1. **Forcing Move Ratio:**
   $$f_{\text{forcing}}(s) = \frac{|\{m \in \text{Legal}(s) : \text{is\_check}(s, m) \lor \text{is\_capture}(s, m)\}|}{\max(1, |\text{Legal}(s)|)}$$
2. **In-Check Indicator:**
   $$I_{\text{check}}(s) = \begin{cases} 1.0 & \text{if } s.\text{is\_check}() \\ 0.0 & \text{otherwise} \end{cases}$$
3. **King Exposure Index:**
   $$\phi_{\text{king}}(s) = \min\left(1.0, \frac{|\text{AttackingPiecesOnKingRing}(s)|}{3.0}\right)$$
4. **Static Exchange Instability:**
   $$\Sigma_{\text{see}}(s) = \min\left(1.0, \frac{\max(0.0, -\min_{m} \text{SEE}(s, m))}{600.0}\right)$$

### 2.2 Volatility Gating Rule for Null Move Pruning (NMP)
Null Move Pruning with reduction $R=2$ is applied if and only if:
$$\text{AllowNMP}(s, d, N) \iff (d \ge 5) \land (N_{\text{subtree}} > 50) \land (V_{\text{tactical}}(s) \le 0.40) \land \neg s.\text{is\_check}() \land \neg \text{ZugzwangDanger}(s) \land (\beta < \text{MATE\_THRESHOLD})$$

Where `ZugzwangDanger(s)` is true if the side to move has only King and Pawns remaining.

### 2.3 Volatility Gating Rule for Late Move Reductions (LMR)
Late Move Reduction with reduction $R=1$ is applied to move index $i$ if and only if:
$$\text{AllowLMR}(s, d, i, m) \iff (d \ge 4) \land (i \ge 3) \land (V_{\text{tactical}}(s) \le 0.40) \land \neg \text{is\_tactical}(s, m)$$

If a reduced move achieves a score $v \ge \beta$ (fail-high), it is immediately re-searched at full depth $d-1$.

---

## 3. Corrected Tier-2 Tactical Risk Evaluation

### 3.1 Causal Diagnosis of EXP-035 Sign Inversion
In EXP-035, the soft risk drop was computed as:
$$\Delta_{\text{drop\_buggy}} = \max(0.0, -qs\_score - v\_static)$$
Because both $v_{\text{static}}$ and $qs_{\text{score}}$ are evaluated *after* `board.push(move)` from the opponent's perspective, negating $qs_{\text{score}}$ inverted the metric. When the position favored the mover (opponent evaluation negative, e.g. $-97.7\text{ cp}$), the expression computed:
$$\Delta_{\text{drop\_buggy}} = -(-97.7) - (-97.7) = +195.4\text{ cp}$$
This falsely labeled winning recaptures (`exd5`, `Nxd5`) as $P_{\text{risk}} > 0.95$ and pruned them.

### 3.2 Corrected Formulation
After `board.push(move)`:
- $v_{\text{static}} = \text{Evaluator}(s \cdot m)$ (Opponent's static evaluation)
- $qs_{\text{score}} = \text{QuiescenceSearch}(s \cdot m)$ (Opponent's search evaluation)

If $qs_{\text{score}} > v_{\text{static}}$, the opponent found tactical captures that improved their evaluation. The mover's tactical drop is:
$$\Delta_{\text{drop}} = \max(0.0, qs_{\text{score}} - v_{\text{static}})$$
The calibrated tactical risk probability is:
$$P_{\text{risk}}(m \mid s) = \frac{1}{1 + \exp\left(-\frac{\Delta_{\text{drop}} - 50.0}{40.0}\right)}$$

When $qs_{\text{score}} \le v_{\text{static}}$ (no opponent tactical surge), $\Delta_{\text{drop}} = 0.0 \implies P_{\text{risk}} = 0.223 \le \tau_{\text{risk}}$ ($0.35$), guaranteeing that natural recaptures and quiet positional moves are never pruned.

---

## 4. Closed-Structure Positional Coordination

To resolve strategic drift and coordination breakdown in locked centers (such as the Queen's Gambit Declined):

### 4.1 Pawn Structure Tension & Lock Detection
$$\text{IsClosedCenter}(s) \iff \text{PawnAt}(d4) \land \text{PawnAt}(d5) \land (\text{PawnAt}(e3) \lor \text{PawnAt}(e4)) \land (\text{PawnAt}(e6) \lor \text{PawnAt}(e5))$$

### 4.2 Positional Coordination Score
In closed centers, the leaf evaluation is augmented by:
$$S_{\text{pos}}(s) = w_{\text{pawn}} \Delta_{\text{pawn\_structure}}(s) + w_{\text{mob}} \Delta_{\text{minor\_mobility}}(s) + w_{\text{outpost}} \Delta_{\text{outpost}}(s)$$
Where:
1. $\Delta_{\text{pawn\_structure}}$: Penalizes doubled pawns ($-20\text{ cp}$) and isolated pawns ($-15\text{ cp}$); rewards connected central pawns ($+15\text{ cp}$).
2. $\Delta_{\text{minor\_mobility}}$: Penalizes bishops with $>4$ friendly pawns on their square color ("bad bishops", $-25\text{ cp}$); rewards knights on outposts ($+30\text{ cp}$).
3. Boundary constraint: $|S_{\text{pos}}(s)| \le 45\text{ cp}$, ensuring positional terms never override tactical material truth.

---

## 5. Bounded Tactical Sacrifice Escalation

For moves with $\text{SEE}(s, m) \le -200\text{ cp}$ meeting sacrifice heuristic criteria:
1. **Forcing Lookahead:** Evaluate all legal replies $r \in \text{Legal}(s \cdot m)$.
2. **Move Ordering:** Replies capturing the sacrificed piece are ordered first, followed by checks.
3. **Universal Minimax Proof:**
   $$\text{SoundSacrifice}(m) \iff \forall r \in \text{Legal}(s \cdot m), \quad \text{Eval}(s \cdot m \cdot r) \ge \text{Eval}(s) - 50.0\text{ cp} \lor \text{ForcedMate}(s \cdot m)$$
4. **Interrupted Fallback:** If $T_{\text{deadline}}$ arrives during escalation, the move is labeled `UNRESOLVED_RISK` and excluded from diverse selection.
