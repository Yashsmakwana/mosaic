# CRAI: Algorithmic Specification & Operational Pseudocode

**Experiment ID:** EXP-MOSAIC-033  
**Architecture:** Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI)  
**Date:** 2026-10-19  

---

## 1. Algorithmic Overview

The CRAI decision process operates in four tightly coupled phases during a single move calculation:

1. **Candidate Expansion & Feature Extraction:** Legal moves are ranked by neural priors and augmented with forcing moves (checks, captures) and quiet strategic rank infiltrations.
2. **Two-Tier Risk Qualification:** Hard tactical blunders (SEE < -300 cp, immediate mates) are strictly filtered out; soft tactical volatility is estimated.
3. **Attribution-Guided Value of Computation (VoC):** Search time is dynamically budgeted across candidate moves based on their probability of flipping the decision and their tactical volatility.
4. **Iterative Deepening & Quiescence Search:** Alpha-beta search is performed per candidate within allocated time bounds, tracking search score stability across plies.
5. **Counterfactual Attribution & MAP-Elites Selection:** If a candidate suffers a sharp drop, attribution updates the risk threshold $\tau$ and future expansion rules. Qualified candidates are mapped into a 2D behavioral niche grid (King Pressure vs. Pawn Structure Dynamism), and the elite candidate maximizing quality and non-repetitive diversity is selected.

---

## 2. Formal Pseudocode

### 2.1 Complete CRAI Decision Process

```python
def select_crai_move(
    board: chess.Board,
    history: GameHistoryTracker,
    wallclock_budget_ms: float = 1000.0,
    model: MosaicNeuralModel,
    transposition_table: TranspositionTable,
    feedback_state: CRAIFeedbackState,
) -> CRAISelectionResult:
    """
    Main entry point for Counterfactual, Risk-Constrained Adaptive Intelligence.
    """
    start_time = now_ms()
    deadline = start_time + wallclock_budget_ms

    # 1. Candidate Generation with Feedback-Adjusted Expansion
    K_priors = feedback_state.current_k_priors  # Default 8, expands if a_gen high
    candidates = generate_expanded_candidates(board, model, K=K_priors)

    if not candidates:
        return fallback_legal_move(board)

    # 2. Two-Tier Tactical Risk Qualification
    qualified_candidates = []
    for cand in candidates:
        r_hard = evaluate_hard_risk(board, cand.move)
        if r_hard >= 1.0:
            continue  # Hard tactical prohibition
        
        r_soft = evaluate_soft_risk(board, cand.move, model)
        cand.risk_score = r_soft
        
        # Conformal risk filter
        if r_soft <= feedback_state.tau_risk:
            qualified_candidates.append(cand)

    # If all candidates fail risk filter, fallback to minimum risk candidate
    if not qualified_candidates:
        qualified_candidates = [min(candidates, key=lambda c: c.risk_score)]

    # 3. Value of Computation (VoC) Budget Allocation
    remaining_budget = max(50.0, deadline - now_ms() - 25.0)  # Reserve 25ms safety margin
    voc_allocations = compute_candidate_voc_allocations(
        board=board,
        candidates=qualified_candidates,
        total_budget_ms=remaining_budget,
        tau_risk=feedback_state.tau_risk
    )

    # 4. Attribution-Guided Candidate Search
    evaluated_candidates = []
    root_leader_score = -INFINITY
    root_leader_move = None

    for cand, alloc_time_ms in zip(qualified_candidates, voc_allocations):
        if now_ms() >= deadline - 20.0:
            break

        cand_start = now_ms()
        cand_deadline = min(deadline - 15.0, cand_start + alloc_time_ms)

        # Execute Alpha-Beta with Quiescence Search on candidate root
        search_result = search_candidate_subtree(
            board=board,
            move=cand.move,
            deadline=cand_deadline,
            tt=transposition_table,
            depth_limit=4
        )

        cand.search_score = search_result.score_cp
        cand.search_depth = search_result.depth_reached
        cand.nodes = search_result.nodes
        cand.volatility = search_result.volatility
        evaluated_candidates.append(cand)

        if cand.search_score > root_leader_score:
            root_leader_score = cand.search_score
            root_leader_move = cand.move

        # 5. Online Counterfactual Attribution Loop
        if search_result.volatility >= 100.0:  # Sharp score drop
            attribution = attribute_failure(
                board=board,
                cand=cand,
                search_result=search_result,
                feedback_state=feedback_state
            )
            # Update feedback state online
            feedback_state.apply_attribution(attribution)

    if not evaluated_candidates:
        evaluated_candidates = qualified_candidates

    # 6. Risk-Constrained 2D MAP-Elites Selection
    soundness_cutoff = root_leader_score - 35.0  # 35 cp ground-truth bound
    map_elites_grid = MAPElitesGrid(dim_x=4, dim_y=4)

    for cand in evaluated_candidates:
        # Strict soundness filter
        if cand.search_score < soundness_cutoff:
            continue
        
        # Calculate behavioral features
        phi_king = compute_king_pressure(board, cand.move)
        phi_pawn = compute_pawn_dynamism(board, cand.move)
        cand.behavior = (phi_king, phi_pawn)

        # Repetition penalty from history tracker
        repetition_count = history.get_repetition_count_after(board, cand.move)
        cand.repetition_penalty = repetition_count * 250.0

        # Effective selection fitness
        cand.fitness = (
            cand.search_score 
            - feedback_state.gamma_risk * cand.risk_score 
            - cand.repetition_penalty
        )

        map_elites_grid.insert(cand)

    # Pick best elite from diverse populated cells
    selected_candidate = map_elites_grid.select_diverse_elite(
        root_leader_move=root_leader_move,
        novelty_weight=feedback_state.gamma_novelty
    )

    elapsed_ms = now_ms() - start_time
    return CRAISelectionResult(
        move=selected_candidate.move,
        score_cp=selected_candidate.search_score,
        risk_score=selected_candidate.risk_score,
        behavior=selected_candidate.behavior,
        depth_reached=selected_candidate.search_depth,
        nodes=sum(c.nodes for c in evaluated_candidates),
        latency_ms=elapsed_ms,
        feedback_state=feedback_state
    )
```

---

## 3. Module Specifications & Interfaces

### 3.1 Two-Tier Risk Qualification Module
- **Input:** `chess.Board`, `chess.Move`, `MosaicNeuralModel`.
- **Output:** `RiskAssessment(hard_prohibited: bool, soft_risk: float, reason: str)`.
- **Latency Budget:** $\le 1.5\text{ ms}$ for 16 candidates.

### 3.2 VoC Search Scheduler Module
- **Input:** `List[Candidate]`, `remaining_budget_ms: float`, `tau_risk: float`.
- **Output:** `List[float]` (allocated wall-clock milliseconds per candidate).
- **Invariants:** $\sum t_i \le \text{remaining\_budget\_ms}$; $t_i \ge 15.0\text{ ms}$.

### 3.3 MAP-Elites 2D Grid Module
- **Grid Dimensions:** $4 \times 4$ (16 discrete behavioral niches).
  - *Axis X (King Attack Pressure):* Low $[0, 0.25)$, Mild $[0.25, 0.5)$, Moderate $[0.5, 0.75)$, Heavy $[0.75, 1.0]$.
  - *Axis Y (Pawn Structure Dynamism):* Solid/Locked $[0, 0.25)$, Moderate $[0.25, 0.5)$, Dynamic $[0.5, 0.75)$, Fluid/Tactical $[0.75, 1.0]$.
- **Elite Storage:** Each cell stores the candidate with highest fitness $V(m) - \lambda \mathcal{R}(m) - \text{Repetition}(m)$.

### 3.4 Counterfactual Failure Attributor Module
- **Trigger:** Score drop between 0-ply and deep search $\Delta V \ge 100.0\text{ cp}$.
- **Attribution Channels:**
  - $a_{\text{gen}}$: Refuting move had policy rank $>20$ and was not generated.
  - $a_{\text{search}}$: Refuting tactical sequence required $\ge 2$ plies of quiet maneuvering.
  - $a_{\text{risk}}$: Soft risk was between $0.20$ and $\tau_{\text{risk}}$, indicating threshold was too permissive.
  - $a_{\text{pref}}$: Selected move was non-leader that blundered on tactical leaf.
- **Feedback Action:** Adjusts `tau_risk`, `K_priors`, and `gamma_novelty` in `CRAIFeedbackState`.
