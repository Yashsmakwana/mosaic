# CRAI Architecture, Interfaces, and Dataflow Specification

**Experiment ID:** EXP-MOSAIC-033  
**Architecture:** Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI)  
**Date:** 2026-10-19  

---

## 1. System Architecture & Component Diagram

The CRAI engine builds on top of the remediated MOSAIC Prime v1.1 search infrastructure, introducing a dynamic bidirectional feedback loop between candidate qualification, search allocation, and behavioral selection.

```mermaid
flowchart TD
    subgraph INGRESS ["1. Game State & Ingress"]
        FEN["Current Position (FEN)"]
        HIST["Game History Tracker"]
        BUDGET["Time Allocator (1.0 - 10.0s)"]
    end

    subgraph EXPANSION ["2. Candidate Expansion & Qualification"]
        GEN["Adaptive Candidate Generator"]
        NEURAL["Frozen Neural Model (77f534ce...)"]
        GEN -->|Neural Priors Top-K| CANDS["Expanded Candidate Pool"]
        GEN -->|Forcing Checks & Captures| CANDS
        GEN -->|7th/8th Rank Infiltrations| CANDS
        
        RISK["Two-Tier Risk Qualifier"]
        CANDS --> RISK
        RISK -->|Hard SEE <= -300cp| PRUNE["Tactical Pruning"]
        RISK -->|Soft Volatility <= tau| QUALIFIED["Qualified Candidate Set"]
    end

    subgraph SEARCH_ALLOCATION ["3. Attribution-Guided VoC Allocation"]
        VOC["Value-of-Computation Scheduler"]
        QUALIFIED --> VOC
        VOC -->|Decision Flip Probability * Risk| TIME_MAP["Candidate Time Allocations t(m_i)"]
    end

    subgraph ENGINE_SEARCH ["4. Alpha-Beta & Quiescence Search"]
        TIME_MAP --> ITER_SEARCH["Iterative Deepening Search"]
        TT["Transposition Table (Normalized Mate)"]
        QS["Quiescence Search (Capture / Checks)"]
        ITER_SEARCH <--> TT
        ITER_SEARCH <--> QS
        ITER_SEARCH --> EVAL_RESULTS["Candidate Evaluations & Volatility"]
    end

    subgraph ATTRIBUTION_FEEDBACK ["5. Closed-Loop Counterfactual Attribution"]
        ATTR["Failure Attribution Operator"]
        EVAL_RESULTS -->|Score Drop >= 100cp| ATTR
        ATTR -->|A_gen: Expand K| GEN
        ATTR -->|A_risk: Tighten tau| RISK
        ATTR -->|A_search: Route VoC| VOC
    end

    subgraph BEHAVIORAL_SELECTION ["6. Risk-Constrained MAP-Elites Selection"]
        EVAL_RESULTS --> SOUND_FILTER["Soundness Gate (V >= V_max - 35cp)"]
        SOUND_FILTER --> BEHAVIOR["2D Behavioral Mapping (King vs Pawn)"]
        HIST -->|Repetition Penalty| BEHAVIOR
        BEHAVIOR --> MAP_GRID["4x4 MAP-Elites Grid"]
        MAP_GRID --> FINAL_SELECT["Elite Selection with Non-Repetitive Novelty"]
    end

    FINAL_SELECT --> BEST_MOVE["Selected Move (UCI / SAN)"]
```

---

## 2. Data Structures & Schema Definitions

### 2.1 CandidateMove
```python
@dataclass
class CandidateMove:
    move: chess.Move
    prior_prob: float
    is_forcing: bool
    is_infiltration: bool
    see_score: float
    hard_risk: float = 0.0
    soft_risk: float = 0.0
    allocated_ms: float = 0.0
    search_score: float = -1e9
    search_depth: int = 0
    nodes: int = 0
    volatility: float = 0.0
    behavior_coords: Tuple[float, float] = (0.0, 0.0)
    fitness: float = -1e9
```

### 2.2 CRAIFeedbackState
```python
@dataclass
class CRAIFeedbackState:
    tau_risk: float = 0.35          # Dynamic risk threshold [0.15, 0.50]
    current_k_priors: int = 8       # Adaptive prior expansion [8, 20]
    gamma_novelty: float = 15.0     # Diversity weight in centipawns
    gamma_risk: float = 100.0       # Risk penalty scaling
    recent_attributions: List[Dict[str, Any]] = field(default_factory=list)

    def apply_attribution(self, a_gen: float, a_search: float, a_risk: float, a_pref: float) -> None:
        """Closed-loop feedback parameter update."""
        if a_gen > 0.5:
            self.current_k_priors = min(20, self.current_k_priors + 4)
        if a_risk > 0.5:
            self.tau_risk = max(0.15, self.tau_risk * 0.85)
        if a_pref > 0.5:
            self.gamma_novelty = max(2.0, self.gamma_novelty * 0.70)
```

### 2.3 MAP-Elites 2D Grid
- **Coordinate Space:** $\mathbb{R}^2 \in [0.0, 1.0] \times [0.0, 1.0]$.
- **Dimension 1 (X):** King Attack Pressure $\in [0, 1]$.
  - Factors: checks, attackers in king zone, open files against opposing king.
- **Dimension 2 (Y):** Pawn Structure Dynamism $\in [0, 1]$.
  - Factors: passed pawns, pawn levers/breaks, center pawn tension.
- **Cell Structure:** 16 bins ($4 \times 4$). Each bin stores the move maximizing:
  $$\text{Fitness}(m) = V(m) - \gamma_{\text{risk}} \cdot \mathcal{R}(m) - 250.0 \cdot \text{RepetitionCount}(m)$$

---

## 3. Real-Time Deadlines, UCI Protocol & Cancellation Hooks

1. **Non-Blocking Interruption:**
   - The engine integrates directly with `threading.Event` stop signals.
   - Quiescence search and Alpha-Beta loops poll the deadline every 8 nodes:
     ```python
     if (self.total_nodes & 7) == 0 and budget_controller.should_terminate():
         return alpha
     ```
2. **UCI Compatibility:**
   - Compatible with `isready`, `position fen ... moves ...`, `go wtime ... btime ...`, `stop`, `quit`.
   - Guaranteed response within 35 ms of `stop` command reception.
3. **Standalone Inference:**
   - Pure Python + PyTorch + python-chess execution.
   - Zero runtime dependence on external engines (Stockfish/Lc0). External engines are quarantined strictly to offline evaluation oracles.
