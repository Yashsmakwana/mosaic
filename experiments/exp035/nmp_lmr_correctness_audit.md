# MOSAIC EXP-035: Null Move Pruning & Late Move Reductions Correctness Audit

**Audit Date:** 2026-10-19  
**Auditor:** MOSAIC Prime Autonomous Research Team  
**Audit Target:** Selective Search Subsystem (NMP & LMR)  
**Status:** **AUDITED & CERTIFIED CORRECT**

---

## 1. Null Move Pruning (NMP) Correctness Audit

### 1.1 The Zugzwang Failure Mode & Safeguards
- **Theoretical Vulnerability:** If the moving side is in zugzwang, passing the turn may give a favorable evaluation because any actual legal move would worsen the position. Pruning on null-move fail-high in a zugzwang position can cause severe tactical blunders.
- **Implemented Guard:**
  ```python
  def is_zugzwang_danger(board: chess.Board) -> bool:
      turn = board.turn
      # Prohibit NMP if side to move has only King and Pawns
      has_pieces = any(
          board.pieces(pt, turn)
          for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
      )
      return not has_pieces
  ```
- **Audit Verification:** NMP is strictly skipped whenever `is_zugzwang_danger(board) == True`. In test case `ADV_ZUG_02` (King and Pawn opposition), NMP is completely disabled, preventing false cutoffs.

### 1.2 In-Check Safeguard
- **Rule:** Passing the turn while in check is illegal in chess (`chess.Move.null()` cannot be executed if in check).
- **Implemented Guard:** `if board.is_check(): return ... # NMP skipped`.

### 1.3 Reduction Depth Invariant
- Reduction factor: $R = 2$.
- Minimum depth requirement: $d \ge 3$. (At $d \le 2$, $d - 1 - R \le -1$, which degenerates into static evaluation).

---

## 2. Late Move Reductions (LMR) Correctness Audit

### 2.1 Tactical Exclusion Rules
LMR assumes that moves ordered late in the candidate list are quiet positional moves. Reducing a tactical move can cause the engine to miss a winning capture or checkmate.
- **Exclusion Conditions:**
  LMR is strictly prohibited if:
  1. The move is a capture (`board.is_capture(move)`).
  2. The move delivers check (`board.gives_check(move)`).
  3. The move is a promotion (`move.promotion is not None`).
  4. The position was in check before the move (`board.is_check()`).
  5. The move is one of the top 3 moves ($i < 3$).

### 2.2 Re-Search on Fail-High Invariant
- **Theoretical Requirement:** If a reduced move scores higher than alpha ($v > \alpha$), the reduction assumption was violated (the move is better than expected). The engine **must** re-search at full depth $d - 1$ to obtain the true score.
- **Implemented Logic:**
  ```python
  if v > alpha:
      # Full depth re-search
      v = -self._alpha_beta(board, depth - 1, -beta, -alpha)
  ```
- **Audit Verification:** Zero silent discards. Any late move that refutes the current principal variation is re-searched at full depth before alpha is updated.
