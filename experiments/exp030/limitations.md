# MOSAIC Prime (EXP-030) — Known Limitations & Future Roadmap

**Experiment ID:** EXP-MOSAIC-030  
**Release Target:** MOSAIC Prime v1.0.0  
**Status:** Preregistered Epistemic Governance Standard  
**Date:** 2026-10-15  

---

## 1. Known Architectural & Operational Limitations

### 1.1 CPU Search Depth Ceiling
- Under the certified 1.0s to 10.0s calculation budget on a standard laptop CPU (Intel i7-1255U), iterative deepening typically reaches depth 2 to 4 plies with selective quiescence up to 6 plies.
- While tactical quiescence prevents 1-ply horizon blunders, deep tactical calculations (such as 7-move deep king hunt combinations) remain beyond the horizon of pure CPU-first minimax.
- **Future Roadmap:** Implement multi-threaded parallel alpha-beta (Lazy SMP / YBW) and vectorized batch leaf expansion.

### 1.2 Neural Value Head Flatness & Gradient Compression
- As documented in EXP-024 through EXP-029, the frozen SoftMoE value head exhibits compressed variation ($\approx -0.71 \pm 0.05$) across quiet positions.
- MOSAIC Prime successfully resolves this by integrating analytical material balance and mobility gradients, but a retrained value head with full-corpus contrastive loss in future releases would enhance strategic depth.

### 1.3 Opening Book Absence
- MOSAIC Prime calculates every opening move from first principles. While candidate expansion now includes standard development (central pawn pushes, castling, minor piece activation), connecting an opening book (such as a 5-ply Polyglot `.bin` book) would preserve compute for critical middlegame tension.

### 1.4 Endgame Tablebase Integration
- The current system relies on 64-bit Zobrist repetition tracking and terminal state detection, but does not query Syzygy 5-piece or 6-piece tablebases.
- In simplified endgames, tablebase probes would guarantee theoretical win/draw conversion.

---

## 2. Ranked Roadmap for MOSAIC Prime v2

| Priority | Milestone ID | Objective | Expected Impact |
|:---:|:---:|---|---|
| **P1** | **EXP-031** | Multi-threaded Lazy SMP Search | Increase search depth from 3 to 6 plies within 2.0s budget |
| **P2** | **EXP-032** | Polyglot Opening Book Integration | Eliminate opening calculation latency; ensure standard opening theory |
| **P3** | **EXP-033** | Syzygy 5-Piece Endgame Tablebase Support | 100% flawless conversion in simplified endgames |
| **P4** | **EXP-034** | Value Head Contrastive Fine-Tuning | Deep scalar positional discrimination without heuristic blending |
