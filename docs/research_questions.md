# MOSAIC: Foundational Research Questions

This document outlines the core scientific questions driving the MOSAIC (Multi-Perspective Chess Intelligence) experimental program.

---

### Question 1: Can multiple chess models provide complementary information?
Traditional chess engines optimize for winning percentage via minimax/alpha-beta and evaluation heuristics. Neural engines like Leela Chess Zero prioritize positional harmony and Monte Carlo win/draw/loss curves. Human models like Maia predict human moves across rating tiers, while models like Otter incorporate game history and time pressure. Can their simultaneous perspectives capture nuances that no single engine can represent alone?

### Question 2: Does sequential ordering of specialist analysis change meta-evaluation?
When specialist evaluations are chained sequentially—such that subsequent models or meta-evaluators receive the prior models' structured insights—does the order of analysis ($4! = 24$ permutations) induce significant framing effects, information synergy, or distortion in downstream qualitative evaluation?

### Question 3: Does model disagreement contain useful information?
Conventional systems resolve disagreement by voting or taking the highest-ranked engine's choice. We hypothesize that high-divergence positions (e.g. Stockfish finding a deep tactical refutation while Maia/Otter predict a natural human blunder or sacrificial trap) correlate strongly with interestingness, practical difficulty, and aesthetic drama.

### Question 4: Can an LLM reliably interpret the combined chess-specialist outputs?
Can a modern frontier LLM (e.g., Gemini 3.8 Flash with high thinking tokens) act as an objective, nuanced meta-evaluator when presented with structured chess data? Can it distinguish between mathematical winning margin, psychological pressure, and strategic beauty without hallucinating chess rules?

### Question 5: Which measurable properties correlate with human-perceived engagement?
What mathematical and structural properties of positions and moves (branching factor, tactical volatility, king danger, evaluation swings, calculation horizon, move asymmetry) genuinely predict human engagement, aesthetic delight, and spectator interest?

### Question 6: Can those properties eventually be learned by a dedicated chess model?
Once a rich, multi-perspective dataset with verified meta-evaluations is compiled, can a dedicated neural policy/value network (the MOSAIC flagship model) be trained directly to generate games that maximize these engagement dimensions while maintaining tactical coherence?

### Question 7: How much of the resulting behavior can be distilled into an ESP32-S3 model?
Through knowledge distillation, quantized weights, and sparse architecture design, can the behavioral nuances of the flagship MOSAIC model be compressed to run in real-time on resource-constrained embedded microcontrollers (such as the Seeed Studio XIAO ESP32-S3)?
