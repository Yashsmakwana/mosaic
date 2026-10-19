# MOSAIC Architectural Decision Log

This is an append-only log of technical and architectural decisions for the MOSAIC research project.

---

## ADR-001: Separation of Raw Engine Outputs, Derived Features, and Meta-Evaluations
- **Decision**: Store raw engine outputs, objective board features, and LLM meta-evaluations in strictly partitioned namespaces and files. Never overwrite raw data.
- **Reason**: Research hypotheses (such as "interesting = high branching factor" or "interesting = Stockfish disagreement") must not be hardcoded into data collection. Preserving raw evidence allows retrospective re-analysis as hypotheses evolve.
- **Alternatives**: Pre-aggregating engine scores into a single weighted composite score; filtering out moves that engines rate below -1.0.
- **Expected Consequence**: Slightly higher disk footprint per example, but complete auditability, reproducibility, and freedom from premature inductive bias.
- **Date**: 2026-10-02

---

## ADR-002: Modular Specialist Engine Interface with Deterministic Fallbacks
- **Decision**: Define a common `ChessEngine` abstract base class returning normalized `EngineAnalysisResult` models, equipped with deterministic synthetic fallback implementations when external binaries/models are absent.
- **Reason**: Research infrastructure must be testable, portable across developer environments, and capable of executing CI/CD smoke tests without forcing multi-gigabyte neural weight downloads upfront.
- **Alternatives**: Fail immediately if any binary is missing; wrap only Stockfish and leave others unimplemented until weights exist.
- **Expected Consequence**: Clean decoupling of pipeline orchestration from binary installation; unambiguous provenance tags (`engine_version` explicitly marks synthetic vs real binary runs).
- **Date**: 2026-10-02

---

## ADR-003: 4! Sequential Permutation Pipeline Architecture
- **Decision**: Implement explicit tracking for both independent multi-engine analysis and all 24 sequential permutations ($4!$) of Stockfish, Lc0, Maia, and Otter, passing prior models' structured outputs into subsequent stages.
- **Reason**: The core scientific question (Question 2) investigates whether ordering effects influence multi-agent synthesis and LLM meta-evaluation.
- **Alternatives**: Hardcoding a fixed pipeline order (e.g. Stockfish → Lc0 → Maia → Otter).
- **Expected Consequence**: Experimental framework can systematically test and compare the variance between all 24 permutations.
- **Date**: 2026-10-02

---

## ADR-004: Configurable Provider-Agnostic LLM Meta-Evaluator
- **Decision**: Decouple the meta-evaluator interface from any single commercial API, using configuration-driven dispatch supporting Gemini 3.8 Flash (high thinking) as the primary experimental target, with built-in mock fallbacks.
- **Reason**: Avoid vendor lock-in; allow seamless switching between cloud models, local open-source LLMs, and offline test harnesses.
- **Alternatives**: Hardcoding Google GenAI SDK calls directly inside analysis routines.
- **Expected Consequence**: Easy configuration changes via `configs/meta_evaluator.yaml`; deterministic offline tests.
- **Date**: 2026-10-02

---

## ADR-005: Strict JSON Schema Validation and Provenance Guarantee
- **Decision**: Enforce strict JSON Schema validation (`annotation_schema.json`) on all exported dataset records, requiring cryptographic hashing of inputs and complete provenance trails (source game, ply, engine versions, prompt versions, timestamps).
- **Reason**: Downstream machine learning models require clean, uncorrupted, reproducible training data. Anonymous labels are strictly disallowed.
- **Alternatives**: Ad-hoc dictionary serialization or unvalidated JSONL dumps.
- **Expected Consequence**: Early detection of schema drift or corrupt records at generation time rather than during model training.
- **Date**: 2026-10-02

---

## ADR-006: Direct In-Session Agentic Meta Judge Protocol
- **Decision**: Support `provider: "agent"` where the active agent (operating as Gemini 3.8 Flash with high thinking tokens) directly serves as the Meta Judge, eliminating the requirement for external `GEMINI_API_KEY` credentials during interactive research sessions.
- **Reason**: The developer/researcher session already runs on Gemini 3.8 Flash (High Thinking). Direct in-session evaluation avoids unnecessary external API calls, latency, rate limits, and authentication overhead while maintaining full grandmaster-level multi-perspective reasoning and strict schema adherence.
- **Alternatives**: Forcing the user to create and paste Google Cloud/AI Studio API keys into `.env`; falling back only to simplistic offline mocks.
- **Expected Consequence**: Immediate zero-config qualitative evaluations grounded in specialist consensus/divergence with complete provenance tagging (`model: gemini-3.8-flash`, `model_version: in-session-expert-judge`).
- **Date**: 2026-10-02
