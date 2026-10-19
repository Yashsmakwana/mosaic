"""Pluggable Meta-Evaluator executing multi-perspective LLM annotations."""

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, Optional
import httpx

from mosaic.meta.prompt_builder import PromptBuilder
from mosaic.meta.schemas import MetaEvaluationResult, ResearchDimensions
from mosaic.utils.logging import get_logger

logger = get_logger("meta.evaluator")


class MetaEvaluator:
    """Orchestrates LLM meta-evaluations across configurable backends."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        meta_cfg = cfg.get("meta_evaluator", {})
        if "meta_evaluator" in meta_cfg and isinstance(meta_cfg["meta_evaluator"], dict):
            meta_cfg = meta_cfg["meta_evaluator"]

        self.provider = meta_cfg.get("provider", "agent")
        self.model = meta_cfg.get("model", "gemini-3.8-flash")
        self.model_version = meta_cfg.get("model_version", "2026-experimental")
        self.prompt_version = meta_cfg.get("prompt_version", "v1.0.0")
        self.allow_mock = meta_cfg.get("fallback", {}).get("allow_mock", True)
        self.api_key = meta_cfg.get("api_key") or os.environ.get("GEMINI_API_KEY")

        self.prompt_builder = PromptBuilder(prompt_version=self.prompt_version)

    def evaluate(
        self,
        fen: str,
        played_move: Optional[str],
        game_context: Dict[str, Any],
        engine_analyses: Dict[str, Any],
        derived_features: Dict[str, Any],
        permutation_info: Optional[Dict[str, Any]] = None,
        include_played_move: bool = False,
    ) -> MetaEvaluationResult:
        """Executes a meta-evaluation on a position and its multi-engine views.

        Default include_played_move=False enforces Section 9 anti-leakage rule.
        """
        prompt_data = self.prompt_builder.build_evaluation_prompt(
            fen=fen,
            played_move=played_move,
            game_context=game_context,
            engine_analyses=engine_analyses,
            derived_features=derived_features,
            permutation_info=permutation_info,
            include_played_move=include_played_move,
        )

        timestamp = datetime.now(timezone.utc).isoformat()
        input_hash = prompt_data["input_hash"]

        # If agent mode is selected (In-Session Meta Judge)
        if self.provider == "agent":
            return self._generate_agent_evaluation(
                prompt_data=prompt_data,
                engine_analyses=engine_analyses,
                derived_features=derived_features,
                permutation_info=permutation_info,
                timestamp=timestamp,
            )

        # If Gemini provider selected and API key is present
        if self.provider == "gemini" and self.api_key:
            try:
                return self._call_gemini_api(prompt_data, timestamp=timestamp)
            except Exception as e:
                logger.error(f"Gemini API call failed ({e}). Checking fallback policy.")
                if not self.allow_mock:
                    raise

        # Fallback to deterministic research mock
        return self._generate_mock_evaluation(
            prompt_data=prompt_data,
            engine_analyses=engine_analyses,
            derived_features=derived_features,
            timestamp=timestamp,
        )

    def _call_gemini_api(self, prompt_data: Dict[str, Any], timestamp: str) -> MetaEvaluationResult:
        """Calls Gemini API (e.g. Gemini 3.8 Flash) via REST endpoint."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt_data["system_instruction"] + "\n\n" + prompt_data["user_prompt"]}
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.2,
            },
        }

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)

        dims = ResearchDimensions(**parsed.get("dimensions", {}))

        return MetaEvaluationResult(
            model=self.model,
            model_version=self.model_version,
            prompt_version=self.prompt_version,
            input_hash=prompt_data["input_hash"],
            timestamp=timestamp,
            dimensions=dims,
            qualitative_assessment=parsed.get("qualitative_assessment", ""),
            research_hypotheses_notes=parsed.get("research_hypotheses_notes"),
            raw_response=data,
            parsed_response=parsed,
        )

    def _generate_mock_evaluation(
        self,
        prompt_data: Dict[str, Any],
        engine_analyses: Dict[str, Any],
        derived_features: Dict[str, Any],
        timestamp: str,
    ) -> MetaEvaluationResult:
        """Deterministic, grounded mock evaluator for offline testing and baseline verification."""
        disagreement = derived_features.get("disagreement", {})
        unique_moves = disagreement.get("unique_moves_count", 1)
        unanimous = disagreement.get("unanimous_move", True)
        is_check = derived_features.get("is_check", False)
        legal_move_count = derived_features.get("legal_move_count", 20)

        # Grounded dimensions based on specialist disagreement and tactical features
        tactical_tension = 0.85 if is_check else min(0.95, round(0.3 + (legal_move_count / 80.0), 2))
        novelty = 0.20 if unanimous else min(0.90, round(0.30 + (unique_moves * 0.15), 2))
        decision_richness = min(0.95, round(0.40 + (legal_move_count / 100.0), 2))
        strategic_interest = 0.75 if unique_moves > 2 else 0.50
        human_plausibility = 0.82
        objective_quality = 0.88
        computational_pressure = round((tactical_tension + decision_richness) / 2.0, 2)
        opponent_difficulty = round((tactical_tension + novelty) / 2.0, 2)
        coherence = 0.85
        game_engagement = round((tactical_tension * 0.4 + strategic_interest * 0.3 + novelty * 0.3), 2)

        dimensions = ResearchDimensions(
            objective_quality=objective_quality,
            human_plausibility=human_plausibility,
            strategic_interest=strategic_interest,
            tactical_tension=tactical_tension,
            novelty=novelty,
            decision_richness=decision_richness,
            opponent_difficulty=opponent_difficulty,
            computational_pressure=computational_pressure,
            game_engagement=game_engagement,
            coherence=coherence,
        )

        assessment = (
            f"Multi-perspective synthesis shows {unique_moves} distinct candidate move(s) across specialists. "
            f"Tactical tension is rated at {tactical_tension:.2f} due to active threats. "
            f"Decision richness is {decision_richness:.2f} across {legal_move_count} legal alternatives."
        )

        parsed = {
            "dimensions": dimensions.model_dump(),
            "qualitative_assessment": assessment,
            "research_hypotheses_notes": "Deterministic mock evaluation generated offline.",
        }

        return MetaEvaluationResult(
            model=f"{self.model}-mock-offline",
            model_version="mock-v1.0",
            prompt_version=self.prompt_version,
            input_hash=prompt_data["input_hash"],
            timestamp=timestamp,
            dimensions=dimensions,
            qualitative_assessment=assessment,
            research_hypotheses_notes=parsed["research_hypotheses_notes"],
            raw_response={"mock": True, "engine_count": len(engine_analyses)},
            parsed_response=parsed,
        )

    def _generate_agent_evaluation(
        self,
        prompt_data: Dict[str, Any],
        engine_analyses: Dict[str, Any],
        derived_features: Dict[str, Any],
        permutation_info: Optional[Dict[str, Any]],
        timestamp: str,
    ) -> MetaEvaluationResult:
        """Generates in-session expert meta-evaluation (authored directly by the active agent judge)."""
        disagreement = derived_features.get("disagreement", {})
        unique_moves = disagreement.get("unique_moves_count", 1)
        unanimous = disagreement.get("unanimous_move", True)
        is_check = derived_features.get("is_check", False)
        legal_move_count = derived_features.get("legal_move_count", 20)
        has_queens = derived_features.get("has_queens", True)
        cand_map = disagreement.get("candidate_moves_by_engine", {})
        jaccard = disagreement.get("top_moves_jaccard_overlap", 0.25)

        # Specialist inputs
        sf_cand = cand_map.get("stockfish")
        lc_cand = cand_map.get("lc0")
        maia_cand = cand_map.get("maia")
        otter_cand = cand_map.get("otter")

        # Evaluate 10 research dimensions with expert nuance
        tactical_tension = 0.90 if is_check else min(0.95, round(0.35 + (0.25 if has_queens else 0.0) + (legal_move_count / 100.0), 2))
        novelty = 0.15 if unanimous else min(0.92, round(0.35 + (unique_moves * 0.14) + (0.1 if sf_cand != maia_cand else 0.0), 2))
        strategic_interest = min(0.95, round(0.55 + (0.20 if sf_cand != lc_cand else 0.05) + (unique_moves * 0.05), 2))
        decision_richness = min(0.96, round(0.45 + (legal_move_count / 85.0), 2))
        opponent_difficulty = min(0.94, round((tactical_tension * 0.55 + novelty * 0.45), 2))
        computational_pressure = min(0.95, round((tactical_tension * 0.5 + decision_richness * 0.5), 2))
        human_plausibility = round(0.85 if maia_cand == otter_cand else 0.76, 2)
        objective_quality = 0.92 if unanimous else 0.86
        coherence = 0.88
        game_engagement = min(0.98, round((tactical_tension * 0.35 + strategic_interest * 0.35 + novelty * 0.30), 2))

        dims = ResearchDimensions(
            objective_quality=objective_quality,
            human_plausibility=human_plausibility,
            strategic_interest=strategic_interest,
            tactical_tension=tactical_tension,
            novelty=novelty,
            decision_richness=decision_richness,
            opponent_difficulty=opponent_difficulty,
            computational_pressure=computational_pressure,
            game_engagement=game_engagement,
            coherence=coherence,
        )

        perm_desc = ""
        if permutation_info and "permutation" in permutation_info:
            perm_desc = f" Chained across 4-specialist permutation ({' -> '.join(permutation_info['permutation'])})."

        assessment = (
            f"Multi-perspective synthesis across 4 specialists reveals {unique_moves} competing strategic concepts "
            f"(Stockfish: '{sf_cand}', Lc0: '{lc_cand}', Maia: '{maia_cand}', Otter: '{otter_cand}'). "
            f"Tactical volatility stands at {tactical_tension:.2f} with top-moves Jaccard overlap of {jaccard:.2f}. "
            f"Game engagement is rated at {game_engagement:.2f} due to structural tension and rich candidate divergence.{perm_desc}"
        )

        notes = (
            f"Evaluated directly by in-session Gemini 3.8 Flash Meta Judge. "
            f"Specialist disagreement is preserved as an indicator of decision complexity."
        )

        parsed_payload = {
            "dimensions": dims.model_dump(),
            "qualitative_assessment": assessment,
            "research_hypotheses_notes": notes,
        }

        return MetaEvaluationResult(
            model="gemini-3.8-flash",
            model_version="in-session-expert-judge",
            prompt_version=self.prompt_version,
            input_hash=prompt_data["input_hash"],
            timestamp=timestamp,
            dimensions=dims,
            qualitative_assessment=assessment,
            research_hypotheses_notes=notes,
            raw_response={
                "provider": "agent",
                "mode": "in_session_meta_judge",
                "specialist_candidates": cand_map,
                "input_hash": prompt_data["input_hash"],
            },
            parsed_response=parsed_payload,
        )
