"""Prompt generation for the LLM Meta-Evaluator."""

import json
from typing import Any, Dict, Optional
from mosaic.utils.hashing import hash_dict, hash_string


class PromptBuilder:
    """Constructs structured, reproducible meta-evaluation prompts."""

    def __init__(self, prompt_version: str = "v1.0.0") -> None:
        self.prompt_version = prompt_version

    def build_evaluation_prompt(
        self,
        fen: str,
        played_move: Optional[str],
        game_context: Dict[str, Any],
        engine_analyses: Dict[str, Any],
        derived_features: Dict[str, Any],
        permutation_info: Optional[Dict[str, Any]] = None,
        include_played_move: bool = False,  # Strict Anti-Leakage default: exclude human target move
    ) -> Dict[str, Any]:
        """Builds prompt payload and calculates deterministic input hash.

        Enforces Section 9 Anti-Leakage rule: played_move is excluded from judge
        inputs by default to prevent leakage into candidate annotations.
        """
        input_payload = {
            "fen": fen,
            "game_context": game_context,
            "engine_analyses": engine_analyses,
            "derived_features": derived_features,
            "permutation_info": permutation_info,
            "prompt_version": self.prompt_version,
        }
        if include_played_move and played_move is not None:
            input_payload["played_move"] = played_move

        input_hash = hash_dict(input_payload)

        system_instruction = (
            "You are the MOSAIC Meta-Evaluator, an impartial, highly analytical chess intelligence researcher. "
            "Your objective is NOT simply to pick the highest engine-rated move, but to synthesize multi-perspective "
            "signals from distinct chess specialists (tactical calculation, positional harmony, human likelihood, "
            "and time-conditioned behavioral momentum).\n\n"
            "Evaluate the position and move along the 10 MOSAIC Research Dimensions (scores 0.0 to 1.0):\n"
            "1. objective_quality: Tactical/positional soundness without blunders.\n"
            "2. human_plausibility: Likelihood of human selection across rating bands.\n"
            "3. strategic_interest: Structural/positional imbalances and dynamic ideas.\n"
            "4. tactical_tension: Active threats, pins, king danger, complications.\n"
            "5. novelty: Departure from common book or engine dogmas.\n"
            "6. decision_richness: Distinct viable plans available for both sides.\n"
            "7. opponent_difficulty: Practical defensive hurdle for the opponent.\n"
            "8. computational_pressure: Search depth required to navigate complications.\n"
            "9. game_engagement: Aesthetic, dramatic, and psychological tension.\n"
            "10. coherence: Logical continuity with prior move history.\n\n"
            "Output STRICT JSON ONLY adhering to this format:\n"
            "{\n"
            '  "dimensions": {\n'
            '    "objective_quality": float,\n'
            '    "human_plausibility": float,\n'
            '    "strategic_interest": float,\n'
            '    "tactical_tension": float,\n'
            '    "novelty": float,\n'
            '    "decision_richness": float,\n'
            '    "opponent_difficulty": float,\n'
            '    "computational_pressure": float,\n'
            '    "game_engagement": float,\n'
            '    "coherence": float\n'
            "  },\n"
            '  "qualitative_assessment": "string",\n'
            '  "research_hypotheses_notes": "string"\n'
            "}"
        )

        board_block = f"### BOARD POSITION\n- FEN: {fen}\n"
        if include_played_move and played_move is not None:
            board_block += f"- Target Played Move: {played_move}\n"
        board_block += "\n"

        user_content = (
            board_block
            + f"### GAME CONTEXT\n"
            f"{json.dumps(game_context, indent=2)}\n\n"
            f"### SPECIALIST ENGINE ANALYSES\n"
            f"{json.dumps(engine_analyses, indent=2, default=str)}\n\n"
            f"### OBJECTIVE DERIVED FEATURES & DISAGREEMENT\n"
            f"{json.dumps(derived_features, indent=2, default=str)}\n"
        )

        if permutation_info:
            user_content += (
                f"\n### SEQUENTIAL PERMUTATION EXPERIMENT\n"
                f"{json.dumps(permutation_info, indent=2, default=str)}\n"
            )

        return {
            "system_instruction": system_instruction,
            "user_prompt": user_content,
            "input_hash": input_hash,
            "prompt_version": self.prompt_version,
            "input_payload": input_payload,
        }
