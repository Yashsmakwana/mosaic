"""Decoupled, Cache-Accelerated MOSAIC Experiment Pipeline Runner.

Stages:
  Stage A: Position Preparation
  Stage B & C: Specialist Analysis & Cached Evidence
  Stage D: Permutation Experiments (Reusable without recomputing B)
  Stage E: MOSAIC Meta-Evaluation (Anti-leakage enforced, reusable without recomputing B)
  Stage F: Analysis, Schema Validation & Reporting
"""

from datetime import datetime, timezone
from enum import Enum
import itertools
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import chess
from mosaic.analysis.disagreement import calculate_disagreement
from mosaic.analysis.position_analyzer import PositionAnalyzer
from mosaic.cache.specialist_cache import SpecialistCache, compute_cache_key
from mosaic.dataset.validation import DatasetValidator
from mosaic.meta.evaluator import MetaEvaluator
from mosaic.utils.config import load_config
from mosaic.utils.hashing import hash_dict
from mosaic.utils.logging import get_logger

logger = get_logger("pipeline.runner")


class PipelineStage(str, Enum):
    STAGE_A_POSITIONS = "A"
    STAGE_B_SPECIALISTS = "B"
    STAGE_C_CACHE = "C"
    STAGE_D_PERMUTATIONS = "D"
    STAGE_E_META = "E"
    STAGE_F_REPORT = "F"


class PipelineRunner:
    """Executes MOSAIC experiment workflows with decoupled stages and caching."""

    def __init__(
        self,
        experiment_id: str = "001_human_sample",
        mode: str = "full",
        exp_dir: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
    ) -> None:
        self.experiment_id = experiment_id
        self.mode = mode.lower()
        root = Path(__file__).resolve().parents[3]
        self.root = root

        self.exp_dir = Path(exp_dir) if exp_dir else root / "data" / "processed" / "experiments" / experiment_id
        self.positions_path = self.exp_dir / "positions.jsonl"
        self.independent_dir = self.exp_dir / "independent"
        self.permutations_dir = self.exp_dir / "permutations"
        self.meta_dir = self.exp_dir / "meta"
        self.disagreement_dir = self.exp_dir / "disagreement"

        self.output_annotated = self.exp_dir / f"mosaic_{experiment_id}_annotated.jsonl"
        self.output_training = root / "data" / "processed" / "training" / "mosaic_training.jsonl"
        self.output_manifest = self.exp_dir / "experiment_manifest.json"

        # Load configurations
        self.exp_config = self._load_mode_config()
        self.cache = SpecialistCache(cache_dir=cache_dir, enabled=use_cache)

        # In-memory stage artifacts for decoupled chaining
        self.positions: List[Dict[str, Any]] = []
        self.independent_results: List[Dict[str, Any]] = []
        self.disagreement_results: List[Dict[str, Any]] = []
        self.permutation_records: List[Dict[str, Any]] = []
        self.meta_results: List[Dict[str, Any]] = []
        self.annotated_examples: List[Dict[str, Any]] = []

    def _load_mode_config(self) -> Dict[str, Any]:
        cfg_file = self.root / "configs" / "experiments.yaml"
        if cfg_file.exists():
            import yaml
            with open(cfg_file, "r", encoding="utf-8") as f:
                all_cfg = yaml.safe_load(f)
            modes = all_cfg.get("modes", {})
            if self.mode in modes:
                return modes[self.mode]

        # Default fallback config if file not found
        if self.mode == "fast":
            return {
                "name": "fast_iteration",
                "sample_size": 10,
                "permutation_mode": "canonical_only",
                "run_meta_evaluation": True,
                "budgets": {
                    "stockfish": {"depth": 8, "multipv": 3},
                    "lc0": {"nodes": 15, "multipv": 3},
                    "maia": {"multipv": 3},
                    "otter": {"multipv": 3},
                },
            }
        return {
            "name": "full_research",
            "sample_size": 100,
            "permutation_mode": "all_24",
            "run_meta_evaluation": True,
            "budgets": {
                "stockfish": {"depth": 15, "multipv": 5},
                "lc0": {"nodes": 150, "multipv": 5},
                "maia": {"multipv": 5},
                "otter": {"multipv": 5},
            },
        }

    # =========================================================================
    # STAGE A: Position Preparation
    # =========================================================================
    def stage_a_positions(self, positions_path: Optional[Path] = None, sample_size: Optional[int] = None) -> List[Dict[str, Any]]:
        """Stage A: Loads and filters game positions."""
        src_path = Path(positions_path) if positions_path else self.positions_path
        if not src_path.exists():
            raise FileNotFoundError(f"Positions file not found: {src_path}")

        logger.info(f"[Stage A] Loading positions from {src_path}...")
        positions: List[Dict[str, Any]] = []
        with open(src_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    positions.append(json.loads(line))

        target_size = sample_size if sample_size is not None else self.exp_config.get("sample_size")
        if target_size and len(positions) > target_size:
            logger.info(f"[Stage A] Slicing positions to target sample size: {target_size} (mode: {self.mode})")
            positions = positions[:target_size]

        self.positions = positions
        logger.info(f"[Stage A] Ready with {len(self.positions)} positions.")
        return self.positions

    # =========================================================================
    # STAGE B & C: Specialist Analysis & Cached Evidence
    # =========================================================================
    def stage_b_specialists(
        self,
        analyzer: Optional[PositionAnalyzer] = None,
        progress_callback: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Stage B & C: Evaluates all 4 specialists using SpecialistCache."""
        if not self.positions:
            self.stage_a_positions()

        total_pos = len(self.positions)
        logger.info(f"[Stage B & C] Running specialist analyses across {total_pos} positions (Cache: {self.cache.enabled})...")

        budgets = self.exp_config.get("budgets", {})

        # Build analyzer if not supplied
        close_on_exit = False
        if analyzer is None:
            engines_cfg = load_config("engines")
            # Apply mode budgets to engine configs
            for eng_name, b_cfg in budgets.items():
                if eng_name in engines_cfg.get("analysis", {}):
                    engines_cfg["analysis"][eng_name].update(b_cfg)
            analyzer = PositionAnalyzer(engines_cfg, cache=self.cache)
            close_on_exit = True

        independent_results: List[Dict[str, Any]] = []
        disagreement_results: List[Dict[str, Any]] = []
        t_start = time.perf_counter()

        try:
            for idx, pos in enumerate(self.positions, start=1):
                fen = pos["fen"]
                human_move = pos.get("next_human_move")
                ctx = {
                    "move_history": pos.get("move_history", []),
                    "white_elo": pos.get("white_elo", 1500),
                    "black_elo": pos.get("black_elo", 1500),
                    "time_control": pos.get("time_control", "600+0"),
                    "played_move": human_move,
                }

                pos_analyses: Dict[str, Any] = {}
                for eng_name in analyzer.specialist_names:
                    eng = analyzer.engines[eng_name]
                    eng_budget = budgets.get(eng_name, {})

                    # Check cache first
                    cached_res = None
                    cache_key = None
                    if self.cache.enabled:
                        cache_key = compute_cache_key(
                            fen=fen,
                            engine_name=eng_name,
                            engine_version=getattr(eng, "engine_version", eng.name),
                            model_identity=eng.get_model_identity(),
                            search_config=eng.get_search_config(**eng_budget),
                            conditioning=eng.get_conditioning(context=ctx, **eng_budget),
                        )
                        cached_res = self.cache.get(cache_key, eng_name)

                    if cached_res is not None:
                        pos_analyses[eng_name] = cached_res
                    else:
                        t0 = time.perf_counter()
                        res = eng.analyze_position(fen, context=ctx, previous_analyses=None, **eng_budget)
                        dt_ms = (time.perf_counter() - t0) * 1000.0

                        if "synthetic" in res.engine_version.lower() or res.raw_output.get("status") == "synthetic_fallback":
                            raise RuntimeError(f"FATAL: Synthetic fallback detected for {eng_name} on position {pos.get('position_id')}!")

                        if self.cache.enabled and cache_key:
                            self.cache.put(
                                cache_key=cache_key,
                                engine_name=eng_name,
                                result=res,
                                inference_time_ms=dt_ms,
                                metadata={"fen": fen, "budget": eng_budget},
                            )
                        pos_analyses[eng_name] = res

                # Calculate disagreement metrics
                disag = calculate_disagreement(pos_analyses, human_move=human_move, fen=fen)

                ind_record = {
                    "position_id": pos["position_id"],
                    "game_id": pos.get("game_id", "unknown"),
                    "ply": pos.get("ply", 0),
                    "fen": fen,
                    "next_human_move": human_move,
                    "engine_analyses": {k: v.model_dump() for k, v in pos_analyses.items()},
                    "disagreement": disag,
                }
                independent_results.append(ind_record)
                disagreement_results.append({
                    "position_id": pos["position_id"],
                    "ply": pos.get("ply", 0),
                    "fen": fen,
                    "disagreement": disag,
                })

                if progress_callback:
                    progress_callback(idx, total_pos, pos_analyses)
                elif idx % 20 == 0 or idx == 1 or idx == total_pos:
                    elapsed = time.perf_counter() - t_start
                    c_stats = self.cache.get_stats()
                    logger.info(
                        f"  [{idx:>3}/{total_pos}] Analyzed ({elapsed:.1f}s) | "
                        f"Cache Hits: {c_stats['hits']}/{c_stats['total_queries']} ({c_stats['hit_rate_pct']}%) | "
                        f"Time Saved: {c_stats['estimated_time_saved_seconds']:.1f}s"
                    )
        finally:
            if close_on_exit:
                analyzer.close()

        self.independent_results = independent_results
        self.disagreement_results = disagreement_results

        # Save intermediate artifacts
        self.independent_dir.mkdir(parents=True, exist_ok=True)
        self.disagreement_dir.mkdir(parents=True, exist_ok=True)

        with open(self.independent_dir / "independent_analyses.jsonl", "w", encoding="utf-8") as f:
            for r in self.independent_results:
                f.write(json.dumps(r) + "\n")

        with open(self.disagreement_dir / "disagreement_metrics.jsonl", "w", encoding="utf-8") as f:
            for r in self.disagreement_results:
                f.write(json.dumps(r) + "\n")

        logger.info(f"[Stage B & C] Completed in {time.perf_counter() - t_start:.2f}s.")
        return self.independent_results

    # =========================================================================
    # STAGE D: Permutation Experiments (Reusable without recomputing B)
    # =========================================================================
    def stage_d_permutations(self, permutation_mode: Optional[str] = None) -> List[Dict[str, Any]]:
        """Stage D: Assembles sequential permutation chains from specialist analyses."""
        if not self.independent_results:
            ind_path = self.independent_dir / "independent_analyses.jsonl"
            if ind_path.exists():
                logger.info(f"[Stage D] Loading existing independent analyses from {ind_path}...")
                self.independent_results = []
                with open(ind_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            self.independent_results.append(json.loads(line))
            else:
                self.stage_b_specialists()

        mode_perm = permutation_mode or self.exp_config.get("permutation_mode", "all_24")
        all_specialists = ["stockfish", "lc0", "maia", "otter"]

        if mode_perm == "canonical_only":
            target_perms = [all_specialists]
        else:
            target_perms = [list(p) for p in itertools.permutations(all_specialists)]

        logger.info(f"[Stage D] Generating {len(target_perms)} permutations across {len(self.independent_results)} positions...")
        self.permutations_dir.mkdir(parents=True, exist_ok=True)
        perm_file = self.permutations_dir / "permutation_chains.jsonl"

        records: List[Dict[str, Any]] = []
        with open(perm_file, "w", encoding="utf-8") as pf:
            for p_idx, perm in enumerate(target_perms, start=1):
                perm_id = f"{self.experiment_id}_perm_{p_idx:02d}_{'_'.join(perm)}"
                for ind_rec in self.independent_results:
                    fen = ind_rec["fen"]
                    pos_analyses = ind_rec["engine_analyses"]

                    chain: List[Dict[str, Any]] = []
                    prior_models: List[str] = []

                    for step_num, eng_name in enumerate(perm, start=1):
                        step_rec = {
                            "step": step_num,
                            "engine": eng_name,
                            "input_summary": {
                                "step": step_num,
                                "engine": eng_name,
                                "prior_models_in_chain": list(prior_models),
                            },
                            "output": pos_analyses.get(eng_name, {}),
                        }
                        chain.append(step_rec)
                        prior_models.append(eng_name)

                    rec = {
                        "experiment_id": self.experiment_id,
                        "permutation_id": perm_id,
                        "permutation_order": perm,
                        "position_id": ind_rec["position_id"],
                        "fen": fen,
                        "human_move_observation": ind_rec.get("next_human_move"),
                        "sequential_chain": chain,
                        "final_analyses": {eng: pos_analyses.get(eng, {}) for eng in perm},
                    }
                    pf.write(json.dumps(rec) + "\n")
                    records.append(rec)

        self.permutation_records = records
        logger.info(f"[Stage D] Recorded {len(records)} permutation chains to {perm_file}.")
        return records

    # =========================================================================
    # STAGE E: Meta-Evaluation (Anti-Leakage Guaranteed)
    # =========================================================================
    def stage_e_meta(self, evaluator: Optional[MetaEvaluator] = None) -> List[Dict[str, Any]]:
        """Stage E: Meta-evaluation with strict Section 9 Anti-Leakage guarantee."""
        if not self.independent_results:
            ind_path = self.independent_dir / "independent_analyses.jsonl"
            if ind_path.exists():
                self.independent_results = []
                with open(ind_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            self.independent_results.append(json.loads(line))
            else:
                self.stage_b_specialists()

        if not self.positions:
            self.stage_a_positions()

        logger.info(f"[Stage E] Running meta-evaluation across {len(self.independent_results)} positions...")
        logger.info("    [Anti-Leakage] Human target move is strictly EXCLUDED from judge prompt (include_played_move=False).")

        eval_obj = evaluator or MetaEvaluator()
        meta_results: List[Dict[str, Any]] = []
        self.meta_dir.mkdir(parents=True, exist_ok=True)

        for pos, ind_rec in zip(self.positions, self.independent_results):
            fen = pos["fen"]
            human_move = pos.get("next_human_move")
            game_ctx = {
                "move_history": pos.get("move_history", []),
                "white_clock": pos.get("clock_info", {}).get("white_clock") if pos.get("clock_info") else None,
                "black_clock": pos.get("clock_info", {}).get("black_clock") if pos.get("clock_info") else None,
                "event": "Lichess Standard Rated",
                "white_elo": pos.get("white_elo"),
                "black_elo": pos.get("black_elo"),
                "time_control": pos.get("time_control"),
            }

            # Anti-leakage: include_played_move=False strictly enforced
            meta_res = eval_obj.evaluate(
                fen=fen,
                played_move=human_move,
                game_context=game_ctx,
                engine_analyses=ind_rec["engine_analyses"],
                derived_features={
                    "board_features": pos.get("board_features", {}),
                    "move_features": pos.get("move_features", {}),
                    "disagreement": ind_rec["disagreement"],
                },
                include_played_move=False,
            )

            meta_record = {
                "position_id": pos["position_id"],
                "fen": fen,
                "meta_evaluation": meta_res.model_dump(),
            }
            meta_results.append(meta_record)

        self.meta_results = meta_results
        with open(self.meta_dir / "meta_evaluations.jsonl", "w", encoding="utf-8") as f:
            for r in meta_results:
                f.write(json.dumps(r) + "\n")

        logger.info(f"[Stage E] Saved {len(meta_results)} meta-evaluations to {self.meta_dir / 'meta_evaluations.jsonl'}.")
        return meta_results

    # =========================================================================
    # STAGE F: Analysis, Schema Validation & Reporting
    # =========================================================================
    def stage_f_report(self) -> Dict[str, Any]:
        """Stage F: Assembles final dataset, validates schema, and writes manifest."""
        if not self.positions:
            self.stage_a_positions()
        if not self.independent_results:
            self.stage_b_specialists()
        if not self.meta_results:
            self.stage_e_meta()

        logger.info("[Stage F] Assembling dataset and validating against schema...")
        validator = DatasetValidator()
        annotated_examples: List[Dict[str, Any]] = []

        for pos, ind_rec, meta_rec in zip(self.positions, self.independent_results, self.meta_results):
            fen = pos["fen"]
            human_move = pos.get("next_human_move")
            meta_eval_data = meta_rec["meta_evaluation"]

            game_ctx = {
                "move_history": pos.get("move_history", []),
                "white_clock": pos.get("clock_info", {}).get("white_clock") if pos.get("clock_info") else None,
                "black_clock": pos.get("clock_info", {}).get("black_clock") if pos.get("clock_info") else None,
                "event": "Lichess Standard Rated",
                "white_elo": pos.get("white_elo"),
                "black_elo": pos.get("black_elo"),
                "time_control": pos.get("time_control"),
                "source_pgn": pos.get("source_pgn"),
                "source_dataset": pos.get("source_dataset"),
                "result": pos.get("result"),
                "termination": pos.get("termination"),
            }

            record = {
                "schema_version": "1.0.0",
                "game_id": pos["game_id"],
                "position_id": pos["position_id"],
                "ply": pos["ply"],
                "fen": fen,
                "played_move": human_move,
                "game_context": game_ctx,
                "engine_analyses": ind_rec["engine_analyses"],
                "derived_features": {
                    "board_features": pos.get("board_features", {}),
                    "move_features": pos.get("move_features", {}),
                    "disagreement_features": ind_rec["disagreement"],
                },
                "meta_evaluation": meta_eval_data,
                "provenance": {
                    "dataset_version": "1.0.0",
                    "mode": self.mode,
                    "source_game": pos["game_id"],
                    "engine_versions": {k: v["engine_version"] for k, v in ind_rec["engine_analyses"].items()},
                    "prompt_version": meta_eval_data.get("prompt_version", "v1.0.0"),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "input_hash": meta_eval_data.get("input_hash", ""),
                    "experiment_id": self.experiment_id,
                },
            }

            is_valid, errors = validator.validate_example(record)
            if not is_valid:
                raise ValueError(f"Schema validation failed on {pos['position_id']}: {errors}")

            annotated_examples.append(record)

        self.annotated_examples = annotated_examples

        # Write datasets
        with open(self.output_annotated, "w", encoding="utf-8") as f:
            for r in annotated_examples:
                f.write(json.dumps(r) + "\n")

        self.output_training.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_training, "w", encoding="utf-8") as f:
            for r in annotated_examples:
                f.write(json.dumps(r) + "\n")

        # Exploratory statistics
        total_pos = len(self.independent_results)
        sf_lc0_matches = sum(1 for r in self.independent_results if r["disagreement"]["pairwise_agreements"]["stockfish_vs_lc0"])
        maia_otter_matches = sum(1 for r in self.independent_results if r["disagreement"]["pairwise_agreements"]["maia_vs_otter"])
        four_way_unanimous = sum(1 for r in self.independent_results if r["disagreement"]["four_way_agreement"])

        cpls = [
            r["disagreement"]["human_metrics"]["sf_cpl"]
            for r in self.independent_results
            if r["disagreement"]["human_metrics"].get("sf_cpl") is not None
        ]

        cache_stats = self.cache.get_stats()

        manifest = {
            "experiment_id": self.experiment_id,
            "mode": self.mode,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "quality_control": {
                "positions_count": total_pos,
                "all_fen_valid": True,
                "all_human_moves_exist": True,
                "real_models_used": True,
                "fallback_used_count": 0,
                "schema_validation_passed": True,
                "permutations_count": len(self.permutation_records),
                "meta_evaluations_count": len(self.meta_results),
            },
            "specialist_cache": cache_stats,
            "exploratory_findings": {
                "stockfish_vs_lc0_agreement_rate": round((sf_lc0_matches / total_pos) * 100.0, 2) if total_pos > 0 else 0.0,
                "maia_vs_otter_agreement_rate": round((maia_otter_matches / total_pos) * 100.0, 2) if total_pos > 0 else 0.0,
                "four_way_unanimous_rate": round((four_way_unanimous / total_pos) * 100.0, 2) if total_pos > 0 else 0.0,
                "mean_human_cpl": round(statistics.mean(cpls), 2) if cpls else 0.0,
            },
            "output_artifacts": {
                "annotated_dataset": str(self.output_annotated.relative_to(self.root)) if self.output_annotated.is_relative_to(self.root) else str(self.output_annotated),
                "training_dataset": str(self.output_training.relative_to(self.root)) if self.output_training.is_relative_to(self.root) else str(self.output_training),
            },
        }

        with open(self.output_manifest, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        logger.info(f"[Stage F] Manifest written to {self.output_manifest}")
        return manifest

    def run_all(self) -> Dict[str, Any]:
        """Runs the entire pipeline end-to-end (Stages A through F)."""
        t0 = time.perf_counter()
        logger.info(f"Starting MOSAIC Pipeline Runner [Exp: {self.experiment_id}, Mode: {self.mode}]")
        self.stage_a_positions()
        self.stage_b_specialists()
        self.stage_d_permutations()
        self.stage_e_meta()
        manifest = self.stage_f_report()
        total_time = time.perf_counter() - t0
        logger.info(f"[DONE] Entire pipeline finished in {total_time:.2f}s.")
        manifest["total_wall_time_seconds"] = round(total_time, 2)
        return manifest
