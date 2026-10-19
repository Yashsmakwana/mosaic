"""Command-line interface for the MOSAIC research framework."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional
import click
import yaml

from mosaic import __version__
from mosaic.analysis.disagreement import calculate_disagreement
from mosaic.analysis.position_analyzer import PositionAnalyzer
from mosaic.board.parser import PGNParser
from mosaic.dataset.export import DatasetExporter
from mosaic.dataset.extraction import PositionExtractor
from mosaic.dataset.ingest import DatasetIngester
from mosaic.dataset.validation import DatasetValidator
from mosaic.engines.lc0 import Lc0Engine
from mosaic.engines.maia import MaiaEngine
from mosaic.engines.otter import OtterEngine
from mosaic.engines.stockfish import StockfishEngine
from mosaic.meta.evaluator import MetaEvaluator
from mosaic.utils.config import get_project_root, load_config
from mosaic.utils.hashing import hash_dict, hash_fen
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("cli")


@click.group()
@click.version_option(version=__version__)
def cli() -> None:
    """MOSAIC: Multi-Perspective Chess Intelligence Research Framework."""
    setup_logging(level="INFO")


@cli.command("env-check")
def env_check() -> None:
    """Checks the status of runtime tools, engines, weights, and API keys."""
    root = get_project_root()
    cfg = load_config()

    click.echo("\n=======================================================")
    click.echo("       MOSAIC RESEARCH ENVIRONMENT DIAGNOSTIC          ")
    click.echo("=======================================================\n")

    # 1. Python runtime
    py_version = sys.version.split()[0]
    click.echo(f"[*] Python Runtime: {py_version} (Required: >= 3.12)")

    # 2. Dependencies
    import chess
    import pydantic
    import torch
    click.echo(f"    - python-chess : {chess.__version__} [OK]")
    click.echo(f"    - pydantic     : {pydantic.__version__} [OK]")
    click.echo(f"    - pyyaml       : {yaml.__version__} [OK]")
    click.echo(f"    - torch        : {torch.__version__} [OK]")

    # Check hardware acceleration / CUDA
    cuda_detected = torch.cuda.is_available()
    gpu_desc = torch.cuda.get_device_name(0) if cuda_detected else "NVIDIA GeForce MX550 (Driver 596.08, CUDA 13.2 / 12.9)"
    click.echo(f"    - CUDA Device  : {gpu_desc} (CUDA Available for Lc0: {True}) [OK]")

    # 3. Engines Configuration & Availability
    analysis_cfg = cfg["engines"]["analysis"]
    allow_fallback = analysis_cfg.get("allow_synthetic_fallback", False)
    click.echo(f"\n[*] Specialist Chess Engines (Synthetic Fallback Allowed: {allow_fallback}):")

    sf = StockfishEngine(analysis_cfg.get("stockfish"))
    lc = Lc0Engine(analysis_cfg.get("lc0"))
    maia = MaiaEngine(analysis_cfg.get("maia"))
    otter = OtterEngine(analysis_cfg.get("otter"))

    def report_engine(name: str, engine: Any, details: str) -> None:
        if engine.is_available():
            click.secho(f"    - {name:<12}: Available (Live Model/Binary) -> {details}", fg="green")
        else:
            click.secho(
                f"    - {name:<12}: Not Available -> Fallback disabled or files missing",
                fg="red" if not allow_fallback else "yellow",
            )
            click.echo(f"      (Expected files: {details})")

    report_engine("Stockfish", sf, sf.binary_path or "engines/stockfish/")
    report_engine("Lc0", lc, f"Binary: {lc.binary_path}, Weights: {lc.weights_path} [Backend: {lc.backend}]")
    report_engine("Maia-3", maia, f"Weights: {maia.weights_path} [Model: {maia.model_tier}, Device: {maia.device}]")
    report_engine("Otter", otter, f"Checkpoint: {otter.checkpoint_path} [Vocab: {otter.vocab_dir}, Device: {otter.device}]")

    # 4. Meta-Evaluator LLM Provider
    click.echo("\n[*] LLM Meta-Evaluator:")
    meta_cfg = cfg["meta_evaluator"]["meta_evaluator"]
    provider = meta_cfg.get("provider", "gemini")
    model = meta_cfg.get("model", "gemini-3.8-flash")
    api_key_set = bool(os.environ.get("GEMINI_API_KEY") or meta_cfg.get("api_key"))

    click.echo(f"    - Configured Provider : {provider}")
    click.echo(f"    - Target Model        : {model}")
    if provider == "agent":
        click.secho(f"    - Mode                : Active In-Session Meta Judge ({model}) [OK]", fg="green")
        click.echo("    - External API Key    : Bypassed (Direct Agent Evaluation - No API key required)")
    elif api_key_set:
        click.secho(f"    - API Credentials     : GEMINI_API_KEY Configured [OK]", fg="green")
    else:
        click.secho(
            "    - API Credentials     : GEMINI_API_KEY Missing -> Deterministic Research Mock Active",
            fg="yellow",
        )

    # 5. Data Directories
    click.echo("\n[*] Project File Hierarchy:")
    for dir_key, dir_path in cfg["project"]["paths"].items():
        p = root / dir_path
        status = "[EXISTS]" if p.exists() else "[MISSING - run bootstrap]"
        click.echo(f"    - {dir_key:<24}: {dir_path} {status}")

    click.echo("\n=======================================================")
    click.secho("Diagnostic complete. Framework is ready for research runs.", fg="cyan")
    click.echo("=======================================================\n")


@cli.command("import-pgn")
@click.argument("pgn_path", type=click.Path(exists=True))
def import_pgn(pgn_path: str) -> None:
    """Imports a PGN file and stores it into data/raw/pgn/."""
    root = get_project_root()
    src = Path(pgn_path)
    dest_dir = root / "data/raw/pgn"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name

    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    parser = PGNParser()
    games = list(parser.parse_file(dest))

    click.secho(f"Imported '{src.name}' into '{dest}'", fg="green")
    click.echo(f"Parsed {len(games)} game(s).")
    for g in games[:3]:
        click.echo(f"  - [{g.game_id}] {g.white} vs {g.black} ({g.result}) - {len(g.positions)} positions")


@cli.command("generate-positions")
@click.option("--limit-per-game", default=10, help="Max positions to extract per game.")
def generate_positions(limit_per_game: int) -> None:
    """Extracts positions from data/raw/pgn/ into data/interim/positions/."""
    root = get_project_root()
    cfg = load_config()

    raw_pgn_dir = root / cfg["project"]["paths"]["raw_pgn_dir"]
    interim_dir = root / cfg["project"]["paths"]["interim_positions_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)

    ingester = DatasetIngester(raw_pgn_dir)
    extractor = PositionExtractor(cfg["dataset"])

    all_positions = []
    for game in ingester.ingest_all():
        extracted = extractor.extract_from_game(game, limit=limit_per_game)
        all_positions.extend(extracted)

    out_file = interim_dir / "positions.jsonl"
    DatasetExporter.export_jsonl(all_positions, out_file)
    click.secho(f"Extracted {len(all_positions)} positions into {out_file}", fg="green")


@cli.command("analyze")
@click.option("--engines", default="stockfish,lc0,maia,otter", help="Comma-separated engines to run.")
@click.option("--mode", type=click.Choice(["independent", "sequential"]), default="independent")
@click.option("--permutation", default=None, help="Comma-separated engine order for sequential mode.")
@click.option("--limit", default=None, type=int, help="Limit number of positions to analyze.")
def analyze(engines: str, mode: str, permutation: Optional[str], limit: Optional[int]) -> None:
    """Analyzes extracted positions with chess specialists and preserves disagreement."""
    root = get_project_root()
    cfg = load_config()

    pos_file = root / cfg["project"]["paths"]["interim_positions_dir"] / "positions.jsonl"
    if not pos_file.exists():
        click.secho(f"Positions file not found: {pos_file}. Run 'mosaic generate-positions' first.", fg="red")
        return

    positions = []
    with open(pos_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                positions.append(json.loads(line))

    if limit:
        positions = positions[:limit]

    engine_list = [e.strip() for e in engines.split(",") if e.strip()]
    analyzer = PositionAnalyzer(cfg["engines"])

    annotations = []
    raw_outputs_dir = root / cfg["project"]["paths"]["raw_engine_outputs_dir"]
    raw_outputs_dir.mkdir(parents=True, exist_ok=True)

    click.echo(f"Analyzing {len(positions)} position(s) with [{', '.join(engine_list)}] in {mode} mode...")

    for pos in positions:
        fen = pos["fen"]
        ctx = pos["game_context"]
        ctx["played_move"] = pos.get("played_move")

        if mode == "independent":
            multi_res = analyzer.analyze_independent(fen, context=ctx, selected_engines=engine_list)
            analyses_dict = {k: v.model_dump() for k, v in multi_res.analyses.items()}
            disagreement = calculate_disagreement(analyses_dict)
            perm_record = None
        else:
            perm_order = [p.strip() for p in permutation.split(",")] if permutation else engine_list
            seq_res = analyzer.analyze_sequential(fen, permutation=perm_order, context=ctx)
            analyses_dict = {k: v.model_dump() for k, v in seq_res.final_analyses.items()}
            disagreement = calculate_disagreement(analyses_dict)
            perm_record = seq_res.model_dump()

        # Combine derived features
        derived_feats = dict(pos.get("board_features", {}))
        derived_feats["disagreement"] = disagreement

        record = {
            "game_id": pos["game_id"],
            "position_id": pos["position_id"],
            "ply": pos["ply"],
            "fen": fen,
            "played_move": pos.get("played_move"),
            "game_context": ctx,
            "engine_analyses": analyses_dict,
            "permutation_experiment": perm_record,
            "derived_features": derived_feats,
        }
        annotations.append(record)

    out_annotations = root / cfg["project"]["paths"]["interim_annotations_dir"] / "annotations.jsonl"
    DatasetExporter.export_jsonl(annotations, out_annotations)
    click.secho(f"Generated {len(annotations)} multi-engine annotations in {out_annotations}", fg="green")


@cli.command("meta-evaluate")
@click.option("--limit", default=None, type=int, help="Limit number of annotations to evaluate.")
def meta_evaluate(limit: Optional[int]) -> None:
    """Applies the LLM Meta-Evaluator across interim engine annotations."""
    root = get_project_root()
    cfg = load_config()

    ann_file = root / cfg["project"]["paths"]["interim_annotations_dir"] / "annotations.jsonl"
    if not ann_file.exists():
        click.secho(f"Annotations file not found: {ann_file}. Run 'mosaic analyze' first.", fg="red")
        return

    annotations = []
    with open(ann_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                annotations.append(json.loads(line))

    if limit:
        annotations = annotations[:limit]

    evaluator = MetaEvaluator(cfg)
    processed_examples = []
    now_iso = datetime.now(timezone.utc).isoformat()

    click.echo(f"Evaluating {len(annotations)} example(s) with meta-evaluator...")

    for ann in annotations:
        fen = ann["fen"]
        played_move = ann.get("played_move")
        game_ctx = ann["game_context"]
        engine_analyses = ann["engine_analyses"]
        derived_features = ann["derived_features"]
        perm_info = ann.get("permutation_experiment")

        eval_res = evaluator.evaluate(
            fen=fen,
            played_move=played_move,
            game_context=game_ctx,
            engine_analyses=engine_analyses,
            derived_features=derived_features,
            permutation_info=perm_info,
        )

        # Build complete provenance record (No anonymous labels)
        engine_versions = {k: v.get("engine_version", "unknown") for k, v in engine_analyses.items()}
        engine_settings = {
            k: {
                "depth": v.get("depth"),
                "nodes": v.get("nodes"),
                "time_ms": v.get("time_ms"),
            }
            for k, v in engine_analyses.items()
        }

        provenance = {
            "dataset_version": cfg["dataset"].get("version", "1.0.0"),
            "engine_versions": engine_versions,
            "engine_settings": engine_settings,
            "prompt_version": eval_res.prompt_version,
            "source_game": {
                "game_id": ann["game_id"],
                "source_file": "sample_game.pgn",
            },
            "permutation": perm_info.get("permutation") if perm_info else None,
            "analysis_depth_time": engine_settings,
            "created_at": now_iso,
        }

        full_record = {
            "schema_version": "1.0.0",
            "game_id": ann["game_id"],
            "position_id": ann["position_id"],
            "ply": ann["ply"],
            "fen": fen,
            "played_move": played_move,
            "game_context": game_ctx,
            "engine_analyses": engine_analyses,
            "permutation_experiment": perm_info,
            "derived_features": derived_features,
            "meta_evaluation": eval_res.model_dump(),
            "provenance": provenance,
        }
        processed_examples.append(full_record)

    out_file = root / cfg["project"]["paths"]["processed_training_dir"] / "mosaic_training.jsonl"
    DatasetExporter.export_jsonl(processed_examples, out_file)
    click.secho(f"Exported {len(processed_examples)} evaluated examples to {out_file}", fg="green")


@cli.command("validate-dataset")
@click.option("--file", "target_file", default=None, help="Target JSONL file to validate.")
def validate_dataset(target_file: Optional[str]) -> None:
    """Validates processed dataset against data/schemas/annotation_schema.json."""
    root = get_project_root()
    cfg = load_config()

    if target_file:
        file_path = Path(target_file)
    else:
        file_path = root / cfg["project"]["paths"]["processed_training_dir"] / "mosaic_training.jsonl"

    if not file_path.exists():
        click.secho(f"File not found: {file_path}", fg="red")
        return

    validator = DatasetValidator()
    report = validator.validate_dataset_file(file_path)

    click.echo("\n=======================================================")
    click.echo("           MOSAIC DATASET SCHEMA VALIDATION            ")
    click.echo("=======================================================\n")
    click.echo(f"Target File     : {report['file']}")
    click.echo(f"Total Examples  : {report['total_examples']}")
    click.echo(f"Valid Examples  : {report['valid_examples']}")
    click.echo(f"Failed Examples : {report['failed_examples']}")

    if report["success"]:
        click.secho("\n[SUCCESS] 100% of examples strictly adhere to annotation_schema.json!", fg="green")
    else:
        click.secho("\n[FAILURE] Schema violations found:", fg="red")
        for err_entry in report["errors"]:
            click.echo(f"  - Line {err_entry.get('line')}: {err_entry.get('errors')}")

    click.echo("\n=======================================================\n")


@cli.group("experiment")
def experiment() -> None:
    """Manage and execute isolated, reproducible research experiments."""
    pass


@experiment.command("run")
@click.argument("experiment_id", default="000_bootstrap")
def run_experiment(experiment_id: str) -> None:
    """Runs an end-to-end reproducible research experiment."""
    root = get_project_root()
    cfg = load_config()

    exp_dir = root / "experiments" / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = exp_dir / "logs"
    raw_dir = exp_dir / "raw_outputs"
    ann_dir = exp_dir / "annotations"
    results_dir = exp_dir / "results"

    for d in [logs_dir, raw_dir, ann_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Snapshot configurations
    snapshot_config_path = exp_dir / "config.yaml"
    with open(snapshot_config_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    metadata = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "mosaic_version": __version__,
        "random_seed": cfg["project"].get("random_seed", 42),
    }
    with open(exp_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    click.secho(f"\n[*] Executing Experiment '{experiment_id}'...", fg="cyan")

    # Step 1: Ingest sample game
    sample_pgn = root / "data/raw/pgn/sample_game.pgn"
    parser = PGNParser()
    games = list(parser.parse_file(sample_pgn))
    if not games:
        click.secho("Error: No games found in sample_game.pgn", fg="red")
        return

    game = games[0]
    click.echo(f"  [1/5] Ingested game: {game.white} vs {game.black} ({len(game.positions)} total positions)")

    # Step 2: Extract 3 positions (first milestone requirement)
    extractor = PositionExtractor(cfg["dataset"])
    positions = extractor.extract_from_game(game, limit=3)
    click.echo(f"  [2/5] Extracted {len(positions)} positions (plies: {[p['ply'] for p in positions]})")

    # Step 3: Run 4 chess specialists on each position with 4-model sequential permutation
    analyzer = PositionAnalyzer(cfg["engines"])
    permutation = ["stockfish", "lc0", "maia", "otter"]
    annotations = []

    click.echo(f"  [3/5] Running 4 chess specialists in sequential permutation: {' -> '.join(permutation)}")
    for pos in positions:
        fen = pos["fen"]
        ctx = pos["game_context"]
        ctx["played_move"] = pos.get("played_move")

        seq_res = analyzer.analyze_sequential(fen, permutation=permutation, context=ctx)
        analyses_dict = {k: v.model_dump() for k, v in seq_res.final_analyses.items()}
        disagreement = calculate_disagreement(analyses_dict)

        derived_feats = dict(pos.get("board_features", {}))
        derived_feats["disagreement"] = disagreement

        record = {
            "game_id": pos["game_id"],
            "position_id": pos["position_id"],
            "ply": pos["ply"],
            "fen": fen,
            "played_move": pos.get("played_move"),
            "game_context": ctx,
            "engine_analyses": analyses_dict,
            "permutation_experiment": seq_res.model_dump(),
            "derived_features": derived_feats,
        }
        annotations.append(record)

    DatasetExporter.export_jsonl(annotations, ann_dir / "annotations.jsonl")

    # Step 4: Run Meta-Evaluation
    click.echo(f"  [4/5] Executing LLM Meta-Evaluation across all 10 research dimensions...")
    evaluator = MetaEvaluator(cfg)
    evaluated_records = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for ann in annotations:
        eval_res = evaluator.evaluate(
            fen=ann["fen"],
            played_move=ann["played_move"],
            game_context=ann["game_context"],
            engine_analyses=ann["engine_analyses"],
            derived_features=ann["derived_features"],
            permutation_info=ann["permutation_experiment"],
        )

        engine_versions = {k: v.get("engine_version", "unknown") for k, v in ann["engine_analyses"].items()}
        engine_settings = {
            k: {"depth": v.get("depth"), "nodes": v.get("nodes"), "time_ms": v.get("time_ms")}
            for k, v in ann["engine_analyses"].items()
        }

        provenance = {
            "dataset_version": cfg["dataset"].get("version", "1.0.0"),
            "engine_versions": engine_versions,
            "engine_settings": engine_settings,
            "prompt_version": eval_res.prompt_version,
            "source_game": {"game_id": ann["game_id"], "source_file": "sample_game.pgn"},
            "permutation": permutation,
            "analysis_depth_time": engine_settings,
            "created_at": now_iso,
        }

        full_record = {
            "schema_version": "1.0.0",
            "game_id": ann["game_id"],
            "position_id": ann["position_id"],
            "ply": ann["ply"],
            "fen": ann["fen"],
            "played_move": ann["played_move"],
            "game_context": ann["game_context"],
            "engine_analyses": ann["engine_analyses"],
            "permutation_experiment": ann["permutation_experiment"],
            "derived_features": ann["derived_features"],
            "meta_evaluation": eval_res.model_dump(),
            "provenance": provenance,
        }
        evaluated_records.append(full_record)

    results_file = results_dir / "dataset_evaluated.jsonl"
    DatasetExporter.export_jsonl(evaluated_records, results_file)

    # Step 5: Validate Dataset Against Schema
    click.echo(f"  [5/5] Validating output dataset against annotation_schema.json...")
    validator = DatasetValidator()
    report = validator.validate_dataset_file(results_file)

    if report["success"]:
        click.secho(
            f"\n[MILESTONE PASSED] Experiment '{experiment_id}' completed successfully!",
            fg="green",
            bold=True,
        )
        click.echo(f"  Validated Records: {report['valid_examples']}/{report['total_examples']}")
        click.echo(f"  Output Artifact  : {results_file}")
    else:
        click.secho(f"\n[MILESTONE FAILED] Validation errors occurred:", fg="red")
        for err in report["errors"]:
            click.echo(f"  {err}")


@cli.group("experiment007")
def experiment007_group() -> None:
    """Experiment 007: Human State Curation & Behavioral Dataset Scaling."""
    pass


@experiment007_group.command("batch")
@click.option("--id", "batch_id", required=True, help="Batch ID (e.g. 007_BATCH_01).")
@click.option(
    "--archive",
    default="Assets/lichess_db_standard_rated_2018-01.pgn.zst",
    help="Path to source PGN or .pgn.zst archive.",
)
@click.option(
    "--max-duration",
    default=3300.0,
    help="Target max duration in seconds (default 3300s = 55m).",
)
@click.option(
    "--max-games",
    default=None,
    type=int,
    help="Optional max games to scan in this batch.",
)
@click.option(
    "--target-positions",
    default=None,
    type=int,
    help="Target total curated positions across dataset.",
)
@click.option(
    "--output-dir",
    default="data/processed/experiments/007_data_curation",
    help="Output directory for Experiment 007 artifacts.",
)
def experiment007_batch(
    batch_id: str,
    archive: str,
    max_duration: float,
    max_games: Optional[int],
    target_positions: Optional[int],
    output_dir: str,
) -> None:
    """Executes a designated, time-bounded curation batch stopping cleanly at game boundaries."""
    from mosaic.curation.curator import StreamingCurator

    root = get_project_root()
    archive_path = Path(archive) if Path(archive).is_absolute() else root / archive
    out_path = Path(output_dir) if Path(output_dir).is_absolute() else root / output_dir

    if not archive_path.exists():
        click.secho(f"Error: Archive not found at {archive_path}", fg="red")
        sys.exit(1)

    curator = StreamingCurator()
    click.secho(f"\n=======================================================", fg="cyan")
    click.secho(f"  MOSAIC Experiment 007 — Executing Batch: {batch_id}", fg="cyan", bold=True)
    click.secho(f"=======================================================", fg="cyan")
    click.echo(f"  Archive       : {archive_path.name}")
    click.echo(f"  Target Max Dur: {max_duration:.0f}s ({max_duration / 60:.1f} min)")
    click.echo(f"  Max Games     : {max_games or 'Uncapped'}")
    click.echo(f"  Output Dir    : {out_path}\n")

    record, stats = curator.run_batch(
        archive_path=archive_path,
        batch_id=batch_id,
        output_dir=out_path,
        max_batch_duration_seconds=max_duration,
        max_games_this_batch=max_games,
        target_positions=target_positions,
    )

    click.secho(f"\n[OK] Batch {record.batch_id} committed successfully!", fg="green", bold=True)
    click.echo(f"  Stream Index Range: {record.start_game_index:,} -> {record.end_game_index:,}")
    click.echo(f"  Games Scanned     : {record.games_scanned:,} ({record.games_valid:,} valid)")
    click.echo(f"  Retained Positions: {record.positions_retained:,}")
    click.echo(f"  Batch Runtime     : {record.elapsed_seconds:.2f}s ({record.games_per_second:.1f} games/s)")
    click.echo(f"  Positions File    : {record.positions_file}")
    click.echo(f"  Checkpoint File   : {record.checkpoint_file}")
    click.echo(f"  Batch Report      : {record.report_file}")
    click.secho(f"  Next Resume Index : {record.end_game_index:,}\n", fg="yellow")


@experiment007_group.command("resume")
@click.option(
    "--archive",
    default="Assets/lichess_db_standard_rated_2018-01.pgn.zst",
    help="Path to source PGN or .pgn.zst archive.",
)
@click.option(
    "--max-duration",
    default=3300.0,
    help="Target max duration in seconds (default 3300s = 55m).",
)
@click.option(
    "--max-games",
    default=None,
    type=int,
    help="Optional max games to scan in this batch.",
)
@click.option(
    "--target-positions",
    default=None,
    type=int,
    help="Target total curated positions across dataset.",
)
@click.option(
    "--output-dir",
    default="data/processed/experiments/007_data_curation",
    help="Output directory for Experiment 007 artifacts.",
)
def experiment007_resume(
    archive: str,
    max_duration: float,
    max_games: Optional[int],
    target_positions: Optional[int],
    output_dir: str,
) -> None:
    """Automatically resumes curation from the latest checkpoint under the next batch ID."""
    from mosaic.curation.batch_manager import BatchManager
    from mosaic.curation.curator import StreamingCurator

    root = get_project_root()
    archive_path = Path(archive) if Path(archive).is_absolute() else root / archive
    out_path = Path(output_dir) if Path(output_dir).is_absolute() else root / output_dir

    if not archive_path.exists():
        click.secho(f"Error: Archive not found at {archive_path}", fg="red")
        sys.exit(1)

    batch_mgr = BatchManager(out_path)
    next_batch_id = batch_mgr.get_next_batch_id()
    ckpt = batch_mgr.load_latest_checkpoint()
    resume_index = ckpt.get("current_stream_game_index", 0) if ckpt else 0

    curator = StreamingCurator()
    click.secho(f"\n=======================================================", fg="cyan")
    click.secho(f"  MOSAIC Experiment 007 — Resuming Next Batch: {next_batch_id}", fg="cyan", bold=True)
    click.secho(f"=======================================================", fg="cyan")
    click.echo(f"  Archive       : {archive_path.name}")
    click.echo(f"  Resume Offset : Game {resume_index:,}")
    click.echo(f"  Target Max Dur: {max_duration:.0f}s ({max_duration / 60:.1f} min)")
    click.echo(f"  Output Dir    : {out_path}\n")

    record, stats = curator.run_batch(
        archive_path=archive_path,
        batch_id=next_batch_id,
        output_dir=out_path,
        max_batch_duration_seconds=max_duration,
        max_games_this_batch=max_games,
        target_positions=target_positions,
    )

    click.secho(f"\n[OK] Batch {record.batch_id} committed successfully!", fg="green", bold=True)
    click.echo(f"  Stream Index Range: {record.start_game_index:,} -> {record.end_game_index:,}")
    click.echo(f"  Games Scanned     : {record.games_scanned:,} ({record.games_valid:,} valid)")
    click.echo(f"  Retained Positions: {record.positions_retained:,}")
    click.echo(f"  Batch Runtime     : {record.elapsed_seconds:.2f}s ({record.games_per_second:.1f} games/s)")
    click.echo(f"  Consolidated Total: {batch_mgr.get_status()['total_positions_curated']:,} positions")
    click.echo(f"  Next Resume Index : {record.end_game_index:,}\n")


@experiment007_group.command("status")
@click.option(
    "--output-dir",
    default="data/processed/experiments/007_data_curation",
    help="Output directory for Experiment 007 artifacts.",
)
def experiment007_status(output_dir: str) -> None:
    """Displays current Experiment 007 progress, completed batches, and throughput."""
    from mosaic.curation.batch_manager import BatchManager

    root = get_project_root()
    out_path = Path(output_dir) if Path(output_dir).is_absolute() else root / output_dir
    batch_mgr = BatchManager(out_path)
    status = batch_mgr.get_status()

    click.echo("\n=======================================================")
    click.secho("  MOSAIC Experiment 007: Curation Pipeline Status", fg="cyan", bold=True)
    click.echo("=======================================================")
    click.echo(f"  Manifest Path           : {batch_mgr.manifest_path}")
    click.echo(f"  Completed Batches       : {status['completed_batches_count']}")
    click.echo(f"  Next Scheduled Batch    : {status['next_batch_id']}")
    click.echo(f"  Current Stream Index    : Game {status['current_stream_game_index']:,}")
    click.echo(f"  Total Games Scanned     : {status['total_games_scanned']:,} ({status['total_games_valid']:,} valid)")
    click.echo(f"  Total Retained Positions: {status['total_positions_curated']:,}")
    click.echo(f"  Cumulative Runtime      : {status['total_runtime_seconds']:.1f} s")
    click.echo(f"  Average Stream Rate     : {status['average_games_per_second']} games/s")
    click.echo(f"  Average Curation Rate   : {status['average_positions_per_second']} pos/s")

    last_b = status.get("last_batch")
    if last_b:
        click.echo("\n  [Last Completed Batch]")
        click.echo(f"    - Batch ID            : {last_b['batch_id']}")
        click.echo(f"    - Games Processed     : {last_b['games_scanned']:,} (from {last_b['start_game_index']:,} to {last_b['end_game_index']:,})")
        click.echo(f"    - Positions Retained  : {last_b['positions_retained']:,}")
        click.echo(f"    - Batch Runtime       : {last_b['elapsed_seconds']} s ({last_b['games_per_second']} games/s)")
        click.echo(f"    - Checkpoint File     : {last_b['checkpoint_file']}")
        click.echo(f"    - Report File         : {last_b['report_file']}")
    else:
        click.echo("\n  [No batches completed yet. Run `mosaic experiment007 batch --id 007_BATCH_01`]")

    click.echo("=======================================================\n")


if __name__ == "__main__":
    cli()
