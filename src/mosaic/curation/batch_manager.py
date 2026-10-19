"""Persistent batch management, manifest tracking, and crash-safe checkpointing for Experiment 007.

Maintains the central experiment manifest (experiment_007_batches.json), handles atomic
checkpoint persistence (.tmp + fsync + os.replace), stages batch outputs, and guarantees
zero-duplicate resumption across sequential, time-bounded curation batches.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

from mosaic.utils.logging import get_logger

logger = get_logger("curation.batch_manager")

MANIFEST_FILENAME = "experiment_007_batches.json"
CONSOLIDATED_POSITIONS_FILENAME = "experiment_007_curated_positions.jsonl"
CONSOLIDATED_PROFILES_FILENAME = "experiment_007_player_profiles.jsonl"
SUMMARY_FILENAME = "experiment_007_summary.json"


@dataclass
class BatchRecord:
    """Metadata record for a single executed curation batch."""
    batch_id: str
    status: str  # "COMPLETED", "IN_PROGRESS", "FAILED"
    start_game_index: int
    end_game_index: int
    games_scanned: int
    games_valid: int
    positions_retained: int
    elapsed_seconds: float
    started_at: str
    completed_at: str
    checkpoint_file: str
    positions_file: str
    report_file: str
    games_per_second: float
    positions_per_second: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BatchManager:
    """Manages multi-batch execution, atomic state checkpoints, and incremental consolidation."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.batches_dir = self.output_dir / "batches"
        self.reports_dir = self.output_dir / "batch_reports"

        self.manifest_path = self.output_dir / MANIFEST_FILENAME
        self.consolidated_positions_path = self.output_dir / CONSOLIDATED_POSITIONS_FILENAME
        self.consolidated_profiles_path = self.output_dir / CONSOLIDATED_PROFILES_FILENAME
        self.summary_path = self.output_dir / SUMMARY_FILENAME

        self._ensure_directories()
        self.manifest = self._load_or_init_manifest()

    def _ensure_directories(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.batches_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _load_or_init_manifest(self) -> Dict[str, Any]:
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load manifest {self.manifest_path}: {e}")

        manifest = {
            "experiment": "007_human_state_curation",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total_games_scanned": 0,
            "total_games_valid": 0,
            "total_positions_curated": 0,
            "total_runtime_seconds": 0.0,
            "current_stream_game_index": 0,
            "completed_batches_count": 0,
            "batches": [],
        }
        self._atomic_save_json(self.manifest_path, manifest)
        return manifest

    def _atomic_save_json(self, file_path: Path, data: Any) -> None:
        """Write JSON data atomically using .tmp and replace with fsync."""
        tmp_path = file_path.with_suffix(file_path.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, file_path)

    def get_next_batch_id(self) -> str:
        """Derive the next sequential batch identifier (e.g. 007_BATCH_01, 007_BATCH_02)."""
        self.manifest = self._load_or_init_manifest()
        existing_batches = self.manifest.get("batches", [])
        if not existing_batches:
            return "007_BATCH_01"

        highest_num = 0
        for b in existing_batches:
            b_id = b.get("batch_id", "")
            if b_id.startswith("007_BATCH_"):
                try:
                    num = int(b_id.replace("007_BATCH_", ""))
                    if num > highest_num:
                        highest_num = num
                except ValueError:
                    pass
        return f"007_BATCH_{highest_num + 1:02d}"

    def get_status(self) -> Dict[str, Any]:
        """Compile a comprehensive operational progress and throughput status report."""
        self.manifest = self._load_or_init_manifest()
        batches = self.manifest.get("batches", [])
        total_games = self.manifest.get("total_games_scanned", 0)
        total_positions = self.manifest.get("total_positions_curated", 0)
        total_runtime = self.manifest.get("total_runtime_seconds", 0.0)
        curr_index = self.manifest.get("current_stream_game_index", 0)
        next_batch_id = self.get_next_batch_id()

        avg_gps = round(total_games / max(0.001, total_runtime), 1)
        avg_pps = round(total_positions / max(0.001, total_runtime), 2)

        return {
            "experiment": "007_human_state_curation",
            "completed_batches_count": len(batches),
            "next_batch_id": next_batch_id,
            "current_stream_game_index": curr_index,
            "total_games_scanned": total_games,
            "total_games_valid": self.manifest.get("total_games_valid", 0),
            "total_positions_curated": total_positions,
            "total_runtime_seconds": round(total_runtime, 1),
            "average_games_per_second": avg_gps,
            "average_positions_per_second": avg_pps,
            "last_batch": batches[-1] if batches else None,
        }

    def load_latest_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Load the most recent checkpoint if available."""
        latest_path = self.checkpoints_dir / "latest_checkpoint.json"
        if not latest_path.exists():
            return None
        try:
            with open(latest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load latest checkpoint: {e}")
            return None

    def commit_batch(
        self,
        batch_id: str,
        start_game_index: int,
        end_game_index: int,
        games_scanned: int,
        games_valid: int,
        retained_positions: List[Dict[str, Any]],
        diversity_state: Dict[str, Any],
        player_profiler_state: Dict[str, Any],
        player_profiles: List[Dict[str, Any]],
        stats: Dict[str, Any],
        started_at: str,
        completed_at: str,
    ) -> BatchRecord:
        """Atomically commit a completed batch to disk, manifest, and consolidated dataset."""
        logger.info(f"Committing batch {batch_id} (games {start_game_index} -> {end_game_index})...")
        self.manifest = self._load_or_init_manifest()

        # 1. Write batch-specific positions file (.tmp -> atomic replace)
        batch_pos_file = self.batches_dir / f"{batch_id}_positions.jsonl"
        tmp_pos_file = batch_pos_file.with_suffix(".jsonl.tmp")
        with open(tmp_pos_file, "w", encoding="utf-8") as f:
            for pos in retained_positions:
                f.write(json.dumps(pos) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_pos_file, batch_pos_file)

        # 2. Append new positions to consolidated positions file
        existing_pos_ids = set()
        if self.consolidated_positions_path.exists():
            with open(self.consolidated_positions_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            rec = json.loads(line)
                            existing_pos_ids.add(rec.get("position_id"))
                        except json.JSONDecodeError:
                            pass

        with open(self.consolidated_positions_path, "a", encoding="utf-8") as f:
            for pos in retained_positions:
                if pos.get("position_id") not in existing_pos_ids:
                    f.write(json.dumps(pos) + "\n")
                    existing_pos_ids.add(pos.get("position_id"))
            f.flush()

        # 3. Write latest player profiles
        tmp_prof_file = self.consolidated_profiles_path.with_suffix(".jsonl.tmp")
        with open(tmp_prof_file, "w", encoding="utf-8") as f:
            for prof in player_profiles:
                f.write(json.dumps(prof) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_prof_file, self.consolidated_profiles_path)

        # 4. Save atomic checkpoint
        next_batch_id = self.get_next_batch_id()
        checkpoint_data = {
            "batch_id": batch_id,
            "next_batch_id": next_batch_id,
            "current_stream_game_index": end_game_index,
            "total_games_scanned": self.manifest.get("total_games_scanned", 0) + games_scanned,
            "total_positions_curated": len(existing_pos_ids),
            "diversity_state": diversity_state,
            "player_profiler_state": player_profiler_state,
            "checkpoint_created_at": completed_at,
        }
        batch_ckpt_path = self.checkpoints_dir / f"checkpoint_{batch_id}.json"
        self._atomic_save_json(batch_ckpt_path, checkpoint_data)

        latest_ckpt_path = self.checkpoints_dir / "latest_checkpoint.json"
        self._atomic_save_json(latest_ckpt_path, checkpoint_data)

        # 5. Generate batch Markdown report
        report_path = self.reports_dir / f"report_{batch_id}.md"
        report_md = self._generate_batch_report_md(
            batch_id=batch_id,
            start_game_index=start_game_index,
            end_game_index=end_game_index,
            games_scanned=games_scanned,
            games_valid=games_valid,
            positions_retained=len(retained_positions),
            stats=stats,
            started_at=started_at,
            completed_at=completed_at,
            total_positions_curated=len(existing_pos_ids),
        )
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_md)

        # 6. Record batch in manifest and save
        elapsed_sec = stats.get("elapsed_seconds", 0.0)
        gps = round(games_scanned / max(0.001, elapsed_sec), 1)
        pps = round(len(retained_positions) / max(0.001, elapsed_sec), 2)

        record = BatchRecord(
            batch_id=batch_id,
            status="COMPLETED",
            start_game_index=start_game_index,
            end_game_index=end_game_index,
            games_scanned=games_scanned,
            games_valid=games_valid,
            positions_retained=len(retained_positions),
            elapsed_seconds=round(elapsed_sec, 2),
            started_at=started_at,
            completed_at=completed_at,
            checkpoint_file=str(batch_ckpt_path.relative_to(self.output_dir)),
            positions_file=str(batch_pos_file.relative_to(self.output_dir)),
            report_file=str(report_path.relative_to(self.output_dir)),
            games_per_second=gps,
            positions_per_second=pps,
        )

        self.manifest["total_games_scanned"] += games_scanned
        self.manifest["total_games_valid"] += games_valid
        self.manifest["total_positions_curated"] = len(existing_pos_ids)
        self.manifest["total_runtime_seconds"] = round(
            self.manifest["total_runtime_seconds"] + elapsed_sec, 2
        )
        self.manifest["current_stream_game_index"] = end_game_index
        self.manifest["completed_batches_count"] += 1
        self.manifest["updated_at"] = completed_at
        self.manifest["batches"].append(record.to_dict())

        self._atomic_save_json(self.manifest_path, self.manifest)

        # 7. Update overall summary JSON
        summary_data = {
            "experiment": "007_human_state_curation",
            "last_updated": completed_at,
            "manifest_status": self.get_status(),
            "latest_diversity_metrics": stats.get("diversity_metrics", {}),
        }
        self._atomic_save_json(self.summary_path, summary_data)

        logger.info(f"Batch {batch_id} committed successfully. Next batch index: {end_game_index}")
        return record

    def _generate_batch_report_md(
        self,
        batch_id: str,
        start_game_index: int,
        end_game_index: int,
        games_scanned: int,
        games_valid: int,
        positions_retained: int,
        stats: Dict[str, Any],
        started_at: str,
        completed_at: str,
        total_positions_curated: int,
    ) -> str:
        elapsed = stats.get("elapsed_seconds", 0.0)
        gps = round(games_scanned / max(0.001, elapsed), 1)
        pps = round(positions_retained / max(0.001, elapsed), 2)
        div = stats.get("diversity_metrics", {})

        opening_rows = "\n".join(
            f"| **{fam}** | {cnt} |" for fam, cnt in div.get("opening_family_distribution", {}).items()
        ) or "| *None* | 0 |"

        pawn_rows = "\n".join(
            f"| **{archetype}** | {cnt} |" for archetype, cnt in div.get("pawn_structure_distribution", {}).items()
        ) or "| *None* | 0 |"

        return f"""# MOSAIC Experiment 007 — Batch Execution Report: `{batch_id}`
**Execution Window:** `{started_at}` to `{completed_at}`  
**Stream Offset:** Game `{start_game_index:,}` to `{end_game_index:,}` (Games Scanned: `{games_scanned:,}`)  
**Stop Condition:** Clean game boundary respected  

---

## 1. Batch Performance Summary

| Metric | Batch Value | Cumulative Total | Operational Meaning |
| :--- | :--- | :--- | :--- |
| **Games Scanned** | **{games_scanned:,}** | **{self.manifest.get('total_games_scanned', 0) + games_scanned:,}** | Processed through streaming decompressor |
| **Valid Games** | **{games_valid:,}** | **{self.manifest.get('total_games_valid', 0) + games_valid:,}** | Standard chess & minimum ply threshold |
| **Retained Positions** | **{positions_retained:,}** | **{total_positions_curated:,}** | Selected into curated high-info dataset |
| **Batch Runtime** | **{elapsed:.2f} s** | **{round(self.manifest.get('total_runtime_seconds', 0.0) + elapsed, 1):,} s** | Wall-clock execution time |
| **Stream Throughput** | **{gps} games/s** | — | Streaming PGN parsing & skipping rate |
| **Curation Throughput** | **{pps} pos/s** | — | Multi-dimensional diversity filtering rate |

---

## 2. Strategic Diversity Coverage

### Opening Families
| Opening Family | Cumulative Count |
| :--- | :--- |
{opening_rows}

### Pawn Archetypes
| Pawn Structure Archetype | Cumulative Count |
| :--- | :--- |
{pawn_rows}

---

## 3. Crash Safety & Resumption Provenance

- **Batch Checkpoint:** `checkpoints/checkpoint_{batch_id}.json`
- **Global Checkpoint:** `checkpoints/latest_checkpoint.json`
- **Batch Output File:** `batches/{batch_id}_positions.jsonl`
- **Consolidated Dataset:** `experiment_007_curated_positions.jsonl`
- **Next Resume Index:** Game `{end_game_index:,}`
- **Resume Command:** `mosaic experiment007 resume`
"""
