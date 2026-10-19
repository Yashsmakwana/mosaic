"""Multi-Source Curation Manager for MOSAIC Experiment 008.

Orchestrates the unified integration and curation of four distinct chess sources:
1. human_standard: 105,226 broad rated human positions from Experiment 007
2. elite: master-level decision states from Lichess Elite Database
3. puzzle: concentrated tactical/decision-critical states from Lichess Puzzle DB
4. opening_reference: canonical opening taxonomy states from chess-openings

Maintains source-aware quotas, cross-source deduplication semantics, unified 24D
feature space, longitudinal player profiling, and comprehensive provenance manifests.
"""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from mosaic.curation.elite_curator import EliteCurator
from mosaic.curation.opening_reference_curator import OpeningReferenceCurator
from mosaic.curation.player_profiler import PlayerProfiler
from mosaic.curation.puzzle_curator import PuzzleCurator
from mosaic.curation.schema import UnifiedCuratedState
from mosaic.utils.logging import get_logger

logger = get_logger("curation.multi_source_manager")

DEFAULT_OUT_DIR = Path("data/processed/experiments/008_multi_source_curation")
EXP007_POSITIONS = Path("data/processed/experiments/007_data_curation/experiment_007_curated_positions.jsonl")
EXP007_CHECKPOINT = Path("data/processed/experiments/007_data_curation/checkpoints/checkpoint_007_BATCH_12.json")


class MultiSourceCurationManager:
    """Coordinates multi-source data ingestion, deduplication, and export."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        exp007_positions_path: Optional[Path] = None,
        target_elite_positions: int = 25000,
        target_puzzle_positions: int = 20000,
    ) -> None:
        self.output_dir = Path(output_dir or DEFAULT_OUT_DIR)
        self.exp007_positions_path = Path(exp007_positions_path or EXP007_POSITIONS)
        self.target_elite_positions = target_elite_positions
        self.target_puzzle_positions = target_puzzle_positions

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.player_profiler = PlayerProfiler()

        # Deduplication & cross-source overlap tracking
        self.fen_source_map: Dict[str, Set[str]] = defaultdict(set)
        self.source_counts: Counter = Counter()
        self.source_strata: Dict[str, Set[str]] = defaultdict(set)

    def load_human_standard_positions(
        self, max_records: Optional[int] = None
    ) -> Iterator[UnifiedCuratedState]:
        """Stream and adapt existing Experiment 007 positions into unified schema."""
        if not self.exp007_positions_path.exists():
            raise FileNotFoundError(f"Experiment 007 positions file not found: {self.exp007_positions_path}")

        count = 0
        with open(self.exp007_positions_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                unified = UnifiedCuratedState.from_exp007_record(r)
                count += 1
                yield unified
                if max_records and count >= max_records:
                    break

    def load_exp007_player_profiles(self) -> None:
        """Seed player profiler with existing Experiment 007 longitudinal state."""
        if EXP007_CHECKPOINT.exists():
            try:
                with open(EXP007_CHECKPOINT, "r", encoding="utf-8") as f:
                    ckpt = json.load(f)
                p_state = ckpt.get("player_profiler_state", {})
                players = p_state.get("players", {})
                for pl, pdata in players.items():
                    # Seed into profiler
                    p = self.player_profiler._players[pl]
                    p["min_elo"] = pdata.get("min_elo", 9999)
                    p["max_elo"] = pdata.get("max_elo", 0)
                    p["elo_sum"] = pdata.get("elo_sum", 0)
                    p["elo_count"] = pdata.get("elo_count", 0)
                    p["total_wins"] = pdata.get("total_wins", 0)
                    p["total_losses"] = pdata.get("total_losses", 0)
                    p["total_draws"] = pdata.get("total_draws", 0)
                logger.info(f"Seeded {len(players):,} human player profiles from Exp 007 checkpoint.")
            except Exception as e:
                logger.warning(f"Could not load player profiles from checkpoint: {e}")

    def execute_full_integration(
        self,
        skip_if_exists: bool = False,
    ) -> Dict[str, Any]:
        """Execute complete Experiment 008 multi-source curation pipeline."""
        t_start = time.perf_counter()
        manifest_path = self.output_dir / "source_manifest.json"
        unified_jsonl_path = self.output_dir / "multi_source_curated_positions.jsonl"

        # Initialize tracking
        self.load_exp007_player_profiles()

        # ---------------------------------------------------------
        # Phase 6: Opening Reference Dataset
        # ---------------------------------------------------------
        logger.info("--- [Phase 6] Curating Opening Reference states ---")
        op_curator = OpeningReferenceCurator()
        opening_records = op_curator.curate_all()
        logger.info(f"Retained {len(opening_records):,} canonical opening reference states.")

        # ---------------------------------------------------------
        # Phase 5: Tactical Puzzle Dataset
        # ---------------------------------------------------------
        logger.info("--- [Phase 5] Curating Tactical Puzzle states ---")
        pz_curator = PuzzleCurator()
        puzzle_records, pz_stats = pz_curator.stream_and_curate(
            target_positions=self.target_puzzle_positions,
            max_puzzles_scan=150000,
            batch_id="008_PUZZLE_BATCH_01",
        )
        logger.info(f"Retained {len(puzzle_records):,} tactical puzzle states.")

        # ---------------------------------------------------------
        # Phase 4: Elite Database Curation
        # ---------------------------------------------------------
        logger.info("--- [Phase 4] Curating Elite Master games ---")
        el_curator = EliteCurator(player_profiler=self.player_profiler)
        elite_records, el_stats = el_curator.stream_and_curate(
            target_positions=self.target_elite_positions,
            max_games_scan=29000,
            month_filename="Lichess Elite Database/lichess_elite_2018-01.pgn",
            batch_id="008_ELITE_BATCH_01",
        )
        logger.info(f"Retained {len(elite_records):,} elite master states.")

        # ---------------------------------------------------------
        # Phase 3: Human Standard Dataset (Exp 007 Integration)
        # ---------------------------------------------------------
        logger.info("--- [Phase 3] Integrating Human Standard positions from Exp 007 ---")
        human_count = 0
        tmp_unified_path = self.output_dir / "multi_source_curated_positions.jsonl.tmp"

        cross_source_matches: Counter = Counter()
        pawn_distribution: Counter = Counter()
        phase_distribution: Counter = Counter()
        rating_distribution: Counter = Counter()

        with open(tmp_unified_path, "w", encoding="utf-8") as out_f:
            # 1. Write Human Standard Records
            for h_rec in self.load_human_standard_positions():
                human_count += 1
                self.fen_source_map[h_rec.fen].add("human_standard")
                self.source_counts["human_standard"] += 1
                self.source_strata["human_standard"].add(h_rec.stratum_key)
                pawn_distribution[h_rec.pawn_structure_archetype] += 1
                phase_distribution[h_rec.game_phase] += 1
                rating_distribution[h_rec.rating_tier] += 1

                out_f.write(json.dumps(h_rec.to_dict()) + "\n")

            # 2. Write Elite Records (with cross-source deduplication checks)
            for el_rec in elite_records:
                is_cross = "human_standard" in self.fen_source_map[el_rec.fen]
                if is_cross:
                    cross_source_matches["human_elite"] += 1
                    el_rec.provenance["cross_source_co_occurrence"] = ["human_standard", "elite"]

                self.fen_source_map[el_rec.fen].add("elite")
                self.source_counts["elite"] += 1
                self.source_strata["elite"].add(el_rec.stratum_key)
                pawn_distribution[el_rec.pawn_structure_archetype] += 1
                phase_distribution[el_rec.game_phase] += 1
                rating_distribution[el_rec.rating_tier] += 1

                out_f.write(json.dumps(el_rec.to_dict()) + "\n")

            # 3. Write Puzzle Records
            for pz_rec in puzzle_records:
                is_cross_human = "human_standard" in self.fen_source_map[pz_rec.fen]
                is_cross_elite = "elite" in self.fen_source_map[pz_rec.fen]
                if is_cross_human or is_cross_elite:
                    sources = ["puzzle"]
                    if is_cross_human:
                        sources.append("human_standard")
                    if is_cross_elite:
                        sources.append("elite")
                    cross_source_matches["puzzle_game_cross"] += 1
                    pz_rec.provenance["cross_source_co_occurrence"] = sources

                self.fen_source_map[pz_rec.fen].add("puzzle")
                self.source_counts["puzzle"] += 1
                self.source_strata["puzzle"].add(pz_rec.stratum_key)
                pawn_distribution[pz_rec.pawn_structure_archetype] += 1
                phase_distribution[pz_rec.game_phase] += 1
                rating_distribution[pz_rec.rating_tier] += 1

                out_f.write(json.dumps(pz_rec.to_dict()) + "\n")

            # 4. Write Opening Reference Records
            for op_rec in opening_records:
                self.fen_source_map[op_rec.fen].add("opening_reference")
                self.source_counts["opening_reference"] += 1
                self.source_strata["opening_reference"].add(op_rec.stratum_key)
                pawn_distribution[op_rec.pawn_structure_archetype] += 1
                phase_distribution[op_rec.game_phase] += 1
                rating_distribution[op_rec.rating_tier] += 1

                out_f.write(json.dumps(op_rec.to_dict()) + "\n")

            out_f.flush()
            os.fsync(out_f.fileno())

        # Atomic commit
        tmp_unified_path.replace(unified_jsonl_path)
        total_positions = sum(self.source_counts.values())

        # ---------------------------------------------------------
        # Phase 9: Player Profiles Export
        # ---------------------------------------------------------
        player_profiles_path = self.output_dir / "player_profiles.jsonl"
        tracked_players_count = len(self.player_profiler._players)
        players_gte_5 = 0
        players_gte_10 = 0
        players_gte_20 = 0

        with open(player_profiles_path, "w", encoding="utf-8") as pf_out:
            for pl_name, p in self.player_profiler._players.items():
                tot_games = p["total_wins"] + p["total_losses"] + p["total_draws"]
                if tot_games >= 5:
                    players_gte_5 += 1
                if tot_games >= 10:
                    players_gte_10 += 1
                if tot_games >= 20:
                    players_gte_20 += 1

                profile = {
                    "player_id": pl_name,
                    "games_recorded": tot_games,
                    "sample_sufficiency": "SUFFICIENT" if tot_games >= 5 else "INSUFFICIENT",
                    "min_elo": p["min_elo"] if p["min_elo"] != 9999 else None,
                    "max_elo": p["max_elo"] if p["max_elo"] != 0 else None,
                    "mean_elo": round(p["elo_sum"] / max(1, p["elo_count"]), 1) if p["elo_count"] else None,
                    "wins": p["total_wins"],
                    "losses": p["total_losses"],
                    "draws": p["total_draws"],
                }
                pf_out.write(json.dumps(profile) + "\n")

        # ---------------------------------------------------------
        # Phase 10: Summaries & Manifest
        # ---------------------------------------------------------
        elapsed_total = time.perf_counter() - t_start
        all_unique_strata = set().union(*self.source_strata.values())

        manifest = {
            "experiment": "008_multi_source_curation",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_positions": total_positions,
            "total_unique_fens": len(self.fen_source_map),
            "total_unique_strata": len(all_unique_strata),
            "runtime_seconds": round(elapsed_total, 2),
            "source_breakdown": {
                "human_standard": {
                    "positions": self.source_counts["human_standard"],
                    "percentage": round(self.source_counts["human_standard"] / total_positions * 100, 2),
                    "strata": len(self.source_strata["human_standard"]),
                    "archive": "lichess_db_standard_rated_2018-01.pgn.zst (Exp 007)",
                },
                "elite": {
                    "positions": self.source_counts["elite"],
                    "percentage": round(self.source_counts["elite"] / total_positions * 100, 2),
                    "strata": len(self.source_strata["elite"]),
                    "archive": "Lichess Elite Database.7z",
                },
                "puzzle": {
                    "positions": self.source_counts["puzzle"],
                    "percentage": round(self.source_counts["puzzle"] / total_positions * 100, 2),
                    "strata": len(self.source_strata["puzzle"]),
                    "archive": "lichess_db_puzzle.csv.zst",
                },
                "opening_reference": {
                    "positions": self.source_counts["opening_reference"],
                    "percentage": round(self.source_counts["opening_reference"] / total_positions * 100, 2),
                    "strata": len(self.source_strata["opening_reference"]),
                    "archive": "chess-openings-master.zip",
                },
            },
            "cross_source_co_occurrences": dict(cross_source_matches),
            "player_profiling": {
                "total_tracked_players": tracked_players_count,
                "players_gte_5_games": players_gte_5,
                "players_gte_10_games": players_gte_10,
                "players_gte_20_games": players_gte_20,
            },
            "pawn_structure_distribution": dict(pawn_distribution),
            "game_phase_distribution": dict(phase_distribution),
            "rating_tier_distribution": dict(rating_distribution),
        }

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        # Write individual source summaries
        for s_name in ["human_standard", "elite", "puzzle", "opening_reference"]:
            s_summary_path = self.output_dir / f"{s_name}_source_summary.json"
            s_data = {
                "source_type": s_name,
                "positions_retained": self.source_counts[s_name],
                "percentage_of_corpus": round(self.source_counts[s_name] / total_positions * 100, 2),
                "unique_strata": len(self.source_strata[s_name]),
            }
            with open(s_summary_path, "w", encoding="utf-8") as f:
                json.dump(s_data, f, indent=2)

        # Summary JSON
        summary_path = self.output_dir / "experiment_008_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        # Research Report Markdown
        report_path = self.output_dir / "experiment_008_report.md"
        self._write_report(report_path, manifest)

        logger.info(
            f"Experiment 008 Full Integration Complete! {total_positions:,} positions "
            f"across 4 sources compiled in {elapsed_total:.2f}s."
        )
        return manifest

    def _write_report(self, report_path: Path, m: Dict[str, Any]) -> None:
        """Write formal scientific Markdown report for Experiment 008."""
        sb = m["source_breakdown"]
        tot = m["total_positions"]
        pl = m["player_profiling"]
        pawn = m["pawn_structure_distribution"]
        phase = m["game_phase_distribution"]

        lines = [
            "# MOSAIC Experiment 008: Multi-Source Chess Data Integration & Curation",
            f"**Execution Date:** {m['created_at']}  ",
            f"**Total Unified Curated Positions:** `{tot:,}`  ",
            f"**Unique Strategic Strata:** `{m['total_unique_strata']:,}`  ",
            f"**Total Cumulative Runtime:** `{m['runtime_seconds']} s`  ",
            "",
            "---",
            "",
            "## 1. Multi-Source Composition & Proportions",
            "",
            "| Source Type | Positions | Percentage | Unique Strata | Primary Provenance | Role in MOSAIC |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
            f"| **`human_standard`** | {sb['human_standard']['positions']:,} | {sb['human_standard']['percentage']}% | {sb['human_standard']['strata']:,} | Lichess 2018-01 (Exp 007) | Broad human behavioral prior |",
            f"| **`elite`** | {sb['elite']['positions']:,} | {sb['elite']['percentage']}% | {sb['elite']['strata']:,} | Lichess Elite Database.7z | Master/expert decision states |",
            f"| **`puzzle`** | {sb['puzzle']['positions']:,} | {sb['puzzle']['percentage']}% | {sb['puzzle']['strata']:,} | Lichess Puzzle DB (CSV.ZST) | Concentrated tactical tension |",
            f"| **`opening_reference`** | {sb['opening_reference']['positions']:,} | {sb['opening_reference']['percentage']}% | {sb['opening_reference']['strata']:,} | chess-openings TSVs | Theoretical taxonomy anchors |",
            f"| **Unified Total** | **{tot:,}** | **100.0%** | **{m['total_unique_strata']:,}** | **4 Verified Archives** | **Substrate for Specialists** |",
            "",
            "---",
            "",
            "## 2. Cross-Source Overlap & Deduplication Dynamics",
            "",
            f"- **Unique State FENs:** `{m['total_unique_fens']:,}` distinct states across all sources.",
            f"- **Cross-Source Co-Occurrences:** `{m['cross_source_co_occurrences']}` instances of the exact same position appearing across different sources.",
            "- **Scientific Non-Collapsing Rule:** Exact position matches across different sources are **deliberately preserved** rather than discarded, because observing the same state played by a human amateur, an elite master, or featured as a puzzle carries vital behavioral differential information.",
            "",
            "---",
            "",
            "## 3. Pawn Structure Stratification",
            "",
            "| Pawn Structure Archetype | Positions Count | Corpus Share |",
            "| :--- | :--- | :--- |",
        ]
        for pw, cnt in sorted(pawn.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"| **`{pw}`** | {cnt:,} | {cnt/tot*100:.2f}% |")

        lines.extend([
            "",
            "---",
            "",
            "## 4. Game Phase Distribution",
            "",
            "| Game Phase | Position Count | Corpus Share |",
            "| :--- | :--- | :--- |",
        ])
        for ph, cnt in sorted(phase.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"| **`{ph}`** | {cnt:,} | {cnt/tot*100:.2f}% |")

        lines.extend([
            "",
            "---",
            "",
            "## 5. Longitudinal Player Profiling",
            "",
            f"- **Total Tracked Players:** `{pl['total_tracked_players']:,}` players across human and elite corpora.",
            f"- **Statistically Actionable Players ($N \\ge 5$ games):** `{pl['players_gte_5_games']:,}` players (strict sample-sufficiency guardrail satisfied).",
            f"- **High-Sample Players ($N \\ge 10$ games):** `{pl['players_gte_10_games']:,}` players.",
            f"- **Deep-Profile Players ($N \\ge 20$ games):** `{pl['players_gte_20_games']:,}` players.",
            "",
            "---",
            "",
            "## 6. Readiness for Downstream Multi-Specialist Inference",
            "",
            "The multi-source curated dataset is now fully compiled into:",
            "`data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl`",
            "",
            "**Next Step:** Downstream Multi-Specialist Inference (Stockfish, Lc0, Maia-3, Otter, and Dragon 3.3).",
        ])

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
