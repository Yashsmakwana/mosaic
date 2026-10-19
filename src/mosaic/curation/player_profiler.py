"""Player-level behavioral and statistical profiling.

Aggregates opening repertoire, performance conditional on opening, rating/time-control
context, and empirically validated weakness signals across observed human games.
Strictly enforces sample-sufficiency guardrails: never claims statistical weaknesses
without sufficient sample sizes.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

from mosaic.utils.logging import get_logger

logger = get_logger("curation.player_profiler")

DEFAULT_MIN_SAMPLE_THRESHOLD = 5
DEFAULT_MAX_TRACKED_PLAYERS = 100000

CAUSALITY_DISCLAIMER = (
    "Per MOSAIC research invariants, player profiles represent observed "
    "empirical distributions and statistical associations only, and do not "
    "imply psychological causality."
)


@dataclass
class OpeningPerformance:
    """Performance statistics in a specific opening family."""
    opening_family: str
    color: str  # "white" or "black"
    games_count: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    win_rate: float = 0.0
    loss_rate: float = 0.0
    draw_rate: float = 0.0
    primary_eco: str = ""

    def update(self, result_score: float, eco: str) -> None:
        self.games_count += 1
        if result_score == 1.0:
            self.wins += 1
        elif result_score == 0.0:
            self.losses += 1
        else:
            self.draws += 1

        self.win_rate = round(self.wins / self.games_count, 3)
        self.loss_rate = round(self.losses / self.games_count, 3)
        self.draw_rate = round(self.draws / self.games_count, 3)
        if eco:
            self.primary_eco = eco


@dataclass
class PlayerProfile:
    """Comprehensive behavioral and competitive profile for a human player."""
    player_id: str
    games_recorded: int
    sample_sufficiency_status: str  # "SUFFICIENT" or "INSUFFICIENT_SAMPLE"
    is_statistically_actionable: bool

    # Explicit research separation & non-causality disclaimer
    causality_disclaimer: str = CAUSALITY_DISCLAIMER
    observed_behavior: Dict[str, Any] = field(default_factory=dict)
    statistical_associations: Dict[str, Any] = field(default_factory=dict)
    candidate_weakness_hypotheses: List[Dict[str, Any]] = field(default_factory=list)

    # Flat metrics for reporting and backward compatibility
    min_elo: int = 0
    max_elo: int = 0
    mean_elo: float = 0.0

    # Time control breakdown
    time_control_distribution: Dict[str, int] = field(default_factory=dict)
    termination_distribution: Dict[str, int] = field(default_factory=dict)

    # Overall performance
    overall_wins: int = 0
    overall_losses: int = 0
    overall_draws: int = 0
    overall_win_rate: float = 0.0
    overall_loss_rate: float = 0.0

    # Opening repertoire & structures
    white_repertoire: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    black_repertoire: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    recurring_structures: Dict[str, int] = field(default_factory=dict)

    # Empirically validated weakness signals
    candidate_weakness_signals: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PlayerProfiler:
    """Aggregates and compiles human player statistics during streaming ingestion."""

    def __init__(
        self,
        min_sample_threshold: int = DEFAULT_MIN_SAMPLE_THRESHOLD,
        max_tracked_players: int = DEFAULT_MAX_TRACKED_PLAYERS,
    ) -> None:
        self.min_sample_threshold = min_sample_threshold
        self.max_tracked_players = max_tracked_players
        # player_id -> internal tracking dictionary
        self._players: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            "min_elo": 9999,
            "max_elo": 0,
            "elo_sum": 0,
            "elo_count": 0,
            "tc_counts": defaultdict(int),
            "term_counts": defaultdict(int),
            "white_games": defaultdict(lambda: {"wins": 0, "losses": 0, "draws": 0, "eco": ""}),
            "black_games": defaultdict(lambda: {"wins": 0, "losses": 0, "draws": 0, "eco": ""}),
            "structures": defaultdict(int),
            "total_wins": 0,
            "total_losses": 0,
            "total_draws": 0,
        })

    def _prune_if_needed(self) -> None:
        """Evicts uninformative single-game players if player registry exceeds memory cap."""
        if len(self._players) <= self.max_tracked_players:
            return
        # Find single-game players with 0 statistical value
        single_game_keys = [
            k for k, p in self._players.items()
            if (p["total_wins"] + p["total_losses"] + p["total_draws"]) <= 1
        ]
        target_evictions = len(self._players) - int(self.max_tracked_players * 0.9)
        for k in single_game_keys[:target_evictions]:
            del self._players[k]

    def record_game(
        self,
        player_name: str,
        color: str,
        elo: int,
        time_control: str,
        result: str,
        termination: str,
        opening_family: str,
        eco: str,
        structures_observed: Optional[List[str]] = None,
    ) -> None:
        """Record observations from a single game for a given player."""
        if not player_name or player_name == "?":
            return

        if len(self._players) >= self.max_tracked_players and player_name not in self._players:
            self._prune_if_needed()

        p = self._players[player_name]
        p["min_elo"] = min(p["min_elo"], elo)
        p["max_elo"] = max(p["max_elo"], elo)
        p["elo_sum"] += elo
        p["elo_count"] += 1
        p["tc_counts"][time_control] += 1
        p["term_counts"][termination] += 1

        # Score from this player's perspective
        if color == "white":
            score = 1.0 if result == "1-0" else (0.0 if result == "0-1" else 0.5)
            rep_bucket = p["white_games"][opening_family]
        else:
            score = 1.0 if result == "0-1" else (0.0 if result == "1-0" else 0.5)
            rep_bucket = p["black_games"][opening_family]

        if score == 1.0:
            p["total_wins"] += 1
            rep_bucket["wins"] += 1
        elif score == 0.0:
            p["total_losses"] += 1
            rep_bucket["losses"] += 1
        else:
            p["total_draws"] += 1
            rep_bucket["draws"] += 1

        if eco:
            rep_bucket["eco"] = eco

        if structures_observed:
            for s in structures_observed:
                p["structures"][s] += 1

    def get_profile(self, player_name: str) -> Optional[PlayerProfile]:
        """Compile a structured profile for a specific player."""
        if player_name not in self._players:
            return None

        p = self._players[player_name]
        total_games = p["total_wins"] + p["total_losses"] + p["total_draws"]
        if total_games == 0:
            return None

        is_sufficient = (total_games >= self.min_sample_threshold)
        status = "SUFFICIENT" if is_sufficient else "INSUFFICIENT_SAMPLE"

        mean_elo = (p["elo_sum"] / float(p["elo_count"])) if p["elo_count"] > 0 else 1500.0
        min_elo = p["min_elo"] if p["min_elo"] <= 3500 else 0
        max_elo = p["max_elo"]
        win_rate = round(p["total_wins"] / float(total_games), 3)
        loss_rate = round(p["total_losses"] / float(total_games), 3)

        # Format repertoires
        def format_rep(source_dict: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
            out = {}
            for fam, data in source_dict.items():
                g_count = data["wins"] + data["losses"] + data["draws"]
                out[fam] = {
                    "games_count": g_count,
                    "wins": data["wins"],
                    "losses": data["losses"],
                    "draws": data["draws"],
                    "win_rate": round(data["wins"] / max(1, g_count), 3),
                    "loss_rate": round(data["losses"] / max(1, g_count), 3),
                    "primary_eco": data["eco"],
                }
            return out

        white_rep = format_rep(p["white_games"])
        black_rep = format_rep(p["black_games"])

        # Candidate weakness signal extraction with STRICT sample sufficiency guards
        weakness_signals: List[Dict[str, Any]] = []

        if is_sufficient:
            # Check opening family underperformance (minimum 3 games in that specific family)
            for color, rep in [("white", white_rep), ("black", black_rep)]:
                for fam, stats in rep.items():
                    if stats["games_count"] >= 3 and stats["loss_rate"] >= 0.65:
                        weakness_signals.append({
                            "signal_type": "opening_family_underperformance",
                            "color": color,
                            "opening_family": fam,
                            "games_evaluated": stats["games_count"],
                            "loss_rate": stats["loss_rate"],
                            "empirical_confidence": "statistically_grounded",
                            "causal_inference": "none_observed_association_only",
                        })

            # Check termination vulnerability (disproportionate time forfeits)
            tf_count = p["term_counts"].get("Time forfeit", 0)
            if tf_count >= 3 and (tf_count / float(total_games)) >= 0.40:
                weakness_signals.append({
                    "signal_type": "time_forfeit_vulnerability",
                    "time_forfeit_count": tf_count,
                    "time_forfeit_rate": round(tf_count / float(total_games), 3),
                    "empirical_confidence": "statistically_grounded",
                    "causal_inference": "none_observed_association_only",
                })
        else:
            weakness_signals.append({
                "signal_type": "insufficient_sample_notice",
                "observed_games": total_games,
                "required_threshold": self.min_sample_threshold,
                "message": (
                    f"Preliminary observation ({total_games} games). "
                    "Per MOSAIC protocol, zero candidate weaknesses are asserted without sufficient sample depth."
                ),
            })

        # Structured sections enforcing research invariants
        observed_behavior = {
            "games_recorded": total_games,
            "overall_wins": p["total_wins"],
            "overall_losses": p["total_losses"],
            "overall_draws": p["total_draws"],
            "time_control_distribution": dict(p["tc_counts"]),
            "termination_distribution": dict(p["term_counts"]),
            "white_repertoire": white_rep,
            "black_repertoire": black_rep,
            "recurring_structures": dict(p["structures"]),
        }

        statistical_associations = {
            "sample_sufficiency": status,
            "is_statistically_actionable": is_sufficient,
            "rating_range": {"min": min_elo, "max": max_elo, "mean": round(mean_elo, 1)},
            "performance_rates": {"win_rate": win_rate, "loss_rate": loss_rate},
            "opening_family_rates": {
                "white": {k: v["win_rate"] for k, v in white_rep.items()},
                "black": {k: v["win_rate"] for k, v in black_rep.items()},
            },
        }

        return PlayerProfile(
            player_id=player_name,
            games_recorded=total_games,
            sample_sufficiency_status=status,
            is_statistically_actionable=is_sufficient,
            causality_disclaimer=CAUSALITY_DISCLAIMER,
            observed_behavior=observed_behavior,
            statistical_associations=statistical_associations,
            candidate_weakness_hypotheses=weakness_signals,
            min_elo=min_elo,
            max_elo=max_elo,
            mean_elo=round(mean_elo, 1),
            time_control_distribution=dict(p["tc_counts"]),
            termination_distribution=dict(p["term_counts"]),
            overall_wins=p["total_wins"],
            overall_losses=p["total_losses"],
            overall_draws=p["total_draws"],
            overall_win_rate=win_rate,
            overall_loss_rate=loss_rate,
            white_repertoire=white_rep,
            black_repertoire=black_rep,
            recurring_structures=dict(p["structures"]),
            candidate_weakness_signals=weakness_signals,
        )

    def get_all_profiles(self, min_games: int = 1) -> List[PlayerProfile]:
        """Return compiled profiles for all players with at least min_games observed."""
        profiles = []
        for name, data in self._players.items():
            g_count = data["total_wins"] + data["total_losses"] + data["total_draws"]
            if g_count >= min_games:
                prof = self.get_profile(name)
                if prof:
                    profiles.append(prof)
        return profiles

    def to_dict(self) -> Dict[str, Any]:
        """Serialize profiler internal tracking state for crash-safe checkpointing."""
        serialized_players = {}
        for name, p in self._players.items():
            serialized_players[name] = {
                "min_elo": p["min_elo"],
                "max_elo": p["max_elo"],
                "elo_sum": p["elo_sum"],
                "elo_count": p["elo_count"],
                "tc_counts": dict(p["tc_counts"]),
                "term_counts": dict(p["term_counts"]),
                "white_games": {fam: dict(d) for fam, d in p["white_games"].items()},
                "black_games": {fam: dict(d) for fam, d in p["black_games"].items()},
                "structures": dict(p["structures"]),
                "total_wins": p["total_wins"],
                "total_losses": p["total_losses"],
                "total_draws": p["total_draws"],
            }
        return {
            "min_sample_threshold": self.min_sample_threshold,
            "max_tracked_players": self.max_tracked_players,
            "players": serialized_players,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlayerProfiler":
        """Reconstruct profiler instance from serialized checkpoint dict."""
        profiler = cls(
            min_sample_threshold=data.get("min_sample_threshold", DEFAULT_MIN_SAMPLE_THRESHOLD),
            max_tracked_players=data.get("max_tracked_players", DEFAULT_MAX_TRACKED_PLAYERS),
        )
        for name, p in data.get("players", {}).items():
            stored = profiler._players[name]
            stored["min_elo"] = p.get("min_elo", 9999)
            stored["max_elo"] = p.get("max_elo", 0)
            stored["elo_sum"] = p.get("elo_sum", 0)
            stored["elo_count"] = p.get("elo_count", 0)
            stored["tc_counts"].update(p.get("tc_counts", {}))
            stored["term_counts"].update(p.get("term_counts", {}))
            for fam, d in p.get("white_games", {}).items():
                stored["white_games"][fam].update(d)
            for fam, d in p.get("black_games", {}).items():
                stored["black_games"][fam].update(d)
            stored["structures"].update(p.get("structures", {}))
            stored["total_wins"] = p.get("total_wins", 0)
            stored["total_losses"] = p.get("total_losses", 0)
            stored["total_draws"] = p.get("total_draws", 0)
        return profiler
