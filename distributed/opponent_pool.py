from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import time
from typing import Iterable


STYLE_AGGRESSIVE = "aggressive"
STYLE_BALANCED = "balanced"
STYLE_DEFENSIVE = "defensive"
KNOWN_STYLES = (STYLE_AGGRESSIVE, STYLE_BALANCED, STYLE_DEFENSIVE)


@dataclass(frozen=True, slots=True)
class OpponentSnapshot:
    """A single policy checkpoint tracked by the shared opponent pool."""

    snapshot_id: int
    style: str
    learner_step: int
    checkpoint_path: str
    created_at_unix: float


@dataclass(frozen=True, slots=True)
class OpponentSample:
    """Result of an opponent sample from the shared pool."""

    snapshot: OpponentSnapshot
    source_bucket: str
    annealed_probability: float


class SharedOpponentPool:
    """Shared opponent pool with annealed recent-vs-older sampling.

    Sampling matches the paper-inspired scheme:
    - Recent bucket: latest `recent_k_per_style` snapshots from each style.
    - Others bucket: all remaining snapshots.
    - Sample from recent with probability p(step), otherwise others.
    - p(step) linearly anneals from `recent_prob_start` to `recent_prob_end`.
    """

    def __init__(
        self,
        recent_k_per_style: int = 5,
        recent_prob_start: float = 0.8,
        recent_prob_end: float = 0.1,
        matchup_prob_start: float = 0.75,
        matchup_prob_end: float = 0.55,
        anneal_steps: int = 1_000_000,
        seed: int | None = None,
    ):
        if recent_k_per_style <= 0:
            raise ValueError("recent_k_per_style must be > 0")
        if not (0.0 <= recent_prob_end <= recent_prob_start <= 1.0):
            raise ValueError("expected 0 <= recent_prob_end <= recent_prob_start <= 1")
        if not (0.0 <= matchup_prob_end <= matchup_prob_start <= 1.0):
            raise ValueError("expected 0 <= matchup_prob_end <= matchup_prob_start <= 1")
        if anneal_steps <= 0:
            raise ValueError("anneal_steps must be > 0")

        self.recent_k_per_style = recent_k_per_style
        self.recent_prob_start = recent_prob_start
        self.recent_prob_end = recent_prob_end
        self.matchup_prob_start = matchup_prob_start
        self.matchup_prob_end = matchup_prob_end
        self.anneal_steps = anneal_steps

        self._rng = Random(seed)
        self._entries: list[OpponentSnapshot] = []
        self._next_snapshot_id = 1

    def register_snapshot(self, style: str, learner_step: int, checkpoint_path: str) -> OpponentSnapshot:
        """Register a checkpoint in the shared pool."""
        if learner_step < 0:
            raise ValueError("learner_step must be >= 0")

        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint path does not exist: {checkpoint}")

        entry = OpponentSnapshot(
            snapshot_id=self._next_snapshot_id,
            style=style,
            learner_step=learner_step,
            checkpoint_path=str(checkpoint),
            created_at_unix=time(),
        )
        self._entries.append(entry)
        self._next_snapshot_id += 1
        return entry

    def annealed_recent_probability(self, global_step: int) -> float:
        """Probability mass assigned to recent snapshots at a given global step."""
        if global_step <= 0:
            return self.recent_prob_start

        progress = min(float(global_step) / float(self.anneal_steps), 1.0)
        return self.recent_prob_start + (self.recent_prob_end - self.recent_prob_start) * progress

    def annealed_matchup_probability(self, global_step: int) -> float:
        """Probability of sampling the counter-style bucket when learner style is known."""
        if global_step <= 0:
            return self.matchup_prob_start

        progress = min(float(global_step) / float(self.anneal_steps), 1.0)
        return self.matchup_prob_start + (self.matchup_prob_end - self.matchup_prob_start) * progress

    def sample_opponent(self, global_step: int, learner_style: str | None = None, matchup_shift: float = 0.0) -> OpponentSample:
        """Sample one opponent snapshot according to the annealed two-bucket scheme."""
        if not self._entries:
            raise RuntimeError("cannot sample opponent from an empty pool")

        if learner_style is not None:
            learner_style = learner_style.lower()
            sampled = self._sample_opponent_for_style(global_step, learner_style, matchup_shift)
            if sampled is not None:
                return sampled

        recent, others = self._partition_recent_and_others()
        p_recent = self.annealed_recent_probability(global_step)

        # Fallbacks keep behavior valid even during early training.
        if not recent:
            chosen = self._rng.choice(self._entries)
            return OpponentSample(snapshot=chosen, source_bucket="all", annealed_probability=p_recent)
        if not others:
            chosen = self._rng.choice(recent)
            return OpponentSample(snapshot=chosen, source_bucket="recent", annealed_probability=p_recent)

        use_recent = self._rng.random() < p_recent
        bucket = recent if use_recent else others
        source = "recent" if use_recent else "others"
        chosen = self._rng.choice(bucket)

        return OpponentSample(snapshot=chosen, source_bucket=source, annealed_probability=p_recent)

    def _counter_style(self, learner_style: str) -> str | None:
        if learner_style == STYLE_AGGRESSIVE:
            return STYLE_DEFENSIVE
        if learner_style == STYLE_DEFENSIVE:
            return STYLE_AGGRESSIVE
        return None

    def _sample_opponent_for_style(self, global_step: int, learner_style: str, matchup_shift: float) -> OpponentSample | None:
        counter_style = self._counter_style(learner_style)
        if counter_style is None:
            return None

        counter_entries = list(self.entries_for_style(counter_style))
        mirror_entries = list(self.entries_for_style(learner_style))
        if not counter_entries and not mirror_entries:
            return None

        # If only one bucket exists, fallback naturally.
        if counter_entries and mirror_entries:
            p_matchup = self.annealed_matchup_probability(global_step) + matchup_shift
            p_matchup = min(1.0, max(0.0, p_matchup))
            choose_counter = self._rng.random() < p_matchup
            style_entries = counter_entries if choose_counter else mirror_entries
            style_label = "counter" if choose_counter else "mirror"
        elif counter_entries:
            style_entries = counter_entries
            style_label = "counter"
        else:
            style_entries = mirror_entries
            style_label = "mirror"

        recent, others = self._partition_recent_and_others_for_entries(style_entries)
        p_recent = self.annealed_recent_probability(global_step)
        if not recent:
            chosen = self._rng.choice(style_entries)
            return OpponentSample(snapshot=chosen, source_bucket=f"{style_label}_all", annealed_probability=p_recent)

        if not others:
            chosen = self._rng.choice(recent)
            return OpponentSample(snapshot=chosen, source_bucket=f"{style_label}_recent", annealed_probability=p_recent)

        use_recent = self._rng.random() < p_recent
        chosen_bucket = recent if use_recent else others
        chosen = self._rng.choice(chosen_bucket)
        source = f"{style_label}_{'recent' if use_recent else 'others'}"
        return OpponentSample(snapshot=chosen, source_bucket=source, annealed_probability=p_recent)

    def entries(self) -> tuple[OpponentSnapshot, ...]:
        return tuple(self._entries)

    def entries_for_style(self, style: str) -> tuple[OpponentSnapshot, ...]:
        return tuple(e for e in self._entries if e.style == style)

    def _partition_recent_and_others(self) -> tuple[list[OpponentSnapshot], list[OpponentSnapshot]]:
        """Partition into recent and older entries, with per-style recent quotas."""
        by_style: dict[str, list[OpponentSnapshot]] = {}
        for entry in self._entries:
            by_style.setdefault(entry.style, []).append(entry)

        recent_ids: set[int] = set()
        for style_entries in by_style.values():
            # Latest snapshots first: higher learner step first, then latest creation time.
            ranked = sorted(
                style_entries,
                key=lambda e: (e.learner_step, e.created_at_unix),
                reverse=True,
            )
            for e in ranked[: self.recent_k_per_style]:
                recent_ids.add(e.snapshot_id)

        recent = [e for e in self._entries if e.snapshot_id in recent_ids]
        others = [e for e in self._entries if e.snapshot_id not in recent_ids]
        return recent, others

    def _partition_recent_and_others_for_entries(self, entries: list[OpponentSnapshot]) -> tuple[list[OpponentSnapshot], list[OpponentSnapshot]]:
        """Partition a style subset by recency using learner step and creation timestamp."""
        ranked = sorted(entries, key=lambda e: (e.learner_step, e.created_at_unix), reverse=True)
        recent = ranked[: self.recent_k_per_style]
        recent_ids = {e.snapshot_id for e in recent}
        others = [e for e in entries if e.snapshot_id not in recent_ids]
        return recent, others


def parse_style_from_name(name: str) -> str:
    """Infer style tag from a run/checkpoint name.

    This helper is intentionally permissive so it can be used with existing naming schemes.
    """
    lowered = name.lower()
    if "aggr" in lowered:
        return STYLE_AGGRESSIVE
    if "def" in lowered:
        return STYLE_DEFENSIVE
    if "bal" in lowered:
        return STYLE_BALANCED
    return "unknown"


def latest_steps(entries: Iterable[OpponentSnapshot]) -> dict[str, int]:
    """Best-effort utility for monitoring latest snapshot step by style."""
    latest: dict[str, int] = {}
    for entry in entries:
        latest[entry.style] = max(latest.get(entry.style, -1), entry.learner_step)
    return latest
