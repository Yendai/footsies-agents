from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from distributed.opponent_pool import OpponentSample, OpponentSnapshot, SharedOpponentPool
from opponents.base import Opponent, OpponentManager


@dataclass(frozen=True, slots=True)
class SharedPoolSelection:
    """Metadata regarding the most recent shared-pool opponent selection."""

    snapshot_id: int
    style: str
    learner_step: int
    source_bucket: str
    annealed_probability: float
    matchup_shift: float


class SharedPoolOpponentManager(OpponentManager):
    """Opponent manager that samples opponents from a SharedOpponentPool.

    This manager is intentionally small so it can be plugged into the existing
    OpponentManagerWrapper without changing the environment loop semantics.
    """

    def __init__(
        self,
        pool: SharedOpponentPool,
        loader: Callable[[OpponentSnapshot], Opponent | None],
        global_step_fn: Callable[[], int] | None = None,
        initial_global_step: int = 0,
        learner_style: str | None = None,
        matchup_shift_max: float = 0.2,
        matchup_shift_step: float = 0.03,
        switch_interval_episodes: int = 5,
    ):
        if initial_global_step < 0:
            raise ValueError("initial_global_step must be >= 0")

        self._pool = pool
        self._loader = loader
        self._global_step_fn = global_step_fn
        self._global_step = initial_global_step
        self._learner_style = learner_style.lower() if isinstance(learner_style, str) else None
        self._matchup_shift_max = max(0.0, matchup_shift_max)
        self._matchup_shift_step = max(0.0, matchup_shift_step)
        self._matchup_shift = 0.0
        self._switch_interval_episodes = max(1, switch_interval_episodes)
        self._episodes_since_switch = 0

        # Cache loaded opponents by snapshot id to avoid expensive model reload churn.
        self._loaded_cache: dict[int, Opponent | None] = {}

        self._current_opponent: Opponent | None = None
        self._current_selection: SharedPoolSelection | None = None

        # Sample once so the first reset has an opponent ready.
        self._sample_new_opponent()

    def update_at_episode(self, game_result: float) -> bool:
        # Dynamic pressure control: increase counter-style exposure when learner is winning,
        # reduce pressure slightly while recovering from losses.
        if game_result > 0.65:
            self._matchup_shift = min(self._matchup_shift_max, self._matchup_shift + self._matchup_shift_step)
        elif game_result < 0.35:
            self._matchup_shift = max(-self._matchup_shift_max, self._matchup_shift - self._matchup_shift_step)
        else:
            self._matchup_shift *= 0.9

        self._global_step = self._effective_global_step(self._global_step + 1)
        self._episodes_since_switch += 1
        if self._episodes_since_switch < self._switch_interval_episodes:
            return False

        changed = self._sample_new_opponent()
        if changed:
            self._episodes_since_switch = 0
        return changed

    def _sample_new_opponent(self) -> bool:
        sampled: OpponentSample = self._pool.sample_opponent(
            global_step=self._effective_global_step(self._global_step),
            learner_style=self._learner_style,
            matchup_shift=self._matchup_shift,
        )
        loaded = self._loaded_cache.get(sampled.snapshot.snapshot_id)
        if loaded is None:
            loaded = self._loader(sampled.snapshot)
            self._loaded_cache[sampled.snapshot.snapshot_id] = loaded

        self._current_opponent = loaded
        self._current_selection = SharedPoolSelection(
            snapshot_id=sampled.snapshot.snapshot_id,
            style=sampled.snapshot.style,
            learner_step=sampled.snapshot.learner_step,
            source_bucket=sampled.source_bucket,
            annealed_probability=sampled.annealed_probability,
            matchup_shift=self._matchup_shift,
        )
        return True

    def _effective_global_step(self, fallback: int) -> int:
        if self._global_step_fn is None:
            return fallback
        step = self._global_step_fn()
        if step < 0:
            raise ValueError("global_step_fn returned a negative value")
        return step

    @property
    def current_selection(self) -> SharedPoolSelection | None:
        return self._current_selection

    @property
    def current_opponent(self) -> Opponent | None:
        return self._current_opponent

    @property
    def exhausted(self) -> bool:
        return False
