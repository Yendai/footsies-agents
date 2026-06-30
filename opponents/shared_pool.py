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
    ):
        if initial_global_step < 0:
            raise ValueError("initial_global_step must be >= 0")

        self._pool = pool
        self._loader = loader
        self._global_step_fn = global_step_fn
        self._global_step = initial_global_step

        self._current_opponent: Opponent | None = None
        self._current_selection: SharedPoolSelection | None = None

        # Sample once so the first reset has an opponent ready.
        self._sample_new_opponent()

    def update_at_episode(self, game_result: float) -> bool:
        # game_result is intentionally ignored in this conservative first pass.
        self._global_step = self._effective_global_step(self._global_step + 1)
        return self._sample_new_opponent()

    def _sample_new_opponent(self) -> bool:
        sampled: OpponentSample = self._pool.sample_opponent(global_step=self._effective_global_step(self._global_step))
        loaded = self._loader(sampled.snapshot)

        self._current_opponent = loaded
        self._current_selection = SharedPoolSelection(
            snapshot_id=sampled.snapshot.snapshot_id,
            style=sampled.snapshot.style,
            learner_step=sampled.snapshot.learner_step,
            source_bucket=sampled.source_bucket,
            annealed_probability=sampled.annealed_probability,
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
