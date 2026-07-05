from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.action import ActionMap
from distributed.opponent_pool import OpponentSnapshot
from footsies_gym.moves import FootsiesMove
from opponents.base import Opponent, OpponentManager


@dataclass(frozen=True, slots=True)
class MetaCounterSelection:
    """Metadata for the currently active counter style."""

    style: str
    aggression_score: float
    cooldown_steps_remaining: int


class MetaCounterOpponent(Opponent):
    """Opponent that switches between aggressive and defensive policies using online style classification with hysteresis."""

    def __init__(
        self,
        aggressive: Opponent,
        defensive: Opponent,
        switch_cooldown_steps: int = 180,
        switch_up_threshold: float = 0.58,
        switch_down_threshold: float = 0.42,
        ema_decay: float = 0.92,
        guard_delta_threshold: float = 1e-6,
    ):
        self._aggressive = aggressive
        self._defensive = defensive

        self._switch_cooldown_steps = max(0, switch_cooldown_steps)
        self._switch_up_threshold = max(0.0, min(1.0, switch_up_threshold))
        self._switch_down_threshold = max(0.0, min(1.0, switch_down_threshold))
        self._ema_decay = max(0.0, min(1.0, ema_decay))
        self._guard_delta_threshold = max(0.0, guard_delta_threshold)

        self._active_style = "defensive"
        self._aggression_score = 0.5
        self._cooldown_steps_remaining = 0
        self._prev_p2_guard: float | None = None

    def _instant_aggression_signal(self, info: dict[str, Any]) -> float:
        move = info.get("move")
        guard = info.get("guard")
        position = info.get("position")

        move_signal = 0.0
        if move is not None and len(move) >= 2:
            p1_move = ActionMap.move_from_move_index(int(move[0]))
            if p1_move in (FootsiesMove.DASH_FORWARD, FootsiesMove.FORWARD):
                move_signal += 0.25
            if p1_move in (FootsiesMove.N_ATTACK, FootsiesMove.B_ATTACK, FootsiesMove.N_SPECIAL, FootsiesMove.B_SPECIAL):
                move_signal += 0.45

        hit_signal = 0.0
        if guard is not None and len(guard) >= 2:
            p2_guard = float(guard[1])
            if self._prev_p2_guard is not None:
                if (self._prev_p2_guard - p2_guard) > self._guard_delta_threshold:
                    hit_signal = 0.5
            self._prev_p2_guard = p2_guard

        proximity_signal = 0.0
        if position is not None and len(position) >= 2:
            distance = max(0.0, float(position[1]) - float(position[0]))
            proximity_signal = max(0.0, 1.0 - min(distance / 1.8, 1.0)) * 0.2

        signal = move_signal + hit_signal + proximity_signal
        return max(0.0, min(1.0, signal))

    def _update_style(self, info: dict[str, Any]):
        instant = self._instant_aggression_signal(info)
        self._aggression_score = self._ema_decay * self._aggression_score + (1.0 - self._ema_decay) * instant

        if self._cooldown_steps_remaining > 0:
            self._cooldown_steps_remaining -= 1
            return

        if self._active_style == "aggressive":
            if self._aggression_score >= self._switch_up_threshold:
                self._active_style = "defensive"
                self._cooldown_steps_remaining = self._switch_cooldown_steps
        else:
            if self._aggression_score <= self._switch_down_threshold:
                self._active_style = "aggressive"
                self._cooldown_steps_remaining = self._switch_cooldown_steps

    def act(self, obs: dict, info: dict) -> tuple[bool, bool, bool]:
        self._update_style(info)
        if self._active_style == "aggressive":
            return self._aggressive.act(obs, info)
        return self._defensive.act(obs, info)

    def reset(self):
        self._aggressive.reset()
        self._defensive.reset()
        self._active_style = "defensive"
        self._aggression_score = 0.5
        self._cooldown_steps_remaining = 0
        self._prev_p2_guard = None

    @property
    def selection(self) -> MetaCounterSelection:
        return MetaCounterSelection(
            style=self._active_style,
            aggression_score=self._aggression_score,
            cooldown_steps_remaining=self._cooldown_steps_remaining,
        )


class MetaCounterOpponentManager(OpponentManager):
    """Opponent manager that exposes one adaptive opponent and keeps it for all episodes."""

    def __init__(self, opponent: MetaCounterOpponent):
        self._opponent = opponent

    def update_at_episode(self, game_result: float) -> bool:
        return False

    @property
    def current_opponent(self) -> Opponent | None:
        return self._opponent

    @property
    def exhausted(self) -> bool:
        return False

    @property
    def current_selection(self) -> MetaCounterSelection:
        return self._opponent.selection


def latest_checkpoint_dir(root: str) -> str:
    """Find the latest checkpoint folder under root by inferred learner step."""
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"checkpoint root does not exist: {base}")

    candidates = [p for p in base.iterdir() if p.is_dir() and (p / "actor").exists()]
    if not candidates:
        raise FileNotFoundError(f"no checkpoint folders with actor file found in: {base}")

    def _step(path: Path) -> int:
        name = path.name
        marker = "step_"
        idx = name.lower().rfind(marker)
        if idx == -1:
            return 0
        suffix = name[idx + len(marker):]
        digits = ""
        for ch in suffix:
            if not ch.isdigit():
                break
            digits += ch
        return int(digits) if digits else 0

    latest = sorted(candidates, key=lambda p: (_step(p), p.stat().st_mtime), reverse=True)[0]
    return str(latest)


def snapshot_for_path(path: str, style: str, snapshot_id: int) -> OpponentSnapshot:
    p = Path(path)
    return OpponentSnapshot(
        snapshot_id=snapshot_id,
        style=style,
        learner_step=0,
        checkpoint_path=str(p),
        created_at_unix=p.stat().st_mtime,
    )
