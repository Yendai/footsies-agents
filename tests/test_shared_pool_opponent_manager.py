from pathlib import Path

from distributed.opponent_pool import OpponentSnapshot, SharedOpponentPool
from opponents.base import Opponent
from opponents.shared_pool import SharedPoolOpponentManager


class _DummyOpponent(Opponent):
    def act(self, obs: dict, info: dict) -> tuple[bool, bool, bool]:
        return (False, False, False)

    def reset(self):
        return None


def _touch(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "actor").write_text("x", encoding="utf-8")


def test_shared_pool_opponent_manager_rotates_samples(tmp_path: Path):
    pool = SharedOpponentPool(recent_k_per_style=1, anneal_steps=10)

    for step in range(3):
        ckpt = tmp_path / f"aggressive_step_{step}"
        _touch(ckpt)
        pool.register_snapshot(style="aggressive", learner_step=step, checkpoint_path=str(ckpt))

    loaded_ids: list[int] = []

    def _loader(snapshot: OpponentSnapshot) -> Opponent:
        loaded_ids.append(snapshot.snapshot_id)
        return _DummyOpponent()

    manager = SharedPoolOpponentManager(pool=pool, loader=_loader)
    assert manager.current_opponent is not None
    assert manager.current_selection is not None

    first_id = manager.current_selection.snapshot_id
    manager.update_at_episode(1.0)
    assert manager.current_selection is not None
    assert len(loaded_ids) >= 2
    assert manager.current_selection.snapshot_id != 0
    assert first_id in loaded_ids
