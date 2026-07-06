from pathlib import Path

from distributed.multi_style import MultiStyleCoordinator, TrainerProcessSpec
from distributed.opponent_pool import SharedOpponentPool


def test_coordinator_registers_snapshots_without_launching(tmp_path: Path):
    pool = SharedOpponentPool()

    root = tmp_path / "aggressive"
    run = root / "run_step_123"
    run.mkdir(parents=True, exist_ok=True)
    (run / "actor").write_text("x", encoding="utf-8")

    specs = [
        TrainerProcessSpec(style="aggressive", command=("python", "-V"), snapshot_root=str(root)),
    ]

    coordinator = MultiStyleCoordinator(specs=specs, pool=pool)
    coordinator.poll_and_register_snapshots()

    entries = pool.entries_for_style("aggressive")
    assert len(entries) == 1
    assert entries[0].learner_step == 123
