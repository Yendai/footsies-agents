from pathlib import Path

from distributed.opponent_pool import SharedOpponentPool


def _touch(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "actor").write_text("x", encoding="utf-8")


def test_partition_and_sampling(tmp_path: Path):
    pool = SharedOpponentPool(recent_k_per_style=2, recent_prob_start=0.8, recent_prob_end=0.1, anneal_steps=100)

    # Register snapshots for each style.
    for style in ("aggressive", "balanced", "defensive"):
        for step in range(5):
            ckpt = tmp_path / f"{style}_step_{step}"
            _touch(ckpt)
            pool.register_snapshot(style=style, learner_step=step, checkpoint_path=str(ckpt))

    assert len(pool.entries()) == 15

    # p should anneal from start to end.
    assert pool.annealed_recent_probability(0) == 0.8
    assert abs(pool.annealed_recent_probability(100) - 0.1) < 1e-9

    sample = pool.sample_opponent(global_step=0)
    assert sample.snapshot.style in {"aggressive", "balanced", "defensive"}
    assert sample.source_bucket in {"recent", "others", "all"}
