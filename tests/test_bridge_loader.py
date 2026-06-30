from pathlib import Path
import json

from distributed.bridge_loader import SnapshotLoaderConfig, resolve_snapshot_agent_spec


def test_resolve_snapshot_agent_spec_prefers_snapshot_parameters(tmp_path: Path):
    snapshot = tmp_path / "snapshot_step_10"
    snapshot.mkdir(parents=True, exist_ok=True)

    training_args = {
        "agent": {
            "model": "to",
            "kwargs": {
                "actor_lr": 0.01,
                "critic_lr": 0.02,
            },
        }
    }
    (snapshot / "training_args_2026-01-01.json").write_text(json.dumps(training_args), encoding="utf-8")

    # parameters.json should override overlapping kwargs from training args
    (snapshot / "parameters.json").write_text(json.dumps({"critic_lr": 0.05}), encoding="utf-8")

    model, kwargs = resolve_snapshot_agent_spec(
        snapshot,
        SnapshotLoaderConfig(default_model="to", default_agent_kwargs={"actor_lr": 0.1, "foo": 1}),
    )

    assert model == "to"
    assert kwargs["actor_lr"] == 0.01
    assert kwargs["critic_lr"] == 0.05
    assert kwargs["foo"] == 1


def test_resolve_snapshot_agent_spec_requires_model_if_unavailable(tmp_path: Path):
    snapshot = tmp_path / "snapshot_unknown"
    snapshot.mkdir(parents=True, exist_ok=True)

    try:
        resolve_snapshot_agent_spec(snapshot, SnapshotLoaderConfig(default_model=None))
        assert False, "expected ValueError"
    except ValueError:
        pass
