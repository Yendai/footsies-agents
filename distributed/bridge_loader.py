from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path
import sys
from typing import Any, Callable

from gymnasium import Env
from gymnasium.spaces import Discrete

from agents.base import FootsiesAgentBase
from distributed.opponent_pool import OpponentSnapshot
from opponents.base import Opponent


@dataclass(slots=True)
class SnapshotLoaderConfig:
    """Configuration for building opponents from snapshot folders."""

    default_model: str | None = None
    default_agent_kwargs: dict[str, Any] = field(default_factory=dict)


def bootstrap_footsies_gym(project_root: str | None) -> None:
    """Make the local footsies_gym project importable from source.

    This is useful when the environment should be imported from a local checkout
    instead of relying on a globally installed package.
    """
    if project_root is None:
        return

    root = Path(project_root)
    package_root = root / "footsies_gym"

    if not package_root.exists():
        raise FileNotFoundError(f"expected footsies_gym project root at: {package_root}")

    package_root_str = str(package_root)
    if package_root_str not in sys.path:
        sys.path.insert(0, package_root_str)

    # Verify import eagerly so failures happen at startup, not mid-training.
    importlib.import_module("footsies_gym")


def create_snapshot_opponent_loader(
    env: Env,
    *,
    config: SnapshotLoaderConfig,
) -> Callable[[OpponentSnapshot], Opponent | None]:
    """Create a loader(snapshot) -> Opponent function for shared-pool managers."""

    if env.observation_space.shape is None:
        raise ValueError("environment observation space must be flat and shaped")
    if not isinstance(env.action_space, Discrete):
        raise ValueError("environment action space must be Discrete")

    obs_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)

    def _loader(snapshot: OpponentSnapshot) -> Opponent | None:
        snapshot_dir = Path(snapshot.checkpoint_path)
        model_name, init_kwargs = resolve_snapshot_agent_spec(snapshot_dir, config)

        models_module = importlib.import_module("models")
        model_init = getattr(models_module, model_name + "_")

        agent, _ = model_init(
            observation_space_size=obs_dim,
            action_space_size=action_dim,
            **init_kwargs,
        )
        if not isinstance(agent, FootsiesAgentBase):
            raise TypeError(f"expected FootsiesAgentBase, got {type(agent)}")

        agent.load(str(snapshot_dir))
        return agent.extract_opponent(env)

    return _loader


def resolve_snapshot_agent_spec(snapshot_dir: Path, config: SnapshotLoaderConfig) -> tuple[str, dict[str, Any]]:
    """Resolve model name and initialization kwargs for a snapshot folder."""
    if not snapshot_dir.exists():
        raise FileNotFoundError(f"snapshot directory does not exist: {snapshot_dir}")

    model_name = config.default_model
    init_kwargs = dict(config.default_agent_kwargs)

    # Best source for model identity and kwargs.
    training_args = _load_latest_training_args(snapshot_dir)
    if training_args is not None:
        agent = training_args.get("agent", {})
        model_name = agent.get("model", model_name)
        init_kwargs.update(agent.get("kwargs", {}))

    # Saved initialization kwargs can override defaults from config/training args.
    params_path = snapshot_dir / "parameters.json"
    if params_path.exists():
        with params_path.open("rt", encoding="utf-8") as f:
            file_kwargs = json.load(f)
            if not isinstance(file_kwargs, dict):
                raise ValueError(f"expected JSON object in {params_path}")
            init_kwargs.update(file_kwargs)

    if model_name is None:
        raise ValueError(
            f"could not resolve model name for snapshot {snapshot_dir}; "
            "set SnapshotLoaderConfig.default_model or include training_args_*.json"
        )

    return model_name, init_kwargs


def _load_latest_training_args(snapshot_dir: Path) -> dict[str, Any] | None:
    files = sorted(snapshot_dir.glob("training_args_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None

    with files[0].open("rt", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {files[0]}")
    return payload
