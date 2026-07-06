import pytest
import torch
import gymnasium as gym
import os
from pathlib import Path
from footsies_gym.envs.footsies import FootsiesEnv
from data import FootsiesDataset, FootsiesTorchDataset
from torch.utils.data import DataLoader
from agents.action import ActionMap
from gymnasium.wrappers.transform_observation import TransformObservation
from gymnasium.wrappers.flatten_observation import FlattenObservation
from footsies_gym.wrappers.action_comb_disc import FootsiesActionCombinationsDiscretized
from footsies_gym.wrappers.normalization import FootsiesNormalized
from functools import partial
from contextlib import contextmanager


def _resolve_game_path() -> str | None:
    """Resolve a usable FOOTSIES executable path for tests."""
    # Allow callers/CI to override explicitly.
    env_path = os.environ.get("FOOTSIES_GAME_PATH")
    if env_path and Path(env_path).exists():
        return env_path

    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / ".." / "Footsies-Gym" / "Build" / "FOOTSIES.x86_64",
        Path("C:/Users/Tendai/Footsies-RL-Agent/Build/FOOTSIES.exe"),
        Path("C:/Users/Tendai/Footsies-RL-Agent/Build/FOOTSIES.x86_64"),
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None


@pytest.fixture(scope="function", autouse=True)
def init_torch():
    torch.manual_seed(0)


@pytest.fixture(scope="package")
def il_dataset():
    dataset = FootsiesDataset.load("footsies-dataset")
    dataset = FootsiesTorchDataset(dataset)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    def dataset_iterator():
        for obs, next_obs, reward, p1_action, p2_action, terminated in dataloader:
            obs = obs.float()
            p1_action, p2_action = ActionMap.simples_from_transition_torch(obs, next_obs)

            yield obs, next_obs, reward, p1_action, p2_action, terminated

    return dataset_iterator


@pytest.fixture(scope="package")
def footsies_env_root():
    if os.environ.get("FOOTSIES_RUN_ENV_TESTS", "0") != "1":
        pytest.skip("FOOTSIES env tests are disabled by default. Set FOOTSIES_RUN_ENV_TESTS=1 to enable.")

    game_path = _resolve_game_path()
    if game_path is None:
        pytest.skip("FOOTSIES executable not found. Set FOOTSIES_GAME_PATH to run environment tests.")

    try:
        env = FootsiesEnv(
            game_path=game_path,
            game_port=15000,
            opponent_port=15001,
            remote_control_port=15002,
            render_mode=None,
            sync_mode="synced_non_blocking",
            fast_forward=False,
            dense_reward=False,
            opponent=lambda o, i: (False, False, False),
        )

        # Set in-game bot as default opponent
        env.set_opponent(None)
    except Exception as exc:
        pytest.skip(f"Could not initialize FOOTSIES environment for tests: {exc}")

    yield env

    env.close()


@pytest.fixture(scope="function")
def footsies_env(footsies_env_root: FootsiesEnv):
    env = footsies_env_root

    yield env

    env.set_opponent(None)
    env.reset()


def wrap_env(footsies_env: FootsiesEnv, wrappers: list[gym.Wrapper]) -> gym.Env:
    env = footsies_env
    for wrapper in wrappers:
        env = wrapper(env)
    return env


def wrap_env_standard(footsies_env: FootsiesEnv) -> gym.Env:
    return wrap_env(footsies_env, [
        FootsiesNormalized,
        FlattenObservation,
        FootsiesActionCombinationsDiscretized,
        partial(TransformObservation, f=lambda o: torch.from_numpy(o).float().unsqueeze(0)),
    ])
