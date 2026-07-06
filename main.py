import os
import importlib
import gymnasium as gym
import numpy as np
import torch as T
import logging
import json
import datetime
import random
import re
import csv
import shutil
import statistics
from gymnasium import Env, Wrapper
try:
    # Newer gymnasium versions expose wrappers at gymnasium.wrappers.
    from gymnasium.wrappers import FlattenObservation
except ImportError:
    # Older versions keep per-wrapper modules.
    from gymnasium.wrappers.flatten_observation import FlattenObservation
from gymnasium.wrappers.transform_observation import TransformObservation
try:
    # Newer gymnasium versions expose wrappers at gymnasium.wrappers.
    from gymnasium.wrappers import TimeLimit
except ImportError:
    # Older versions keep per-wrapper modules.
    from gymnasium.wrappers.time_limit import TimeLimit
from agents.wrappers import FootsiesSimpleActions, FootsiesEncourageAdvance, FootsiesPhasicMoveProgress, AppendSimpleHistoryWrapper, AggressiveRewardShapingWrapper, DefensiveRewardShapingWrapper
from footsies_gym.envs.footsies import FootsiesEnv
from footsies_gym.envs.exceptions import FootsiesGameClosedError
from footsies_gym.wrappers.normalization import FootsiesNormalized
from footsies_gym.wrappers.action_comb_disc import FootsiesActionCombinationsDiscretized
from footsies_gym.wrappers.frame_skip import FootsiesFrameSkipped
from tqdm import tqdm
from itertools import count
from copy import deepcopy
from functools import partial
from typing import Any, Callable, Iterable, cast
from stable_baselines3.common.base_class import BaseAlgorithm
from agents.base import FootsiesAgentBase, FootsiesAgentTorch
from agents.diayn import DIAYN, DIAYNWrapper
from agents.logger import TrainingLoggerWrapper
from agents.torch_utils import hogwild
from args import MainArgs, parse_args, EnvArgs
from opponents.self_play import SelfPlayManager
from opponents.curriculum import BSpecialSpammer, CurriculumManager, BSpammer, NSpecialSpammer, NSpammer, WhiffPunisher
from opponents.base import OpponentManager
from opponents.shared_pool import SharedPoolOpponentManager
from distributed.bridge_loader import SnapshotLoaderConfig, bootstrap_footsies_gym, create_snapshot_opponent_loader
from distributed.opponent_pool import SharedOpponentPool
from opponents.meta_counter import MetaCounterOpponent, MetaCounterOpponentManager, latest_checkpoint_dir, snapshot_for_path
from intrinsic.base import IntrinsicRewardScheme
from dataclasses import asdict, dataclass
from stable_baselines3.common.callbacks import BaseCallback
from collections import deque
from gymnasium.spaces import Discrete
from models import ModelInit
from torch.utils.tensorboard import SummaryWriter # type: ignore
from agents.wrappers import OpponentManagerWrapper

LOGGER = logging.getLogger("main")
_STEP_REGEX = re.compile(r"(?:step|updates?)[_-]?(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class CheckpointEvalRecord:
    name: str
    step: int
    eval_win_rate: float


def import_sb3(model: str, env: Env, parameters: dict) -> BaseAlgorithm:
    import stable_baselines3
    agent_class = stable_baselines3.__dict__[model.upper()]
    return agent_class(
        policy="MlpPolicy", # we assume we will never need the CnnPolicy
        env=env,
        **parameters,
    )


def import_agent(model: str, env: Env, parameters: dict) -> tuple[FootsiesAgentBase, dict[str, list]]:
    models = importlib.import_module("models")
    model_init: ModelInit = getattr(models, model + "_")

    assert env.observation_space.shape
    assert isinstance(env.action_space, Discrete)

    agent, loggables = model_init(
        observation_space_size=env.observation_space.shape[0],
        action_space_size=int(env.action_space.n),
        **parameters
    )

    return agent, loggables


def load_agent(agent: FootsiesAgentBase | BaseAlgorithm, name: str, folder: str = "saved") -> bool:
    """Load the trained parameters of the `agent` from disk."""
    agent_path = os.path.join(folder, name)
    is_footsies_agent = isinstance(agent, FootsiesAgentBase)
    if not is_footsies_agent:
        agent_path = os.path.join(agent_path, name + ".zip")

    if os.path.exists(agent_path):
        if is_footsies_agent and not os.path.isdir(agent_path):
            raise OSError(f"the existing file '{agent_path}' is not a folder!")

        if is_footsies_agent:
            agent.load(agent_path)
        else:
            agent.set_parameters(agent_path)

        LOGGER.info("Agent '%s' loaded", name)
        return True

    LOGGER.info("Can't load agent '%s', there was no agent saved!", name)    
    return False


def save_agent(agent: FootsiesAgentBase | BaseAlgorithm, name: str, folder: str = "saved"):
    """Save the trained parameters of the `agent` to disk."""
    agent_folder_path = os.path.join(folder, name)
    is_footsies_agent = isinstance(agent, FootsiesAgentBase)

    if not os.path.exists(agent_folder_path):
        os.makedirs(agent_folder_path)

    # Both FOOTSIES and SB3 agents use the same method and signature (mostly).
    # FOOTSIES agents expect a folder, and SB3 agents expect the actual file.
    if is_footsies_agent:
        agent.save(agent_folder_path)
    else:
        agent_path = os.path.join(agent_folder_path, name)
        agent.save(agent_path)
    LOGGER.info("Agent '%s' saved", name)


def load_agent_parameters(name: str, folder: str = "saved") -> dict:
    """Load the agent initialization parameters from disk."""
    agent_folder_path = os.path.join(folder, name)
    
    # Save the parameters used to instantiate this agent
    with open(os.path.join(agent_folder_path, "parameters.json"), "rt") as f:
        return json.load(f)


def save_agent_parameters(parameters: dict, name: str, folder: str = "saved"):
    """Save the agent initialization parameters to disk."""
    agent_folder_path = os.path.join(folder, name)
    
    # Save the parameters used to instantiate this agent
    with open(os.path.join(agent_folder_path, "parameters.json"), "wt") as f:
        json.dump(parameters, f, indent=4)


def save_agent_training_args(training_args: dict, name: str, folder: str = "saved"):
    """Save the arguments passed for training the agent to disk. If there are training args already saved, then older ones will be renamed (similar to how logging does it)."""
    agent_folder_path = os.path.join(folder, name)

    timestamp = datetime.datetime.now().strftime("%d-%m-%y_%H-%M-%S")
    file_name = os.path.join(agent_folder_path, f"training_args_{timestamp}.json")

    # Save the parameters used to instantiate this agent
    with open(file_name, "wt") as f:
        json.dump(training_args, f, indent=4)


def extract_opponent_manager(env: Env) -> OpponentManager:
    """Iterate over the environment wrappers, find the OpponentManagerWrapper and get its opponent manager. This is required, for instance, when we want to programatically know when the oppponent manager has exhausted"""
    e = env
    while e != e.unwrapped:
        if isinstance(e, OpponentManagerWrapper):
            return e.opponent_manager
        e = e.env # type: ignore

    raise ValueError("the provided wrapped environment doesn't have an opponent manager wrapper")


def train(
    agent: FootsiesAgentBase,
    env: Env,
    n_episodes: int | None = None,
    n_timesteps: int | None = None,
    update_interval_steps: int = 1,
    penalize_truncation: float | None = None,
    intrinsic_reward_scheme: IntrinsicRewardScheme | None = None,
    episode_finished_callback: Callable[[int], None] = lambda episode: None,
    step_finished_callback: Callable[[int, FootsiesAgentBase], bool] = lambda step, agent: False,
    progress_bar: bool = True,
    progress_bar_kwargs: dict | None = None,
    skip_freeze: bool = True,
    initial_seed: int | None = None,
):
    """
    Train an `agent` on the given Gymnasium environment `env`.

    Parameters
    ----------
    - `agent`: implementation of FootsiesAgentBase, representing the agent
    - `env`: the Gymnasium environment to train on
    - `n_episodes`: if specified, the number of training episodes. Should not be specified along with `n_timesteps`
    - `n_timesteps`: if specified, the number of timesteps to train on. Should not be specified along with `n_episodes`
    - `update_interval_steps`: how many environment steps to collect before applying updates
    - `penalize_truncation`: penalize the agent if the time limit was exceeded, to discourage lengthening the episode
    - `intrinsic_reward`: the intrinsic reward scheme to use, if any
    - `episode_finished_callback`: function that will be called after each episode is finished
    - `step_finished_callback`: function called after each environment step with global step and agent
    - `progress_bar`: whether to display a progress bar (with `tqdm`)
    - `progress_bar_kwargs`: keyword arguments to pass to the `tqdm` progress bar
    - `skip_freeze`: whether to skip environment freezes, such as histop in FOOTSIES
    - `initial_seed`: the environment seed that will be passed to the first `reset()` call
    """
    try:
        opponent_manager = extract_opponent_manager(env)
    except ValueError:
        LOGGER.info("Not using an opponent manager")
        opponent_manager = None
    else:
        LOGGER.info("Using an opponent manager")

    if n_episodes is not None and n_timesteps is not None:
        raise ValueError(f"either 'n_episodes' ({n_episodes}) or 'n_timesteps' ({n_timesteps}) is allowed to be specified, not both")

    seed = initial_seed

    agent.preprocess(env)
    LOGGER.info("Preprocessing done!")

    base_training_iterator = count() if n_episodes is None else range(n_episodes)

    training_iterator: Iterable[int]
    if progress_bar:
        total = n_episodes if n_episodes is not None else n_timesteps // 140 if n_timesteps is not None else None
        training_iterator = tqdm(base_training_iterator,
            total=total,
            unit="ep",
            colour="#80e4ed",
            dynamic_ncols=True,
            **progress_bar_kwargs, # type: ignore
        )

    else:
        training_iterator = base_training_iterator

    timestep_counter = 0

    if update_interval_steps <= 0:
        raise ValueError("update_interval_steps must be greater than 0")

    pending_updates: list[tuple] = []

    stop_requested = False

    def flush_pending_updates():
        nonlocal pending_updates
        for upd in pending_updates:
            agent.update(*upd)
        pending_updates = []

    for episode in training_iterator:
        if stop_requested:
            break
        obs, info = env.reset(seed=seed)
        
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = agent.act(obs, info)
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            reward = float(reward)

            # Discard histop/freeze
            if skip_freeze:
                while next_info["p1_hitstun"] and next_info["p2_hitstun"] and obs.isclose(next_obs).all().item():
                    # The agent keeps acting. For the case of the_one, this means that they have more time to react when hitstop occurs which makes sense.
                    # We are only doing this freeze-skipping thing to avoid updating the agent on meaningless transitions.
                    action = agent.act(next_obs, next_info)
                    next_obs, r, terminated, truncated, next_info = env.step(action)
                    r = float(r)
                    reward += r
                    LOGGER.debug("Skipped one transition, which is presumed to be artificial freeze")

            if penalize_truncation is not None and truncated:
                reward = penalize_truncation
            
            if intrinsic_reward_scheme is not None:
                # BUG: probably not info, maybe it's next_info
                intrinsic_reward = intrinsic_reward_scheme.update_and_reward(obs, next_obs, reward, terminated, truncated, info)
                # It's not great to use the `info` dict as the storage for intrinsic reward, but this allows the addition of such without breaking the current API.
                # I could change it but I won't bother. Whathever agent wants to use intrinsic reward can just check if the key is present.
                if "intrinsic_reward" in info:
                    LOGGER.warning("'intrinsic reward' key already present in info, will overwrite it although it shouldn't be present in the first place")
                info["intrinsic_reward"] = intrinsic_reward

            pending_updates.append((obs, next_obs, reward, terminated, truncated, info, next_info))
            if len(pending_updates) >= update_interval_steps or terminated or truncated:
                flush_pending_updates()

            obs = next_obs
            info = next_info

            timestep_counter += 1
            stop_requested = step_finished_callback(timestep_counter, agent)
            if stop_requested:
                flush_pending_updates()
                break

        LOGGER.debug("Episode finished with reward %s and info %s, with termination (%s) or truncation (%s)", reward, info, terminated, truncated)

        if opponent_manager is not None and opponent_manager.exhausted:
            LOGGER.info("Opponent pool exhausted, quitting training")
            break

        episode_finished_callback(episode)

        if n_timesteps is not None and timestep_counter > n_timesteps:
            break
    
        # Only use the seed for the first episode/reset call
        seed = None


def dummy_opponent(o: dict, i: dict) -> tuple[bool, bool, bool]:
    return (False, False, False)


def observation_to_torch(obs: np.ndarray) -> T.Tensor:
    return T.from_numpy(obs).float().unsqueeze(0)


def _extract_step(name: str) -> int:
    match = _STEP_REGEX.search(name)
    if match is None:
        return 0
    return int(match.group(1))


def register_shared_pool_snapshots(pool: SharedOpponentPool, snapshot_roots: dict[str, int | float | bool | str]) -> int:
    """Scan style-tagged roots and register discovered checkpoints in the pool."""
    discovered = 0
    for style, root_raw in snapshot_roots.items():
        root = os.fspath(root_raw)
        if not os.path.exists(root):
            LOGGER.warning("Shared-pool snapshot root for style '%s' does not exist: %s", style, root)
            continue

        for current_root, dirs, _ in os.walk(root):
            # We only care about checkpoint-like directories that contain an actor file.
            for d in dirs:
                candidate = os.path.join(current_root, d)
                actor_path = os.path.join(candidate, "actor")
                if os.path.exists(actor_path):
                    pool.register_snapshot(
                        style=style,
                        learner_step=_extract_step(d),
                        checkpoint_path=candidate,
                    )
                    discovered += 1

    return discovered


def count_periodic_snapshots(model_folder: str, agent_name: str) -> int:
    """Count periodic snapshot directories for the given agent name."""
    if not os.path.exists(model_folder):
        return 0

    prefix = f"{agent_name}_step_"
    return sum(
        1
        for child in os.listdir(model_folder)
        if child.startswith(prefix) and os.path.isdir(os.path.join(model_folder, child))
    )


def create_env(args: EnvArgs, log_dir: str | None = "runs", use_custom_opponent: bool = False, seed: int | None = None) -> Env:
    # Create environment with initial wrappers
    if args.is_footsies:
        opponent = dummy_opponent if use_custom_opponent or args.self_play.enabled or args.curriculum.enabled or args.shared_pool.enabled else None

        env = FootsiesEnv(
            opponent=opponent,
            fast_forward_speed=12.0, # manually adjusted to my CPU
            **args.kwargs, # type: ignore
        )

        if args.footsies_wrapper_norm:
            if not args.footsies_wrapper_norm_guard:
                raise NotImplementedError("non-normalized guard observation variable is not supported until ActionMap (and potentially other regions of code) are slice-independent when evaluating observation regions")
            env = FootsiesNormalized(env, normalize_guard=args.footsies_wrapper_norm_guard)

        if args.footsies_wrapper_simple.enabled:
            env = FootsiesSimpleActions(env,
                agent_allow_special_moves=args.footsies_wrapper_simple.allow_agent_special_moves,
                assumed_agent_action_on_nonactionable=args.footsies_wrapper_simple.assumed_agent_action_on_nonactionable,
                assumed_opponent_action_on_nonactionable=args.footsies_wrapper_simple.assumed_opponent_action_on_nonactionable,
            )

        if args.footsies_wrapper_history:
            env = AppendSimpleHistoryWrapper(env,
                p1=cast(bool, args.footsies_wrapper_history.get("p1", True)),
                n=cast(int, args.footsies_wrapper_history.get("p1_n", 5)),
                distinct=cast(bool, args.footsies_wrapper_history.get("p1_distinct", True)),
            )
            env = AppendSimpleHistoryWrapper(env,
                p1=cast(bool, args.footsies_wrapper_history.get("p2", True)),
                n=cast(int, args.footsies_wrapper_history.get("p2_n", 5)),
                distinct=cast(bool, args.footsies_wrapper_history.get("p2_distinct", True)),
            )

        if args.footsies_wrapper_adv:
            env = FootsiesEncourageAdvance(
                env,
                log_dir=log_dir,
            )

        if args.aggressive_reward.enabled:
            env = AggressiveRewardShapingWrapper(
                env,
                activation_mode=args.aggressive_reward.activation_mode,
                target_style=args.aggressive_reward.target_style,
                reward_distance_closed=args.aggressive_reward.reward_distance_closed,
                reward_block=args.aggressive_reward.reward_block,
                reward_pressure=args.aggressive_reward.reward_pressure,
                reward_hit=args.aggressive_reward.reward_hit,
                reward_position_advantage=args.aggressive_reward.reward_position_advantage,
                penalty_corner=args.aggressive_reward.penalty_corner,
                penalty_excessive_distance=args.aggressive_reward.penalty_excessive_distance,
                corner_threshold_ratio=args.aggressive_reward.corner_threshold_ratio,
                guard_delta_threshold=args.aggressive_reward.guard_delta_threshold,
                block_move_index=args.aggressive_reward.block_move_index,
                min_reward_distance=args.aggressive_reward.min_reward_distance,
                log_dir=log_dir,
            )

        if args.defensive_reward.enabled:
            env = DefensiveRewardShapingWrapper(
                env,
                activation_mode=args.defensive_reward.activation_mode,
                target_style=args.defensive_reward.target_style,
                reward_health_advantage=args.defensive_reward.reward_health_advantage,
                reward_whiff_punish=args.defensive_reward.reward_whiff_punish,
                reward_block_punish=args.defensive_reward.reward_block_punish,
                reward_tight_play=args.defensive_reward.reward_tight_play,
                reward_survival_vs_aggressive=args.defensive_reward.reward_survival_vs_aggressive,
                reward_accuracy_episode=args.defensive_reward.reward_accuracy_episode,
                penalty_low_accuracy_episode=args.defensive_reward.penalty_low_accuracy_episode,
                penalty_wild_swing=args.defensive_reward.penalty_wild_swing,
                guard_delta_threshold=args.defensive_reward.guard_delta_threshold,
                tight_distance_ratio=args.defensive_reward.tight_distance_ratio,
                punish_window_steps=args.defensive_reward.punish_window_steps,
                min_attempts_for_accuracy=args.defensive_reward.min_attempts_for_accuracy,
                accuracy_target=args.defensive_reward.accuracy_target,
                log_dir=log_dir,
            )

        if args.footsies_wrapper_phasic:
            env = FootsiesPhasicMoveProgress(env)

        if args.footsies_wrapper_fs:
            raise NotImplementedError("don't use the environment's frame skipping wrapper as it's deprecated")
            env = FootsiesFrameSkipped(env)

    else:
        env = gym.make(
            args.name,
            **args.kwargs # type: ignore
        )

    # Wrap with additional, environment-independent wrappers
    if args.wrapper_time_limit > 0:
        env = TimeLimit(env, max_episode_steps=args.wrapper_time_limit)

    env = FlattenObservation(env)

    # Final FOOTSIES wrappers
    if args.is_footsies:
        if args.footsies_wrapper_acd:
            env = FootsiesActionCombinationsDiscretized(env)

    if args.torch:
        env = TransformObservation(env, observation_to_torch)

    # Final miscellaneous wrappers
    if args.diayn.enabled:
        assert env.observation_space.shape

        env = DIAYNWrapper(
            env,
            DIAYN(
                observation_dim=env.observation_space.shape[0],
                skill_dim=args.diayn.skill_dim,
                include_baseline=args.diayn.include_baseline,
                discriminator_learning_rate=args.diayn.discriminator_learning_rate,
                discriminator_hidden_layer_sizes=args.diayn.discriminator_hidden_layer_sizes,
                discriminator_hidden_layer_activation=args.diayn.discriminator_hidden_layer_activation,
            ),
            log_dir=log_dir,
        )

    # These should ideally be applied at the end only (mainly the self-play wrapper)
    if args.is_footsies:
        if args.self_play.enabled:
            self_play_manager = SelfPlayManager(
                agent=None,
                env=env,
                max_opponents=args.self_play.max_opponents,
                snapshot_interval=args.self_play.snapshot_interval,
                switch_interval=args.self_play.switch_interval,
                mix_bot=args.self_play.mix_bot,
                log_dir=log_dir,
                starter_opponent=None, # default opponent is in-game bot initially
                evaluate_every=args.self_play.evaluate_every,
                csv_save=log_dir is not None,
            )

            if args.self_play.add_curriculum_opps:
                self_play_manager.populate_with_curriculum_opponents(
                    NSpammer(),
                    BSpammer(),
                    NSpecialSpammer(),
                    BSpecialSpammer(),
                    WhiffPunisher(),
                )

            LOGGER.info("Activated self-play")

            env = OpponentManagerWrapper(env, self_play_manager)
        
        elif args.curriculum.enabled:
            curriculum_manager = CurriculumManager(
                win_rate_threshold=args.curriculum.win_rate_threshold,
                win_rate_over_episodes=args.curriculum.win_rate_over_episodes,
                episode_threshold=args.curriculum.episode_threshold,
                log_dir=log_dir,
                csv_save=log_dir is not None,
            )

            LOGGER.info("Activated curriculum learning")

            env = OpponentManagerWrapper(env, curriculum_manager)

        elif args.shared_pool.enabled:
            bootstrap_footsies_gym(args.shared_pool.footsies_project_root)

            pool = SharedOpponentPool(
                recent_k_per_style=args.shared_pool.recent_k_per_style,
                recent_prob_start=args.shared_pool.recent_prob_start,
                recent_prob_end=args.shared_pool.recent_prob_end,
                matchup_prob_start=args.shared_pool.matchup_prob_start,
                matchup_prob_end=args.shared_pool.matchup_prob_end,
                anneal_steps=args.shared_pool.anneal_steps,
                seed=args.shared_pool.seed,
            )
            discovered = register_shared_pool_snapshots(pool, args.shared_pool.snapshot_roots)
            if discovered == 0 and args.shared_pool.require_snapshots:
                raise ValueError("shared-pool mode was enabled but no snapshots were discovered")

            loader = create_snapshot_opponent_loader(
                env,
                config=SnapshotLoaderConfig(
                    default_model=args.shared_pool.default_model,
                ),
            )
            manager = SharedPoolOpponentManager(
                pool=pool,
                loader=loader,
                initial_global_step=args.shared_pool.initial_global_step,
                learner_style=args.shared_pool.learner_style,
                matchup_shift_max=args.shared_pool.matchup_shift_max,
                matchup_shift_step=args.shared_pool.matchup_shift_step,
                switch_interval_episodes=args.shared_pool.switch_interval_episodes,
            )

            LOGGER.info("Activated shared-pool opponents with %s discovered snapshots", discovered)

            env = OpponentManagerWrapper(env, manager)

        elif args.meta_counter.enabled:
            loader = create_snapshot_opponent_loader(
                env,
                config=SnapshotLoaderConfig(
                    default_model=args.meta_counter.default_model,
                ),
            )

            aggressive_checkpoint = args.meta_counter.aggressive_checkpoint or latest_checkpoint_dir(args.meta_counter.aggressive_root)
            defensive_checkpoint = args.meta_counter.defensive_checkpoint or latest_checkpoint_dir(args.meta_counter.defensive_root)

            aggressive_opponent = loader(snapshot_for_path(aggressive_checkpoint, style="aggressive", snapshot_id=1))
            defensive_opponent = loader(snapshot_for_path(defensive_checkpoint, style="defensive", snapshot_id=2))
            if aggressive_opponent is None or defensive_opponent is None:
                raise ValueError("meta-counter mode failed to load aggressive/defensive opponents")

            meta_counter = MetaCounterOpponent(
                aggressive=aggressive_opponent,
                defensive=defensive_opponent,
                switch_cooldown_steps=args.meta_counter.switch_cooldown_steps,
                switch_up_threshold=args.meta_counter.switch_up_threshold,
                switch_down_threshold=args.meta_counter.switch_down_threshold,
                ema_decay=args.meta_counter.ema_decay,
                guard_delta_threshold=args.meta_counter.guard_delta_threshold,
            )
            manager = MetaCounterOpponentManager(meta_counter)

            LOGGER.info(
                "Activated meta-counter opponents with aggressive='%s' defensive='%s'",
                aggressive_checkpoint,
                defensive_checkpoint,
            )

            env = OpponentManagerWrapper(env, manager)

    if seed is not None:
        env.action_space.seed(seed)
        env.observation_space.seed(seed)

    return env


def setup_logger(agent_name: str, stdout_level: int = logging.INFO, file_level: int = logging.DEBUG, log_to_file: bool = True, multiprocessing: bool = False) -> logging.Logger:
    from logging.handlers import RotatingFileHandler
    from sys import stdout

    # Capture all warnings that are issued with the `warnings` package.
    # The advantage of `warnings` is that they are only issued once.
    logging.captureWarnings(True)

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    
    if multiprocessing:
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(processName)s - %(name)s - %(levelname)s - %(message)s",
        )
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
    
    ch = logging.StreamHandler(stdout)
    ch.setFormatter(formatter)
    ch.setLevel(stdout_level)

    logger.addHandler(ch)

    if log_to_file:
        if not os.path.exists("logs"):
            os.mkdir("logs")
        
        log_file_path = os.path.join("logs", f"{agent_name}.log")
        rfh = RotatingFileHandler(log_file_path, maxBytes=int(1e7), backupCount=9)
        rfh.setFormatter(formatter)
        rfh.setLevel(file_level)

        logger.addHandler(rfh)

    return logger


# For logging the win-rate of the SB3 algorithm
class WinRateCallback(BaseCallback):
    def __init__(self, log_frequency: int, log_dir: str, last: int = 100, start_step: int = 0):
        super().__init__()
        self.log_frequency = log_frequency
        self.summary_writer = SummaryWriter(log_dir=log_dir)
        self.current_step = start_step

        self._wins = deque([], maxlen=last)

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        terminated = self.locals["dones"][0]
        truncated = info["TimeLimit.truncated"]
        reward = self.locals["rewards"][0]

        if terminated or truncated:
            won = (info["guard"][0] > info["guard"][1]) if truncated else (reward > 0)
            self._wins.append(won)

        if self.current_step % self.log_frequency == 0:
            self.summary_writer.add_scalar(
                f"Performance/Win rate over the last {self._wins.maxlen} games",
                (sum(self._wins) / len(self._wins)) if self._wins else 0.5,
                self.current_step,
            )
        
        self.current_step += 1

        # Never stop because of this
        return True


def close_resources(env: Env, agent: Any):
    try:
        opponent_manager = extract_opponent_manager(env)
        if opponent_manager is not None:
            opponent_manager.close()
    except ValueError:
        pass
    
    env.close()

    if isinstance(agent, TrainingLoggerWrapper):
        agent.close()


def main(args: MainArgs):
    # Use the same logging directory as the one the environment uses. Everything should be logging to the same place.
    log_dir: str = args.log_folder

    # Alleviate the need of specifically specifying different ports for each parallel instance.
    # Still, allow the user to specify specific ports if they want to.
    ports = FootsiesEnv.find_ports(start=11000)
    args.env.kwargs.setdefault("game_port", ports["game_port"])
    args.env.kwargs.setdefault("opponent_port", ports["opponent_port"])
    args.env.kwargs.setdefault("remote_control_port", ports["remote_control_port"])

    # Set up the main logger

    setup_logger(args.agent.name, stdout_level=args.misc.log_stdout_level, file_level=args.misc.log_file_level, log_to_file=args.misc.log_file, multiprocessing=args.misc.hogwild)

    # Pre-processing

    if args.seed is not None:
        T.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        LOGGER.info("Seed was set to %s", args.seed)

    if args.threads is not None:
        T.set_num_threads(args.threads)

    # Prepare environment

    if LOGGER.isEnabledFor(logging.INFO):
        environment_initialization_msg = (
            f"Initializing {'FOOTSIES' if args.env.is_footsies else ('environment ' + args.env.name)}\n"
            " Environment arguments:\n"
        )
        environment_initialization_msg += "\n".join(f"  {k}: {v} ({type(v).__name__})" for k, v in args.env.kwargs.items())
        LOGGER.info(environment_initialization_msg)
    
    env = create_env(args.env, log_dir=log_dir, seed=args.seed, use_custom_opponent=args.against_self)

    # Log which wrappers are being used
    e = env
    using_wrappers = "Using wrappers:"
    while not isinstance(e, FootsiesEnv):
        using_wrappers += f"\n {e.__class__.__name__}"
        e = e.env # type: ignore
    LOGGER.info(using_wrappers)

    # Prepare agent
    
    if args.agent.is_sb3:
        agent = import_sb3(args.agent.model, env, args.agent.kwargs)
            
    else:
        agent, loggables = import_agent(args.agent.model, env, args.agent.kwargs)

    if LOGGER.isEnabledFor(logging.INFO):
        agent_initialization_msg = (
            f"Imported agent '{args.agent.model + (' (SB3)' if args.agent.is_sb3 else '')}' with name '{args.agent.name}'\n"
            f" Agent arguments:\n"
        )
        agent_initialization_msg += "\n".join(f"  {k}: {v} ({type(v).__name__})" for k, v in args.agent.kwargs.items())
        LOGGER.info(agent_initialization_msg)

    if args.misc.load:
        load_agent(agent, args.agent.name, folder=args.misc.model_folder)

    if args.against_self:
        if isinstance(agent, BaseAlgorithm):
            raise ValueError("can't train against self using an SB3 implementation")
        
        opponent = agent.extract_opponent(env)
        cast(FootsiesEnv, env.unwrapped).set_opponent(opponent.act)

    # Identity function, used when logging is disabled
    agent_logging_wrapper = lambda a: a
    if args.misc.log_tensorboard and not args.agent.is_sb3:
        LOGGER.info("Logging enabled on the agent")

        agent_logging_wrapper = lambda a: TrainingLoggerWrapper(
            a,
            log_frequency=args.misc.log_frequency,
            log_dir=log_dir,
            episode_reward=True,
            average_reward=True,
            average_reward_coef=0.99,
            win_rate=True,
            truncation=True,
            episode_length=True,
            test_states_number=args.misc.log_test_states_number,
            step_start_value=args.misc.log_step_start,
            episode_start_value=args.misc.log_episode_start,
            csv_save=True,
            **loggables, # type: ignore
        )
    
    if args.intrinsic_reward_scheme:
        intrinsic_reward_scheme = args.intrinsic_reward_scheme.basic()
        
    else:
        intrinsic_reward_scheme = None

    # We need to treat self-play differently, we can't set the snapshot method in create_env
    if args.env.self_play.enabled:
        if isinstance(agent, BaseAlgorithm):
            raise ValueError("it is not possible to use self-play with an SB3 agent")
        
        self_play_manager = extract_opponent_manager(env)

        if not isinstance(self_play_manager, SelfPlayManager):
            raise RuntimeError("even though it was requested, the environment does not have the self-play manager set, or it could not be found")
        
        self_play_manager.set_agent(agent)

    # Train

    if isinstance(agent, BaseAlgorithm):
        try:
            from stable_baselines3.common.logger import configure
            sb3_logger = configure(log_dir, ["tensorboard"])
            agent.set_logger(sb3_logger)

            if args.misc.log_tensorboard:
                logging_callback = WinRateCallback(
                    log_frequency=args.misc.log_frequency,
                    log_dir=log_dir,
                    last=args.misc.win_rate_over_last_games,
                    start_step=args.misc.log_step_start,
                )
            else:
                logging_callback = None

            if args.time_steps is None:
                raise ValueError("the number of time steps has to be specified for SB3 algorithms")

            agent.learn(
                total_timesteps=args.time_steps,
                callback=logging_callback,
                tb_log_name=log_dir,
                reset_num_timesteps=False,
                progress_bar=True,
            )

        except KeyboardInterrupt:
            LOGGER.info("Training manually interrupted")
        
        except FootsiesGameClosedError as e:
            LOGGER.warning("Quitting training since game closed: '%s'", e)
            if args.raise_game_closed:
                raise e

        except Exception as e:
            LOGGER.exception(f"Training stopped due to {type(e).__name__}: '{e}', ignoring and quitting training")
        
        finally:
            close_resources(env, agent)

    else:
        last_snapshot_step = 0
        warmup_history: deque[tuple[int, float, float]] = deque([], maxlen=args.warmup_stop.history_windows)
        warmup_plateau_passes = 0
        previous_warmup_eval: tuple[int, float, float, int, int] | None = None
        warmup_gate_file = None
        warmup_gate_writer = None
        reset_log_file = None
        reset_log_writer = None
        snapshots_published = 0
        reset_count = 0
        consecutive_collapses = 0
        session_best_eval_win_rate = float("-inf")
        eval_win_rate_history: deque[float] = deque([], maxlen=max(2, args.stochastic_reset.instability_history_checks))
        last_curriculum_opponent_idx: int | None = None
        recent_checkpoint_pool: deque[CheckpointEvalRecord] = deque([], maxlen=max(1, args.stochastic_reset.recent_pool_size))
        elite_checkpoint_pool: list[CheckpointEvalRecord] = []

        if args.warmup_stop.enabled:
            os.makedirs(log_dir, exist_ok=True)
            warmup_gate_file = open(os.path.join(log_dir, "warmup_gate.csv"), "wt", newline="")
            warmup_gate_writer = csv.writer(warmup_gate_file, dialect="unix", quoting=csv.QUOTE_MINIMAL)
            warmup_gate_writer.writerow((
                "step",
                "win_rate",
                "entropy",
                "snapshot_count",
                "plateau_passes",
                "criteria_met",
                "prev_step",
                "prev_win_rate",
                "prev_entropy",
                "prev_snapshot_count",
                "prev_plateau_passes",
                "delta_win_rate",
                "delta_entropy",
                "delta_snapshot_count",
                "delta_plateau_passes",
            ))

        if args.stochastic_reset.enabled:
            os.makedirs(log_dir, exist_ok=True)
            reset_log_file = open(os.path.join(log_dir, "stochastic_reset.csv"), "wt", newline="")
            reset_log_writer = csv.writer(reset_log_file, dialect="unix", quoting=csv.QUOTE_MINIMAL)
            reset_log_writer.writerow((
                "step",
                "snapshot_name",
                "current_eval_win_rate",
                "session_best_eval_win_rate",
                "normalized_drawdown",
                "local_win_rate_change",
                "instability_std",
                "best_elite_win_rate",
                "collapse_gap",
                "trigger_count",
                "severe_trigger_count",
                "reset_tier",
                "collapse",
                "consecutive_collapses",
                "curriculum_opponent_idx",
                "curriculum_opponent_episodes",
                "recent_sample_probability",
                "sample_source",
                "selected_checkpoint",
                "loaded",
                "reset_count",
            ))

        def current_curriculum_state() -> tuple[int | None, int | None, bool]:
            try:
                manager = extract_opponent_manager(env)
            except ValueError:
                return None, None, False

            if not isinstance(manager, CurriculumManager):
                return None, None, False

            opponent_idx = manager.current_opponent_idx
            opponent_episodes = manager.current_opponent_episodes
            in_grace = opponent_episodes < args.stochastic_reset.curriculum_grace_episodes
            return opponent_idx, opponent_episodes, in_grace

        def evaluate_reset_metric(current_agent: FootsiesAgentBase) -> float | None:
            if isinstance(current_agent, TrainingLoggerWrapper):
                return float(current_agent.win_rate)
            return None

        def upsert_elite(record: CheckpointEvalRecord):
            nonlocal elite_checkpoint_pool

            elite_checkpoint_pool = [r for r in elite_checkpoint_pool if r.name != record.name]
            elite_checkpoint_pool.append(record)
            elite_checkpoint_pool.sort(key=lambda r: r.eval_win_rate, reverse=True)
            elite_checkpoint_pool = elite_checkpoint_pool[:max(1, args.stochastic_reset.elite_pool_size)]

        def sample_reset_checkpoint(current_reset_count: int, collapse_gap: float, current_snapshot_name: str, consecutive_collapse_count: int) -> tuple[CheckpointEvalRecord | None, str, float]:
            recent_records = list(recent_checkpoint_pool)
            if args.stochastic_reset.exclude_current_from_recent:
                recent_records = [record for record in recent_records if record.name != current_snapshot_name]

            elite_records = elite_checkpoint_pool
            p_recent = max(
                args.stochastic_reset.recent_prob_floor,
                args.stochastic_reset.recent_prob_start - args.stochastic_reset.recent_prob_decay_per_reset * current_reset_count,
            )

            if collapse_gap >= args.stochastic_reset.severe_gap_threshold:
                p_recent = min(p_recent, args.stochastic_reset.severe_recent_prob_cap)

            if consecutive_collapse_count >= args.stochastic_reset.consecutive_collapse_trigger:
                p_recent = min(p_recent, args.stochastic_reset.consecutive_recent_prob_cap)

            if not recent_records and not elite_records:
                return None, "none", p_recent

            choose_recent = random.random() < p_recent
            if choose_recent and recent_records:
                # Linearly favor newer snapshots while keeping support over the whole recent pool.
                weights = list(range(1, len(recent_records) + 1))
                return random.choices(recent_records, weights=weights, k=1)[0], "recent", p_recent

            if elite_records:
                return random.choice(elite_records), "elite", p_recent

            weights = list(range(1, len(recent_records) + 1))
            return random.choices(recent_records, weights=weights, k=1)[0], "recent-fallback", p_recent

        def prune_non_pool_snapshots():
            keep_names = {record.name for record in recent_checkpoint_pool}
            keep_names.update(record.name for record in elite_checkpoint_pool)

            snapshot_prefix = f"{args.agent.name}_step_"
            if not os.path.isdir(args.misc.model_folder):
                return

            for entry in os.listdir(args.misc.model_folder):
                if not entry.startswith(snapshot_prefix):
                    continue
                if entry in keep_names:
                    continue

                entry_path = os.path.join(args.misc.model_folder, entry)
                if os.path.isdir(entry_path):
                    shutil.rmtree(entry_path, ignore_errors=True)
                    LOGGER.info("Pruned snapshot '%s' because it is outside recent/elite pools", entry)

        def maybe_apply_stochastic_reset(step: int, current_agent: FootsiesAgentBase, snapshot_name: str):
            nonlocal snapshots_published
            nonlocal reset_count
            nonlocal consecutive_collapses
            nonlocal session_best_eval_win_rate
            nonlocal last_curriculum_opponent_idx

            if not args.stochastic_reset.enabled:
                return

            current_eval_win_rate = evaluate_reset_metric(current_agent)
            if current_eval_win_rate is None:
                LOGGER.warning("Stochastic reset requires TrainingLoggerWrapper win rate metric; skipping")
                return

            session_best_eval_win_rate = max(session_best_eval_win_rate, current_eval_win_rate)
            previous_eval_win_rate = eval_win_rate_history[-1] if eval_win_rate_history else current_eval_win_rate
            local_win_rate_change = current_eval_win_rate - previous_eval_win_rate
            eval_win_rate_history.append(current_eval_win_rate)
            instability_std = statistics.pstdev(eval_win_rate_history) if len(eval_win_rate_history) >= 2 else 0.0
            normalized_drawdown = 0.0 if session_best_eval_win_rate <= 0 else max(0.0, (session_best_eval_win_rate - current_eval_win_rate) / session_best_eval_win_rate)

            curriculum_opponent_idx, curriculum_opponent_episodes, curriculum_in_grace = current_curriculum_state()
            curriculum_recent_switch = curriculum_opponent_idx is not None and curriculum_opponent_idx != last_curriculum_opponent_idx
            if curriculum_opponent_idx is not None:
                last_curriculum_opponent_idx = curriculum_opponent_idx

            snapshots_published += 1
            record = CheckpointEvalRecord(
                name=snapshot_name,
                step=step,
                eval_win_rate=current_eval_win_rate,
            )
            recent_checkpoint_pool.append(record)
            upsert_elite(record)

            if snapshots_published % max(1, args.stochastic_reset.eval_interval_snapshots) != 0:
                return

            best_elite_win_rate = max((r.eval_win_rate for r in elite_checkpoint_pool), default=current_eval_win_rate)
            collapse_gap = best_elite_win_rate - current_eval_win_rate
            drawdown_triggered = normalized_drawdown >= args.stochastic_reset.normalized_drawdown_trigger
            local_drop_triggered = local_win_rate_change <= -args.stochastic_reset.local_drop_trigger
            instability_triggered = instability_std >= args.stochastic_reset.instability_threshold
            severe_drawdown_triggered = normalized_drawdown >= args.stochastic_reset.severe_drawdown_trigger
            severe_local_drop_triggered = local_win_rate_change <= -args.stochastic_reset.severe_local_drop_trigger
            severe_instability_triggered = instability_std >= (args.stochastic_reset.instability_threshold * args.stochastic_reset.severe_instability_multiplier)
            trigger_count = sum((drawdown_triggered, local_drop_triggered, instability_triggered))
            severe_trigger_count = sum((severe_drawdown_triggered, severe_local_drop_triggered, severe_instability_triggered))
            collapse = (
                len(eval_win_rate_history) >= args.stochastic_reset.min_eval_checks_before_reset
                and not curriculum_recent_switch
                and not curriculum_in_grace
                and trigger_count >= 1
            )
            consecutive_collapses = (consecutive_collapses + 1) if collapse else 0

            reset_tier = 0
            if collapse:
                if severe_trigger_count >= args.stochastic_reset.tier3_severe_trigger_count:
                    reset_tier = 3
                elif severe_trigger_count >= 1 or trigger_count >= args.stochastic_reset.tier2_trigger_count or consecutive_collapses >= args.stochastic_reset.consecutive_collapse_trigger:
                    reset_tier = 2
                else:
                    reset_tier = 1

            sample_source = "none"
            selected_checkpoint_name = ""
            loaded = False
            selected_record = None
            p_recent = max(
                args.stochastic_reset.recent_prob_floor,
                args.stochastic_reset.recent_prob_start - args.stochastic_reset.recent_prob_decay_per_reset * reset_count,
            )

            if collapse:
                selected_record, sample_source, p_recent = sample_reset_checkpoint(
                    current_reset_count=reset_count,
                    collapse_gap=collapse_gap,
                    current_snapshot_name=snapshot_name,
                    consecutive_collapse_count=consecutive_collapses,
                )
                if reset_tier >= 2:
                    p_recent = min(p_recent, args.stochastic_reset.severe_recent_prob_cap)
                    if elite_checkpoint_pool and (reset_tier >= 3 or severe_trigger_count >= 1):
                        sample_source = "elite"
                        selected_record = random.choice(elite_checkpoint_pool)
                if selected_record is not None:
                    selected_checkpoint_name = selected_record.name
                    loaded = load_agent(current_agent, selected_record.name, folder=args.misc.model_folder)
                    if loaded:
                        reset_count += 1
                        if isinstance(current_agent, TrainingLoggerWrapper):
                            current_agent.recent_wins.clear()
                            current_agent.agent.reset()
                        LOGGER.warning(
                            "Stochastic reset fired at step %s: current_eval=%.3f best_elite=%.3f loaded='%s' source=%s resets=%s",
                            step,
                            current_eval_win_rate,
                            best_elite_win_rate,
                            selected_checkpoint_name,
                            sample_source,
                            reset_count,
                        )

            if reset_log_writer is not None:
                reset_log_writer.writerow((
                    step,
                    snapshot_name,
                    current_eval_win_rate,
                    session_best_eval_win_rate,
                    normalized_drawdown,
                    local_win_rate_change,
                    instability_std,
                    best_elite_win_rate,
                    collapse_gap,
                    trigger_count,
                    severe_trigger_count,
                    reset_tier,
                    int(collapse),
                    consecutive_collapses,
                    curriculum_opponent_idx,
                    curriculum_opponent_episodes,
                    p_recent,
                    sample_source,
                    selected_checkpoint_name,
                    int(loaded),
                    reset_count,
                ))
                reset_log_file.flush()

            prune_non_pool_snapshots()

        def periodic_snapshot_callback(step: int, current_agent: FootsiesAgentBase):
            nonlocal last_snapshot_step

            interval = args.misc.snapshot_publish_interval_steps
            if interval <= 0:
                return
            if step - last_snapshot_step < interval:
                return

            snapshot_name = f"{args.agent.name}_step_{step}"
            save_agent(current_agent, snapshot_name, folder=args.misc.model_folder)
            save_agent_parameters(args.agent.kwargs, snapshot_name, folder=args.misc.model_folder)
            last_snapshot_step = step
            LOGGER.info("Published periodic snapshot '%s' at step %s", snapshot_name, step)
            maybe_apply_stochastic_reset(step, current_agent, snapshot_name)

        def warmup_stop_callback(step: int, current_agent: FootsiesAgentBase) -> bool:
            nonlocal warmup_plateau_passes
            nonlocal previous_warmup_eval

            if not args.warmup_stop.enabled:
                return False
            if step < args.warmup_stop.min_steps:
                return False
            if step >= args.warmup_stop.max_steps:
                LOGGER.info("Warmup hard stop reached at step %s", step)
                return True
            if step % args.misc.log_frequency != 0:
                return False
            if not isinstance(current_agent, TrainingLoggerWrapper):
                LOGGER.warning("Warmup-stop requires TrainingLoggerWrapper metrics; skipping automatic stop")
                return False

            entropy = current_agent.evaluate_custom_metric("Learning/Policy entropy")
            if entropy is None:
                LOGGER.warning("Warmup-stop could not evaluate policy entropy; skipping automatic stop")
                return False

            win_rate = current_agent.win_rate
            warmup_history.append((step, win_rate, float(entropy)))

            if len(warmup_history) < args.warmup_stop.history_windows:
                return False

            snapshot_count = count_periodic_snapshots(args.misc.model_folder, args.agent.name)
            recent_win_rates = [entry[1] for entry in warmup_history]
            recent_entropies = [entry[2] for entry in warmup_history]

            criteria_met = (
                win_rate >= args.warmup_stop.win_rate_threshold
                and min(recent_entropies) >= args.warmup_stop.entropy_floor
                and (max(recent_win_rates) - min(recent_win_rates)) <= args.warmup_stop.win_rate_plateau_delta
                and (max(recent_entropies) - min(recent_entropies)) <= args.warmup_stop.entropy_plateau_delta
                and snapshot_count >= args.warmup_stop.snapshot_count_min
            )

            if criteria_met:
                warmup_plateau_passes += 1
            else:
                warmup_plateau_passes = 0

            prev_step, prev_win_rate, prev_entropy, prev_snapshot_count, prev_plateau_passes = previous_warmup_eval if previous_warmup_eval is not None else (None, None, None, None, None)
            delta_win_rate = (win_rate - prev_win_rate) if prev_win_rate is not None else None
            delta_entropy = (float(entropy) - prev_entropy) if prev_entropy is not None else None
            delta_snapshot_count = (snapshot_count - prev_snapshot_count) if prev_snapshot_count is not None else None
            delta_plateau_passes = (warmup_plateau_passes - prev_plateau_passes) if prev_plateau_passes is not None else None

            LOGGER.info(
                "Warmup gate eval step=%s win_rate=%.3f entropy=%.3f snapshots=%s plateau_passes=%s criteria_met=%s prev_win_rate=%s prev_entropy=%s prev_snapshots=%s prev_plateau_passes=%s",
                step,
                win_rate,
                float(entropy),
                snapshot_count,
                warmup_plateau_passes,
                criteria_met,
                f"{prev_win_rate:.3f}" if prev_win_rate is not None else "n/a",
                f"{prev_entropy:.3f}" if prev_entropy is not None else "n/a",
                prev_snapshot_count if prev_snapshot_count is not None else "n/a",
                prev_plateau_passes if prev_plateau_passes is not None else "n/a",
            )

            if isinstance(current_agent, TrainingLoggerWrapper) and current_agent.summary_writer is not None:
                writer = current_agent.summary_writer
                writer.add_scalar("WarmupGate/Win rate", win_rate, step)
                writer.add_scalar("WarmupGate/Entropy", float(entropy), step)
                writer.add_scalar("WarmupGate/Snapshot count", snapshot_count, step)
                writer.add_scalar("WarmupGate/Plateau passes", warmup_plateau_passes, step)
                writer.add_scalar("WarmupGate/Criteria met", int(criteria_met), step)

                if prev_win_rate is not None:
                    writer.add_scalar("WarmupGate/Previous win rate", prev_win_rate, step)
                    writer.add_scalar("WarmupGate/Delta win rate", delta_win_rate, step)
                if prev_entropy is not None:
                    writer.add_scalar("WarmupGate/Previous entropy", prev_entropy, step)
                    writer.add_scalar("WarmupGate/Delta entropy", delta_entropy, step)
                if prev_snapshot_count is not None:
                    writer.add_scalar("WarmupGate/Previous snapshot count", prev_snapshot_count, step)
                    writer.add_scalar("WarmupGate/Delta snapshot count", delta_snapshot_count, step)
                if prev_plateau_passes is not None:
                    writer.add_scalar("WarmupGate/Previous plateau passes", prev_plateau_passes, step)
                    writer.add_scalar("WarmupGate/Delta plateau passes", delta_plateau_passes, step)

            if warmup_gate_writer is not None:
                warmup_gate_writer.writerow((
                    step,
                    win_rate,
                    float(entropy),
                    snapshot_count,
                    warmup_plateau_passes,
                    int(criteria_met),
                    prev_step,
                    prev_win_rate,
                    prev_entropy,
                    prev_snapshot_count,
                    prev_plateau_passes,
                    delta_win_rate,
                    delta_entropy,
                    delta_snapshot_count,
                    delta_plateau_passes,
                ))
                warmup_gate_file.flush()

            previous_warmup_eval = (step, win_rate, float(entropy), snapshot_count, warmup_plateau_passes)

            if warmup_plateau_passes >= args.warmup_stop.patience_checks:
                LOGGER.info(
                    "Warmup stop criteria satisfied at step %s (win_rate=%.3f, entropy=%.3f, snapshots=%s)",
                    step,
                    win_rate,
                    entropy,
                    snapshot_count,
                )
                return True

            return False

        def step_callback(step: int, current_agent: FootsiesAgentBase) -> bool:
            periodic_snapshot_callback(step, current_agent)
            return warmup_stop_callback(step, current_agent)

        train_kwargs = {
            "n_episodes": args.episodes,
            "n_timesteps": args.time_steps,
            "update_interval_steps": args.update_interval_steps,
            "penalize_truncation": args.penalize_truncation,
            "intrinsic_reward_scheme": intrinsic_reward_scheme,
            "progress_bar_kwargs": args.progress_bar_kwargs,
            "skip_freeze": args.skip_freeze,
            "initial_seed": args.seed,
            "step_finished_callback": step_callback,
        }

        if args.misc.hogwild:
            if args.episodes is None:
                raise NotImplementedError("indefinite training using Hogwild! is not supported (KeyboardInterrupt signal not handled by the main process), please set a fixed number of episodes for each worker to perform")
            if not isinstance(agent, FootsiesAgentTorch):
                raise ValueError("Hogwild! is only supported for PyTorch-based agents")
            
            # Close the dummy environment above, which was useful for setting up the agent.
            # However, each worker will have its own instance of the environment.
            env.close()

            # Define a wrapper on create_env, which instantiates a Gymnasium environment with the provided kwargs
            def create_env_with_args(env_args: EnvArgs, **kwargs):
                # I'm likely being paranoid with multiprocessing... just making sure *nothing* is shared
                env_args = deepcopy(env_args)

                # Indicate whether there are conflicting arguments before updating
                conflicting_kwargs = env_args.kwargs.keys() & kwargs.keys()
                if conflicting_kwargs:
                    LOGGER.warning(f"Will overwrite environment kwargs: {conflicting_kwargs}")
                
                env_args.kwargs.update(kwargs)

                return create_env(env_args)

            hogwild(
                agent,
                partial(create_env_with_args, env_args=args.env),
                train,
                n_workers=args.misc.hogwild_n_workers,
                cpus_to_use=args.misc.hogwild_cpus,
                is_footsies=args.env.is_footsies,
                logging_wrapper=agent_logging_wrapper,
                **train_kwargs,
            )
        
        else:
            try:
                agent = agent_logging_wrapper(agent)
                train(agent, env, **train_kwargs)

            except KeyboardInterrupt:
                LOGGER.info("Training manually interrupted (KeyboardInterrupt)")

            except FootsiesGameClosedError as e:
                LOGGER.warning("Quitting training since game closed: '%s'", e)
                if args.raise_game_closed:
                    raise e

            except Exception as e:
                LOGGER.exception("Training stopped due to %s: '%s', ignoring and quitting training", type(e).__name__, e)
            
            finally:
                close_resources(env, agent)
                if warmup_gate_file is not None:
                    warmup_gate_file.close()
                if reset_log_file is not None:
                    reset_log_file.close()
                
    if args.misc.save:
        save_agent(agent, args.agent.name, folder=args.misc.model_folder)
        save_agent_parameters(args.agent.kwargs, args.agent.name, folder=args.misc.model_folder)
        save_agent_training_args(asdict(args), args.agent.name, folder=args.misc.model_folder)


if __name__ == "__main__":
    args = parse_args()
    main(args)
