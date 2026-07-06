import logging
import tyro
from dataclasses import dataclass, field
from intrinsic.base import IntrinsicRewardScheme
from intrinsic.counts import CountBasedScheme
from intrinsic.icm import ICMScheme
from intrinsic.rnd import RNDScheme
from typing import Literal, Dict, Annotated
from torch import nn


@dataclass
class MainArgs:
    agent: "AgentArgs"
    """Agent arguments"""
    misc: "MiscArgs" = field(default_factory=lambda: MiscArgs())
    """Miscellaneous arguments"""
    env: "EnvArgs" = field(default_factory=lambda: EnvArgs())
    """Environment arguments"""
    warmup_stop: "WarmupStopArgs" = field(default_factory=lambda: WarmupStopArgs())
    """Automatic warmup stopping criteria"""
    stochastic_reset: "StochasticResetArgs" = field(default_factory=lambda: StochasticResetArgs())
    """Periodic checkpoint-pool stochastic reset policy"""

    episodes: int | None = None
    """Number of episodes. Doesn't work if an SB3 agent is used"""
    time_steps: int | None = None
    """Number of time steps"""
    update_interval_steps: int = 1
    """How many environment steps to collect before applying policy updates"""
    penalize_truncation: float | None = None
    """How much to penalize the agent in case the environment is truncated, useful when a time limit is defined for instance. No penalization by default"""
    intrinsic_reward_scheme_: Literal["count", "icm", "rnd", None] = None
    """The type of intrinsic reward to use (string specification)"""
    skip_freeze: bool = True
    """Skip any environment freeze in which an environment transition has equal observations. This is useful for handling hitstop in FOOTSIES"""
    seed: int | None = None
    """Random seed for both the agent and the environment. For the environment, it's only set on the first `reset()` call"""
    threads: int | None = None
    """Number of threads for PyTorch to use. If `None`, won't attempt to set any number of threads (the default)"""
    against_self: bool = False
    """Whether to have the agent play against itself (for debugging)."""
    raise_game_closed: bool = False
    """Whether to raise an exception when the game has closed. Note that this will skip saving the agent to disk."""
    progress_bar_kwargs: tyro.conf.UseAppendAction[Dict[str, int | float | bool | str]] = field(default_factory=dict)
    """Keyword arguments to pass to the `tqdm` progress bar during training"""

    post_process_init: tyro.conf.Suppress[bool] = True
    """If this is `False`, do not perform `__post_init__` initializations, which are mainly useful when passing arguments throught the CLI. If `False`, there may be a risk of ill-set arguments"""

    def __post_init__(self):
        if not self.post_process_init:
            return
        
        if self.agent.is_sb3 and self.episodes is not None:
            raise ValueError("specifying a number of episodes for SB3 algorithms is not supported")
        
        if self.env.is_footsies:
            if "game_path" not in self.env.kwargs:
                raise ValueError(
                    "the path to the FOOTSIES executable should be specified when using the FOOTSIES environment, through the environment keyword argument ('game_path')"
                )
        
        if self.skip_freeze and not self.env.torch:
            raise ValueError("skipping environment freezes is not supported on observations that aren't PyTorch tensors")
    
    @property
    def intrinsic_reward_scheme(self) -> type[IntrinsicRewardScheme] | None:
        """The type of intrinsic reward to use"""
        if self.intrinsic_reward_scheme_ == "count":
            return CountBasedScheme
        elif self.intrinsic_reward_scheme_ == "icm":
            return ICMScheme
        elif self.intrinsic_reward_scheme_ == "rnd":
            return RNDScheme

        return None

    @property
    def log_folder(self) -> str:
        """The directory to which all Tensorboard logs are to be saved"""
        return f"{self.misc.log_base_folder}/{self.agent.name}"


@dataclass
class MiscArgs:
    save: bool = True
    """Whether the agent is saved to disk after training"""
    load: bool = True
    """Whether the agent is loaded from disk before training"""
    model_folder: str = "saved"
    """Root folder for loading/saving agent checkpoints"""
    snapshot_publish_interval_steps: int = 0
    """If > 0, publish intermediate snapshots every N training steps"""
    
    log_tensorboard: bool = True
    """Whether the agent is logged (Tensorboard logs)"""
    log_base_folder: str = "runs"
    """The root directory in which all Tensorboard logs are to be saved. Not meant to be used directly"""
    log_file: bool = True
    """Whether to write standard logs to a file"""
    log_frequency: int = 2000
    """Number of time steps between each Tensorboard log"""
    win_rate_over_last_games: int = 100
    """Number of completed episodes used to compute rolling win rate"""
    log_test_states_number: int = 5000
    """Number of test states to use when evaluating some metrics for Tensorboard logging"""
    log_step_start: int = 0
    """Value at which the logging time step will start, useful for appending to existing Tensorboard logs"""
    log_episode_start: int = 0
    """Value at which the logging episode will start, useful for appending to existing Tensorboard logs"""
    log_file_level_: Annotated[Literal["critical", "error", "warning", "info", "debug"], tyro.conf.arg(name="log_file_level")] = "debug"
    """The log level of the logs created in the log file. Recommended to be either `debug` or `info`"""
    log_stdout_level_: Annotated[Literal["critical", "error", "warning", "info", "debug"], tyro.conf.arg(name="log_stdout_level")] = "info"
    """The log level of the logs printed to the standard output. Recommended to be `info`"""

    hogwild: bool = False
    """Whether to use the Hogwild! asynchronous training algorithm. Only available for FOOTSIES agents based on PyTorch (for sharing of model parameters)"""
    hogwild_cpus: int | None = None
    """Maximum number of CPUs to use for Hogwild! training. If `None`, will use all available"""
    hogwild_n_workers: int = 6
    """Number of parallel workers to use for Hogwild! training"""

    @property
    def log_file_level(self) -> int:
        """The log level of the logs created in the log file"""
        return getattr(logging, self.log_file_level_.upper())

    @property
    def log_stdout_level(self) -> int:
        """The log level of the logs printed to the standard output"""
        return getattr(logging, self.log_stdout_level_.upper())


@dataclass
class AgentArgs:
    model: tyro.conf.Positional[str]
    """Name of the agent initializer/class to use, either from the 'models' folder or from Stable-Baselines3"""
    kwargs: tyro.conf.UseAppendAction[Dict[str, int | float | bool | str]] = field(default_factory=dict)
    """Keyword arguments to pass to the agent initializer/constructor"""
    name_: Annotated[str | None, tyro.conf.arg(name="name")] = None
    """The name of the agent, for saving, loading and logging. If `None`, will use `model` as the name"""
    is_sb3: tyro.conf.Suppress[bool] = False
    """Whether the agent is a Stable-Baselines3 agent"""

    post_process_init: tyro.conf.Suppress[bool] = True
    """If this is `False`, do not perform `__post_init__` initializations, which are mainly useful when passing arguments throught the CLI. If `False`, there may be a risk of ill-set arguments"""

    def __post_init__(self):
        if not self.post_process_init:
            return
        
        self._name = self.name_ if self.name_ is not None else self.model
        self.is_sb3 = "sb3." == self.model[:4]
        if self.is_sb3:
            self.model = self.model[4:]

    @property
    def name(self) -> str:
        """The name of the agent, for saving, loading and logging"""
        return self._name


@dataclass
class EnvArgs:
    diayn: "DIAYNArgs" = field(default_factory=lambda: DIAYNArgs())
    """Arguments for the DIAYN wrapper"""
    self_play: "SelfPlayArgs" = field(default_factory=lambda: SelfPlayArgs())
    """Arguments for self-play"""
    curriculum: "CurriculumArgs" = field(default_factory=lambda: CurriculumArgs())
    """Arguments for curriculum learning"""
    shared_pool: "SharedPoolArgs" = field(default_factory=lambda: SharedPoolArgs())
    """Arguments for shared-pool opponent sampling"""
    meta_counter: "MetaCounterArgs" = field(default_factory=lambda: MetaCounterArgs())
    """Arguments for adaptive meta-counter opponent manager"""

    name: str = "FOOTSIES"
    """Gymnasium environment to use. The special value 'FOOTSIES' instantiates the FOOTSIES environment"""
    kwargs: tyro.conf.UseAppendAction[Dict[str, int | float | bool | str]] = field(default_factory=dict)
    """Keyword arguments to pass to the environment contructor"""
    wrapper_time_limit: int = 99 * 60 # NOTE: not actually sure if it's 60, for FOOTSIES it may be 50
    """Add a time limit wrapper to the environment, with the time limit being enforced after the given number of time steps. Defaults to a number equivalent to 99 seconds in FOOTSIES"""
    
    footsies_wrapper_norm: bool = True
    """Use the Normalized wrapper for FOOTSIES"""
    footsies_wrapper_norm_guard: bool = True
    """For the Normalized wrapper, whether to normalize the guard variable"""
    footsies_wrapper_acd: bool = False
    """Use the Action Combinations Discretized wrapper for FOOTSIES"""
    footsies_wrapper_simple: "FootsiesSimpleActionsArgs" = field(default_factory=lambda: FootsiesSimpleActionsArgs())
    """Arguments for the Simple Actions wrapper for FOOTSIES"""
    footsies_wrapper_fs: bool = False
    """Use the Frame Skipped wrapper for FOOTSIES"""
    footsies_wrapper_adv: bool = False
    """Use the Encourage Advance wrapper for FOOTSIES"""
    footsies_wrapper_phasic: bool = False
    """Use the Phasic Move Progress wrapper for FOOTSIES"""
    aggressive_reward: "AggressiveRewardArgs" = field(default_factory=lambda: AggressiveRewardArgs())
    """Arguments for aggressive reward shaping"""
    defensive_reward: "DefensiveRewardArgs" = field(default_factory=lambda: DefensiveRewardArgs())
    """Arguments for defensive reward shaping"""
    footsies_wrapper_history: Dict[str, int | float | bool | str] | None = None
    """Use the Simple History wrapper for FOOTSIES, if not `None`. This specifies the arguments that should be passed to the wrapper (`p{1,2}`, `p{1,2}_n` and `p{1,2}_distinct`)"""
    torch: bool = True
    """Whether to transform environment observations to torch tensors"""

    def __post_init__(self):
        enabled_opponent_managers = sum((
            self.self_play.enabled,
            self.curriculum.enabled,
            self.shared_pool.enabled,
            self.meta_counter.enabled,
        ))
        if enabled_opponent_managers > 1:
            raise ValueError("only one opponent-manager mode can be enabled at a time: self-play, curriculum, shared-pool, or meta-counter")

        if self.aggressive_reward.enabled and self.defensive_reward.enabled:
            raise ValueError("aggressive_reward and defensive_reward cannot be enabled simultaneously")

    @property
    def is_footsies(self) -> bool:
        """Whether the environment is FOOTSIES"""
        return self.name == "FOOTSIES"


@dataclass
class FootsiesSimpleActionsArgs:
    enabled: bool = True
    """Whether to use the Simple Actions wrapper"""
    allow_agent_special_moves: bool = True
    """Whether to allow the agent to utilize special moves"""
    assumed_agent_action_on_nonactionable: Literal["last", "none", "stand"] = "last"
    """Which action to assume of the agent when they cannot act"""
    assumed_opponent_action_on_nonactionable: Literal["last", "none", "stand"] = "last"
    """Which action to assume of the opponent when they cannot act"""


@dataclass
class AggressiveRewardArgs:
    enabled: bool = False
    """Enable aggressive reward shaping wrapper"""
    activation_mode: Literal["always", "style_aggressive"] = "style_aggressive"
    """How shaping is activated: always, or only when opponent style is aggressive"""
    target_style: str = "aggressive"
    """Opponent style string that activates shaping when activation mode is style-based"""

    reward_distance_closed: float = 0.01
    """Reward for closing distance toward opponent"""
    reward_block: float = 0.015
    """Reward for successful block action"""
    reward_pressure: float = 0.012
    """Reward for pushing opponent back (pressure)"""
    reward_hit: float = 0.025
    """Reward for landing hit on opponent"""
    reward_position_advantage: float = 0.005
    """Small reward for maintaining close range advantage"""
    penalty_corner: float = -0.02
    """Severe penalty for being cornered"""
    penalty_excessive_distance: float = -0.008
    """Penalty for backing away when not in corner"""
    corner_threshold_ratio: float = 0.6
    """Fraction of round-start distance used to define own-corner threshold"""
    guard_delta_threshold: float = 1e-6
    """Minimum opponent guard decrease to register contact"""
    block_move_index: int = 6
    """Move index for block action"""
    min_reward_distance: float = 0.5
    """Minimum distance to reward closing toward"""


@dataclass
class DefensiveRewardArgs:
    enabled: bool = False
    """Enable defensive reward shaping wrapper"""
    activation_mode: Literal["always", "style_aggressive"] = "always"
    """How shaping is activated: always, or only when opponent style is aggressive"""
    target_style: str = "aggressive"
    """Opponent style string that marks aggressive opponents"""

    reward_health_advantage: float = 0.01
    """Per-step reward scaled by current guard advantage (p1_guard - p2_guard)"""
    reward_whiff_punish: float = 0.03
    """Reward for landing a hit while the opponent is in recovery"""
    reward_block_punish: float = 0.025
    """Reward for landing a hit shortly after successfully blocking"""
    reward_tight_play: float = 0.004
    """Per-step reward for maintaining tight spacing"""
    reward_survival_vs_aggressive: float = 0.001
    """Per-step reward for extending rounds while not behind against aggressive opponents"""
    reward_accuracy_episode: float = 0.06
    """Episode-end reward scale when hit accuracy is above target"""
    penalty_low_accuracy_episode: float = -0.04
    """Episode-end penalty scale when hit accuracy is below target"""
    penalty_wild_swing: float = -0.008
    """Penalty for low-discipline attack attempts that miss"""

    guard_delta_threshold: float = 1e-6
    """Minimum guard decrease to register contact"""
    tight_distance_ratio: float = 0.72
    """Fraction of round-start distance used to define tight defensive spacing"""
    punish_window_steps: int = 40
    """How long (in steps) a post-block punish window remains open"""
    min_attempts_for_accuracy: int = 6
    """Minimum number of attacks in an episode before accuracy reward is applied"""
    accuracy_target: float = 0.55
    """Target hit accuracy used for episode-end bonus/penalty"""


@dataclass
class DIAYNArgs:
    enabled: bool = False
    """Use the DIAYN wrapper, which replaces the environment's reward with the pseudo-reward from DIAYN, fostering the creation of a diverse set of task-agnostic skills"""
    skill_dim: int = 5
    """The dimensionality of the skill vectors for DIAYN, roughly equivalent to the desired number of skills to learn"""
    include_baseline: bool = True
    """Whether to include the baseline in the pseudo-reward of DIAYN. Excluding it encourages haste rather than staying alive"""
    discriminator_learning_rate: float = 1e-3
    """The learning rate for the discriminator network in DIAYN"""
    discriminator_hidden_layer_sizes: list[int] = field(default_factory=lambda: [32])
    """Hidden layer sizes for the discriminator network in DIAYN"""
    discriminator_hidden_layer_activation_: str = "ReLU"
    """Hidden layer activation for the discriminator network in DIAYN (string specification)"""

    @property
    def discriminator_hidden_layer_activation(self) -> type[nn.Module]:
        """Hidden layer activation for the discriminator network in DIAYN"""
        return getattr(nn, self.discriminator_hidden_layer_activation_)


@dataclass
class SelfPlayArgs:
    enabled: bool = False
    """Whether to use self-play during training on FOOTSIES. It's recommended to use the time limit wrapper"""
    max_opponents: int = 10
    """Maximum number of opponents to hold at once in the opponent pool. Doesn't count the in-game bot"""
    snapshot_interval: int = 2000
    """The interval between snapshots of the current policy for the opponent pool, in number of episodes"""
    switch_interval: int = 100
    """The interval between opponent switched, in number of episodes"""
    mix_bot: int = 1
    """How many opponents will the in-game opponent count as, when sampling from the opponent pool. In-game bot won't be sampled if 0"""
    add_curriculum_opps: bool = False
    """Add all opponents that are used for curriculum learning into the self-play's opponent pool"""
    evaluate_every: int | None = None
    """The interval in episodes with which to evaluate the agent against *all* past opponents. If `None`, no evaluation is performed"""


@dataclass
class CurriculumArgs:
    enabled: bool = False
    """Perform curriculum learning on FOOTSIES with pre-made rule-based opponents"""
    win_rate_threshold: float = 0.7
    """The threshold beyond which it is considered that the agent has surpassed the current opponent"""
    win_rate_over_episodes: int = 100
    """The number of episodes to consider when calculating the win rate"""
    episode_threshold: int | None = None
    """The maximum number of episodes allowed for the agent to beat the current curriculum opponent before passing on to the next"""


@dataclass
class SharedPoolArgs:
    enabled: bool = False
    """Enable shared-pool opponent sampling from previously saved snapshots"""
    footsies_project_root: str | None = "C:/Users/Tendai/Footsies-RL-Agent"
    """Local Footsies-RL-Agent root. If provided, footsies_gym will be imported from source."""
    snapshot_roots: Dict[str, int | float | bool | str] = field(default_factory=lambda: {
        "aggressive": "meta_agent/checkpoints/aggressive",
        "defensive": "meta_agent/checkpoints/defensive",
    })
    """Mapping style -> snapshot root folder to scan for saved checkpoints"""
    learner_style: str | None = None
    """Optional learner style tag (aggressive/defensive) used for curriculum-aware opponent sampling"""
    default_model: str | None = None
    """Fallback model initializer name if snapshot metadata doesn't include one"""
    recent_k_per_style: int = 5
    """How many latest checkpoints per style are considered recent"""
    recent_prob_start: float = 0.8
    """Initial probability mass assigned to recent checkpoints"""
    recent_prob_end: float = 0.1
    """Final probability mass assigned to recent checkpoints"""
    matchup_prob_start: float = 0.75
    """Initial probability of sampling counter-style opponents when learner_style is known"""
    matchup_prob_end: float = 0.55
    """Final probability of sampling counter-style opponents when learner_style is known"""
    matchup_shift_max: float = 0.2
    """Maximum adaptive offset applied to matchup probability based on episode outcomes"""
    matchup_shift_step: float = 0.03
    """Step size for adaptive matchup probability offset updates"""
    switch_interval_episodes: int = 5
    """How many episodes to keep the sampled opponent before switching"""
    anneal_steps: int = 1_000_000
    """Global-step horizon for linear probability annealing"""
    initial_global_step: int = 0
    """Initial global step used for shared-pool annealing"""
    seed: int | None = None
    """Optional RNG seed for deterministic opponent sampling"""
    require_snapshots: bool = True
    """Whether to error if no compatible snapshots are discovered"""


@dataclass
class MetaCounterArgs:
    enabled: bool = False
    """Enable adaptive in-match style countering opponent manager"""
    aggressive_checkpoint: str | None = None
    """Optional direct path to aggressive checkpoint folder; if None latest from aggressive_root is used"""
    defensive_checkpoint: str | None = None
    """Optional direct path to defensive checkpoint folder; if None latest from defensive_root is used"""
    aggressive_root: str = "meta_agent/checkpoints/aggressive"
    """Root folder used to discover latest aggressive checkpoint"""
    defensive_root: str = "meta_agent/checkpoints/defensive"
    """Root folder used to discover latest defensive checkpoint"""
    default_model: str = "to"
    """Model initializer name used when loading checkpoints"""
    switch_cooldown_steps: int = 180
    """Minimum steps between style switches"""
    switch_up_threshold: float = 0.58
    """Aggression-score threshold to switch into defensive counter mode"""
    switch_down_threshold: float = 0.42
    """Aggression-score threshold to switch into aggressive counter mode"""
    ema_decay: float = 0.92
    """EMA decay for online aggression score"""
    guard_delta_threshold: float = 1e-6
    """Minimum guard change considered meaningful in the classifier"""


@dataclass
class WarmupStopArgs:
    enabled: bool = False
    """Enable automatic stopping once warmup metrics plateau"""
    min_steps: int = 250_000
    """Minimum number of environment steps before warmup can stop"""
    max_steps: int = 600_000
    """Hard stop for warmup, regardless of metric plateau"""
    win_rate_threshold: float = 0.75
    """Minimum rolling win rate required before warmup can stop"""
    win_rate_plateau_delta: float = 0.02
    """Maximum spread in recent win-rate windows considered a plateau"""
    entropy_plateau_delta: float = 0.02
    """Maximum spread in recent entropy windows considered a plateau"""
    entropy_floor: float = 0.15
    """Minimum acceptable normalized policy entropy at warmup exit"""
    history_windows: int = 25
    """How many logged metric windows are used to detect plateau"""
    patience_checks: int = 3
    """How many consecutive plateau checks must pass before stopping"""
    snapshot_count_min: int = 20
    """Minimum number of published snapshots required before warmup can stop"""


@dataclass
class StochasticResetArgs:
    enabled: bool = False
    """Enable conditional stochastic resets from checkpoint pools"""
    recent_pool_size: int = 5
    """Number of latest checkpoints kept in the recency-weighted pool"""
    elite_pool_size: int = 3
    """Number of best checkpoints kept in the elite pool"""
    eval_interval_snapshots: int = 10
    """How many published checkpoints between collapse checks"""
    collapse_margin: float = 0.08
    """Reset when current eval win rate is below best elite by more than this margin"""
    recent_prob_start: float = 0.8
    """Initial probability of sampling resets from the recent pool"""
    recent_prob_floor: float = 0.5
    """Lower bound on recent-pool reset sampling probability"""
    recent_prob_decay_per_reset: float = 0.006
    """Linear decay on recent-pool sampling probability per actual reset"""
    severe_gap_threshold: float = 0.12
    """If collapse gap exceeds this, cap recent-pool probability to favor elite recovery"""
    severe_recent_prob_cap: float = 0.25
    """Upper bound on recent-pool probability during severe collapses"""
    consecutive_collapse_trigger: int = 2
    """Number of consecutive collapse checks before extra elite bias is applied"""
    consecutive_recent_prob_cap: float = 0.4
    """Upper bound on recent-pool probability after repeated collapses"""
    exclude_current_from_recent: bool = True
    """Avoid selecting the just-saved checkpoint as a reset target"""
    min_eval_checks_before_reset: int = 3
    """Minimum number of reset evaluations before reflex resets are allowed"""
    normalized_drawdown_trigger: float = 0.15
    """Trigger resets when normalized drawdown from the session best reaches this threshold"""
    severe_drawdown_trigger: float = 0.30
    """Treat collapses as severe when normalized drawdown reaches this threshold"""
    local_drop_trigger: float = 0.06
    """Trigger resets when win rate drops by at least this amount since the previous evaluation"""
    severe_local_drop_trigger: float = 0.12
    """Treat collapses as severe when local win-rate drop reaches this threshold"""
    instability_history_checks: int = 3
    """How many recent reset evaluations to use when estimating instability"""
    instability_threshold: float = 0.07
    """Volatility threshold above which performance is considered unstable"""
    severe_instability_multiplier: float = 2.0
    """Instability becomes severe when it exceeds this multiple of the base instability threshold"""
    curriculum_grace_episodes: int = 25
    """Number of episodes to wait after a curriculum opponent switch before permitting resets"""
    tier2_trigger_count: int = 2
    """Upgrade to tier 2 when at least this many independent triggers fire"""
    tier3_severe_trigger_count: int = 2
    """Upgrade to tier 3 when at least this many severe triggers fire"""


@dataclass
class ExperimentArgs:
    agent: "AgentArgs"
    """Agent arguments"""
    env: "EnvArgs"
    """Environment arguments"""
    time_steps: int = int(1e5)
    """Number of time steps"""
    study_name: str | None = None
    """Name of the study (should be the same among processes on the same study). If `None`, will use the agent's name as the study name and save it in the `tuning` scripts folder"""
    maximize: bool = True
    """Whether to maximize or minimize the objective value"""
    n_trials: int | None = None
    """The number of trials to attempt. If `None`, will run indefinitely (may send SIGTERM to finish the study)"""
    time_steps_before_eval: int = 50000
    """The number of time steps to train on before evaluating the current model"""
    curriculum_objective: bool = True
    """If using the curriculum, whether to use the objective function designed specifically for it, instead of any custom one"""
    pruning: bool = True
    """Whether to enable pruning of unpromising trials (early-stopping)."""


def parse_args() -> MainArgs:
    return tyro.cli(MainArgs)


def parse_args_experiment() -> ExperimentArgs:
    return tyro.cli(ExperimentArgs)
