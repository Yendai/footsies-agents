import logging
from collections import deque
from typing import Any, Literal, SupportsFloat, cast
from gymnasium import Env, ObservationWrapper, Wrapper, spaces
from agents.action import ActionMap
from footsies_gym.moves import FootsiesMove
from footsies_gym.envs.footsies import FootsiesEnv
from torch.utils.tensorboard import SummaryWriter # type: ignore
from footsies_gym.wrappers.normalization import FootsiesNormalized
from opponents.base import OpponentManager
from opponents.curriculum import CurriculumOpponent


class AppendSimpleHistoryWrapper(Wrapper):
    """Observation wrapper for appending the action history of one of the players. Must be put after `FootsiesNormalized`."""
    def __init__(self, env, p1: bool, n: int, distinct: bool):
        super().__init__(env)

        e = env
        has_normalized = False
        while e != e.unwrapped:
            if isinstance(e, FootsiesNormalized):
                has_normalized = True
                break
            e = e.env
        
        if not has_normalized:
            raise ValueError("AppendSimpleHistoryWrapper must be put after FootsiesNormalized")

        self.observation_space: spaces.Dict = env.observation_space
        self.observation_space.spaces[f"p{1 if p1 else 2}_history"] = spaces.MultiDiscrete([ActionMap.n_simple()] * n)

        self.p1 = p1
        self.distinct = distinct
        # Fill history with no-ops
        self.history = deque([0] * n, maxlen=n)
        self.history_len = n

        self.prev_obs = None
    
    def observation(self, obs: dict) -> dict:
        obs = obs.copy()
        
        # Determine which action the player performed into `obs`
        if self.prev_obs is not None:
            action = ActionMap.simple_from_transition(
                previous_player_move_index=self.prev_obs["move"][0 if self.p1 else 1],
                previous_opponent_move_index=self.prev_obs["move"][1 if self.p1 else 0],
                previous_player_move_frame=self.prev_obs["move_frame"][0 if self.p1 else 1],
                previous_opponent_move_frame=self.prev_obs["move_frame"][1 if self.p1 else 0],
                player_move_index=obs["move"][0 if self.p1 else 1],
            )

            if action is not None and (not self.distinct or (self.history[-1] != action)):
                self.history.append(action)

        self.prev_obs = obs

        # Append the history of actions so far to the observation
        obs[f"p{1 if self.p1 else 2}_history"] = list(self.history)

        return obs

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict]:
        self.history.clear()
        self.history.extend([0] * self.history_len)
        self.prev_obs = None

        obs, info = self.env.reset(seed=seed, options=options)
        obs = self.observation(obs)

        return obs, info

    def step(self, action) -> tuple[Any, SupportsFloat, bool, bool, dict]:
        next_obs, reward, terminated, truncated, info = self.env.step(action)

        next_obs = self.observation(next_obs)

        return next_obs, reward, terminated, truncated, info
    

class FootsiesEncourageAdvance(Wrapper):
    """Wrapper for providing a reward for advancing towards the opponent based on the distance between players."""

    LOGGER = logging.getLogger("main.wrapper.footsies-advance")
    
    def __init__(self, env,
        distance_cap: float = 4.0,
        advance_reward: float = 0.02,
        log_dir: str | None = None,
    ):
        """
        Wrapper for providing a reward for advancing towards the opponent based on the distance between players.
        
        Parameters
        ----------
        - `distance_cap`: the maximum distance beyond which 0 reward will be given. The default corresponds to round start position
        - `advance_reward`: the maximum reward for advancing towards the opponent, which will decrease towards 0 the greater the distance is between the players
        - `log_dir`: the directory where to save the Tensorboard logs regarding how much extra reward was given on each episode
        """
        super().__init__(env)

        self.footsies_env: FootsiesEnv = env.unwrapped

        self.distance_cap = distance_cap
        self.advance_reward = advance_reward

        # For logging
        self._summary_writer = SummaryWriter(log_dir=log_dir) if log_dir is not None else None
        self._episode_extra_reward = 0.0
        self._episodes = 0

    def step(self, action: tuple[bool, bool, bool]) -> tuple[dict, float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)

        obs_original = self.footsies_env.most_recent_observation

        distance_between_players = min(obs_original["position"][1] - obs_original["position"][0], self.distance_cap)

        # Reward agent for advancing forward, and close to the opponent
        p1_move = ActionMap.move_from_move_index(obs_original["move"][0])
        if p1_move == FootsiesMove.FORWARD:
            extra = self.advance_reward * (self.distance_cap - distance_between_players) / self.distance_cap
            self._episode_extra_reward += extra
            reward += extra

        # Logging
        if terminated or truncated:
            if self._summary_writer is not None:
                try:
                    self._summary_writer.add_scalar(
                        "Performance/Reward from advancing",
                        self._episode_extra_reward,
                        self._episodes,
                    )
                except (OSError, PermissionError, RuntimeError, ValueError) as exc:
                    self.LOGGER.warning("Disabling advance wrapper TensorBoard writer due to logging error: %s", exc)
                    try:
                        self._summary_writer.close()
                    except Exception:
                        pass
                    self._summary_writer = None

            self._episode_extra_reward = 0.0
            self._episodes += 1

        return obs, reward, terminated, truncated, info


class AggressiveRewardShapingWrapper(Wrapper):
    """
    Reward shaping for aggressive rushdown style:
    - Walks into confrontation (reward for closing distance)
    - Not afraid to block hits (reward for blocks)
    - Puts on pressure (reward for pushing opponent back)
    - Always wants to land the next strike (reward for successful hits)
    - Patient when ahead (no penalty for waiting with positioning advantage)
    """

    LOGGER = logging.getLogger("main.wrapper.aggressive-reward")

    def __init__(
        self,
        env,
        activation_mode: Literal["always", "style_aggressive"] = "style_aggressive",
        target_style: str = "aggressive",
        reward_distance_closed: float = 0.01,        # Reward for closing distance toward opponent
        reward_block: float = 0.015,                  # Reward for successful block
        reward_pressure: float = 0.012,               # Reward for pushing opponent back
        reward_hit: float = 0.025,                    # Reward for landing hit on opponent
        reward_position_advantage: float = 0.005,    # Small reward for maintaining close range advantage
        penalty_corner: float = -0.02,                # Penalty for being cornered (severe)
        penalty_excessive_distance: float = -0.008,  # Penalty for backing away when not needed
        corner_threshold_ratio: float = 0.6,        # Threshold for corner detection
        guard_delta_threshold: float = 1e-6,        # Guard change threshold for hit detection
        block_move_index: int = 6,                   # Move index for block
        min_reward_distance: float = 0.5,            # Minimum distance to reward closing toward
        log_dir: str | None = None,
    ):
        super().__init__(env)

        if activation_mode not in ("always", "style_aggressive"):
            raise ValueError("activation_mode should be either 'always' or 'style_aggressive'")

        self.activation_mode = activation_mode
        self.target_style = target_style.lower()

        self.reward_distance_closed = reward_distance_closed
        self.reward_block = reward_block
        self.reward_pressure = reward_pressure
        self.reward_hit = reward_hit
        self.reward_position_advantage = reward_position_advantage
        self.penalty_corner = penalty_corner
        self.penalty_excessive_distance = penalty_excessive_distance
        self.corner_threshold_ratio = max(0.0, corner_threshold_ratio)
        self.guard_delta_threshold = max(0.0, guard_delta_threshold)
        self.block_move_index = block_move_index
        self.min_reward_distance = max(0.0, min_reward_distance)

        self._summary_writer = SummaryWriter(log_dir=log_dir) if log_dir is not None else None
        self._episodes = 0

        self._start_p1_pos = 0.0
        self._start_p2_pos = 0.0
        self._start_distance = 0.0
        self._baseline_initialized = False
        self._prev_distance = 0.0

        self._previous_opponent_guard = None
        self._previous_player_move = None

        self._episode_reward_distance_closed = 0.0
        self._episode_reward_block = 0.0
        self._episode_reward_pressure = 0.0
        self._episode_reward_hit = 0.0
        self._episode_reward_position = 0.0
        self._episode_penalty_corner = 0.0
        self._episode_penalty_excessive_distance = 0.0

    def _style_matches(self, info: dict[str, Any]) -> bool:
        if self.activation_mode == "always":
            return True
        style_raw = info.get("opponent_style")
        return isinstance(style_raw, str) and style_raw.lower() == self.target_style

    def _capture_round_baseline(self, info: dict[str, Any]):
        position = info.get("position")
        if position is None or len(position) < 2:
            return
        p1_pos = float(position[0])
        p2_pos = float(position[1])
        self._start_p1_pos = p1_pos
        self._start_p2_pos = p2_pos
        self._start_distance = max(1e-6, p2_pos - p1_pos)
        self._prev_distance = self._start_distance
        self._baseline_initialized = True

    def _opponent_guard_from_info(self, info: dict[str, Any]) -> float | None:
        guard = info.get("guard")
        if guard is None or len(guard) < 2:
            return None
        return float(guard[1])

    def _player_move_from_info(self, info: dict[str, Any]) -> int | None:
        move = info.get("move")
        if move is None or len(move) < 2:
            return None
        return int(move[0])

    def _compute_rewards(self, info: dict[str, Any]) -> tuple[float, dict[str, float]]:
        """Compute reward components for aggressive behavior."""
        rewards_dict = {
            "distance_closed": 0.0,
            "block": 0.0,
            "pressure": 0.0,
            "hit": 0.0,
            "position_advantage": 0.0,
        }
        penalties_dict = {
            "corner": 0.0,
            "excessive_distance": 0.0,
        }
        
        if not self._baseline_initialized:
            return 0.0, {**rewards_dict, **penalties_dict}

        position = info.get("position")
        if position is None or len(position) < 2:
            return 0.0, {**rewards_dict, **penalties_dict}

        p1_pos = float(position[0])
        p2_pos = float(position[1])
        current_distance = max(0.0, p2_pos - p1_pos)

        total_reward = 0.0

        # REWARD: Closing distance toward opponent
        distance_closed = self._prev_distance - current_distance
        if distance_closed > 1e-4:  # Only reward if meaningfully closing
            closing_reward = self.reward_distance_closed * min(distance_closed / self._start_distance, 1.0)
            total_reward += closing_reward
            rewards_dict["distance_closed"] = closing_reward

        # REWARD: Pushing opponent back (pressure)
        opponent_pushed_back = max(0.0, self._start_p2_pos - p2_pos)
        if opponent_pushed_back > 1e-4:
            pressure_reward = self.reward_pressure * min(opponent_pushed_back / (self._start_distance * 0.3), 1.0)
            total_reward += pressure_reward
            rewards_dict["pressure"] = pressure_reward

        # PENALTY: Being cornered (severe)
        corner_line = self._start_p1_pos - self._start_distance * self.corner_threshold_ratio
        corner_depth = max(0.0, corner_line - p1_pos)
        if corner_depth > 1e-4:
            corner_penalty = self.penalty_corner * min(corner_depth / (self._start_distance * 0.3), 1.0)
            total_reward += corner_penalty
            penalties_dict["corner"] = corner_penalty

        # PENALTY: Excessive distance (backing away when not in corner)
        if corner_depth < 1e-4:  # Only apply if not cornered
            distance_over_start = max(0.0, current_distance - self._start_distance)
            if distance_over_start > 1e-4:
                excessive_distance_penalty = self.penalty_excessive_distance * min(distance_over_start / (self._start_distance * 0.5), 1.0)
                total_reward += excessive_distance_penalty
                penalties_dict["excessive_distance"] = excessive_distance_penalty

        # REWARD: Position advantage (close range, not cornered)
        if current_distance < (self._start_distance * 0.7) and corner_depth < 1e-4:
            position_reward = self.reward_position_advantage
            total_reward += position_reward
            rewards_dict["position_advantage"] = position_reward

        # REWARD: Successful block
        player_move = self._player_move_from_info(info)
        if player_move == self.block_move_index:
            block_reward = self.reward_block
            total_reward += block_reward
            rewards_dict["block"] = block_reward

        # REWARD: Landing hit (opponent guard decrease)
        opponent_guard = self._opponent_guard_from_info(info)
        if opponent_guard is not None and self._previous_opponent_guard is not None:
            guard_delta = self._previous_opponent_guard - opponent_guard
            if guard_delta > self.guard_delta_threshold:
                hit_reward = self.reward_hit
                total_reward += hit_reward
                rewards_dict["hit"] = hit_reward

        self._prev_distance = current_distance
        self._previous_opponent_guard = opponent_guard

        return total_reward, {**rewards_dict, **penalties_dict}

    def _reset_episode_state(self, info: dict[str, Any]):
        self._capture_round_baseline(info)
        self._previous_opponent_guard = self._opponent_guard_from_info(info)
        self._previous_player_move = self._player_move_from_info(info)
        self._episode_reward_distance_closed = 0.0
        self._episode_reward_block = 0.0
        self._episode_reward_pressure = 0.0
        self._episode_reward_hit = 0.0
        self._episode_reward_position = 0.0
        self._episode_penalty_corner = 0.0
        self._episode_penalty_excessive_distance = 0.0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._reset_episode_state(info)
        return obs, info

    def step(self, action) -> tuple[Any, SupportsFloat, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)

        if not self._baseline_initialized:
            self._capture_round_baseline(info)

        active = self._style_matches(info)
        if active:
            shaping_reward, components = self._compute_rewards(info)
            reward += shaping_reward

            # Track components
            self._episode_reward_distance_closed += components.get("distance_closed", 0.0)
            self._episode_reward_block += components.get("block", 0.0)
            self._episode_reward_pressure += components.get("pressure", 0.0)
            self._episode_reward_hit += components.get("hit", 0.0)
            self._episode_reward_position += components.get("position_advantage", 0.0)
            self._episode_penalty_corner += components.get("corner", 0.0)
            self._episode_penalty_excessive_distance += components.get("excessive_distance", 0.0)

        if terminated or truncated:
            if self._summary_writer is not None:
                try:
                    self._summary_writer.add_scalar("Aggressive/Reward distance closed", self._episode_reward_distance_closed, self._episodes)
                    self._summary_writer.add_scalar("Aggressive/Reward block", self._episode_reward_block, self._episodes)
                    self._summary_writer.add_scalar("Aggressive/Reward pressure", self._episode_reward_pressure, self._episodes)
                    self._summary_writer.add_scalar("Aggressive/Reward hit", self._episode_reward_hit, self._episodes)
                    self._summary_writer.add_scalar("Aggressive/Reward position advantage", self._episode_reward_position, self._episodes)
                    self._summary_writer.add_scalar("Aggressive/Penalty corner", self._episode_penalty_corner, self._episodes)
                    self._summary_writer.add_scalar("Aggressive/Penalty excessive distance", self._episode_penalty_excessive_distance, self._episodes)
                except (OSError, PermissionError, RuntimeError, ValueError) as exc:
                    self.LOGGER.warning("Disabling aggressive wrapper TensorBoard writer due to logging error: %s", exc)
                    try:
                        self._summary_writer.close()
                    except Exception:
                        pass
                    self._summary_writer = None

            self._episodes += 1

        return obs, reward, terminated, truncated, info


class DefensiveRewardShapingWrapper(Wrapper):
    """
    Reward shaping for defensive style:
    - Preserve and leverage guard (health) advantage
    - Whiff punish and block-punish opportunities
    - Play tight spacing rather than panic disengaging
    - Maintain high hit accuracy
    - Extend rounds against aggressive opponents when holding up
    """

    LOGGER = logging.getLogger("main.wrapper.defensive-reward")

    def __init__(
        self,
        env,
        activation_mode: Literal["always", "style_aggressive"] = "always",
        target_style: str = "aggressive",
        reward_health_advantage: float = 0.01,
        reward_whiff_punish: float = 0.03,
        reward_block_punish: float = 0.025,
        reward_tight_play: float = 0.004,
        reward_survival_vs_aggressive: float = 0.001,
        reward_accuracy_episode: float = 0.06,
        penalty_low_accuracy_episode: float = -0.04,
        penalty_wild_swing: float = -0.008,
        guard_delta_threshold: float = 1e-6,
        tight_distance_ratio: float = 0.72,
        punish_window_steps: int = 40,
        min_attempts_for_accuracy: int = 6,
        accuracy_target: float = 0.55,
        log_dir: str | None = None,
    ):
        super().__init__(env)

        if activation_mode not in ("always", "style_aggressive"):
            raise ValueError("activation_mode should be either 'always' or 'style_aggressive'")

        self.activation_mode = activation_mode
        self.target_style = target_style.lower()

        self.reward_health_advantage = reward_health_advantage
        self.reward_whiff_punish = reward_whiff_punish
        self.reward_block_punish = reward_block_punish
        self.reward_tight_play = reward_tight_play
        self.reward_survival_vs_aggressive = reward_survival_vs_aggressive
        self.reward_accuracy_episode = reward_accuracy_episode
        self.penalty_low_accuracy_episode = penalty_low_accuracy_episode
        self.penalty_wild_swing = penalty_wild_swing

        self.guard_delta_threshold = max(0.0, guard_delta_threshold)
        self.tight_distance_ratio = max(0.0, tight_distance_ratio)
        self.punish_window_steps = max(0, punish_window_steps)
        self.min_attempts_for_accuracy = max(1, min_attempts_for_accuracy)
        self.accuracy_target = max(0.0, min(1.0, accuracy_target))

        self._summary_writer = SummaryWriter(log_dir=log_dir) if log_dir is not None else None
        self._episodes = 0

        self._start_distance = 0.0
        self._baseline_initialized = False
        self._previous_player_guard: float | None = None
        self._previous_opponent_guard: float | None = None
        self._previous_player_move: FootsiesMove | None = None
        self._previous_player_move_progress = 0.0
        self._blocked_recent_steps_remaining = 0
        self._attacks_attempted = 0
        self._hits_landed = 0

        self._episode_reward_health_advantage = 0.0
        self._episode_reward_whiff_punish = 0.0
        self._episode_reward_block_punish = 0.0
        self._episode_reward_tight_play = 0.0
        self._episode_reward_survival = 0.0
        self._episode_penalty_wild_swing = 0.0
        self._episode_reward_accuracy = 0.0

    def _style_matches(self, info: dict[str, Any]) -> bool:
        if self.activation_mode == "always":
            return True

        style_raw = info.get("opponent_style")
        return isinstance(style_raw, str) and style_raw.lower() == self.target_style

    def _is_aggressive_opponent(self, info: dict[str, Any]) -> bool:
        style_raw = info.get("opponent_style")
        return isinstance(style_raw, str) and style_raw.lower() == self.target_style

    def _capture_round_baseline(self, info: dict[str, Any]):
        position = info.get("position")
        if position is None or len(position) < 2:
            return

        p1_pos = float(position[0])
        p2_pos = float(position[1])
        self._start_distance = max(1e-6, p2_pos - p1_pos)
        self._baseline_initialized = True

    def _player_guard_from_info(self, info: dict[str, Any]) -> float | None:
        guard = info.get("guard")
        if guard is None or len(guard) < 2:
            return None
        return float(guard[0])

    def _opponent_guard_from_info(self, info: dict[str, Any]) -> float | None:
        guard = info.get("guard")
        if guard is None or len(guard) < 2:
            return None
        return float(guard[1])

    def _move_and_progress(self, info: dict[str, Any], p1: bool) -> tuple[FootsiesMove | None, float]:
        move = info.get("move")
        move_frame = info.get("move_frame")
        if move is None or move_frame is None or len(move) < 2 or len(move_frame) < 2:
            return None, 0.0

        idx = 0 if p1 else 1
        footsies_move = ActionMap.move_from_move_index(int(move[idx]))
        progress = float(move_frame[idx])
        return footsies_move, progress

    def _is_attack_move(self, move: FootsiesMove | None) -> bool:
        return move in (FootsiesMove.N_ATTACK, FootsiesMove.B_ATTACK, FootsiesMove.N_SPECIAL, FootsiesMove.B_SPECIAL)

    def _is_recovery_phase(self, move: FootsiesMove | None, progress: float) -> bool:
        if move is None:
            return False
        frame = round(progress * move.value.duration)
        return move.in_recovery(frame)

    def _guard_advantage(self, info: dict[str, Any]) -> float:
        guard = info.get("guard")
        if guard is None or len(guard) < 2:
            return 0.0
        return float(guard[0]) - float(guard[1])

    def _track_attack_attempt(self, player_move: FootsiesMove | None, player_progress: float) -> bool:
        if not self._is_attack_move(player_move):
            return False

        # Detect attack startup transition once to avoid counting multi-frame attempts.
        starting_now = (
            self._previous_player_move != player_move
            or (self._previous_player_move_progress > player_progress)
            or (self._previous_player_move_progress > 0.1 and player_progress <= 0.1)
        )
        if starting_now and player_progress <= 0.1:
            self._attacks_attempted += 1
            return True

        return False

    def _reset_episode_state(self, info: dict[str, Any]):
        self._capture_round_baseline(info)

        self._previous_player_guard = self._player_guard_from_info(info)
        self._previous_opponent_guard = self._opponent_guard_from_info(info)
        player_move, player_progress = self._move_and_progress(info, p1=True)
        self._previous_player_move = player_move
        self._previous_player_move_progress = player_progress

        self._blocked_recent_steps_remaining = 0
        self._attacks_attempted = 0
        self._hits_landed = 0

        self._episode_reward_health_advantage = 0.0
        self._episode_reward_whiff_punish = 0.0
        self._episode_reward_block_punish = 0.0
        self._episode_reward_tight_play = 0.0
        self._episode_reward_survival = 0.0
        self._episode_penalty_wild_swing = 0.0
        self._episode_reward_accuracy = 0.0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._reset_episode_state(info)
        return obs, info

    def step(self, action) -> tuple[Any, SupportsFloat, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)

        if not self._baseline_initialized:
            self._capture_round_baseline(info)

        active = self._style_matches(info)
        if active:
            player_move, player_progress = self._move_and_progress(info, p1=True)
            opponent_move, opponent_progress = self._move_and_progress(info, p1=False)

            player_guard = self._player_guard_from_info(info)
            opponent_guard = self._opponent_guard_from_info(info)
            guard_adv = self._guard_advantage(info)

            if player_guard is not None and self._previous_player_guard is not None:
                player_guard_delta = self._previous_player_guard - player_guard
                if player_guard_delta > self.guard_delta_threshold and player_move == FootsiesMove.BACKWARD:
                    self._blocked_recent_steps_remaining = self.punish_window_steps

            hit_landed = False
            if opponent_guard is not None and self._previous_opponent_guard is not None:
                opponent_guard_delta = self._previous_opponent_guard - opponent_guard
                hit_landed = opponent_guard_delta > self.guard_delta_threshold
                if hit_landed:
                    self._hits_landed += 1

            # Reward maintaining health/guard advantage over time.
            health_component = self.reward_health_advantage * guard_adv
            reward += health_component
            self._episode_reward_health_advantage += health_component

            position = info.get("position")
            if position is not None and len(position) >= 2 and self._baseline_initialized:
                distance = max(0.0, float(position[1]) - float(position[0]))
                if distance <= self._start_distance * self.tight_distance_ratio:
                    reward += self.reward_tight_play
                    self._episode_reward_tight_play += self.reward_tight_play

            if self._is_aggressive_opponent(info) and guard_adv >= 0.0:
                reward += self.reward_survival_vs_aggressive
                self._episode_reward_survival += self.reward_survival_vs_aggressive

            attempted_attack = self._track_attack_attempt(player_move, player_progress)

            if hit_landed:
                if self._is_recovery_phase(opponent_move, opponent_progress):
                    reward += self.reward_whiff_punish
                    self._episode_reward_whiff_punish += self.reward_whiff_punish

                if self._blocked_recent_steps_remaining > 0:
                    reward += self.reward_block_punish
                    self._episode_reward_block_punish += self.reward_block_punish
                    self._blocked_recent_steps_remaining = 0
            elif attempted_attack:
                reward += self.penalty_wild_swing
                self._episode_penalty_wild_swing += self.penalty_wild_swing

            if self._blocked_recent_steps_remaining > 0:
                self._blocked_recent_steps_remaining -= 1

            self._previous_player_guard = player_guard
            self._previous_opponent_guard = opponent_guard
            self._previous_player_move = player_move
            self._previous_player_move_progress = player_progress

        if terminated or truncated:
            accuracy_component = 0.0
            if self._attacks_attempted >= self.min_attempts_for_accuracy:
                accuracy = self._hits_landed / max(1, self._attacks_attempted)
                if accuracy >= self.accuracy_target:
                    accuracy_component = self.reward_accuracy_episode * (accuracy - self.accuracy_target)
                else:
                    accuracy_component = self.penalty_low_accuracy_episode * (self.accuracy_target - accuracy)
                reward += accuracy_component
                self._episode_reward_accuracy = accuracy_component

            if self._summary_writer is not None:
                try:
                    self._summary_writer.add_scalar("Defensive/Reward health advantage", self._episode_reward_health_advantage, self._episodes)
                    self._summary_writer.add_scalar("Defensive/Reward whiff punish", self._episode_reward_whiff_punish, self._episodes)
                    self._summary_writer.add_scalar("Defensive/Reward block punish", self._episode_reward_block_punish, self._episodes)
                    self._summary_writer.add_scalar("Defensive/Reward tight play", self._episode_reward_tight_play, self._episodes)
                    self._summary_writer.add_scalar("Defensive/Reward survival vs aggressive", self._episode_reward_survival, self._episodes)
                    self._summary_writer.add_scalar("Defensive/Penalty wild swing", self._episode_penalty_wild_swing, self._episodes)
                    self._summary_writer.add_scalar("Defensive/Reward accuracy episode", self._episode_reward_accuracy, self._episodes)
                    self._summary_writer.add_scalar("Defensive/Attacks attempted", float(self._attacks_attempted), self._episodes)
                    self._summary_writer.add_scalar("Defensive/Hits landed", float(self._hits_landed), self._episodes)
                except (OSError, PermissionError, RuntimeError, ValueError) as exc:
                    self.LOGGER.warning("Disabling defensive wrapper TensorBoard writer due to logging error: %s", exc)
                    try:
                        self._summary_writer.close()
                    except Exception:
                        pass
                    self._summary_writer = None

            self._episodes += 1

        return obs, reward, terminated, truncated, info


class FootsiesPhasicMoveProgress(ObservationWrapper):
    """Wrapper for bucketizing the move progress according to the move's phase (startup, active, recovery). Must be put after `FootsiesNormalized`, since it works with unflattened observations and normalized move progress."""

    def __init__(self, env: Env):
        super().__init__(env)

        self.observation_space = cast(spaces.Dict, env.observation_space)
        self.observation_space.spaces["move_frame"] = spaces.MultiDiscrete([3, 3]) # type: ignore

    def observation(self, obs: dict) -> dict:
        obs = obs.copy()

        p1_move = ActionMap.move_from_move_index(obs["move"][0])
        p2_move = ActionMap.move_from_move_index(obs["move"][1])

        p1_move_frame = round(obs["move_frame"][0] * p1_move.value.duration)
        p2_move_frame = round(obs["move_frame"][1] * p2_move.value.duration)
        p1_move_phase = 2 if p1_move.in_recovery(p1_move_frame) else 1 if p1_move.in_active(p1_move_frame) else 0
        p2_move_phase = 2 if p2_move.in_recovery(p2_move_frame) else 1 if p2_move.in_active(p2_move_frame) else 0

        obs["move_frame"] = (p1_move_phase, p2_move_phase)

        return obs


class FootsiesSimpleActionExecutor:
    """Class for executing simple actions (integers) as primitive actions on FOOTSIES."""

    LOGGER = logging.getLogger("main.wrapper.simple-action-executor")

    def __init__(self, allow_special_moves: bool):
        self._allow_special_moves = allow_special_moves
        self._simple_action = None
        self._simple_action_queue: deque[tuple[bool, bool, bool]] = deque([])

    def act(self, simple_action: int | None) -> tuple[bool, bool, bool]:
        """
        Request the simple action to be executed and return the primitive action that should be performed now on FOOTSIES.
        If another simple action is still being performed, then this one will be ignored.
        If the simple action is `None`, then it is ignored, but the primitive actions are still returned from any action that was still being performed.
        """
        if not self._allow_special_moves:
            # Convert the detected special move input to a simple action.
            if simple_action == 8 or simple_action == 7:
                self.LOGGER.warning("We detected the agent performing a special move, even though they can't perform special moves! Will convert to the respective attack action.")
                simple_action -= 2

        if self._simple_action_queue:
            primitive_action = self._simple_action_queue.popleft()

        elif simple_action is None:
            return (False, False, False)

        else:
            self._simple_action = simple_action
            self._simple_action_queue.extend(ActionMap.simple_to_primitive(simple_action))
            primitive_action = self._simple_action_queue.popleft()

        return primitive_action

    def update(self, info: dict) -> dict:
        info = info.copy()

        info["agent_simple"] = self._simple_action
        info["agent_simple_completed"] = len(self._simple_action_queue) == 0

        return info

    def reset(self, info: dict) -> dict:
        """Reset the executor state, which should be done everytime the environment terminates/truncates."""
        info = info.copy()

        info["agent_simple"] = 0
        info["agent_simple_completed"] = True

        self._simple_action = None
        self._simple_action_queue.clear()

        return info


class FootsiesSimpleActionExtractor:
    """Class for extracting information regarding simple actions from FOOTSIES."""

    def __init__(self,
            assumed_agent_action_on_nonactionable: Literal["last", "none", "stand"],
            assumed_opponent_action_on_nonactionable: Literal["last", "none", "stand"],
        ):
        self._assumed_agent_action_on_nonactionable: Literal["last", "none", "stand"] = assumed_agent_action_on_nonactionable
        self._assumed_opponent_action_on_nonactionable: Literal["last", "none", "stand"] = assumed_opponent_action_on_nonactionable

        self._last_valid_p1_action = 0
        self._last_valid_p2_action = 0
        self._p1_hitstop_frame = 0
        self._p2_hitstop_frame = 0
        self._current_info = {}
    
    def update(self, info: dict) -> dict:
        info = info.copy()
        inferred_p1_action, inferred_p2_action = ActionMap.simples_from_transition_ori(self._current_info, info)

        info["p1_simple"] = self.effective_action(inferred_p1_action, self._assumed_agent_action_on_nonactionable, self._last_valid_p1_action)
        info["p2_simple"] = self.effective_action(inferred_p2_action, self._assumed_opponent_action_on_nonactionable, self._last_valid_p2_action)
        info["p1_was_actionable"] = inferred_p1_action is not None
        info["p2_was_actionable"] = inferred_p2_action is not None
        info["p1_is_actionable"] = ActionMap.is_state_actionable_ori(info, p1=True)
        info["p2_is_actionable"] = ActionMap.is_state_actionable_ori(info, p1=False)

        self._current_info = info
        if inferred_p1_action is not None:
            self._last_valid_p1_action = inferred_p1_action
        if inferred_p2_action is not None:
            self._last_valid_p2_action = inferred_p2_action
        
        return info

    def reset(self, info: dict) -> dict:
        """Reset the extractor state, which should be done everytime the environment terminates/truncates. Also, return the updated info dictionary."""
        info = info.copy()

        info["p1_simple"] = 0
        info["p2_simple"] = 0
        info["p1_was_actionable"] = False
        info["p2_was_actionable"] = False
        info["p1_is_actionable"] = True
        info["p2_is_actionable"] = True

        self._current_info = info
        self._last_valid_p1_action = 0
        self._last_valid_p2_action = 0
        self._p1_hitstop_frame = 0
        self._p2_hitstop_frame = 0

        return info

    def effective_action(self, inferred_action: int | None, nonactionable_resolution_method: Literal["last", "none", "stand"], last_valid_action: int) -> int | None:
        """Get the effective action that was performed from observation. If obtained in an nonactionable state, then resolve it according to the arguments."""
        if inferred_action is None:
            if nonactionable_resolution_method == "last":
                return last_valid_action
            elif nonactionable_resolution_method == "stand":
                return 0
            elif nonactionable_resolution_method == "none":
                return None
        
        return inferred_action

    @property
    def current_info(self) -> dict:
        """The current info (the one that was created in the last `reset` or `update` call)."""
        return self._current_info


class FootsiesSimpleActions(Wrapper):
    """
    Wrapper for using simple actions. Appends to the info dictionaries the simple action that each player performed, and correctly executes simple actions from the agent on `step`.

    The agent's and opponent's simplified actions are treated differently.
    For the opponent, we don't care how they performed the action at the low level, we only care about its effect on the state (i.e. the move they are performing).
    
    The agent works a little differently however.
    Since for executing the simple actions ourselves we do need to perform them at the low level, when the agent requests simple action X there is some
    "overhead" involved, which is the sequence of primitive actions required to execute the simple action.
    This has implications on the Markov property that environment states should ideally have.
    As such, the move information of the agent is changed to incorporate this.

    For example: the agent wants to perform `DASH_FORWARD`, so the sequence is `[(0, 1, 0), (0, 0, 0), (0, 1, 0)]`.
    As a result, the environment state will have `DASH_FORWARD` as the move the moment the first primitive sequence starts, and it will be considered to have 2 more frames of duration.

    TLDR: we assume the opponent does simple actions instantly; we consider the agent needs some more timesteps to execute one
    """

    def __init__(self, env,
        agent_allow_special_moves: bool = True,
        assumed_agent_action_on_nonactionable: Literal["last", "none", "stand"] = "last",
        assumed_opponent_action_on_nonactionable: Literal["last", "none", "stand"] = "last",
    ):
        """
        Wrapper for using simple actions.

        Parameters
        ----------
        - `agent_allow_special_moves`: whether to allow the agent the ability to perform special moves
        - `assumed_{agent,opponent}_action_on_nonactionable`: when frameskipping (i.e. the agent's or opponent's action is `None`), we can do one of three things:
            - Consider the agent/opponent to be doing an invalid action, corresponding to `"none"`. This usually means models consider "any" action
            - Consider the agent/opponent to still be doing the last valid action before frameskipping (update on a single action), corresponding to `"last"`
            - Consider the agent/opponent to do the `STAND` no-op action (0), corresponding to `"stand"`
        
        If using tabular models, it's recommended to use "none", since it's technically more correct.
        However, if using a function approximator such as a neural network, it's likely that considering "any" action (i.e. broadcasting) will leak into the state in which the original action
        was performed (since states are similar), which will muddy the function's output.
        In such cases, it's recommended to use either `"last"` or `"stand"`.
        """
        super().__init__(env)

        if assumed_agent_action_on_nonactionable not in ("last", "stand", "none"):
            raise ValueError("'assumed_agent_action_on_nonactionable' must be either 'last', 'stand' or 'none'")
        if assumed_opponent_action_on_nonactionable not in ("last", "stand", "none"):
            raise ValueError("'assumed_opponent_action_on_nonactionable' must be either 'last', 'stand' or 'none'")

        self._executor = FootsiesSimpleActionExecutor(
            allow_special_moves=agent_allow_special_moves
        )
        self._extractor = FootsiesSimpleActionExtractor(
            assumed_agent_action_on_nonactionable=assumed_agent_action_on_nonactionable,
            assumed_opponent_action_on_nonactionable=assumed_opponent_action_on_nonactionable
        )
        
        self._agent_allow_special_moves = agent_allow_special_moves
        self._assumed_agent_action_on_nonactionable: Literal["last", "none", "stand"] = assumed_agent_action_on_nonactionable
        self._assumed_opponent_action_on_nonactionable: Literal["last", "none", "stand"] = assumed_opponent_action_on_nonactionable
        
        n_simple = ActionMap.n_simple()

        self.action_space = spaces.Discrete(n_simple - (2 if not agent_allow_special_moves else 0))
        self._opponent_action_space = spaces.Discrete(n_simple)
    
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict]:
        obs, info = self.env.reset(seed=seed, options=options)
        
        info = self._executor.reset(info)
        info = self._extractor.reset(info)

        return obs, info

    def step(self, simple_action: int) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        primitive_action = self._executor.act(simple_action)

        obs, reward, terminated, truncated, info = self.env.step(primitive_action)

        info = self._executor.update(info)
        info = self._extractor.update(info)

        return obs, reward, terminated, truncated, info

    @property
    def current_agent_simple_action(self) -> int:
        return self._agent_simple_action

    @property
    def opponent_action_space(self) -> spaces.Discrete:
        """The opponent's action space."""
        return self._opponent_action_space

    @property
    def assumed_agent_action_on_nonactionable(self) -> Literal["last", "stand", "none"]:
        """Which agent action to assume when it can't act."""
        return self._assumed_agent_action_on_nonactionable
    
    @property
    def assumed_opponent_action_on_nonactionable(self) -> Literal["last", "stand", "none"]:
        """Which opponent action to assume when it can't act."""
        return self._assumed_opponent_action_on_nonactionable

    @property
    def agent_allow_special_moves(self) -> bool:
        """Whether to allow the agent the ability to perform special moves."""
        return self._agent_allow_special_moves


class OpponentManagerWrapper(Wrapper):
    """
    Wrapper that includes an opponent manager into the environment interaction.
    Mainly used for applying opponent managers, such as the curriculum, to SB3 algorithms.
    May only be applied to FOOTSIES (`FootsiesEnv`).
    """

    def __init__(self, env, opponent_manager: OpponentManager):
        super().__init__(env)

        self.env = env
        self.footsies_env = cast(FootsiesEnv, env.unwrapped)
        self._opponent_manager = opponent_manager

    def _current_style(self) -> str | None:
        selection = getattr(self._opponent_manager, "current_selection", None)
        if selection is None:
            return None

        style = getattr(selection, "style", None)
        return style if isinstance(style, str) else None
    
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict]:
        if self._opponent_manager.current_opponent is not None:
            self._opponent_manager.current_opponent.reset()

        # This makes sure the environment and the curriculum manager are in sync
        opponent = self._opponent_manager.current_opponent.act if self._opponent_manager.current_opponent is not None else None
        self.footsies_env.set_opponent(opponent)

        obs, info = self.env.reset(seed=seed, options=options)
        info["opponent_style"] = self._current_style()

        return obs, info

    def step(self, action: int) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["opponent_style"] = self._current_style()

        # Whether to notify the agent of the opponent's next action distribution
        if isinstance(self._opponent_manager.current_opponent, CurriculumOpponent):
            info["next_opponent_policy"] = self._opponent_manager.current_opponent.peek(info)

        if terminated or truncated:
            # Determine the final game result, to provide to the self-play manager
            result = 0.5
            if terminated and (reward != 0.0):
                result = 1 if float(reward) > 0.0 else 0
            elif truncated and (info["guard"][0] != info["guard"][1]):
                result = 1 if info["guard"][0] > info["guard"][1] else 0

            # Set a new opponent from the opponent pool
            should_change = self._opponent_manager.update_at_episode(result)

            if should_change:
                opponent = self._opponent_manager.current_opponent.act if self._opponent_manager.current_opponent is not None else None
                self.footsies_env.set_opponent(opponent)

        return obs, reward, terminated, truncated, info

    def close(self):
        self.env.close()
        self._opponent_manager.close()

    @property
    def opponent_manager(self) -> OpponentManager:
        return self._opponent_manager
