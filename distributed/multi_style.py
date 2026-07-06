from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from subprocess import Popen
from time import sleep
from typing import Sequence
import logging
import re

from distributed.opponent_pool import OpponentSample, SharedOpponentPool, parse_style_from_name

LOGGER = logging.getLogger("main.distributed.multi-style")


_STEP_REGEX = re.compile(r"(?:step|updates?)[_-]?(\d+)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class TrainerProcessSpec:
    """Description of one style-specific trainer process."""

    style: str
    command: tuple[str, ...]
    snapshot_root: str
    pythonpath_entries: tuple[str, ...] = ()


class MultiStyleCoordinator:
    """Conservative process-level coordinator for multi-style training.

    This first pass does not replace your current training loop. It launches style
    trainer processes and continuously registers newly discovered snapshots into a
    shared opponent pool that rollout workers can query.
    """

    def __init__(self, specs: Sequence[TrainerProcessSpec], pool: SharedOpponentPool):
        if not specs:
            raise ValueError("at least one trainer spec is required")

        self._specs = list(specs)
        self.pool = pool
        self._procs: dict[str, Popen] = {}
        self._known_paths: set[str] = set()

    def launch_trainers(self):
        """Start all style trainer processes."""
        for spec in self._specs:
            if spec.style in self._procs:
                raise RuntimeError(f"trainer for style '{spec.style}' already running")

            LOGGER.info("Launching trainer for style '%s' with command: %s", spec.style, " ".join(spec.command))
            env = os.environ.copy()
            if spec.pythonpath_entries:
                existing = env.get("PYTHONPATH", "")
                injected = os.pathsep.join(spec.pythonpath_entries)
                env["PYTHONPATH"] = injected if not existing else os.pathsep.join((injected, existing))
            self._procs[spec.style] = Popen(spec.command, env=env)

    def poll_and_register_snapshots(self):
        """Scan snapshot roots and register unseen checkpoints into the pool."""
        for spec in self._specs:
            root = Path(spec.snapshot_root)
            if not root.exists():
                continue

            # Checkpoint granularity is intentionally broad for compatibility with your existing save format.
            for candidate in sorted(root.rglob("*")):
                if candidate.is_dir():
                    marker = candidate / "actor"
                    # FOOTSIES-style save folders commonly include files like 'actor' and 'parameters.json'.
                    if marker.exists() and str(candidate) not in self._known_paths:
                        style = spec.style if spec.style else parse_style_from_name(candidate.name)
                        step = self._extract_step(candidate.name)
                        self.pool.register_snapshot(style=style, learner_step=step, checkpoint_path=str(candidate))
                        self._known_paths.add(str(candidate))
                        LOGGER.info("Registered snapshot style=%s step=%s path=%s", style, step, candidate)

    def all_trainers_running(self) -> bool:
        return all(proc.poll() is None for proc in self._procs.values())

    def any_trainer_failed(self) -> bool:
        """Whether at least one trainer exited with non-zero status."""
        for proc in self._procs.values():
            code = proc.poll()
            if code is not None and code != 0:
                return True
        return False

    def sample_opponent_snapshot(self, global_step: int) -> OpponentSample:
        """Worker-facing API for sampling from the shared pool."""
        return self.pool.sample_opponent(global_step=global_step)

    def wait(self, poll_seconds: float = 15.0):
        """Keep discovering snapshots while trainers run."""
        while self.all_trainers_running() and not self.any_trainer_failed():
            self.poll_and_register_snapshots()
            sleep(poll_seconds)

    @staticmethod
    def _extract_step(name: str) -> int:
        match = _STEP_REGEX.search(name)
        if match is None:
            return 0
        return int(match.group(1))
