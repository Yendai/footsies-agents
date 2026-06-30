from __future__ import annotations

import argparse
import logging
import shlex
from pathlib import Path
import sys
from distributed.multi_style import MultiStyleCoordinator, TrainerProcessSpec
from distributed.bridge_loader import bootstrap_footsies_gym
from distributed.opponent_pool import SharedOpponentPool, latest_steps


def main():
    parser = argparse.ArgumentParser(description="Launch conservative multi-style training coordination.")

    parser.add_argument("--aggressive-cmd", required=True, help="Command to launch the aggressive trainer")
    parser.add_argument("--balanced-cmd", required=True, help="Command to launch the balanced trainer")
    parser.add_argument("--defensive-cmd", required=True, help="Command to launch the defensive trainer")

    parser.add_argument("--aggressive-snapshots", required=True, help="Folder watched for aggressive snapshots")
    parser.add_argument("--balanced-snapshots", required=True, help="Folder watched for balanced snapshots")
    parser.add_argument("--defensive-snapshots", required=True, help="Folder watched for defensive snapshots")

    parser.add_argument("--recent-k", type=int, default=5)
    parser.add_argument("--p-start", type=float, default=0.8)
    parser.add_argument("--p-end", type=float, default=0.1)
    parser.add_argument("--anneal-steps", type=int, default=1_000_000)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument(
        "--footsies-project-root",
        default="C:/Users/Tendai/Footsies-RL-Agent",
        help="Local Footsies-RL-Agent project root used to import footsies_gym from source",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    bootstrap_footsies_gym(args.footsies_project_root)

    footsies_pythonpath = str(Path(args.footsies_project_root) / "footsies_gym")
    launcher_pythonpath = [footsies_pythonpath]
    cwd = str(Path.cwd())
    if cwd not in launcher_pythonpath:
        launcher_pythonpath.append(cwd)

    pool = SharedOpponentPool(
        recent_k_per_style=args.recent_k,
        recent_prob_start=args.p_start,
        recent_prob_end=args.p_end,
        anneal_steps=args.anneal_steps,
    )

    specs = [
        TrainerProcessSpec(style="aggressive", command=tuple(shlex.split(args.aggressive_cmd)), snapshot_root=args.aggressive_snapshots),
        TrainerProcessSpec(style="balanced", command=tuple(shlex.split(args.balanced_cmd)), snapshot_root=args.balanced_snapshots),
        TrainerProcessSpec(style="defensive", command=tuple(shlex.split(args.defensive_cmd)), snapshot_root=args.defensive_snapshots),
    ]

    specs = [
        TrainerProcessSpec(
            style=s.style,
            command=s.command,
            snapshot_root=s.snapshot_root,
            pythonpath_entries=tuple(launcher_pythonpath),
        )
        for s in specs
    ]

    coordinator = MultiStyleCoordinator(specs=specs, pool=pool)
    coordinator.launch_trainers()
    coordinator.wait(poll_seconds=args.poll_seconds)

    # Summary report
    steps = latest_steps(pool.entries())
    logging.getLogger("main.distributed.multi-style").info("Final latest snapshot steps by style: %s", steps)


if __name__ == "__main__":
    main()
