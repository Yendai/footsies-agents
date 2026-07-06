#!/bin/sh
./runners/the_one/base.sh \
    --agent.name meta_balanced \
    --misc.model-folder meta_agent/checkpoints/balanced \
    --misc.log-base-folder meta_agent/runs/balanced \
    --time-steps 1024000 \
    --update-interval-steps 10240 \
    --misc.win-rate-over-last-games 100 \
    --misc.snapshot-publish-interval-steps 20480 \
    --warmup-stop.no-enabled \
    --stochastic-reset.enabled \
    --stochastic-reset.recent-pool-size 5 \
    --stochastic-reset.elite-pool-size 3 \
    --stochastic-reset.eval-interval-snapshots 5 \
    --stochastic-reset.collapse-margin 0.08 \
    --stochastic-reset.recent-prob-start 0.75 \
    --stochastic-reset.recent-prob-floor 0.5 \
    --stochastic-reset.recent-prob-decay-per-reset 0.006 \
    --stochastic-reset.severe-gap-threshold 0.12 \
    --stochastic-reset.severe-recent-prob-cap 0.2 \
    --stochastic-reset.consecutive-collapse-trigger 2 \
    --stochastic-reset.consecutive-recent-prob-cap 0.4 \
    --stochastic-reset.exclude-current-from-recent \
    --env.kwargs dense_reward True \
    --penalize-truncation -0.1 \
    "$@"
