#!/bin/sh
set -eu

# Stage 1: Bootstrap each style against curriculum-provided opponents with reflex resets.
./runners/meta_agent/aggressive.sh \
    --time-steps 614400 \
    --update-interval-steps 10240 \
    --misc.win-rate-over-last-games 100 \
    --misc.snapshot-publish-interval-steps 20480 \
    --warmup-stop.no-enabled \
    --env.curriculum.enabled \
    --curriculum.win-rate-threshold 0.8 \
    --curriculum.win-rate-over-episodes 100 \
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
    --stochastic-reset.min-eval-checks-before-reset 3 \
    --stochastic-reset.normalized-drawdown-trigger 0.15 \
    --stochastic-reset.severe-drawdown-trigger 0.30 \
    --stochastic-reset.local-drop-trigger 0.06 \
    --stochastic-reset.severe-local-drop-trigger 0.12 \
    --stochastic-reset.instability-history-checks 3 \
    --stochastic-reset.instability-threshold 0.07 \
    --stochastic-reset.curriculum-grace-episodes 25 \
    "$@" &
PID_A=$!

./runners/meta_agent/balanced.sh \
    --time-steps 614400 \
    --update-interval-steps 10240 \
    --misc.win-rate-over-last-games 100 \
    --misc.snapshot-publish-interval-steps 20480 \
    --warmup-stop.no-enabled \
    --env.curriculum.enabled \
    --curriculum.win-rate-threshold 0.8 \
    --curriculum.win-rate-over-episodes 100 \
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
    --stochastic-reset.min-eval-checks-before-reset 3 \
    --stochastic-reset.normalized-drawdown-trigger 0.15 \
    --stochastic-reset.severe-drawdown-trigger 0.30 \
    --stochastic-reset.local-drop-trigger 0.06 \
    --stochastic-reset.severe-local-drop-trigger 0.12 \
    --stochastic-reset.instability-history-checks 3 \
    --stochastic-reset.instability-threshold 0.07 \
    --stochastic-reset.curriculum-grace-episodes 25 \
    "$@" &
PID_B=$!

./runners/meta_agent/defensive.sh \
    --time-steps 614400 \
    --update-interval-steps 10240 \
    --misc.win-rate-over-last-games 100 \
    --misc.snapshot-publish-interval-steps 20480 \
    --warmup-stop.no-enabled \
    --env.curriculum.enabled \
    --curriculum.win-rate-threshold 0.8 \
    --curriculum.win-rate-over-episodes 100 \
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
    --stochastic-reset.min-eval-checks-before-reset 3 \
    --stochastic-reset.normalized-drawdown-trigger 0.15 \
    --stochastic-reset.severe-drawdown-trigger 0.30 \
    --stochastic-reset.local-drop-trigger 0.06 \
    --stochastic-reset.severe-local-drop-trigger 0.12 \
    --stochastic-reset.instability-history-checks 3 \
    --stochastic-reset.instability-threshold 0.07 \
    --stochastic-reset.curriculum-grace-episodes 25 \
    "$@" &
PID_D=$!

wait "$PID_A" "$PID_B" "$PID_D"

# Stage 2: Continue training with shared-pool opponents populated by Stage 1 snapshots.
./runners/the_one/base.sh \
    --agent.name meta_pool \
    --misc.model-folder meta_agent/checkpoints/pool \
    --misc.log-base-folder meta_agent/runs/pool \
    --update-interval-steps 2048 \
    --misc.snapshot-publish-interval-steps 10240 \
    --env.shared-pool.enabled \
    --env.shared-pool.default-model to \
    "$@"
