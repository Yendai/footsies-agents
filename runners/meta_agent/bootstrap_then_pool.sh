#!/bin/sh
set -eu

# Stage 1: Bootstrap each style against FOOTSIES built-in battle opponent.
./runners/meta_agent/aggressive.sh \
    --update-interval-steps 2048 \
    --misc.snapshot-publish-interval-steps 10240 \
    "$@" &
PID_A=$!

./runners/meta_agent/balanced.sh \
    --update-interval-steps 2048 \
    --misc.snapshot-publish-interval-steps 10240 \
    "$@" &
PID_B=$!

./runners/meta_agent/defensive.sh \
    --update-interval-steps 2048 \
    --misc.snapshot-publish-interval-steps 10240 \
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
