#!/bin/sh
./runners/meta_agent/aggressive.sh \
    --env.kwargs game_port 11000 \
    --env.kwargs opponent_port 11001 \
    --env.kwargs remote_control_port 11002 \
    --env.shared-pool.enabled \
    --env.shared-pool.default-model to \
    --env.shared-pool.learner-style aggressive \
    --env.shared-pool.snapshot-roots.aggressive meta_agent/checkpoints/aggressive \
    --env.shared-pool.snapshot-roots.defensive meta_agent/checkpoints/defensive \
    --env.shared-pool.recent-k-per-style 6 \
    --env.shared-pool.recent-prob-start 0.85 \
    --env.shared-pool.recent-prob-end 0.35 \
    --env.shared-pool.matchup-prob-start 0.8 \
    --env.shared-pool.matchup-prob-end 0.6 \
    --env.shared-pool.matchup-shift-max 0.2 \
    --env.shared-pool.matchup-shift-step 0.03 \
    --env.shared-pool.switch-interval-episodes 6 \
    --env.shared-pool.anneal-steps 1024000 \
    "$@"
