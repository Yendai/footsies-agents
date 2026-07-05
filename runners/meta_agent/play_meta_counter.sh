#!/bin/sh
./runners/test.sh ./runners/the_one/base.sh \
    --agent.name meta_counter_play \
    --misc.no-load \
    --misc.no-log-file \
    --agent.kwargs learn none \
    --env.meta-counter.enabled \
    --env.meta-counter.default-model to \
    --env.meta-counter.aggressive-root meta_agent/checkpoints/aggressive \
    --env.meta-counter.defensive-root meta_agent/checkpoints/defensive \
    --env.meta-counter.switch-cooldown-steps 180 \
    --env.meta-counter.switch-up-threshold 0.58 \
    --env.meta-counter.switch-down-threshold 0.42 \
    --env.meta-counter.ema-decay 0.92 \
    "$@"
