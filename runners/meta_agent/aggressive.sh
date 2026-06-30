#!/bin/sh
./runners/the_one/base.sh \
    --agent.name meta_aggressive \
    --misc.model-folder meta_agent/checkpoints/aggressive \
    --misc.log-base-folder meta_agent/runs/aggressive \
    --warmup-stop.enabled \
    --warmup-stop.min-steps 250000 \
    --warmup-stop.max-steps 600000 \
    --warmup-stop.win-rate-threshold 0.75 \
    --warmup-stop.entropy-floor 0.12 \
    --warmup-stop.history-windows 25 \
    --warmup-stop.patience-checks 3 \
    --warmup-stop.snapshot-count-min 20 \
    --env.footsies-wrapper-adv \
    --env.kwargs dense_reward True \
    --penalize-truncation -0.2 \
    "$@"
