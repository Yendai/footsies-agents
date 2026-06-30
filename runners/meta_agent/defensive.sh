#!/bin/sh
./runners/the_one/base.sh \
    --agent.name meta_defensive \
    --misc.model-folder meta_agent/checkpoints/defensive \
    --misc.log-base-folder meta_agent/runs/defensive \
    --warmup-stop.enabled \
    --warmup-stop.min-steps 250000 \
    --warmup-stop.max-steps 600000 \
    --warmup-stop.win-rate-threshold 0.75 \
    --warmup-stop.entropy-floor 0.10 \
    --warmup-stop.history-windows 25 \
    --warmup-stop.patience-checks 3 \
    --warmup-stop.snapshot-count-min 20 \
    --penalize-truncation -0.25 \
    --agent.kwargs actor_entropy_coef 0.02 \
    "$@"
