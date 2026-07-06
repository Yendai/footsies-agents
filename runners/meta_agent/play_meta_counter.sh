#!/bin/sh

AGG_CKPT_DEFAULT="meta_agent/checkpoints/aggressive/archive/agg_run_20260704_220340/meta_aggressive_step_819200"
DEF_CKPT_DEFAULT="meta_agent/checkpoints/defensive/archive/def_run_20260704_220340/meta_defensive_step_204800"

AGG_CKPT="${AGG_CKPT:-$AGG_CKPT_DEFAULT}"
DEF_CKPT="${DEF_CKPT:-$DEF_CKPT_DEFAULT}"

./runners/test.sh ./runners/the_one/base.sh \
    --agent.name meta_counter_play \
    --misc.no-load \
    --misc.no-log-file \
    --agent.kwargs learn none \
    --env.meta-counter.enabled \
    --env.meta-counter.default-model to \
    --env.meta-counter.aggressive-checkpoint "$AGG_CKPT" \
    --env.meta-counter.defensive-checkpoint "$DEF_CKPT" \
    --env.meta-counter.switch-cooldown-steps 180 \
    --env.meta-counter.switch-up-threshold 0.58 \
    --env.meta-counter.switch-down-threshold 0.42 \
    --env.meta-counter.ema-decay 0.92 \
    "$@"
