#!/bin/sh
./runners/the_one/base.sh \
    --agent.name meta_aggressive \
    --misc.model-folder meta_agent/checkpoints/aggressive \
    --misc.log-base-folder meta_agent/runs/aggressive \
    --env.footsies-wrapper-adv \
    --env.kwargs dense_reward True \
    --penalize-truncation -0.2 \
    "$@"
