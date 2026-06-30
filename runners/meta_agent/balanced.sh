#!/bin/sh
./runners/the_one/base.sh \
    --agent.name meta_balanced \
    --misc.model-folder meta_agent/checkpoints/balanced \
    --misc.log-base-folder meta_agent/runs/balanced \
    --env.kwargs dense_reward True \
    --penalize-truncation -0.1 \
    "$@"
