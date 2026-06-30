#!/bin/sh
./runners/the_one/base.sh \
    --agent.name meta_defensive \
    --misc.model-folder meta_agent/checkpoints/defensive \
    --misc.log-base-folder meta_agent/runs/defensive \
    --penalize-truncation -0.25 \
    --agent.kwargs actor_entropy_coef 0.02 \
    "$@"
