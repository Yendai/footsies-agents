#!/bin/sh
set -eu

./runners/meta_agent/aggressive_shared_curriculum.sh "$@" &
PID_A=$!

./runners/meta_agent/defensive_shared_curriculum.sh "$@" &
PID_D=$!

wait "$PID_A" "$PID_D"
