#!/bin/sh
set -eu

./runners/meta_agent/aggressive.sh "$@" &
PID_A=$!
./runners/meta_agent/balanced.sh "$@" &
PID_B=$!
./runners/meta_agent/defensive.sh "$@" &
PID_D=$!

wait "$PID_A" "$PID_B" "$PID_D"
