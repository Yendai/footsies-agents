#!/bin/sh
agent=$1
shift 1 # Remove the first argument, which is the path to the wrapped script, so that the rest of the arguments are passed to it

PYTHON_BIN="./.venv/Scripts/python.exe"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

# Allow explicit override, otherwise auto-detect a local FOOTSIES binary.
if [ -n "$FOOTSIES_GAME_PATH" ] && [ -f "$FOOTSIES_GAME_PATH" ]; then
    GAME_PATH="$FOOTSIES_GAME_PATH"
else
    GAME_PATH=""
    for candidate in \
        "../Footsies-Gym/Build/FOOTSIES.exe" \
        "../Footsies-Gym/Build/FOOTSIES.x86_64" \
        "C:/Users/Tendai/Footsies-RL-Agent/Build/FOOTSIES.exe" \
        "C:/Users/Tendai/Footsies-RL-Agent/Build/FOOTSIES.x86_64"
    do
        if [ -f "$candidate" ]; then
            GAME_PATH="$candidate"
            break
        fi
    done
fi

if [ -z "$GAME_PATH" ]; then
    echo "Could not locate FOOTSIES executable. Set FOOTSIES_GAME_PATH to your game binary path."
    exit 1
fi

# This is supposed to be the very last script in the runner script chain
"$PYTHON_BIN" main.py $agent \
    --env.wrapper-time-limit 3000 \
    --env.kwargs game_path "$GAME_PATH" \
    --env.kwargs dense_reward True \
    --env.kwargs render_mode human \
    --misc.log-file-level info \
    "$@"

MAIN_EXIT_CODE=$?

if [ "$MAIN_EXIT_CODE" -eq 0 ]; then
    if command -v powershell.exe >/dev/null 2>&1; then
        powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./scripts/misc/archive_run_a.ps1 \
            -CheckpointRoot meta_agent/checkpoints/balanced \
            -RunRoot meta_agent/runs/balanced/meta_balanced
    elif command -v powershell >/dev/null 2>&1; then
        powershell -NoProfile -ExecutionPolicy Bypass -File ./scripts/misc/archive_run_a.ps1 \
            -CheckpointRoot meta_agent/checkpoints/balanced \
            -RunRoot meta_agent/runs/balanced/meta_balanced
    else
        echo "Training finished, but PowerShell was not found so archive cleanup was skipped."
    fi
fi

exit "$MAIN_EXIT_CODE"
