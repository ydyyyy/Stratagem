#!/bin/bash

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: bash $0 <MODEL_PATH> [--wandb_id ID] [extra args...]"
    exit 1
fi

MODEL_PATH=$1
shift
WANDB_ID=""
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --wandb_id)
            WANDB_ID="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    . "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-spiral-eval}"
else
    echo "Unable to find conda initialization script."
    exit 1
fi

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    echo "Please export OPENROUTER_API_KEY before running game evaluation."
    exit 1
fi

export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
export WANDB_MODE=disabled

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"

BASE_PORT=${GAME_BASE_PORT:-8050}

if [ -n "$WANDB_ID" ]; then
    bash evals/game/run.sh --model_path "$MODEL_PATH" --base_port "$BASE_PORT" --wandb_id "$WANDB_ID" --run_name_suffix "" "${EXTRA_ARGS[@]}"
else
    bash evals/game/run.sh --model_path "$MODEL_PATH" --base_port "$BASE_PORT" --run_name_suffix "" "${EXTRA_ARGS[@]}"
fi
