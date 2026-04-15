#!/bin/bash

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: bash $0 <MODEL_PATH> [WANDB_ID]"
    exit 1
fi

MODEL_PATH=$1
WANDB_ID=${2:-""}

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    . "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-spiral-eval}"
else
    echo "conda initialization script not found; please edit evals/benchmarks/eval_sbatch.sh"
    exit 1
fi

export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
export HTTP_PROXY=
export HTTPS_PROXY=
export EVAL_TAG="${EVAL_TAG:-local}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

echo "[BENCH-EVAL] Host: $(hostname)"
echo "[BENCH-EVAL] Start time: $(date)"
echo "[BENCH-EVAL] Model: $MODEL_PATH"
echo "[BENCH-EVAL] WANDB_ID: ${WANDB_ID:-<empty>}"

RUN_TAGS=${RUN_TAGS:-"run1"}
for tag in $RUN_TAGS; do
    export EVAL_TAG="$tag"
    echo "[BENCH-EVAL] Running eval with EVAL_TAG=$EVAL_TAG"
    bash eval.sh "$MODEL_PATH" "$WANDB_ID"
done

echo "[BENCH-EVAL] Finished at $(date)"
