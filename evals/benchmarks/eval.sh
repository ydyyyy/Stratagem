#!/bin/bash
set -e  # Exit on error

# Configuration
MODEL_NAME=$1
WANDB_ID=$2
MODEL_BASE_NAME=$(basename $MODEL_NAME)
EVAL_ENGINE="vllm"  # either vllm or sglang, recommend sglang for native data parallel
SERVER_PORT=7000
SERVER_HOST="127.0.0.1"
SERVER_URL="http://${SERVER_HOST}:${SERVER_PORT}/v1"

# Validate input
if [ -z "$MODEL_NAME" ]; then
    echo "Error: Model name not provided"
    echo "Usage: $0 <model_path>"
    exit 1
fi

echo "Starting evaluation for model: $MODEL_NAME"
echo "Using evaluation engine: $EVAL_ENGINE"

# Function to start the inference server
start_server() {
    echo "Starting $EVAL_ENGINE server..."
    
    if [ "$EVAL_ENGINE" == "vllm" ]; then
        TENSOR_PARALLEL_SIZE=$(echo $CUDA_VISIBLE_DEVICES | tr -cd ',' | wc -c)
        TENSOR_PARALLEL_SIZE=$((TENSOR_PARALLEL_SIZE + 1))
        CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES vllm serve $MODEL_NAME \
            --port $SERVER_PORT --tensor-parallel-size $TENSOR_PARALLEL_SIZE --max-model-len 16384 \
            --enable-prefix-caching --dtype bfloat16 > vllm.log 2>&1 &
        SERVER_PID=$!
    elif [ "$EVAL_ENGINE" == "sglang" ]; then
        DATA_PARALLEL_SIZE=$(echo $CUDA_VISIBLE_DEVICES | tr -cd ',' | wc -c)
        DATA_PARALLEL_SIZE=$((DATA_PARALLEL_SIZE + 1))
        CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python -m sglang.launch_server --model-path $MODEL_NAME \
            --host $SERVER_HOST --dp $DATA_PARALLEL_SIZE --port $SERVER_PORT > sglang.log 2>&1 &
        SERVER_PID=$!
    else
        echo "Error: Unknown evaluation engine '$EVAL_ENGINE'"
        exit 1
    fi
    
    # Wait for server to start up
    echo "Waiting for server to start up..."
    while ! curl -s --noproxy "*" "$SERVER_URL/models" > /dev/null; do
        sleep 2
        echo "Still waiting for server..."
        # Check if server process is still running
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            echo "Error: Server process died unexpectedly. Check logs."
            exit 1
        fi
    done
    echo "Server is up and running!"
}

# Function to stop the server
stop_server() {
    echo "Stopping $EVAL_ENGINE server..."
    if [ "$EVAL_ENGINE" == "vllm" ]; then
        pkill -f "vllm serve $MODEL_NAME --port $SERVER_PORT" || true
    elif [ "$EVAL_ENGINE" == "sglang" ]; then
        pkill -f "python -m sglang.launch_server --model-path $MODEL_NAME --host $SERVER_HOST --dp $DATA_PARALLEL_SIZE --port $SERVER_PORT" || true
    fi
    sleep 2
}

# Cleanup on script exit
cleanup() {
    stop_server
    echo "Cleanup complete"
}
trap cleanup EXIT

# Extract step number from model name if it follows the pattern of having "step" followed by numbers
if [[ $MODEL_NAME =~ step[_-]?([0-9]+) ]]; then
    STEP="${BASH_REMATCH[1]}"
    echo "Extracted step: $STEP"
else
    STEP="None"
    echo "No step number found in model name"
fi


RUN_NAME=$(basename "$MODEL_NAME")
echo "Extracted run name: $RUN_NAME"

if [[ $MODEL_NAME =~ ^(.+)[_-]?step[_-]?[0-9]+$ ]]; then
    WANDB_GROUP="${BASH_REMATCH[1]}"
    WANDB_GROUP="${WANDB_GROUP%-}"
    WANDB_GROUP="${WANDB_GROUP%-}"
else
    WANDB_GROUP="$MODEL_NAME"
fi

echo "WANDB_GROUP: $WANDB_GROUP"

SUFFIX=""
if [ -n "${EVAL_TAG:-}" ]; then
    SUFFIX="_${EVAL_TAG}"
fi

# Math Evaluation Harness
# 逻辑：未设置 DATA_NAME 时用默认列表；显式设置为空时跳过。
MATH_OUTPUT_DIR=""
if [ -z "${DATA_NAME+x}" ]; then
    DATA_NAME="math500,aime24,aime25,olympiadbench,amc23,minerva_math"
fi
if [ -n "$DATA_NAME" ]; then
    echo "Running Math Evaluation Harness..."
    cd math-evaluation-harness || { echo "Error: math-evaluation-harness directory not found"; exit 1; }
    MATH_OUTPUT_DIR="data/eval/${MODEL_BASE_NAME}${SUFFIX}"
    mkdir -p "$MATH_OUTPUT_DIR"
    PROMPT_TYPE="qwen3-self-play"
    # This stores the results to $MATH_OUTPUT_DIR/metrics.csv
    CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES bash sh/eval.sh \
        $PROMPT_TYPE \
        $MODEL_NAME \
        $MATH_OUTPUT_DIR \
        $WANDB_ID
    cd ..
else
    echo "Skipping Math Evaluation Harness because DATA_NAME is empty."
fi

# Start inference server for remaining evaluations
start_server

# Run LiveCodeBench and IF-Eval
# echo "Running LiveCodeBench and IF-Eval..."
# cd qwq-eval || { echo "Error: qwq-eval directory not found"; exit 1; }
# QWQ_OUTPUT_DIR="data/eval/$MODEL_BASE_NAME"
# mkdir -p $QWQ_OUTPUT_DIR
# bash run.sh $MODEL_NAME $SERVER_URL $QWQ_OUTPUT_DIR
# cd ..

# Run general benchmarks (默认 gpqa+mmlu_pro+humaneval，可用 GENERAL_TASKS 覆盖；置空则跳过)
if [ -z "${GENERAL_TASKS+x}" ]; then
    GENERAL_TASKS="gpqa mmlu_pro humaneval"
fi

if [ -n "$GENERAL_TASKS" ]; then
    echo "Running SimpleEvals ($GENERAL_TASKS)..."
    SIMPLE_OUTPUT_DIR="simple-evals/data/eval/${MODEL_BASE_NAME}${SUFFIX}"
    mkdir -p $SIMPLE_OUTPUT_DIR
    python -m simple-evals.simple_evals \
        --model_name_or_path $MODEL_NAME \
        --base_url $SERVER_URL \
        --max_tokens 8192 \
        --tasks $GENERAL_TASKS \
        --output_path $SIMPLE_OUTPUT_DIR/metrics.csv
else
    echo "Skipping SimpleEvals because GENERAL_TASKS is empty."
    SIMPLE_OUTPUT_DIR=""
fi

# Upload results to Weights & Biases
echo "Uploading results to Weights & Biases..."
if [ -n "$WANDB_ID" ]; then
    COLLECT_PATHS=()
    if [ -n "$MATH_OUTPUT_DIR" ] && [ -d "$MATH_OUTPUT_DIR" ]; then
        COLLECT_PATHS+=("$MATH_OUTPUT_DIR")
    fi
    if [ -n "$SIMPLE_OUTPUT_DIR" ] && [ -d "$SIMPLE_OUTPUT_DIR" ]; then
        COLLECT_PATHS+=("$SIMPLE_OUTPUT_DIR")
    fi
    if [ ${#COLLECT_PATHS[@]} -eq 0 ]; then
        echo "No eval outputs found, skip wandb upload."
    else
        python wandb_summary.py \
            --collect_paths "${COLLECT_PATHS[@]}" \
            --wandb_id $WANDB_ID \
            --wandb_project "oat-game-eval" \
            --wandb_org "stlm" \
            --wandb_run_name $WANDB_GROUP \
            --step $STEP
    fi
else
    echo "WANDB_ID empty, skip wandb upload."
fi

echo "Finished all evaluations successfully!"

stop_server
