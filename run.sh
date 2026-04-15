#!/bin/bash

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    . "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate "${CONDA_ENV:-stratagem}"

export LD_LIBRARY_PATH=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"):$LD_LIBRARY_PATH
export NCCL_CUMEM_ENABLE=0
export LP_DEBUG=1
export LP_LOG_LEVEL=DEBUG

if [ -n "${WANDB_API_KEY:-}" ]; then
    wandb login "$WANDB_API_KEY"
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
PRETRAIN=${PRETRAIN:-Qwen/Qwen3-4B-Base}
WB_PROJECT=${WB_PROJECT:-stratagem}
WB_RUN_NAME=${WB_RUN_NAME:-stratagem-qwen3-4b-base-sim-xv}
TAM_SCORING_BACKEND=${TAM_SCORING_BACKEND:-openai}
TAM_SAMPLE_RATE=${TAM_SAMPLE_RATE:-1}
TAM_BETA=${TAM_BETA:-0}

python train_spiral.py \
    --env_ids SimpleNegotiation-v1 \
    --use_llm_obs_wrappers True \
    --eval_env_ids \
    --eval_use_llm_obs_wrappers \
    --eval_split aime \
    --gamma 1 \
    --gpus 2 \
    --gradient-checkpointing \
    --num_samples 1 \
    --rollout_batch_size 32 \
    --dump_game_state_every 1 \
    --num_envs 1 \
    --rollout_batch_size_per_device 16 \
    --pi_buffer_maxlen_per_device 16 \
    --pretrain "$PRETRAIN" \
    --enable_prefix_caching \
    --collocate \
    --vllm_sleep \
    --vllm_gpu_ratio 0.45 \
    --rnd-seed \
    --learning_rate 0.000001 \
    --lr_scheduler constant \
    --lr_warmup_ratio 0 \
    --num_ppo_epochs 2 \
    --train_batch_size 32 \
    --train_batch_size_per_device 1 \
    --beta 0 \
    --max_model_len 12800 \
    --generate_max_length 4096 \
    --max_context_length 32768 \
    --temperature 1.0 \
    --top_p 1 \
    --eval_steps 32 \
    --save_steps 32 \
    --save_ckpt \
    --eval_games 16 \
    --eval_temperature 0.6 \
    --eval_top_p 0.95 \
    --eval_generate_max_length 4096 \
    --max_train 51200 \
    --max_save_num 40 \
    --use-wb \
    --wb-run-name "$WB_RUN_NAME" \
    --wb_project "$WB_PROJECT" \
    --tam_enable \
    --tam_scoring_backend "$TAM_SCORING_BACKEND" \
    --tam_sample_rate "$TAM_SAMPLE_RATE" \
    --tam_beta "$TAM_BETA" \
    ${RESUME_DIR:+--resume_dir $RESUME_DIR} \
    ${RESUME_TAG:+--resume_tag $RESUME_TAG}
