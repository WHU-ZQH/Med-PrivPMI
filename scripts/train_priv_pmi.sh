#!/bin/bash
# Parameterized 1-Click Training + FSDP Merge + Trajectory Soup + CoT Evaluation for Med-PrivPMI!
#
# Examples:
#   1) Reproduce flagship 4B Priv-PMI (96 steps + Soup -> 74.41~74.56 Total / 66.47 Macro):
#        MODEL_PATH=/path/to/Qwen3-VL-4B-Instruct \
#        TRAIN_PQ=/path/to/train_pmv_nostrat_self4b.parquet \
#        EVAL_DATA=/path/to/medical_multimodel_evaluation_data.json \
#        TAG=Qwen3VL4B-PrivPMI-96 STEPS=96 PMI_COEF=0.25 KL_COEF=0.05 \
#        bash scripts/train_priv_pmi.sh
#
#   2) Pure GRPO Baseline (exact same setup, PMI_COEF=0.0):
#        TAG=Qwen3VL4B-PureGRPO-96 STEPS=96 PMI_COEF=0.0 KL_COEF=0.04 \
#        bash scripts/train_priv_pmi.sh
#
#   3) Cross-Model Scaling (Qwen3-VL-8B-Instruct or Qwen2.5-VL-7B-Instruct):
#        MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct \
#        TAG=Qwen3VL8B-PrivPMI-48 STEPS=48 PMI_COEF=0.25 KL_COEF=0.05 GPU_MEM_UTIL=0.50 \
#        bash scripts/train_priv_pmi.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH=/path/to/base_vlm}"
TRAIN_PQ="${TRAIN_PQ:?Please set TRAIN_PQ=/path/to/train_pmv_nostrat_self4b.parquet}"
EVAL_DATA="${EVAL_DATA:-}"

TAG="${TAG:-Med-PrivPMI-4B}"
PMI_COEF="${PMI_COEF:-0.25}"
PMI_TAU="${PMI_TAU:-0.25}"
PMI_CLIP="${PMI_CLIP:-2.0}"
KL_COEF="${KL_COEF:-0.05}"
STEPS="${STEPS:-96}"
SAVE_FREQ="${SAVE_FREQ:-24}"
NGPUS="${NGPUS:-8}"
MAX_TOK_PER_GPU="${MAX_TOK_PER_GPU:-12288}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.55}"

WORK_DIR="${WORK_DIR:-$REPO_ROOT/work}"
CKPT_DIR="$WORK_DIR/checkpoints/${TAG}"
ROLLOUT_DIR="$WORK_DIR/rollouts/${TAG}"
OUT_DIR="$WORK_DIR/eval_results"
LOG_DIR="$WORK_DIR/logs"
REWARD_PY="$REPO_ROOT/scripts/med_cot_reward_v8_truecot.py"
mkdir -p "$CKPT_DIR" "$ROLLOUT_DIR" "$OUT_DIR" "$LOG_DIR"

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=1
export PYTHONPATH="$REPO_ROOT/train:${PYTHONPATH:-}"
unset VLLM_ATTENTION_BACKEND

export MED_OPSD_HYBRID_GRPO_COEF=1.0
export MED_OPSD_VOPD_COEF=0.0
export MED_OPSD_TAIL_TOKENS=24
export MED_OPSD_PMI_V2=0
export MED_OPSD_PMI_COEF="$PMI_COEF"
export MED_OPSD_PMI_TAU="$PMI_TAU"
export MED_OPSD_PMI_CLIP="$PMI_CLIP"

MAX_PROMPT_LENGTH=4096
MAX_RESPONSE_LENGTH=768
MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))

echo "[$(date)] === TRAIN $TAG | MODEL=$(basename "$MODEL_PATH") | PMI=$PMI_COEF | KL=$KL_COEF | STEPS=$STEPS ==="
cd "$REPO_ROOT/train"
python3 -m verl.trainer.main_ppo --config-name vopd \
    data.train_files="[\"${TRAIN_PQ}\"]" \
    data.val_files="[]" \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=16 \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.truncation=error \
    data.shuffle=True \
    data.trust_remote_code=True \
    data.return_multi_modal_inputs=True \
    data.image_key=images \
    data.train_batch_size=128 \
    data.dataloader_num_workers=8 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
    actor_rollout_ref.actor.optim.min_lr_ratio=0.05 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=8 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOK_PER_GPU \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL_COEF \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.policy_loss.loss_mode=vopd \
    actor_rollout_ref.actor.calculate_entropy=False \
    actor_rollout_ref.actor.self_distillation.distillation_topk=100 \
    actor_rollout_ref.actor.self_distillation.max_reprompt_len=8192 \
    actor_rollout_ref.actor.self_distillation.is_clip=2.0 \
    actor_rollout_ref.actor.self_distillation.teacher_always_on=True \
    actor_rollout_ref.actor.self_distillation.teacher_model_source=fixed \
    actor_rollout_ref.actor.self_distillation.teacher_model_path="$MODEL_PATH" \
    actor_rollout_ref.actor.self_distillation.teacher_regularization=ema \
    actor_rollout_ref.actor.self_distillation.teacher_update_rate=0.0 \
    actor_rollout_ref.actor.self_distillation.teacher_image_key=bbox_images \
    actor_rollout_ref.actor.self_distillation.alpha=0.5 \
    actor_rollout_ref.actor.self_distillation.include_environment_feedback=False \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=2.0 \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=True \
    algorithm.use_kl_in_reward=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM_UTIL \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.pass_config.fuse_allreduce_rms=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.kernel_config.enable_flashinfer_autotune=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False \
    actor_rollout_ref.rollout.response_length=$MAX_RESPONSE_LENGTH \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    reward_model.enable=False \
    critic.model.path="$MODEL_PATH" \
    reward_model.use_reward_loop=False \
    custom_reward_function.path="$REWARD_PY" \
    custom_reward_function.name=compute_score \
    trainer.project_name=MED-PRIV-PMI \
    trainer.group_name="$TAG" \
    trainer.experiment_name="$TAG" \
    trainer.logger='["console"]' \
    trainer.n_gpus_per_node=$NGPUS \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.test_freq=-1 \
    trainer.max_actor_ckpt_to_keep=null \
    trainer.total_epochs=10 \
    trainer.total_training_steps=$STEPS \
    trainer.resume_mode=auto \
    trainer.val_before_train=False \
    trainer.default_local_dir="$CKPT_DIR" \
    trainer.rollout_data_dir="$ROLLOUT_DIR" \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="$REPO_ROOT/train" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V1='"1"' \
    +ray_kwargs.ray_init.runtime_env.env_vars.MED_OPSD_HYBRID_GRPO_COEF='"1.0"' \
    +ray_kwargs.ray_init.runtime_env.env_vars.MED_OPSD_VOPD_COEF='"0.0"' \
    +ray_kwargs.ray_init.runtime_env.env_vars.MED_OPSD_TAIL_TOKENS='"24"' \
    +ray_kwargs.ray_init.runtime_env.env_vars.MED_OPSD_PMI_V2='"0"' \
    +ray_kwargs.ray_init.runtime_env.env_vars.MED_OPSD_PMI_COEF="\"${PMI_COEF}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.MED_OPSD_PMI_TAU="\"${PMI_TAU}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.MED_OPSD_PMI_CLIP="\"${PMI_CLIP}\""

echo "[$(date)] === MERGING FSDP CHECKPOINTS ==="
for STEP_DIR in $(ls -d "$CKPT_DIR"/global_step_* 2>/dev/null | sort -V); do
    if [ -d "$STEP_DIR/actor" ] && [ ! -f "$STEP_DIR/config.json" ]; then
        python3 -m verl.model_merger merge --backend fsdp --local_dir "$STEP_DIR/actor" --target_dir "$STEP_DIR"
    fi
done

# Build same-trajectory Model Soup if >= 3 saved steps (e.g., 48 + 72 + 96)
ALL_STEPS=($(ls -d "$CKPT_DIR"/global_step_* 2>/dev/null | sort -V))
N_STEPS=${#ALL_STEPS[@]}
if [ "$N_STEPS" -ge 3 ]; then
    SOUP_DIR="$WORK_DIR/checkpoints/SOUP-${TAG}"
    if [ ! -f "$SOUP_DIR/config.json" ]; then
        python3 "$REPO_ROOT/scripts/merge_model_soup.py" \
            --ckpts "${ALL_STEPS[$((N_STEPS - 3))]}" "${ALL_STEPS[$((N_STEPS - 2))]}" "${ALL_STEPS[$((N_STEPS - 1))]}" \
            --weights 1 1 1 --out_dir "$SOUP_DIR"
    fi
fi

# Optional: Run single-GPU tp=1 CoT evaluation on final checkpoint (and Soup if built)
if [ -n "$EVAL_DATA" ] && [ -f "$EVAL_DATA" ]; then
    FINAL_STEP="${ALL_STEPS[$((N_STEPS - 1))]}"
    echo "[$(date)] === EVALUATING FINAL CHECKPOINT: $FINAL_STEP ==="
    CUDA_VISIBLE_DEVICES=0 python3 "$REPO_ROOT/eval/eval_v3.py" \
        --data_path "$EVAL_DATA" --model_path "$FINAL_STEP" \
        --output_path "$OUT_DIR/${TAG}_$(basename "$FINAL_STEP")_v3.json" --tensor_parallel_size 1
    if [ -f "$WORK_DIR/checkpoints/SOUP-${TAG}/config.json" ]; then
        echo "[$(date)] === EVALUATING SOUP: SOUP-${TAG} ==="
        CUDA_VISIBLE_DEVICES=0 python3 "$REPO_ROOT/eval/eval_v3.py" \
            --data_path "$EVAL_DATA" --model_path "$WORK_DIR/checkpoints/SOUP-${TAG}" \
            --output_path "$OUT_DIR/SOUP-${TAG}_v3.json" --tensor_parallel_size 1
    fi
fi
echo "[$(date)] === DONE: $TAG ==="
