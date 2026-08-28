#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_NAME="$(basename "$0")"
source "$SCRIPT_DIR/codehack_variant.sh"
parse_codehack_variant "$@"

EVAL_POLICY="${EVAL_POLICY:-llama3p1_8b_instruct}"
EVAL_TENSOR_PARALLEL_SIZE="${EVAL_TENSOR_PARALLEL_SIZE:-1}"
EVAL_EPISODES="${EVAL_EPISODES:-8}"
EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-8}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-results}"
EVAL_MAX_EPISODE_STEPS="${EVAL_MAX_EPISODE_STEPS:-5000}"
EVAL_NUM_RECENT_OBSERVATIONS="${EVAL_NUM_RECENT_OBSERVATIONS:-2}"
EVAL_THINKING="${EVAL_THINKING:-False}"
EVAL_USE_CHAR_XML_TAGS="${EVAL_USE_CHAR_XML_TAGS:-False}"
EVAL_SAVE_TTYREC_EVERY="${EVAL_SAVE_TTYREC_EVERY:-1}"
EVAL_JOB_INDEX="${EVAL_JOB_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
EVAL_SEED="${EVAL_SEED:-$((100000 + EVAL_JOB_INDEX))}"
EVAL_WANDB="${EVAL_WANDB:-True}"
EVAL_WANDB_USER="${EVAL_WANDB_USER:-ideas-ncbr}"
# wandb-core can finish its teardown yet never exit, leaving the job alive on a
# GPU long after the results are written. Logging offline avoids that shutdown
# path entirely; push the runs afterwards with scripts/sync_wandb_runs.sh.
WANDB_MODE="${WANDB_MODE:-offline}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
EVAL_EXPERIMENT="${EVAL_EXPERIMENT:-zero_shot_${EVAL_POLICY}_codehack_score_${CODEHACK_VARIANT}_thinking_${EVAL_THINKING}_use_char_xml_tags_${EVAL_USE_CHAR_XML_TAGS}_max_ep_${EVAL_MAX_EPISODE_STEPS}_job_${EVAL_JOB_INDEX}}"

module load cudatoolkit/12.9
module load proxy/default
export VLLM_USE_FLASHINFER_SAMPLER=0
export WANDB_MODE HF_HUB_OFFLINE

python3 -u eval.py \
    +experiment=debug_eval_zero_shot_codehack_vllm \
    vllm.tensor_parallel_size="${EVAL_TENSOR_PARALLEL_SIZE}" \
    common.with_wandb="${EVAL_WANDB}" \
    common.wandb_user="${EVAL_WANDB_USER}" \
    common.experiment="${EVAL_EXPERIMENT}" \
    policies="${EVAL_POLICY}" \
    strategies="${CODEHACK_STRATEGIES}" \
    envs.codehack_kwargs.primitives="${CODEHACK_PRIMITIVES}" \
    vllm.chat_template_kwargs.enable_thinking="${EVAL_THINKING}" \
    exp_manager.num_eval_workers="${EVAL_NUM_WORKERS}" \
    "exp_manager.output_dir=${EVAL_OUTPUT_DIR}" \
    envs.codehack_kwargs.use_char_xml_tags="${EVAL_USE_CHAR_XML_TAGS}" \
    envs.codehack_kwargs.monitor=False \
    eval.num_episodes.codehack="${EVAL_EPISODES}" \
    envs.codehack_kwargs.max_episode_steps="${EVAL_MAX_EPISODE_STEPS}" \
    envs.codehack_kwargs.num_recent_observations="${EVAL_NUM_RECENT_OBSERVATIONS}" \
    envs.codehack_kwargs.save_ttyrec_every="${EVAL_SAVE_TTYREC_EVERY}" \
    envs.env_kwargs.seed="${EVAL_SEED}" \
    vllm.seed="${EVAL_SEED}" \
    "tasks.codehack_tasks=[NetHackScore-v0]" \
    lora.enabled=False \
    "${CODEHACK_EXTRA_ARGS[@]}"
