#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_NAME="$(basename "$0")"
source "$SCRIPT_DIR/codehack_variant.sh"
parse_codehack_variant "$@"

SFT_TRAIN_DATA="${SFT_TRAIN_DATA:-/scratch/gpfs/KARTHIKN/bc6374/vllm-ppo/results/zero_shot_gemma4_31b_ncw_score_${CODEHACK_VARIANT}_thinking_True_use_char_xml_tags_False_max_ep_5000}"

module load cudatoolkit/12.9
module load proxy/default
export VLLM_USE_FLASHINFER_SAMPLER=0

python3 -u train_sft.py \
    +experiment=train_sft_codehack \
    common.with_wandb=True \
    common.wandb_user=ideas-ncbr \
    policies=llama3p1_8b_instruct \
    envs.codehack_kwargs.primitives="${CODEHACK_PRIMITIVES}" \
    envs.codehack_kwargs.max_strategy_steps=100000 \
    strategies="${CODEHACK_STRATEGIES}" \
    common.experiment="sft_llama3p1_8b_instruct_ncw_${CODEHACK_VARIANT}_think_False_xml_tags_False_kl_0.0_max_ep_5000" \
    vllm.chat_template_kwargs.enable_thinking=False \
    envs.codehack_kwargs.max_episode_steps=5000 \
    envs.codehack_kwargs.use_char_xml_tags=False \
    eval.num_episodes.codehack=32 \
    train.beta=0.0 \
    train.per_device_train_batch_size=2 \
    agent.actor.sampling_params.max_tokens=32 \
    train.sft_train_data="$SFT_TRAIN_DATA" \
    envs.codehack_kwargs.monitor=False \
    "tasks.codehack_tasks=[NetHackScore-v0]" \
    "${CODEHACK_EXTRA_ARGS[@]}"
