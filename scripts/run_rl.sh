#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# sbatch copies this file into /var/spool, so BASH_SOURCE is no longer scripts/.
if [[ ! -f "$SCRIPT_DIR/codehack_variant.sh" ]]; then
    SCRIPT_DIR="$(cd -- "${CODEHACK_REPO_DIR:-${SLURM_SUBMIT_DIR:?}}/scripts" && pwd)"
fi
SCRIPT_NAME="$(basename "$0")"
source "$SCRIPT_DIR/codehack_variant.sh"
parse_codehack_variant "$@"

module load cudatoolkit/12.9
module load proxy/default
export VLLM_USE_FLASHINFER_SAMPLER=0

python3 -u train_rl.py \
    +experiment=train_rl_codehack \
    common.with_wandb=True \
    common.wandb_user=ideas-ncbr \
    policies=llama3p1_8b_instruct \
    critics=llama3p2_1b_instruct \
    strategies="${CODEHACK_STRATEGIES}" \
    envs.codehack_kwargs.primitives="${CODEHACK_PRIMITIVES}" \
    envs.codehack_kwargs.max_strategy_steps=100000 \
    common.experiment="rl_base_llama3p1_8b_instruct_codehack_score_${CODEHACK_VARIANT}_think_False_xml_tags_False_kl_0.0_max_ep_5000" \
    vllm.chat_template_kwargs.enable_thinking=False \
    envs.codehack_kwargs.max_episode_steps=5000 \
    envs.codehack_kwargs.use_char_xml_tags=False \
    envs.codehack_kwargs.monitor=True \
    envs.codehack_kwargs.num_recent_observations=2 \
    train.beta=0.0 \
    agent.actor.sampling_params.max_tokens=32 \
    train.on_policy=False \
    train.policy.lr=2e-6 \
    train.value.lr=2e-6 \
    train.lam=0.95 \
    train.per_device_train_batch_size=8 \
    train.entropy_coef=0.0 \
    train.cliprange_upper=0.2 \
    train.shared_policy_value_model=False \
    "tasks.codehack_tasks=[NetHackScore-v0]" \
    train.local_rollout_batch_size=32 \
    exp_manager.steps_per_rollout=16 \
    "${CODEHACK_EXTRA_ARGS[@]}"
