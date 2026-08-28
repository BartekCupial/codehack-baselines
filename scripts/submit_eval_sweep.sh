#!/usr/bin/env bash
set -euo pipefail

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
REPO_DIR="${CODEHACK_REPO_DIR:-$SUBMIT_DIR}"
REPO_DIR="$(cd -- "$REPO_DIR" && pwd)"
SCRIPT_DIR="$REPO_DIR/scripts"

MODELS=(
    gemma3_1b
    gemma3_4b
    gemma3_12b
    gemma3_27b
    gemma4_e2b
    gemma4_e4b
    gemma4_31b
    qwen3p5_4b
    qwen3p5_9b
    qwen3p5_27b
    llama3p2_1b_instruct
    llama3p2_3b_instruct
    llama3p1_8b_instruct
    llama3p3_70b_instruct
    gpt_oss_120b
)

VARIANTS=(skills primitives mixed)
TWO_GPU_MODELS=(gpt_oss_120b llama3p3_70b_instruct)

# Space-separated subsets to submit. Seeds stay keyed on each model's and
# variant's position in the lists above, so filtering never shifts them.
ONLY_MODELS="${ONLY_MODELS:-}"
ONLY_VARIANTS="${ONLY_VARIANTS:-}"

JOBS_PER_EVAL="${JOBS_PER_EVAL:-8}"
EPISODES_PER_JOB="${EPISODES_PER_JOB:-8}"
EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-8}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-results}"
EVAL_MAX_EPISODE_STEPS="${EVAL_MAX_EPISODE_STEPS:-5000}"
EVAL_THINKING="${EVAL_THINKING:-False}"
EVAL_USE_CHAR_XML_TAGS="${EVAL_USE_CHAR_XML_TAGS:-False}"
EVAL_WANDB="${EVAL_WANDB:-True}"
EVAL_WANDB_USER="${EVAL_WANDB_USER:-ideas-ncbr}"
EVAL_SEED_BASE="${EVAL_SEED_BASE:-100000}"
EVAL_DONE_MARKER="${EVAL_DONE_MARKER:-codehack_averaged_stats.json}"

SBATCH_NODES="${SBATCH_NODES:-1}"
SBATCH_NTASKS="${SBATCH_NTASKS:-1}"
SBATCH_TIME="${SBATCH_TIME:-00-23:59:59}"
SBATCH_CPUS_PER_TASK="${SBATCH_CPUS_PER_TASK:-12}"
SBATCH_MEM="${SBATCH_MEM:-100G}"
SBATCH_LOG_DIR="${SBATCH_LOG_DIR:-$REPO_DIR/slurm_output}"
SBATCH_OUTPUT_PATTERN="${SBATCH_OUTPUT_PATTERN:-$SBATCH_LOG_DIR/%x-%A-%a.out}"
SBATCH_ERROR_PATTERN="${SBATCH_ERROR_PATTERN:-$SBATCH_OUTPUT_PATTERN}"
SBATCH_GRES_PREFIX="${SBATCH_GRES_PREFIX:-gpu}"

SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-}"
SBATCH_PARTITION="${SBATCH_PARTITION:-}"
SBATCH_QOS="${SBATCH_QOS:-}"
SBATCH_EXTRA_ARGS="${SBATCH_EXTRA_ARGS:-}"

DRY_RUN=0

usage() {
    cat <<USAGE
Usage: $(basename "$0") [--dry-run]

Submits one Slurm array per model/variant/thinking mode. Each array has
${JOBS_PER_EVAL} tasks and each task runs ${EPISODES_PER_JOB} CodeHack episode(s).

Reasoning models (qwen3p5_*, gemma4_*, gpt_oss_*) always run with thinking
enabled; qwen3p5_4b runs both thinking and non-thinking.

Seeds are derived from the model/variant pair. Existing result directories are
matched against those seeds via their config.yaml, and only the tasks whose seed
has no run with \${EVAL_DONE_MARKER} are (re)submitted.

Environment knobs:
  ONLY_MODELS            Optional space-separated subset of MODELS
  ONLY_VARIANTS          Optional space-separated subset of VARIANTS
  JOBS_PER_EVAL          Default: ${JOBS_PER_EVAL}
  EPISODES_PER_JOB       Default: ${EPISODES_PER_JOB}
  EVAL_NUM_WORKERS       Default: ${EVAL_NUM_WORKERS}
  EVAL_THINKING          Default: ${EVAL_THINKING} (models without a forced mode)
  EVAL_DONE_MARKER       Default: ${EVAL_DONE_MARKER}
  EVAL_OUTPUT_DIR        Default: ${EVAL_OUTPUT_DIR}
  EVAL_WANDB             Default: ${EVAL_WANDB}
  EVAL_WANDB_USER        Default: ${EVAL_WANDB_USER}
  SBATCH_NODES           Default: ${SBATCH_NODES}
  SBATCH_NTASKS          Default: ${SBATCH_NTASKS}
  SBATCH_TIME            Default: ${SBATCH_TIME}
  SBATCH_CPUS_PER_TASK   Default: ${SBATCH_CPUS_PER_TASK}
  SBATCH_MEM             Default: ${SBATCH_MEM}
  SBATCH_LOG_DIR         Default: ${SBATCH_LOG_DIR}
  SBATCH_OUTPUT_PATTERN  Default: ${SBATCH_OUTPUT_PATTERN}
  SBATCH_ERROR_PATTERN   Default: ${SBATCH_ERROR_PATTERN}
  SBATCH_GRES_PREFIX     Default: ${SBATCH_GRES_PREFIX} (for --gres=\${prefix}:\${gpus})
  SBATCH_ACCOUNT         Optional
  SBATCH_PARTITION       Optional
  SBATCH_QOS             Optional
  SBATCH_EXTRA_ARGS      Optional extra sbatch flags
USAGE
}

while (($# > 0)); do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

contains() {
    local needle="$1"
    shift
    local item
    for item in "$@"; do
        [[ "$item" == "$needle" ]] && return 0
    done
    return 1
}

# gemma4_31b generates about 15 tok/s on a single GPU, too slow to finish a
# thinking episode within the wall time, so it gets a second GPU when thinking
# is on. Without thinking its episodes are short enough for one.
gpus_for_model() {
    local model="$1"
    local thinking="$2"
    if contains "$model" "${TWO_GPU_MODELS[@]}"; then
        echo 2
    elif [[ "$model" == gemma4_31b && "$thinking" == True ]]; then
        echo 2
    else
        echo 1
    fi
}

thinking_modes_for_model() {
    local model="$1"
    case "$model" in
        qwen3p5_4b) echo "True False" ;;
        qwen3p5_*|gemma4_*|gpt_oss_*) echo True ;;
        *) echo "$EVAL_THINKING" ;;
    esac
}

seed_of_run() {
    awk '
        /^vllm:/ { in_vllm = 1; next }
        /^[^[:space:]]/ { in_vllm = 0 }
        in_vllm && $1 == "seed:" { print $2; exit }
    ' "$1"
}

# Task ids whose seed has no completed run yet. A run counts as complete only
# once it has written its averaged-stats file; runs that died mid-way leave a
# timestamped directory behind and must be redone.
missing_task_ids() {
    local experiment="$1"
    local seed_base="$2"
    local marker seed task_id
    local -A done_seeds=()
    local ids=()

    for marker in "$RESULTS_ROOT/$experiment"/*/"$EVAL_DONE_MARKER"; do
        [[ -f "$marker" ]] || continue
        [[ -f "${marker%/*}/config.yaml" ]] || continue
        seed="$(seed_of_run "${marker%/*}/config.yaml")"
        [[ -n "$seed" ]] && done_seeds["$seed"]=1
    done

    for ((task_id = 0; task_id < JOBS_PER_EVAL; task_id++)); do
        [[ -n "${done_seeds[$((seed_base + task_id))]:-}" ]] || ids+=("$task_id")
    done

    (IFS=,; echo "${ids[*]-}")
}

require_policy_configs() {
    local missing=0
    local model
    for model in "${MODELS[@]}"; do
        if [[ ! -f "$REPO_DIR/codehack_baselines/configs/policies/${model}.yaml" ]]; then
            echo "Missing policy config: codehack_baselines/configs/policies/${model}.yaml" >&2
            missing=1
        fi
    done
    if ((missing)); then
        exit 1
    fi
}

run_worker() {
    cd "$REPO_DIR"
    export EVAL_JOB_INDEX="${SLURM_ARRAY_TASK_ID:-0}"
    export EVAL_SEED="$((EVAL_SEED_BASE + EVAL_JOB_INDEX))"
    exec bash "$SCRIPT_DIR/run_eval.sh" "$EVAL_VARIANT"
}

if [[ "${CODEHACK_EVAL_SWEEP_WORKER:-0}" == "1" ]]; then
    run_worker
fi

require_policy_configs
mkdir -p "$SBATCH_LOG_DIR"

RESULTS_ROOT="$EVAL_OUTPUT_DIR"
[[ "$RESULTS_ROOT" == /* ]] || RESULTS_ROOT="$REPO_DIR/$RESULTS_ROOT"

if ((DRY_RUN == 0)) && ! command -v sbatch >/dev/null 2>&1; then
    echo "sbatch not found. Re-run on a Slurm login node, or use --dry-run to inspect commands." >&2
    exit 1
fi

submitted=0
skipped=0
model_idx=0

if [[ -n "$ONLY_MODELS" ]]; then
    read -r -a only_models <<< "$ONLY_MODELS"
    for model in "${only_models[@]}"; do
        contains "$model" "${MODELS[@]}" || { echo "ONLY_MODELS: unknown model '$model'" >&2; exit 2; }
    done
fi

if [[ -n "$ONLY_VARIANTS" ]]; then
    read -r -a only_variants <<< "$ONLY_VARIANTS"
    for variant in "${only_variants[@]}"; do
        contains "$variant" "${VARIANTS[@]}" || { echo "ONLY_VARIANTS: unknown variant '$variant'" >&2; exit 2; }
    done
fi

for model in "${MODELS[@]}"; do
    if [[ -n "$ONLY_MODELS" ]] && ! contains "$model" "${only_models[@]}"; then
        model_idx=$((model_idx + 1))
        continue
    fi
    read -r -a thinking_modes <<< "$(thinking_modes_for_model "$model")"
    variant_idx=0
    for variant in "${VARIANTS[@]}"; do
        # Keyed on model/variant only, so seeds stay stable as thinking modes
        # are added and keep matching the runs of earlier sweeps.
        seed_base=$((EVAL_SEED_BASE + (model_idx * ${#VARIANTS[@]} + variant_idx) * 1000))
        variant_idx=$((variant_idx + 1))
        if [[ -n "$ONLY_VARIANTS" ]] && ! contains "$variant" "${only_variants[@]}"; then
            continue
        fi
        for thinking in "${thinking_modes[@]}"; do
            gpus="$(gpus_for_model "$model" "$thinking")"
            job_name="eval_${model}_${variant}_thinking_${thinking}"
            experiment="zero_shot_${model}_codehack_score_${variant}_thinking_${thinking}_use_char_xml_tags_${EVAL_USE_CHAR_XML_TAGS}_max_ep_${EVAL_MAX_EPISODE_STEPS}"

            task_ids="$(missing_task_ids "$experiment" "$seed_base")"
            if [[ -z "$task_ids" ]]; then
                echo "Skipping ${job_name}: all ${JOBS_PER_EVAL} seeds already complete."
                skipped=$((skipped + 1))
                continue
            fi
            if [[ "$task_ids" != "$(seq -s, 0 $((JOBS_PER_EVAL - 1)))" ]]; then
                echo "Resuming ${job_name}: missing seeds for task(s) ${task_ids}."
            fi

            sbatch_args=(
                --job-name="$job_name"
                --array="$task_ids"
                --output="$SBATCH_OUTPUT_PATTERN"
                --error="$SBATCH_ERROR_PATTERN"
                --nodes="$SBATCH_NODES"
                --ntasks="$SBATCH_NTASKS"
                --gres="${SBATCH_GRES_PREFIX}:${gpus}"
                --cpus-per-task="$SBATCH_CPUS_PER_TASK"
                --mem="$SBATCH_MEM"
                --time="$SBATCH_TIME"
                --chdir="$REPO_DIR"
                --export="ALL,CODEHACK_REPO_DIR=${REPO_DIR},CODEHACK_EVAL_SWEEP_WORKER=1,EVAL_POLICY=${model},EVAL_VARIANT=${variant},EVAL_TENSOR_PARALLEL_SIZE=${gpus},EVAL_EPISODES=${EPISODES_PER_JOB},EVAL_NUM_WORKERS=${EVAL_NUM_WORKERS},EVAL_OUTPUT_DIR=${EVAL_OUTPUT_DIR},EVAL_MAX_EPISODE_STEPS=${EVAL_MAX_EPISODE_STEPS},EVAL_THINKING=${thinking},EVAL_USE_CHAR_XML_TAGS=${EVAL_USE_CHAR_XML_TAGS},EVAL_WANDB=${EVAL_WANDB},EVAL_WANDB_USER=${EVAL_WANDB_USER},EVAL_SEED_BASE=${seed_base},EVAL_EXPERIMENT=${experiment}"
            )

            [[ -n "$SBATCH_ACCOUNT" ]] && sbatch_args+=(--account="$SBATCH_ACCOUNT")
            [[ -n "$SBATCH_PARTITION" ]] && sbatch_args+=(--partition="$SBATCH_PARTITION")
            [[ -n "$SBATCH_QOS" ]] && sbatch_args+=(--qos="$SBATCH_QOS")
            if [[ -n "$SBATCH_EXTRA_ARGS" ]]; then
                read -r -a extra_args <<< "$SBATCH_EXTRA_ARGS"
                sbatch_args+=("${extra_args[@]}")
            fi

            if ((DRY_RUN)); then
                printf 'sbatch'
                printf ' %q' "${sbatch_args[@]}" "$0"
                printf '\n'
            else
                sbatch "${sbatch_args[@]}" "$0"
            fi
            submitted=$((submitted + 1))
        done
    done
    model_idx=$((model_idx + 1))
done

echo "Prepared ${submitted} Slurm arrays (${skipped} skipped as complete) out of $((submitted + skipped)) model/variant/thinking combinations, up to ${JOBS_PER_EVAL} tasks each, ${EPISODES_PER_JOB} episodes per task."
