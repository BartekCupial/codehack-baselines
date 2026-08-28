#!/usr/bin/env bash
# Cancel eval jobs that finished their work but never exited.
#
# wandb-core can complete its teardown without exiting, leaving the job parked
# on a GPU until the time limit. Such a job has written its averaged-stats file
# and has produced no log output since. run_eval.sh now logs offline, so this
# only matters for jobs started before that change.
#
# Dry run by default; pass --cancel to act.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${CODEHACK_REPO_DIR:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
LOG_DIR="${SBATCH_LOG_DIR:-$REPO_DIR/slurm_output}"
IDLE_MINUTES="${IDLE_MINUTES:-5}"
DONE_MARKER="${EVAL_DONE_MARKER:-codehack_averaged_stats.json}"

CANCEL=0
[[ "${1:-}" == "--cancel" ]] && CANCEL=1

cd "$REPO_DIR"
now="$(date +%s)"
victims=()

while IFS='|' read -r job_id job_name; do
    [[ -n "$job_id" ]] || continue
    log="$LOG_DIR/${job_name}-${job_id%_*}-${job_id#*_}.out"
    [[ -f "$log" ]] || continue

    marker="$(grep -o "results/[^ ]*/${DONE_MARKER}" "$log" | tail -1 || true)"
    [[ -n "$marker" && -f "$marker" ]] || continue

    idle=$(( (now - $(stat -c %Y "$log")) / 60 ))
    ((idle >= IDLE_MINUTES)) || continue

    printf '%-14s %-44s idle %sm\n' "$job_id" "$job_name" "$idle"
    victims+=("$job_id")
done < <(squeue -u "$USER" -t RUNNING -h -o '%i|%j')

if ((${#victims[@]} == 0)); then
    echo "No finished-but-hung jobs found."
    exit 0
fi

if ((CANCEL)); then
    scancel "${victims[@]}"
    echo "Cancelled ${#victims[@]} job(s); their results were already on disk."
else
    echo
    echo "Found ${#victims[@]} finished-but-hung job(s). Re-run with --cancel to stop them."
fi
