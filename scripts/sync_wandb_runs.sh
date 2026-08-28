#!/usr/bin/env bash
# Upload the offline runs produced by run_eval.sh (see WANDB_MODE there).
# Run this from a login node, where the network is reachable without the proxy
# module. Already-synced runs are skipped.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${CODEHACK_REPO_DIR:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
WANDB_DIR="${WANDB_DIR:-$REPO_DIR/wandb}"

if [[ ! -d "$WANDB_DIR" ]]; then
    echo "No wandb directory at $WANDB_DIR" >&2
    exit 1
fi

pending=$(find "$WANDB_DIR" -maxdepth 1 -type d -name 'offline-run-*' | wc -l)
echo "Offline run directories: ${pending}"

wandb sync --sync-all --include-offline --no-include-synced --mark-synced "$WANDB_DIR" "$@"
