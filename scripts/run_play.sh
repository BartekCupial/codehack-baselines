#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_NAME="$(basename "$0")"
source "$SCRIPT_DIR/codehack_variant.sh"
parse_codehack_variant "$@"

CODEHACK_PLAY_STRATEGY_ARGS=()
if [[ "$CODEHACK_VARIANT" == "primitives" ]]; then
    CODEHACK_PLAY_STRATEGY_ARGS=("envs.codehack_kwargs.strategies=[]")
fi

python3 -u play.py \
    +envs=codehack \
    envs.codehack_kwargs.primitives="${CODEHACK_PRIMITIVES}" \
    "${CODEHACK_PLAY_STRATEGY_ARGS[@]}" \
    "${CODEHACK_EXTRA_ARGS[@]}"
