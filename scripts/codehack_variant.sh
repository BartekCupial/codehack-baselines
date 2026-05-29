#!/usr/bin/env bash

codehack_variant_usage() {
    cat <<USAGE
Usage: ${SCRIPT_NAME:-$(basename "$0")} [skills|primitives|mixed] [hydra overrides...]

Variants:
  skills      CodeHack strategy actions only
  primitives  NetHack primitive actions only
  mixed       CodeHack strategy actions plus NetHack primitive actions

Any remaining arguments are passed through to Hydra.
USAGE
}

parse_codehack_variant() {
    CODEHACK_VARIANT="skills"

    if (($# > 0)); then
        case "$1" in
            skills|primitives|mixed)
                CODEHACK_VARIANT="$1"
                shift
                ;;
            -h|--help)
                codehack_variant_usage
                exit 0
                ;;
            *=*|+*)
                ;;
            *)
                echo "Unknown CodeHack variant: $1" >&2
                codehack_variant_usage >&2
                exit 2
                ;;
        esac
    fi

    case "$CODEHACK_VARIANT" in
        skills)
            CODEHACK_STRATEGIES="codehack"
            CODEHACK_PRIMITIVES="False"
            ;;
        primitives)
            CODEHACK_STRATEGIES="none"
            CODEHACK_PRIMITIVES="True"
            ;;
        mixed)
            CODEHACK_STRATEGIES="codehack"
            CODEHACK_PRIMITIVES="True"
            ;;
    esac

    CODEHACK_EXTRA_ARGS=("$@")
}
