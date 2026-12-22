#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export MSYS2_ARG_CONV_EXCL='*'

# The shared planner generates and re-parses each full train.py command.
# 01–06 UDA, 07–12 warm Source Only. Each half is A1 A3 A4 C1 C2 C3.
args=()
while (($#)); do
    case "$1" in
        --plan) args+=("$1") ;;
        --from|--to)
            [[ ${2:-} =~ ^(0?[1-9]|1[0-2])$ ]] || { echo "$1 requires 1–12" >&2; exit 2; }
            args+=("$1" "$2")
            shift ;;
        -h|--help)
            echo "Usage: bash $0 [--plan] [--from 1-12] [--to 1-12]"
            echo "A1 A3 A4 C1 C2 C3: 01–06 UDA, 07–12 Source Only. Use equal endpoints for one job."
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
exec python -B tools/run_uda_baselines.py train --group comparison --backbone dinov2_vitl14 "${args[@]}"
