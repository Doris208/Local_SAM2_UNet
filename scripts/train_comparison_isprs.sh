#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for arg in "$@"; do
    case "$arg" in
        --group|--group=*) echo "Group fixed to isprs" >&2; exit 2 ;;
    esac
done
python tools/run_uda_baselines.py train --group isprs "$@"
