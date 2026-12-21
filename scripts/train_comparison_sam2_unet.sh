#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# 15K，六个方向共 12 项，每个方向先 Source Only 再 UDA。
for arg in "$@"; do
    case "$arg" in
        --group|--group=*) echo "Group fixed to comparison" >&2; exit 2 ;;
    esac
done
exec python -B tools/run_uda_baselines.py train --group comparison "$@"
