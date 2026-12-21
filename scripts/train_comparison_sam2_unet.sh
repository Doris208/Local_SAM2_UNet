#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# 15K，六对均预热 1500 步，先 Source Only 再 UDA。单项验证请用 train_uda_validation.sh。
for arg in "$@"; do
    case "$arg" in
        --group|--group=*) echo "Group fixed to comparison" >&2; exit 2 ;;
    esac
done
exec python -B tools/run_uda_baselines.py train --group comparison "$@"
