#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

cfg=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
if (($#)) && [[ $1 != -* ]]; then
    cfg=$1
    shift
fi
overrides=()
while (($#)); do
    case "$1" in
        --datasets-root|--hiera-checkpoint)
            [[ -n ${2:-} ]] || { echo "Missing value for $1" >&2; exit 2; }
            overrides+=("$1" "$2")
            shift ;;
        --datasets-root=*|--hiera-checkpoint=*) overrides+=("$1") ;;
        *) echo "Unsupported smoke argument: $1" >&2; exit 2 ;;
    esac
    shift
done

base=/root/shared-nvme/experiments/sam2_unet/uda/smoke
mkdir -p "$base"
if [[ -n ${SMOKE_DIR:-} ]]; then
    run=$SMOKE_DIR
    mkdir -- "$run"
else
    run=$(mktemp -d "$base/source_only.XXXXXXXX")
fi
echo "Smoke output: $run"
common=("$cfg" --mode source_only --seed 2026 --precision bf16
        --max-iters 4 --val-interval 2 --checkpoint-interval 2
        --log-interval 1 --source-batch-size 1 --num-workers 0 --trace-batches
        "${overrides[@]}")
python tools/train.py "${common[@]}" --work-dir "$run/continuous"
python tools/train.py "${common[@]}" --work-dir "$run/part1" --stop-after-iters 2
python tools/train.py "${common[@]}" --work-dir "$run/part2" --resume-from "$run/part1/latest.pth"
python -B -m uda.smoke "$run"
