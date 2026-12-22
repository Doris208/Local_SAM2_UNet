#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export MSYS2_ARG_CONV_EXCL='*'
plan=0
case "$#:${1:-}" in
    0:) ;;
    1:--plan) plan=1 ;;
    *) echo "Usage: bash $0 [--plan]" >&2; exit 2 ;;
esac

root=/root/shared-nvme/experiments/sam2_unet/smoke
weights=/root/shared-nvme/weights/dinov2_vitl14_pretrain.pth
a3=vaihingenIRRG2potsdamRGB
c3=goji26IRRG2goji30RGB
direct="$root/$a3/${a3}_dinov2_vitl14_unet_uda_targetbn_warm_4steps"
source="$root/$a3/${a3}_dinov2_vitl14_unet_source_only_warm_4steps"
native="$root/$c3/${c3}_dinov2_vitl14_unet_uda_targetbn_warm_4steps"
paused="${direct}_pause"
resumed="${direct}_resume"

if ((!plan)); then
    [[ -f $weights && -r $weights && -s $weights && ! -L $weights ]] ||
        { echo "Missing, unreadable or linked weights: $weights" >&2; exit 1; }
    shopt -s nullglob dotglob
    for dir in "$direct" "$source" "$native" "$paused" "$resumed"; do
        parent=$dir
        while [[ $parent != / ]]; do
            if [[ -L $parent || ( -e $parent && ! -d $parent ) || -e $parent/run_state.json ||
                  -e $parent/.sam2unet-run || -e $parent/baseline_snapshot.json ]]; then
                echo "Unsafe smoke output: $parent" >&2
                exit 1
            fi
            parent=${parent%/*}
            parent=${parent:-/}
        done
        files=("$dir"/*)
        ((${#files[@]} == 0)) || { echo "Occupied smoke output: $dir" >&2; exit 1; }
    done
fi

run() {
    printf '%s\n' "$*"
    if ((!plan)); then "$@"; fi
}
common=(--backbone dinov2_vitl14 --seed 2026 --max-iters 4 --val-interval 2 --checkpoint-interval 2
        --datasets-root /root/shared-nvme/datasets)
init=(--dinov2-checkpoint "$weights")
uda=(--mode uda --run-purpose smoke)
a3cfg="configs/sam2_unet/${a3}_sam2_unet.py"
c3cfg="configs/sam2_unet/${c3}_sam2_unet.py"

run python -u tools/train.py "$a3cfg" "${common[@]}" "${uda[@]}" "${init[@]}" --work-dir "$direct"
run python -u tools/train.py "$a3cfg" "${common[@]}" --mode source_only --warm-source --trace-batches \
    "${init[@]}" --work-dir "$source"
run python -u tools/train.py "$c3cfg" "${common[@]}" "${uda[@]}" "${init[@]}" --work-dir "$native"
run python -u tools/train.py "$a3cfg" "${common[@]}" "${uda[@]}" "${init[@]}" --stop-after-iters 2 --work-dir "$paused"
run python -u tools/train.py "$a3cfg" "${common[@]}" "${uda[@]}" --resume-from "$paused/latest.pth" --work-dir "$resumed"
run python -B tools/run_uda_baselines.py verify-resume --backbone dinov2_vitl14 --direct-run "$direct" --resumed-run "$resumed"
run python -B tools/test.py "$a3cfg" --mode uda --backbone dinov2_vitl14 --split target_val --run-dir "$resumed"
