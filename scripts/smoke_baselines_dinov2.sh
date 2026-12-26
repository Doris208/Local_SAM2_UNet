#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export MSYS2_ARG_CONV_EXCL='*'
plan=0
resume_only=0
verify_only=0
deterministic=0
for arg in "$@"; do
    case "$arg" in
        --plan) plan=1 ;;
        --resume-check-only) resume_only=1 ;;
        --verify-only) verify_only=1 ;;
        --deterministic) deterministic=1 ;;
        *) echo "Usage: bash $0 [--plan] [--resume-check-only | --verify-only [--deterministic]]" >&2; exit 2 ;;
    esac
done
if ((verify_only && resume_only || deterministic && !verify_only)); then
    echo "Use --verify-only [--deterministic] to read existing runs, or --resume-check-only to train A3." >&2
    exit 2
fi

root=/root/shared-nvme/experiments/sam2_unet/smoke
weights=/root/shared-nvme/weights/dinov2_vitl14_pretrain.pth
a3=vaihingenIRRG2potsdamRGB
c3=goji26IRRG2goji30RGB
a3cfg="configs/sam2_unet/${a3}_sam2_unet.py"
direct="$root/$a3/${a3}_dinov2_vitl14_unet_uda_targetbn_warm_4steps"
replay=()
if ((!verify_only || deterministic)); then
    direct+=_deterministic
    replay=(env CUBLAS_WORKSPACE_CONFIG=:4096:8)
fi
source="$root/$a3/${a3}_dinov2_vitl14_unet_source_only_warm_4steps"
native="$root/$c3/${c3}_dinov2_vitl14_unet_uda_targetbn_warm_4steps"
paused="${direct}_pause"
resumed="${direct}_resume"

run() {
    printf '%s\n' "$*"
    if ((!plan)); then "$@"; fi
}

verify_and_replay() {
    run python -B tools/run_uda_baselines.py verify-resume --backbone dinov2_vitl14 \
        --direct-run "$direct" --resumed-run "$resumed"
    run "${replay[@]}" python -B tools/test.py "$a3cfg" --mode uda --backbone dinov2_vitl14 \
        --split target_val --run-dir "$resumed"
}

if ((verify_only)); then
    # Check the requested trio before history() follows the recorded parent.
    if ((!plan)); then
        python -B - "$direct" "$paused" "$resumed" <<'PY'
from pathlib import Path
import sys
from uda.config import require
from uda.protocol import read
from uda.run_io import logs

direct, paused, resumed = map(Path, sys.argv[1:])
for root, status, step in ((direct, 'completed', 4), (paused, 'paused', 2), (resumed, 'completed', 4)):
    require(root.is_dir() and not root.is_symlink(), f'Missing or linked smoke directory: {root}')
    state = read(root / 'run_state.json')
    require(state['status'] == status and state['progress']['iter'] == step and state['task_id'] == 'A3',
            f'{root}: expected A3 {status} at step {step}')
    for name in ('config.json', *logs(state)):
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size, f'Missing or invalid record: {path}')
    if root == resumed:
        require(state['parent']['path'] == str(paused / 'latest.pth'), f'{root}: wrong pause directory')
    print(root, logs(state)[1])
PY
    fi
    verify_and_replay
    exit 0
fi

outputs=("$direct" "$paused" "$resumed")
if ((!resume_only)); then outputs+=("$source" "$native"); fi

if ((!plan)); then
    [[ -f $weights && -r $weights && -s $weights && ! -L $weights ]] ||
        { echo "Missing, unreadable or linked weights: $weights" >&2; exit 1; }
    shopt -s nullglob dotglob
    for dir in "${outputs[@]}"; do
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

common=(--backbone dinov2_vitl14 --seed 2026 --max-iters 4 --val-interval 2 --checkpoint-interval 2
        --datasets-root /root/shared-nvme/datasets)
init=(--dinov2-checkpoint "$weights")
uda=(--mode uda --run-purpose smoke)
c3cfg="configs/sam2_unet/${c3}_sam2_unet.py"

# Set cuBLAS policy before CUDA initialization in all three comparison processes and replay.
a3train=(env CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u tools/train.py "$a3cfg"
         "${common[@]}" "${uda[@]}" --deterministic-smoke)
run "${a3train[@]}" "${init[@]}" --work-dir "$direct"
if ((!resume_only)); then
    run python -u tools/train.py "$a3cfg" "${common[@]}" --mode source_only --warm-source --trace-batches \
        "${init[@]}" --work-dir "$source"
    run python -u tools/train.py "$c3cfg" "${common[@]}" "${uda[@]}" "${init[@]}" --work-dir "$native"
fi
run "${a3train[@]}" "${init[@]}" --stop-after-iters 2 --work-dir "$paused"
run "${a3train[@]}" --resume-from "$paused/latest.pth" --work-dir "$resumed"
verify_and_replay
