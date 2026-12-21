#!/usr/bin/env bash
# One UDA student only. The 12-run comparison scripts are separate.
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { printf '%s\n' "$*" >&2; exit 2; }

task=A3
plan=0
smoke=0
resume=''
stop=''
work=''
declare -A seen=()
while (($#)); do
    case "$1" in
        --task|--resume-from|--stop-after-iters|--work-dir)
            [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1" ;;
        --plan|--smoke) ;;
        *) fail "Unknown option: $1" ;;
    esac
    [[ ! ${seen[$1]+x} ]] || fail "Repeated option: $1"
    seen[$1]=1
    case "$1" in
        --task) task=$2; shift ;;
        --plan) plan=1 ;;
        --smoke) smoke=1 ;;
        --resume-from) resume=$2; shift ;;
        --stop-after-iters) stop=$2; shift ;;
        --work-dir) work=$2; shift ;;
    esac
    shift
done
case "$task" in
    A3) direction=vaihingenIRRG2potsdamRGB ;;
    A4) direction=potsdamRGB2vaihingenIRRG ;;
    *) fail 'Select exactly one of A3 or A4' ;;
esac

root=/root/shared-nvme/experiments/sam2_unet
name=${direction}_sam2_unet
base=$root/work_dirs/$direction/${name}_uda_targetbn_warm_15k
budget=15000
extra=()
if ((smoke)); then
    base=$root/smoke/$direction/${name}_uda_targetbn_warm_4steps
    budget=4
    extra+=(--run-purpose smoke --val-interval 2 --checkpoint-interval 2 --log-interval 10)
fi
if [[ -n $stop ]]; then
    [[ -z $resume && $stop =~ ^[1-9][0-9]{0,4}$ ]] && ((stop < budget)) || fail 'Invalid pause or pause with resume'
    extra+=(--stop-after-iters "$stop")
    work=${work:-${base}_pause_$stop}
fi
if [[ -n $resume ]]; then
    [[ $resume == /*/latest.pth ]] || fail 'Expected absolute path to latest.pth'
    extra+=(--resume-from "$resume")
    work=${work:-${resume%/latest.pth}_resume}
else
    extra+=(--hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt)
fi
work=${work:-$base}
[[ ${work%/*} == "${base%/*}" && ( $work == "$base" || $work == "${base}_"* ) ]] ||
    fail "Use a sibling named ${base}_SUFFIX"
if ((plan)); then
    # Preserve Linux paths in read-only plans under Windows Git Bash.
    export MSYS2_ARG_CONV_EXCL='*'
    extra+=(--plan)
fi
exec python -B tools/train.py "configs/sam2_unet/$name.py" \
    --mode uda --seed 2026 --max-iters "$budget" \
    --datasets-root /root/shared-nvme/datasets --work-dir "$work" "${extra[@]}"
