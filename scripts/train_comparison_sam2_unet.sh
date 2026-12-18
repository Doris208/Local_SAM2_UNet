#!/usr/bin/env bash
set -euo pipefail
cd /root/projects/Local_SAM2_UNet

from=1
to=12
extra=()
action=Train
while (($#)); do
    case "$1" in
        --from|--to)
            [[ ${2:-} =~ ^(0?[1-9]|1[0-2])$ ]] || { echo "$1 requires a number from 1 to 12" >&2; exit 2; }
            if [[ $1 == --from ]]; then from=$((10#$2)); else to=$((10#$2)); fi
            shift 2 ;;
        --plan) extra=(--plan); action=Plan; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
((from <= to)) || { echo "--from must not exceed --to" >&2; exit 2; }

trap 'printf "Interrupted %s\n" "${label:-}" >&2; exit 130' INT
shopt -s dotglob nullglob

# Keep each command explicit. Only selected jobs reach Python.
run() {
    local number=$1 task=$2
    ((number >= from && number <= to)) || return 0
    shift 2
    # python -u TRAIN CONFIG --mode MODE --work-dir DIR
    local config=$4 mode=$6 work=$8 label status
    printf -v label '[%02d/12] %s %s' "$number" "$task" "$mode"
    printf '\n%s %s\n  config   %s\n  work_dir %s\n' "$label" "$action" "$config" "$work"

    if [[ $action == Train && ( -e $work || -L $work ) ]]; then
        local entries=("$work"/*)
        if [[ ! -d $work || -L $work ]] || ((${#entries[@]})); then
            printf '%s failed: output path is occupied: %s\n' "$label" "$work" >&2
            exit 1
        fi
    fi
    "$@" "${extra[@]}" || {
        status=$?
        printf '%s failed (exit %d): %s\n' "$label" "$status" "$work" >&2
        exit "$status"
    }
    printf '%s %s complete\n' "$label" "$action"
}

# A1 | vaihingen IRRG -> potsdam IRRG
run 1 A1 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py \
    --mode source_only \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_source_only
run 2 A1 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py \
    --mode ema \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_ema

# A3 | vaihingen IRRG -> potsdam RGB
run 3 A3 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py \
    --mode source_only \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/vaihingenIRRG2potsdamRGB/vaihingenIRRG2potsdamRGB_sam2_unet_source_only
run 4 A3 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py \
    --mode ema \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/vaihingenIRRG2potsdamRGB/vaihingenIRRG2potsdamRGB_sam2_unet_ema

# A4 | potsdam RGB -> vaihingen IRRG
run 5 A4 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py \
    --mode source_only \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/potsdamRGB2vaihingenIRRG/potsdamRGB2vaihingenIRRG_sam2_unet_source_only
run 6 A4 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py \
    --mode ema \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/potsdamRGB2vaihingenIRRG/potsdamRGB2vaihingenIRRG_sam2_unet_ema

# C1 | HN_30 IRRG -> ZN_26 IRRG
run 7 C1 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py \
    --mode source_only \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_sam2_unet_source_only
run 8 C1 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py \
    --mode ema \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_sam2_unet_ema

# C2 | ZN_26 IRRG -> HN_30 IRRG
run 9 C2 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py \
    --mode source_only \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/goji26IRRG2goji30IRRG/goji26IRRG2goji30IRRG_sam2_unet_source_only
run 10 C2 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py \
    --mode ema \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/goji26IRRG2goji30IRRG/goji26IRRG2goji30IRRG_sam2_unet_ema

# C3 | ZN_26 IRRG -> HN_30 RGB
run 11 C3 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py \
    --mode source_only \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/goji26IRRG2goji30RGB/goji26IRRG2goji30RGB_sam2_unet_source_only
run 12 C3 \
    python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py \
    --mode ema \
    --work-dir /root/shared-nvme/experiments/sam2_unet/uda/target_val/work_dirs/goji26IRRG2goji30RGB/goji26IRRG2goji30RGB_sam2_unet_ema

printf '\n%s complete for all selected jobs [%02d-%02d].\n' "$action" "$from" "$to"
