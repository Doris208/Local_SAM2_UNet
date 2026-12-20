#!/usr/bin/env bash
set -euo pipefail

# 12 组命令按方向排列。单独执行时从 python -u 开始复制，直到 --work-dir 行末。
# Source Only 仅记录原始训练命令和历史路径，不执行。UDA 序号为 1–6。
# 在远端激活 doris 后执行。--plan 只打印，--from N --to M 选择闭区间。
commands() {

    # 01  A1  Source Only（已完成）
    # python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    #     /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py \
    #     --mode source_only --seed 2026 \
    #     --datasets-root /root/shared-nvme/datasets \
    #     --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
    #     --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_source_only

    # 02  A1  UDA（第 1/6 项）
    run 1 A1 \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py \
            --mode uda --seed 2026 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_uda

    # 03  A3  Source Only（已完成）
    # python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    #     /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py \
    #     --mode source_only --seed 2026 \
    #     --datasets-root /root/shared-nvme/datasets \
    #     --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
    #     --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/vaihingenIRRG2potsdamRGB/vaihingenIRRG2potsdamRGB_sam2_unet_source_only

    # 04  A3  UDA（第 2/6 项）
    run 2 A3 \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py \
            --mode uda --seed 2026 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/vaihingenIRRG2potsdamRGB/vaihingenIRRG2potsdamRGB_sam2_unet_uda

    # 05  A4  Source Only（已完成）
    # python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    #     /root/projects/Local_SAM2_UNet/configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py \
    #     --mode source_only --seed 2026 \
    #     --datasets-root /root/shared-nvme/datasets \
    #     --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
    #     --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/potsdamRGB2vaihingenIRRG/potsdamRGB2vaihingenIRRG_sam2_unet_source_only

    # 06  A4  UDA（第 3/6 项）
    run 3 A4 \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py \
            --mode uda --seed 2026 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/potsdamRGB2vaihingenIRRG/potsdamRGB2vaihingenIRRG_sam2_unet_uda

    # 07  C1  Source Only（已完成）
    # python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    #     /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py \
    #     --mode source_only --seed 2026 \
    #     --datasets-root /root/shared-nvme/datasets \
    #     --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
    #     --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_sam2_unet_source_only

    # 08  C1  UDA（第 4/6 项）
    run 4 C1 \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py \
            --mode uda --seed 2026 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_sam2_unet_uda

    # 09  C2  Source Only（已完成）
    # python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    #     /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py \
    #     --mode source_only --seed 2026 \
    #     --datasets-root /root/shared-nvme/datasets \
    #     --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
    #     --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji26IRRG2goji30IRRG/goji26IRRG2goji30IRRG_sam2_unet_source_only

    # 10  C2  UDA（第 5/6 项）
    run 5 C2 \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py \
            --mode uda --seed 2026 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji26IRRG2goji30IRRG/goji26IRRG2goji30IRRG_sam2_unet_uda

    # 11  C3  Source Only（已完成）
    # python -u /root/projects/Local_SAM2_UNet/tools/train.py \
    #     /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py \
    #     --mode source_only --seed 2026 \
    #     --datasets-root /root/shared-nvme/datasets \
    #     --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
    #     --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji26IRRG2goji30RGB/goji26IRRG2goji30RGB_sam2_unet_source_only

    # 12  C3  UDA（第 6/6 项）
    run 6 C3 \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py \
            --mode uda --seed 2026 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji26IRRG2goji30RGB/goji26IRRG2goji30RGB_sam2_unet_uda
}

from=1
to=6
plan=0
while (($#)); do
    case "$1" in
        --plan) plan=1 ;;
        --from|--to)
            [[ ${2:-} =~ ^[1-6]$ ]] || { echo "$1 requires 1–6" >&2; exit 2; }
            if [[ $1 == --from ]]; then from=$2; else to=$2; fi
            shift ;;
        -h|--help)
            echo "Usage: bash $0 [--plan] [--from 1-6] [--to 1-6]"
            echo "UDA only: 1 A1, 2 A3, 3 A4, 4 C1, 5 C2, 6 C3"
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
((from <= to)) || { echo "--from must be <= --to" >&2; exit 2; }

# 预检所有选中目录后才启动第一项。执行时原样传递上面写出的命令。
shopt -s nullglob dotglob
declare -A seen=()
run() {
    local n=$1 id=$2 dir parent
    shift 2
    ((n >= from && n <= to)) || return 0
    dir=${!#}
    [[ " $* " == *" --mode uda "* && $dir == /root/shared-nvme/experiments/sam2_unet/work_dirs/*/*_sam2_unet_uda ]] ||
        { echo "[$n/6] $id invalid UDA command" >&2; exit 2; }
    if [[ $phase == check ]]; then
        [[ ! ${seen[$dir]+exists} ]] || { echo "Duplicate work-dir: $dir" >&2; exit 2; }
        seen[$dir]=1
        if ((plan)); then
            printf '[%s/6] %s uda  %s\n' "$n" "$id" "$*"
            return 0
        fi
        parent=$dir
        while [[ $parent != / ]]; do
            if [[ -L $parent || ( -e $parent && ! -d $parent ) || -e $parent/run_state.json ||
                  -e $parent/.sam2unet-run || -e $parent/baseline_snapshot.json ]]; then
                echo "[$n/6] $id unsafe output: $parent" >&2
                exit 1
            fi
            parent=${parent%/*}
            parent=${parent:-/}
        done
        local files=("$dir"/*)
        ((${#files[@]} == 0)) || { echo "[$n/6] $id occupied: $dir" >&2; exit 1; }
        return 0
    fi
    printf '[%s/6] %s uda  %s\n' "$n" "$id" "$*"
    "$@" || { echo "[$n/6] $id failed: $dir" >&2; exit 1; }
}

phase=check
commands
if ((!plan)); then
    phase=train
    commands
fi
