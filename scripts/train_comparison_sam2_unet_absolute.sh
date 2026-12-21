#!/usr/bin/env bash
set -euo pipefail

# 12 组命令按训练方法排列。单独执行时从 python -u 开始复制，直到 --work-dir 行末。
# 正式 15K 对比共 12 项。1–6 为 UDA，7–12 为 Source Only，均从 Hiera 独立初始化。
# 两组共用 1500 步线性预热和余弦日程。UDA 教师使用目标批统计。单独验证请用 train_uda_validation.sh。
# 在远端激活 doris 后执行。--plan 只打印，--from N --to M 选择闭区间。
commands() {

    # 01  A1_uda_targetbn_warm_15k
    run 1 A1 uda \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py \
            --mode uda --seed 2026 --max-iters 15000 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_uda_targetbn_warm_15k

    # 02  A3_uda_targetbn_warm_15k
    run 2 A3 uda \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py \
            --mode uda --seed 2026 --max-iters 15000 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/vaihingenIRRG2potsdamRGB/vaihingenIRRG2potsdamRGB_sam2_unet_uda_targetbn_warm_15k

    # 03  A4_uda_targetbn_warm_15k
    run 3 A4 uda \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py \
            --mode uda --seed 2026 --max-iters 15000 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/potsdamRGB2vaihingenIRRG/potsdamRGB2vaihingenIRRG_sam2_unet_uda_targetbn_warm_15k

    # 04  C1_uda_targetbn_warm_15k
    run 4 C1 uda \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py \
            --mode uda --seed 2026 --max-iters 15000 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_sam2_unet_uda_targetbn_warm_15k

    # 05  C2_uda_targetbn_warm_15k
    run 5 C2 uda \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py \
            --mode uda --seed 2026 --max-iters 15000 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji26IRRG2goji30IRRG/goji26IRRG2goji30IRRG_sam2_unet_uda_targetbn_warm_15k

    # 06  C3_uda_targetbn_warm_15k
    run 6 C3 uda \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py \
            --mode uda --seed 2026 --max-iters 15000 \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji26IRRG2goji30RGB/goji26IRRG2goji30RGB_sam2_unet_uda_targetbn_warm_15k

    # 07  A1_source_only_warm_15k
    run 7 A1 source_only \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py \
            --mode source_only --seed 2026 --max-iters 15000 --warm-source \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/vaihingenIRRG2potsdamIRRG/vaihingenIRRG2potsdamIRRG_sam2_unet_source_only_warm_15k

    # 08  A3_source_only_warm_15k
    run 8 A3 source_only \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py \
            --mode source_only --seed 2026 --max-iters 15000 --warm-source \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/vaihingenIRRG2potsdamRGB/vaihingenIRRG2potsdamRGB_sam2_unet_source_only_warm_15k

    # 09  A4_source_only_warm_15k
    run 9 A4 source_only \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py \
            --mode source_only --seed 2026 --max-iters 15000 --warm-source \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/potsdamRGB2vaihingenIRRG/potsdamRGB2vaihingenIRRG_sam2_unet_source_only_warm_15k

    # 10  C1_source_only_warm_15k
    run 10 C1 source_only \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py \
            --mode source_only --seed 2026 --max-iters 15000 --warm-source \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji30IRRG2goji26IRRG/goji30IRRG2goji26IRRG_sam2_unet_source_only_warm_15k

    # 11  C2_source_only_warm_15k
    run 11 C2 source_only \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py \
            --mode source_only --seed 2026 --max-iters 15000 --warm-source \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji26IRRG2goji30IRRG/goji26IRRG2goji30IRRG_sam2_unet_source_only_warm_15k

    # 12  C3_source_only_warm_15k
    run 12 C3 source_only \
        python -u /root/projects/Local_SAM2_UNet/tools/train.py \
            /root/projects/Local_SAM2_UNet/configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py \
            --mode source_only --seed 2026 --max-iters 15000 --warm-source \
            --datasets-root /root/shared-nvme/datasets \
            --hiera-checkpoint /root/shared-nvme/weights/sam2_hiera_large.pt \
            --work-dir /root/shared-nvme/experiments/sam2_unet/work_dirs/goji26IRRG2goji30RGB/goji26IRRG2goji30RGB_sam2_unet_source_only_warm_15k
}

from=1
to=12
plan=0
while (($#)); do
    case "$1" in
        --plan) plan=1 ;;
        --from|--to)
            [[ ${2:-} =~ ^([1-9]|1[0-2])$ ]] || { echo "$1 requires 1–12" >&2; exit 2; }
            if [[ $1 == --from ]]; then from=$2; else to=$2; fi
            shift ;;
        -h|--help)
            echo "Usage: bash $0 [--plan] [--from 1-12] [--to 1-12]"
            echo "15K: 1-6 UDA, 7-12 Source Only. Each group runs A1, A3, A4, C1, C2, C3."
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
    local n=$1 id=$2 mode=$3 dir parent
    shift 3
    ((n >= from && n <= to)) || return 0
    dir=${!#}
    local tag=uda_targetbn_warm
    if [[ $mode == source_only ]]; then
        tag=source_only_warm
        [[ " $* " == *" --warm-source "* ]] || exit 2
    fi
    [[ $mode == source_only || $mode == uda ]] &&
        [[ " $* " == *" --mode $mode --seed 2026 --max-iters 15000 "* &&
           $dir == /root/shared-nvme/experiments/sam2_unet/work_dirs/*/*_sam2_unet_${tag}_15k ]] ||
        { echo "[$n/12] $id invalid 15K command" >&2; exit 2; }
    if [[ $phase == check ]]; then
        [[ ! ${seen[$dir]+exists} ]] || { echo "Duplicate work-dir: $dir" >&2; exit 2; }
        seen[$dir]=1
        if ((plan)); then
            printf '[%s/12] %s_%s_15k  %s\n' "$n" "$id" "$tag" "$*"
            return 0
        fi
        parent=$dir
        while [[ $parent != / ]]; do
            if [[ -L $parent || ( -e $parent && ! -d $parent ) || -e $parent/run_state.json ||
                  -e $parent/.sam2unet-run || -e $parent/baseline_snapshot.json ]]; then
                echo "[$n/12] $id unsafe output: $parent" >&2
                exit 1
            fi
            parent=${parent%/*}
            parent=${parent:-/}
        done
        local files=("$dir"/*)
        ((${#files[@]} == 0)) || { echo "[$n/12] $id occupied: $dir" >&2; exit 1; }
        return 0
    fi
    printf '[%s/12] %s_%s_15k  %s\n' "$n" "$id" "$tag" "$*"
    "$@" || { echo "[$n/12] $id failed: $dir" >&2; exit 1; }
}

phase=check
commands
if ((!plan)); then
    phase=train
    commands
fi
