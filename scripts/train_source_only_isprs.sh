#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# 15K Source Only，包含本数据集的全部四个方向。
args=()
while (($#)); do
    case "$1" in
        --all-directions) ;;  # All views now select independently.
        --mode)
            [[ ${2:-} == source_only ]] || { echo "This standalone entry accepts source_only only." >&2; exit 2; }
            shift ;;
        --mode=source_only) ;;
        --max-iters|--max-iters=*|--mode=*|--work-dir|--work-dir=*|--resume-from|--resume-from=*)
            echo "Use tools/train.py for custom budgets, work directories or resumes. Only source_only is supported." >&2
            exit 2 ;;
        *) args+=("$1") ;;
    esac
    shift
done

first=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
third=configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py
python -B tools/train.py "$first" --mode source_only --max-iters 15000 "${args[@]}"
python -B tools/train.py configs/sam2_unet/potsdamIRRG2vaihingenIRRG_sam2_unet.py --mode source_only --max-iters 15000 "${args[@]}"
python -B tools/train.py "$third" --mode source_only --max-iters 15000 "${args[@]}"
python -B tools/train.py configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py --mode source_only --max-iters 15000 "${args[@]}"
