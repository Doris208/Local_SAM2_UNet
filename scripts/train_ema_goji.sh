#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

args=()
while (($#)); do
    case "$1" in
        --mode)
            [[ ${2:-} == ema ]] || { echo "EMA only" >&2; exit 2; }
            shift ;;
        --mode=ema) ;;
        --mode=*|--work-dir|--work-dir=*|--resume-from|--resume-from=*)
            echo "Use tools/train.py for individual work directories or resumes. EMA only." >&2
            exit 2 ;;
        *) args+=("$1") ;;
    esac
    shift
done

python tools/train.py configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py --mode ema "${args[@]}"
python tools/train.py configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py --mode ema "${args[@]}"
python tools/train.py configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py --mode ema "${args[@]}"
python tools/train.py configs/sam2_unet/goji26RGB2goji30RGB_sam2_unet.py --mode ema "${args[@]}"
