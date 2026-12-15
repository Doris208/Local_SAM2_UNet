#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

all=false
args=()
while (($#)); do
    case "$1" in
        --all-directions) all=true ;;
        --mode)
            [[ ${2:-} == source_only ]] || { echo "Use train_ema_isprs.sh for EMA." >&2; exit 2; }
            shift ;;
        --mode=source_only) ;;
        --mode=*|--work-dir|--work-dir=*|--resume-from|--resume-from=*)
            echo "Use tools/train.py for individual work directories or resumes. Only source_only is supported." >&2
            exit 2 ;;
        *) args+=("$1") ;;
    esac
    shift
done

first=configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py
third=configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py
if [[ $all == false ]]; then
    python -B -c 'import sys; from uda.train_config import check_shared_source; check_shared_source(*sys.argv[1:])' \
        "$first" "$third" "${args[@]}"
    echo "A3 skipped. A1 is a candidate source for 03-E, pending identity checks." >&2
fi

python tools/train.py "$first" --mode source_only "${args[@]}"
python tools/train.py configs/sam2_unet/potsdamIRRG2vaihingenIRRG_sam2_unet.py --mode source_only "${args[@]}"
if [[ $all == true ]]; then
    python tools/train.py "$third" --mode source_only "${args[@]}"
fi
python tools/train.py configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py --mode source_only "${args[@]}"
