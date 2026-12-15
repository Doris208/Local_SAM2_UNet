#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-ema}"
python tools/inspect_uda.py configs/sam2_unet/goji30IRRG2goji26IRRG_sam2_unet.py --mode "$mode" --plan
python tools/inspect_uda.py configs/sam2_unet/goji26IRRG2goji30IRRG_sam2_unet.py --mode "$mode" --plan
python tools/inspect_uda.py configs/sam2_unet/goji26IRRG2goji30RGB_sam2_unet.py --mode "$mode" --plan
python tools/inspect_uda.py configs/sam2_unet/goji26RGB2goji30RGB_sam2_unet.py --mode "$mode" --plan
