#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-ema}"
python tools/inspect_uda.py configs/sam2_unet/vaihingenIRRG2potsdamIRRG_sam2_unet.py --mode "$mode" --plan
python tools/inspect_uda.py configs/sam2_unet/potsdamIRRG2vaihingenIRRG_sam2_unet.py --mode "$mode" --plan
python tools/inspect_uda.py configs/sam2_unet/vaihingenIRRG2potsdamRGB_sam2_unet.py --mode "$mode" --plan
python tools/inspect_uda.py configs/sam2_unet/potsdamRGB2vaihingenIRRG_sam2_unet.py --mode "$mode" --plan
