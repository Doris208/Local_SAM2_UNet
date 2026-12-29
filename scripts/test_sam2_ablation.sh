#!/usr/bin/env bash
# 独立 Target Test。默认只预览，--run 显式推理，--summary 只汇总已完成的 preds。
# bash scripts/test_sam2_ablation.sh --run --variant M1
# bash scripts/test_sam2_ablation.sh --run --variant M2 M1_M2 --task C2 C3
# bash scripts/test_sam2_ablation.sh --summary --variant all
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python -B -u tools/eval_sam2_ablation.py "$@"
