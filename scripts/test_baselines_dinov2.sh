#!/usr/bin/env bash
# DINOv2 ViT-L/14，默认只预览。--run 测试全部 12 组，--summary 只读已有指标。
# bash scripts/test_baselines_dinov2.sh --run --mode uda
# bash scripts/test_baselines_dinov2.sh --run --mode source_only --task A1 C1
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python -B -u tools/eval_dinov2_baselines.py "$@"
