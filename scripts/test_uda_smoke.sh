#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# < 4 )); then
    echo "Usage: $0 CONFIG RUN_DIR --mode source_only|ema [--seed N] [--datasets-root PATH] [--plan]" >&2
    exit 2
fi
cfg=$1
run=$2
shift 2
for arg in "$@"; do
    case "$arg" in
        --split|--split=*|--manifest|--manifest=*|--run-dir|--run-dir=*) echo "Source Val only" >&2; exit 2 ;;
    esac
done
python tools/test.py "$cfg" --run-dir "$run" --split source_val --audit-source --export-patches "$@"
