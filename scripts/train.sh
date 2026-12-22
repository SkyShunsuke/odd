#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( ${GPUS:-1} > 1 )); then
    exec torchrun --standalone --nproc-per-node="$GPUS" main.py train "$@"
fi
exec python main.py train "$@"
