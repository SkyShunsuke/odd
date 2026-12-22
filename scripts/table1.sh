#!/usr/bin/env bash
# Run one model/dataset pair. Additional arguments are passed to both jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
dataset=${1:?Usage: bash scripts/table1.sh DATASET MODEL [options]}
model=${2:?Specify a model preset}
shift 2
output=${OUTPUT:-logs}
read -r -a seeds <<< "${SEEDS:-0 1 2 3 4 5}"
for seed in "${seeds[@]}"; do
    args=(--dataset "$dataset" --model "$model" --seed "$seed" --output "$output")
    bash scripts/train.sh "${args[@]}" "$@"
    bash scripts/eval.sh "${args[@]}" "$@"
done
python scripts/summarize.py "$output/$dataset/$model" --seeds "${seeds[@]}"
