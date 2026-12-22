#!/usr/bin/env bash
# Run the Table 2 experiments serially on one device. Use DATASETS to select a subset.
set -euo pipefail
cd "$(dirname "$0")/.."
read -r -a datasets <<< "${DATASETS:-hr_stc hr_ubn real3d_ad anomalyshape smd ucr}"
for dataset in "${datasets[@]}"; do
    options=(--dataset "$dataset" "$@")
    if [[ $dataset == real3d_ad || $dataset == anomalyshape ]]; then
        python modalities.py prepare "${options[@]}"
    fi
    python modalities.py train "${options[@]}"
    python modalities.py eval "${options[@]}"
done
