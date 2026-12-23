#!/usr/bin/env bash
# Compatibility with the original optional positional archive argument.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# == 0 && -f data/mvtec_anomaly_detection.tar.xz ]]; then
    set -- data/mvtec_anomaly_detection.tar.xz
fi
if [[ $# -gt 0 && "$1" != -* ]]; then
    set -- --source "$@"
fi
exec bash scripts/download_datasets.sh mvtec_ad "$@"
