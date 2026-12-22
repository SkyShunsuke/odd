#!/usr/bin/env bash
# Use the archive URL from the original MVTec AD release or pass a local archive.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/mvtec_ad
archive=${1:-data/mvtec_anomaly_detection.tar.xz}
if [[ $# == 0 && ! -f "$archive" ]]; then
    curl --fail --location --retry 3 --output "$archive.part" \
        https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938113-1629952094/mvtec_anomaly_detection.tar.xz
    mv "$archive.part" "$archive"
fi
tar -xf "$archive" -C data/mvtec_ad
test -d data/mvtec_ad/bottle/train/good
