#!/usr/bin/env bash
# Download, extract and check the selected datasets. Use --list for supported IDs.
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
exec python -m src.datasets.install "$@"
