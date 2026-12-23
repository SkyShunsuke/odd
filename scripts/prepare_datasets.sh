#!/usr/bin/env bash
# Prepare downloaded archives or import a local copy without network access.
set -euo pipefail
exec bash "$(dirname "$0")/download_datasets.sh" --offline "$@"
