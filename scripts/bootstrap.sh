#!/usr/bin/env bash
# Sets up a development environment, then runs the pipeline and the tests without a radio.
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v conda >/dev/null; then
  conda env update -f environment.yml --prune
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate rephosphor
else
  echo "conda not found; falling back to pip into the current env"
  python -m pip install -e '.[dev]'
fi
rephos make-sample
rephos run -c configs/file_replay.yaml
pytest
echo "OK: no-radio pipeline works."
