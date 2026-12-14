#!/usr/bin/env bash
# First-run bootstrap (roadmap 6.3). Phase A part only: env + no-radio smoke test.
# Phase B will add: pinned clones of gr-tempest / deep-tempest / KAIR under external/ and the
# pretrained drunet + deep-tempest checkpoint downloads.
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
