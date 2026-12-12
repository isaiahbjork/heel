#!/bin/sh
# Rebuild the disposable venv .venv-cam from requirements.txt (hub + go2agent: anthropic SDK).
# Usage: go2hub/rebuild_venv.sh   (VENV=<path> to override)
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$HERE/../.venv-cam}"
uv venv --python 3.12 --allow-existing "$VENV"
uv pip install --python "$VENV/bin/python" -r "$HERE/requirements.txt"
# camera memory: fetch the CLIP weights now so the hub's first stored frame does not wait on a download
"$VENV/bin/python" -c "import open_clip; open_clip.create_model_and_transforms('MobileCLIP2-S2', pretrained='dfndr2b')" \
  || echo "warning: CLIP weights not fetched; memory search stays off until they are" >&2
echo "venv ready: $VENV"
