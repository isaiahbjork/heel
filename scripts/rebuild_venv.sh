#!/usr/bin/env bash
# Rebuild the disposable DimOS venv (.venv): dimos==0.0.14 from PyPI (cp312) + our patches + the hub
# client's one extra dependency. Never edit site-packages by hand; patches live in patches.
#   scripts/rebuild_venv.sh            # refuses under 10 GB free
#   MIN_FREE_GB=6 scripts/rebuild_venv.sh
# torch: DimOS 0.0.14's VoxelGridMapper imports it without declaring it (mapping/voxels/module.py ->
# memory/module.py -> models/embedding/base.py `import torch`), so nav needs it (~0.6 GB). unitree_webrtc_connect: imported
# by dimos/robot/unitree/connection.py at module load (we never open its link). No perception extras.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$(cd "$HERE/.." && pwd)"
VENV="${VENV:-$APP/.venv}"
MIN_FREE_GB="${MIN_FREE_GB:-10}"
free_gb=$(df -g /System/Volumes/Data 2>/dev/null | awk 'NR==2{print $4}' || df -BG "$APP" | awk 'NR==2{gsub("G","",$4);print $4}')
if [ "${free_gb:-0}" -lt "$MIN_FREE_GB" ]; then
  echo "refusing: ${free_gb} GB free, need ${MIN_FREE_GB} GB (dimos pulls open3d, opencv, numba, rerun, pinocchio)" >&2
  exit 3
fi
rm -rf "$VENV"
uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" "dimos==0.0.14" "aiohttp>=3.9" torch unitree_webrtc_connect pyyaml
"$HERE/apply_patches.sh" "$VENV"
"$VENV/bin/python" -c "import dimos, aiohttp; print('dimos venv ok:', dimos.__file__)"
du -sh "$VENV"
