#!/bin/bash
# Decode checks for the external-camera contract models (contract v1), on the Mac (no Simulator, no device).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/.build"; mkdir -p "$out"
xcrun swiftc -swift-version 6 -default-isolation MainActor -o "$out/camera_models_test" \
  "$here/../Sources/CameraModels.swift" "$here/cameras/main.swift"
"$out/camera_models_test"
