#!/bin/bash
# Offscreen stills of the Go2 model (Sources/Go2Model.swift) on the Mac, no Simulator. Out: tests/.build/go2model/*.png
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/.build/go2model"; mkdir -p "$out"
xcrun swiftc -swift-version 6 -default-isolation MainActor -o "$here/.build/go2model_render" \
  "$here/../Sources/Go2Model.swift" "$here/go2model/main.swift"
"$here/.build/go2model_render" "$here/../Resources/Go2Model" "$out"
