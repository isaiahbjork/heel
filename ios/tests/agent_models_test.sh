#!/bin/bash
# Decode checks for the memory + agent contract models, on the Mac (no Simulator, no device).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/.build"; mkdir -p "$out"
xcrun swiftc -swift-version 6 -default-isolation MainActor -o "$out/agent_models_test" \
  "$here/../Sources/Agent/AgentModels.swift" "$here/main.swift" 2>&1 | grep -v "^$" || true
"$out/agent_models_test"
