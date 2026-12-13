#!/bin/bash
# Mac test of the H.264 depacketizer (Sources/H264Feed.swift): libx264 access units -> sample buffers -> VideoToolbox.
set -e
D="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-"$D/../../.venv-cam/bin/python"}
OUT="$D/h264/.out"; mkdir -p "$OUT"
"$PY" "$D/h264/gen.py" "$OUT/aus.bin"
sed -n '/^nonisolated final class H264Depacketizer/,/^}$/p' "$D/../Sources/H264Feed.swift" | sed 's/^nonisolated //' | cat <(printf 'import AVFoundation\nimport VideoToolbox\n') - > "$OUT/dep.swift"
swiftc -O -o "$OUT/t" "$OUT/dep.swift" "$D/h264/main.swift" 2>&1 | grep -v warning || true
"$OUT/t" "$OUT/aus.bin"
rm -rf "$OUT"
