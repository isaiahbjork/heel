#!/usr/bin/env bash
# Apply the local DimOS patches in patches/ to a venv. Idempotent; refuses if dimos != 0.0.14.
# usage: apply_patches.sh <venv-dir> [--sim-only | --real-only | --check]
#   default     all patches
#   --sim-only  only the sim patches (0001-0003)
#   --real-only only patches that touch the real-robot path (0004)
#   --check     report state, change nothing (exit 1 if any patch is missing)
set -euo pipefail
WANT_VERSION="0.0.14"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCHES="$HERE/../patches"
VENV="${1:?usage: apply_patches.sh <venv-dir> [--sim-only|--real-only|--check]}"
MODE="${2:-all}"
PY="$VENV/bin/python"
[ -x "$PY" ] || { echo "no python at $PY" >&2; exit 2; }
have="$("$PY" -c 'import importlib.metadata as m; print(m.version("dimos"))' 2>/dev/null || true)"
[ "$have" = "$WANT_VERSION" ] || { echo "refusing: dimos is '${have:-not installed}', patches are for $WANT_VERSION" >&2; exit 3; }
SP="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
case "$MODE" in
  all|--check) list="0001 0002 0003 0004" ;;
  --sim-only) list="0001 0002 0003" ;;
  --real-only) list="0004" ;;
  *) echo "unknown option $MODE" >&2; exit 2 ;;
esac
rc=0
for n in $list; do
  f="$(ls "$PATCHES/$n"-*.patch)"
  name="$(basename "$f")"
  # -N: skip patches that look already applied (exit 1 + "previously applied" on both GNU and BSD patch).
  out="$(patch -p1 -N --dry-run -d "$SP" < "$f" 2>&1)" && ok=1 || ok=0
  if [ "$ok" = 1 ] && ! printf '%s' "$out" | grep -qi 'previously applied'; then
    if [ "$MODE" = "--check" ]; then
      echo "NOT applied:     $name"
      rc=1
    else
      patch -p1 -N -s -d "$SP" < "$f"
      echo "applied:         $name"
    fi
  elif printf '%s' "$out" | grep -qi 'previously applied' && patch -p1 -R --dry-run -f -d "$SP" < "$f" >/dev/null 2>&1; then
    echo "already applied: $name"
  else
    echo "CONFLICT (file differs from pristine $WANT_VERSION): $name" >&2
    exit 4
  fi
done
exit $rc
