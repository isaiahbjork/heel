"""Run DimOS navigation on the dog through go2hub. Dry run by default: plans, never sends a move.

  .venv/bin/python -m go2dimos.run --hub http://127.0.0.1:8766 --costmap-dir go2dimos/out
  # real driving (hub started with --allow-motion, phone e-stop in hand):
  .venv/bin/python -m go2dimos.run --hub http://127.0.0.1:8766 --drive --code <6 digits>

DimOS connects to the hub as role "planner" (name "DimOS"); it never opens a WebRTC link to the dog.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # repo root


def main() -> int:
    p = argparse.ArgumentParser(prog="go2dimos")
    p.add_argument("--hub", default=os.environ.get("GO2DIMOS_HUB", "http://127.0.0.1:8766"))
    p.add_argument("--drive", action="store_true", help="send moves (default: dry run, plans only)")
    p.add_argument("--code", default=os.environ.get("GO2DIMOS_CODE"), help="hub pairing code (needed to drive)")
    p.add_argument("--costmap-dir", default=os.environ.get("GO2DIMOS_COSTMAP_DIR", str(HERE / "go2dimos/out")))
    a = p.parse_args()
    if a.drive and not a.code:
        p.error("--drive needs --code (the hub's pairing code): motion is paired-only")
    # Module configs read these at import time in every worker process.
    os.environ.update(GO2DIMOS_HUB=a.hub, GO2DIMOS_DRY_RUN="0" if a.drive else "1",
                      GO2DIMOS_COSTMAP_DIR=a.costmap_dir)
    if a.code:
        os.environ["GO2DIMOS_CODE"] = a.code
    os.environ["PYTHONPATH"] = os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")])
    sys.path.insert(0, str(HERE))

    from dimos.core.coordination.module_coordinator import ModuleCoordinator

    from go2dimos.blueprint import go2_hub_nav

    bp = go2_hub_nav()
    print(f"go2dimos: hub {a.hub}, {'DRIVING (paired)' if a.drive else 'DRY RUN: plans only, no moves'}, "
          f"costmaps -> {a.costmap_dir}", flush=True)
    coordinator = ModuleCoordinator.build(bp)

    def _term(_s, _f):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try:
        coordinator.loop()
    except KeyboardInterrupt:
        pass
    finally:
        coordinator.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
