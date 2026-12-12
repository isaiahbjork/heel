"""Tests that need the DimOS venv (.venv has dimos + scipy, no pytest): runs the dimos/scipy tests of
test_recovery_units.py without pytest, plus the fail-1640 replay. Never starts DimOS modules.

  .venv/bin/python -m go2dimos.tests.run_dimos_checks
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


class _Skip(Exception):
    pass


class _PytestShim:
    @staticmethod
    def importorskip(name):
        import importlib
        return importlib.import_module(name)


sys.modules.setdefault("pytest", _PytestShim)  # the units file only uses importorskip here

from go2dimos.tests import test_recovery_units as U  # noqa: E402
from go2dimos import replay_costmap as RC  # noqa: E402


def replay_fail_1640():
    d = HERE / "data/fail-1640"
    after = RC.load(d / "costmap_latest.png")
    start = RC.load(d / "plan_latest.png")
    goal = start.goal
    # where the dog stopped vs where goal 5 started: DimOS's own odom, drawn by write_costmap_png
    moved = math.dist(after.dog, start.dog)
    assert 2.0 < moved < 3.0, moved
    # 2 min after the give-up the same planner finds a path from where the dog stood: the block was transient
    for w in (0.45, 0.36):
        p, _ = RC.plan(after.grid, after.dog, goal, w)
        assert p is not None and len(p.poses) > 50, w
    return moved


if __name__ == "__main__":
    U.test_blocked_spot_and_way_width()
    U.test_planner_width_changes_inflation_at_runtime()
    m = replay_fail_1640()
    print(f"ok: way_width, planner width at runtime, fail-1640 replay (dog moved {m:.2f} m in 22 s of path_following)")
