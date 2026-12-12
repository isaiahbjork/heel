"""ReplanningAStarPlanner whose robot width can change at runtime (Tight mode), without patching DimOS.

DimOS 0.0.14 reads robot_width when it plans, not only at start: GlobalPlanner keeps one GlobalConfig object
(a model_copy with our overrides) and hands the same object to its NavigationMaps (inflation radius =
robot_width x 1.1 / 2 in make_gradient_costmap) and to the LocalPlanner's PathClearance (the "obstacle ahead" mask
width). GlobalConfig allows assignment (validate_assignment=True). So setting robot_width on that object changes
the next plan / replan and the obstacle check; no restart. HubGO2Connection publishes the width on
`nav_robot_width` whenever the hub's Tight mode toggles (0.36 m tight, 0.45 m normal).

UNVERIFIED on a running DimOS (this Mac runs the live one; a second DimOS knocks it out): the stream wiring
nav_robot_width Out -> In is checked statically (tests/test_recovery.py), the width change on a GlobalPlanner
in-process.
"""
from __future__ import annotations

from dimos_lcm.std_msgs import Float64
from reactivex.disposable import Disposable

from dimos.core.core import rpc
from dimos.core.stream import In
from dimos.navigation.replanning_a_star.module import ReplanningAStarPlanner
from dimos.utils.logging_config import setup_logger

logger = setup_logger()
MIN_WIDTH_M, MAX_WIDTH_M = 0.33, 0.6  # Go2 body is 0.31 m wide; below 0.33 the plan would graze walls


def set_planner_width(global_planner, width: float) -> float | None:
    """Set the width every part of this GlobalPlanner reads. Returns the width now in force (None = refused)."""
    w = float(width)
    if not (MIN_WIDTH_M <= w <= MAX_WIDTH_M):
        logger.warning("planner width refused", width=w)
        return None
    gc = global_planner._global_config
    gc.robot_width = w
    # the maps and the local planner hold the same object; re-point them if a DimOS update copied it
    for part in (global_planner._navigation_map, global_planner._navigation_map_near, global_planner._local_planner):
        if getattr(part, "_global_config", gc) is not gc:
            part._global_config = gc
    return gc.robot_width


class HubAStarPlanner(ReplanningAStarPlanner):
    nav_robot_width: In[Float64]

    @rpc
    def start(self) -> None:
        super().start()
        if self.nav_robot_width.transport is not None:
            self.register_disposable(Disposable(self.nav_robot_width.subscribe(self._on_width)))

    def _on_width(self, msg: Float64) -> None:
        try:
            w = set_planner_width(self._planner, msg.data)
            logger.info("planner robot_width", width=w)
        except Exception:
            logger.warning("planner width change failed", exc_info=True)
