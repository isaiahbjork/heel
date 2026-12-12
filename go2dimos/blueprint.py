"""go2_hub_nav: DimOS's own Go2 navigation stack on go2hub data (DimOS 0.0.14).

    HubGO2Connection --lidar--> VoxelGridMapper --global_map--> CostMapper --global_costmap--+
          ^   |  odom ------------------------------------------------------------------+   |
          |   +--clicked_point / stop_movement--> ReplanningAStarPlanner <--------------+---+
          |                                       | path, goal_reached --> HubGO2Connection (status to hub)
          +---- cmd_vel <-- MovementManager <-- nav_cmd_vel

Same modules as DimOS's `unitree_go2` blueprint (minus exploration/patrol/rerun), with two settings carried over
from earlier DimOS sim work: CPU voxels, "simple" occupancy 0.15-0.7 m above the
floor (DimOS's default height_cost made a parked car invisible), planner width 0.45 m / turn 0.8 m.
"""
from __future__ import annotations

import os
from typing import Any

ROBOT_WIDTH_M = float(os.environ.get("GO2DIMOS_ROBOT_WIDTH_M", 0.45))
TURN_DIAMETER_M = float(os.environ.get("GO2DIMOS_TURN_DIAMETER_M", 0.8))
MIN_Z_M = float(os.environ.get("GO2DIMOS_MIN_Z_M", 0.15))
MAX_Z_M = float(os.environ.get("GO2DIMOS_MAX_Z_M", 0.7))


def go2_hub_nav() -> Any:
    from dimos.core.coordination.blueprints import autoconnect
    from dimos.mapping.costmapper import CostMapper
    from dimos.mapping.pointclouds.occupancy import SimpleOccupancyConfig
    from dimos.mapping.voxels.module import VoxelGridMapper
    from dimos.navigation.movement_manager.movement_manager import MovementManager

    from go2dimos.connection import HubGO2Connection
    from go2dimos.planner import HubAStarPlanner  # ReplanningAStarPlanner + runtime width (Tight mode)

    parts = [
        HubGO2Connection.blueprint(),
        VoxelGridMapper.blueprint(emit_every=1, device="CPU:0"),
        CostMapper.blueprint(algo="simple", config=SimpleOccupancyConfig(min_height=MIN_Z_M, max_height=MAX_Z_M)),
        HubAStarPlanner.blueprint(robot_width=ROBOT_WIDTH_M, robot_rotation_diameter=TURN_DIAMETER_M),
        MovementManager.blueprint(),
    ]
    return autoconnect(*parts).global_config(n_workers=len(parts), robot_model="unitree_go2", viewer="none")
