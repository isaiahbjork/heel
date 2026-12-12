"""Replay DimOS's global planner on a costmap snapshot PNG (written by connection.write_costmap_png).

The PNG is the raw global costmap (free grey, unknown black, occupied red, 4 px per 0.05 m cell, y up) with the
dog, goal and path drawn on top. This rebuilds the int8 grid (drawn marks count as free), finds the dog and goal
markers, and runs the same code DimOS runs on a replan: NavigationMap.make_gradient_costmap(1.1) (inflate by
robot_width * 1.1 / 2, voronoi gradient), _clear_robot_footprint, min_cost_astar. Coordinates are grid-local
(origin 0,0); the PNG carries no odom origin.

  ../.venv/bin/python -m go2dimos.replay_costmap go2dimos/tests/data/fail-1640/costmap_latest.png \
      --goal-from go2dimos/tests/data/fail-1640/plan_latest.png --widths 0.45 0.40 0.36

Pure numpy + DimOS's planner functions: no DimOS modules, no zenoh, no robot.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCALE = 4
RES = 0.05
# BGR as written by write_costmap_png
FREE, OCC = (60, 60, 60), (40, 40, 230)
DOG, GOAL, PATH = (255, 200, 0), (80, 220, 80), (255, 255, 255)


@dataclass
class Snapshot:
    grid: np.ndarray  # int8, rows = y (row 0 = lowest y), -1 unknown, 0 free, 100 occupied
    dog: tuple[float, float] | None  # grid-local metres
    dog_yaw: float | None
    goal: tuple[float, float] | None


def _centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _px_to_m(px: float, py: float, h: int) -> tuple[float, float]:
    return px / SCALE * RES, (h - py / SCALE) * RES


def load(png: str | Path) -> Snapshot:
    import cv2

    img = cv2.imread(str(png), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(png)
    H, W = img.shape[0] // SCALE, img.shape[1] // SCALE
    # sample the centre pixel of each cell (marks are drawn over the nearest-neighbour upscale)
    c = img[SCALE // 2::SCALE, SCALE // 2::SCALE][:H, :W].astype(int)

    def near(col, ref, tol=12):
        return np.all(np.abs(c - np.array(ref)) <= tol, axis=-1)
    grid = np.full((H, W), -1, np.int8)
    grid[near(c, FREE)] = 0
    grid[near(c, OCC)] = 100
    for mark in (DOG, GOAL, PATH):
        grid[near(c, mark, 40)] = 0
    grid[:7, :90] = np.where(grid[:7, :90] == 100, -1, grid[:7, :90])  # header text band
    grid = grid[::-1].copy()  # PNG row 0 = highest y

    full = img.astype(int)
    dog_px = np.all(np.abs(full - np.array(DOG)) <= 30, axis=-1)
    goal_px = np.all(np.abs(full - np.array(GOAL)) <= 30, axis=-1)
    dog = goal = yaw = None
    # the dog is a filled circle r=6 + a heading line: the densest blob is the body
    if dog_px.any():
        import cv2 as _cv
        n, lab, stats, cents = _cv.connectedComponentsWithStats(dog_px.astype(np.uint8))
        if n > 1:
            k = 1 + int(np.argmax(stats[1:, _cv.CC_STAT_AREA]))
            blob = lab == k
            # body centre = densest 13x13 window
            dens = _cv.boxFilter(blob.astype(np.float32), -1, (13, 13), normalize=False)
            py, px = np.unravel_index(int(np.argmax(dens)), dens.shape)
            ys, xs = np.nonzero(blob)
            far = np.argmax((xs - px) ** 2 + (ys - py) ** 2)
            yaw = math.atan2(-(ys[far] - py), xs[far] - px)
            dog = _px_to_m(px, py, H)
    g = _centroid(goal_px)
    if g:
        goal = _px_to_m(*g, H)
    return Snapshot(grid, dog, yaw, goal)


def plan(grid: np.ndarray, start: tuple[float, float], goal: tuple[float, float], robot_width: float,
         rotation_diameter: float = 0.8, size: float = 1.1):
    """DimOS 0.0.14 GlobalPlanner._find_wide_path on this grid. Returns (path or None, navigation costmap)."""
    from dimos.core.global_config import GlobalConfig
    from dimos.msgs.geometry_msgs.Vector3 import Vector3
    from dimos.msgs.nav_msgs.OccupancyGrid import OccupancyGrid
    from dimos.navigation.replanning_a_star.global_planner import GlobalPlanner
    from dimos.navigation.replanning_a_star.min_cost_astar import min_cost_astar
    from dimos.navigation.replanning_a_star.navigation_map import NavigationMap

    gc = GlobalConfig().model_copy(update={"robot_width": robot_width, "robot_rotation_diameter": rotation_diameter})
    og = OccupancyGrid(grid=grid.astype(np.int8), resolution=RES)
    sp, gp = Vector3(start[0], start[1], 0.0), Vector3(goal[0], goal[1], 0.0)
    nm = NavigationMap(gc, "voronoi" if sp.distance(gp) > 1.5 else "gradient")
    nm.update(og)
    cm = nm.make_gradient_costmap(size)
    gp_obj = GlobalPlanner.__new__(GlobalPlanner)
    gp_obj._global_config = gc
    GlobalPlanner._clear_robot_footprint(gp_obj, cm, nm.binary_costmap, sp)
    return min_cost_astar(cm, gp, sp), cm


def gap_report(grid: np.ndarray, x: float, y: float, radius_m: float = 3.0) -> float | None:
    """Narrowest free width (m) any passage near (x, y) offers: max over the area of 2 x distance to the nearest
    occupied cell, i.e. the widest body that fits somewhere within radius_m. Used for the fail reason."""
    from scipy import ndimage

    occ = grid >= 100
    if not occ.any():
        return None
    d = ndimage.distance_transform_edt(~occ) * RES
    H, W = grid.shape
    cx, cy = int(x / RES), int(y / RES)
    r = int(radius_m / RES)
    sub = d[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
    return float(2 * sub.max()) if sub.size else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("png")
    ap.add_argument("--goal-from", help="PNG with the goal marker (e.g. plan_latest.png)")
    ap.add_argument("--widths", type=float, nargs="+", default=[0.45, 0.40, 0.36])
    a = ap.parse_args()
    s = load(a.png)
    goal = s.goal or (load(a.goal_from).goal if a.goal_from else None)
    print(f"grid {s.grid.shape[1]}x{s.grid.shape[0]} occ {(s.grid >= 100).sum()} dog {s.dog} yaw "
          f"{None if s.dog_yaw is None else round(math.degrees(s.dog_yaw))} goal {goal}")
    if not (s.dog and goal):
        raise SystemExit("dog or goal marker not found")
    for w in a.widths:
        p, _ = plan(s.grid, s.dog, goal, w)
        n = len(p.poses) if p else 0
        L = sum(math.dist((p.poses[i].x, p.poses[i].y), (p.poses[i + 1].x, p.poses[i + 1].y))
                for i in range(n - 1)) if p else 0.0
        print(f"robot_width {w:.2f} (inflate r {w * 1.1 / 2:.3f} m): {'PATH ' + f'{n} pts {L:.1f} m' if p else 'NO PATH'}")


if __name__ == "__main__":
    main()
