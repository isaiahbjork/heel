# Copyright 2026 Isaiah Bjorklund
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Footprint sweep check behind TeleopGuard. Pure numpy, no dimos imports.

Given a body-frame twist, the robot pose and a costmap grid, roll the robot's rectangular footprint
forward along the constant-twist arc and find how far it can go before a swept cell is lethal. The
command is then scaled (all three axes by one factor, so the arc keeps its shape) to the speed the
robot can still stop from inside that free distance:

    v * t_react + v^2 / (2 * decel) <= free_distance - stop_margin

Cells under the footprint at the start pose are ignored: the robot is already there, and counting
them would lock it in place (a leg or a stale return under the body would forbid every move).

Unknown cells are allowed in general (driving into unexplored space is normal), but unknown cells
swept while reversing cap the speed at ``reverse_unknown_speed``: on a robot whose lidar looks
forward and down (Go2's head-mounted L1), the area behind and below the body is never observed, so
unknown there means "not looked at", not "free".
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

UNKNOWN = -1


@dataclass(frozen=True)
class GuardParams:
    length: float = 0.70  # footprint along body x (m)
    width: float = 0.31  # footprint along body y (m)
    center_offset: float = 0.0  # footprint center ahead of the pose point (m)
    margin: float = 0.05  # added on every side of the footprint (m)
    lethal: int = 100  # cost at or above this blocks
    check_distance: float = 1.2  # how far along the arc to look (m)
    check_angle: float = 1.6  # how far to look for a turn in place (rad)
    decel: float = 1.0  # m/s^2 the robot is assumed to brake at
    angular_decel: float = 3.0  # rad/s^2
    t_react: float = 0.25  # command latency + one control period (s)
    stop_margin: float = 0.05  # stop this far short of the first lethal cell (m)
    reverse_unknown_speed: float = 0.10  # m/s cap when reversing over unknown cells
    min_speed: float = 0.02  # below this a scaled linear speed is sent as zero (m/s)


@dataclass(frozen=True)
class GuardResult:
    vx: float
    vy: float
    wz: float
    scale: float
    free_distance: float  # m along the arc (rad for a turn in place); inf if nothing in range
    reason: str | None


def _footprint_points(p: GuardParams, spacing: float) -> NDArray[np.float64]:
    """Sample points covering the inflated footprint rectangle in the body frame (perimeter + interior)."""
    half_l = p.length / 2 + p.margin
    half_w = p.width / 2 + p.margin
    nx = max(2, math.ceil(2 * half_l / spacing) + 1)
    ny = max(2, math.ceil(2 * half_w / spacing) + 1)
    xs = np.linspace(-half_l, half_l, nx) + p.center_offset
    ys = np.linspace(-half_w, half_w, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def _integrate(x: float, y: float, yaw: float, vx: float, vy: float, wz: float, t: float):
    """Exact pose after time t under a constant body-frame twist."""
    if abs(wz) < 1e-9:
        c, s = math.cos(yaw), math.sin(yaw)
        return x + (vx * c - vy * s) * t, y + (vx * s + vy * c) * t, yaw
    th = wz * t
    # body-frame displacement for a constant twist, rotated into the world by the start yaw
    sx = (vx * math.sin(th) + vy * (math.cos(th) - 1.0)) / wz
    sy = (vx * (1.0 - math.cos(th)) + vy * math.sin(th)) / wz
    c, s = math.cos(yaw), math.sin(yaw)
    return x + sx * c - sy * s, y + sx * s + sy * c, yaw + th


def _cells(
    pts: NDArray[np.float64], x: float, y: float, yaw: float, origin: tuple[float, float], res: float
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    c, s = math.cos(yaw), math.sin(yaw)
    wx = x + pts[:, 0] * c - pts[:, 1] * s
    wy = y + pts[:, 0] * s + pts[:, 1] * c
    col = np.floor((wx - origin[0]) / res).astype(np.int64)
    row = np.floor((wy - origin[1]) / res).astype(np.int64)
    return row, col


def _allowed_speed(free: float, decel: float, t_react: float) -> float:
    """Largest v with v * t_react + v^2 / (2 decel) <= free."""
    if free <= 0:
        return 0.0
    a_t = decel * t_react
    return -a_t + math.sqrt(a_t * a_t + 2.0 * decel * free)


def check_twist(
    vx: float,
    vy: float,
    wz: float,
    pose: tuple[float, float, float],
    grid: NDArray[np.int8],
    origin: tuple[float, float],
    resolution: float,
    params: GuardParams = GuardParams(),
) -> GuardResult:
    """Scale a body-frame twist so the swept footprint stops short of lethal costmap cells.

    ``grid`` is indexed [row, col] = [y, x] with cell (0, 0) at ``origin`` (no rotation), as in
    OccupancyGrid. ``pose`` is (x, y, yaw) in the grid's frame. Cells outside the grid count as unknown.
    """
    p = params
    lin = math.hypot(vx, vy)
    if lin < 1e-6 and abs(wz) < 1e-6:
        return GuardResult(0.0, 0.0, 0.0, 1.0, math.inf, None)

    spacing = resolution / 2
    pts = _footprint_points(p, spacing)
    h, w = grid.shape
    x0, y0, yaw0 = pose

    def lookup(row, col):
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        vals = np.full(row.shape, UNKNOWN, dtype=np.int16)
        vals[inside] = grid[row[inside], col[inside]]
        return vals, inside

    # Cells under the start footprint, as flat indices into a grid padded so off-grid cells also hash.
    r0, c0 = _cells(pts, x0, y0, yaw0, origin, resolution)
    start = np.unique(r0 * (w + 4096) + c0)

    turn_in_place = lin < 1e-6
    if turn_in_place:
        rate = abs(wz)
        total, step = p.check_angle, spacing / max(p.length / 2 + p.margin, 1e-3)
    else:
        rate = lin
        total, step = p.check_distance, spacing
    n = max(1, math.ceil(total / step))

    free = math.inf
    unknown_reverse = False
    reversing = vx < -1e-6
    for i in range(1, n + 1):
        t = (i * step) / rate
        x, y, yaw = _integrate(x0, y0, yaw0, vx, vy, wz, t)
        row, col = _cells(pts, x, y, yaw, origin, resolution)
        vals, _ = lookup(row, col)
        new = ~np.isin(row * (w + 4096) + col, start, assume_unique=False)
        if np.any((vals >= p.lethal) & new):
            free = (i - 1) * step
            break
        if reversing and np.any((vals == UNKNOWN) & new):
            unknown_reverse = True

    reason = None
    if turn_in_place:
        allowed = _allowed_speed(free - p.stop_margin / max(p.length / 2, 1e-3), p.angular_decel, p.t_react) \
            if math.isfinite(free) else math.inf
    else:
        allowed = _allowed_speed(free - p.stop_margin, p.decel, p.t_react) if math.isfinite(free) else math.inf
    scale = 1.0 if allowed >= rate else max(0.0, allowed / rate)
    if math.isfinite(free) and scale < 1.0:
        reason = f"obstacle {free:.2f} {'rad' if turn_in_place else 'm'} along the {'turn' if turn_in_place else 'path'}"
    if unknown_reverse and not turn_in_place and lin * scale > p.reverse_unknown_speed:
        scale = p.reverse_unknown_speed / lin
        reason = reason or "reversing into unobserved space"
    if not turn_in_place and lin * scale < p.min_speed:
        scale = 0.0
    return GuardResult(vx * scale, vy * scale, wz * scale, scale, free, reason)
