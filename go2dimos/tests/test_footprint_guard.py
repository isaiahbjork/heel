# Copyright 2026 Dimensional Inc.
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

import math

import numpy as np
import pytest

from go2dimos.guard import GUARD

GuardParams, check_twist = GUARD.GuardParams, GUARD.check_twist

RES = 0.05
ORIGIN = (-5.0, -5.0)  # 200 x 200 cells, robot at the centre
P = GuardParams(length=0.70, width=0.31, margin=0.05)


def _grid(fill=0):
    return np.full((200, 200), fill, dtype=np.int8)


def _mark(grid, x, y, value=100):
    """Set the cell holding world point (x, y)."""
    grid[int((y - ORIGIN[1]) / RES), int((x - ORIGIN[0]) / RES)] = value


def _check(grid, vx=0.0, vy=0.0, wz=0.0, pose=(0.0, 0.0, 0.0), params=P):
    return check_twist(vx, vy, wz, pose, grid, ORIGIN, RES, params)


def test_free_space_passes_unchanged():
    r = _check(_grid(), vx=0.5, wz=0.3)
    assert (r.vx, r.wz, r.scale, r.reason) == (0.5, 0.3, 1.0, None)


def test_zero_twist_is_zero():
    r = _check(_grid())
    assert (r.vx, r.vy, r.wz) == (0.0, 0.0, 0.0)


def test_wall_close_ahead_slows_forward():
    g = _grid()
    for y in np.arange(-1.0, 1.0, RES):
        _mark(g, 0.60, y)  # front of the inflated footprint is at 0.40 m: 0.2 m of room
    r = _check(g, vx=0.5)
    assert 0.0 <= r.vx < 0.5
    assert r.free_distance == pytest.approx(0.20, abs=0.05)
    assert "obstacle" in r.reason


def test_wall_touching_stops_forward_but_not_reverse():
    g = _grid()
    for y in np.arange(-1.0, 1.0, RES):
        _mark(g, 0.45, y)
    assert _check(g, vx=0.3).vx == 0.0
    assert _check(g, vx=-0.3).vx == pytest.approx(-0.3)


def test_far_wall_does_not_slow():
    g = _grid()
    for y in np.arange(-1.0, 1.0, RES):
        _mark(g, 2.5, y)
    assert _check(g, vx=0.5).scale == 1.0


def test_low_obstacle_behind_off_centre_blocks_reverse():
    """The motivating case: a small obstacle behind one hind leg. A centre-line corridor misses it;
    the swept footprint (0.31 m wide + margin) does not."""
    g = _grid()
    _mark(g, -0.50, 0.12)
    r = _check(g, vx=-0.4)
    assert r.vx > -0.4  # slowed
    assert r.free_distance < 0.2
    assert _check(g, vx=0.4).vx == pytest.approx(0.4)  # forward unaffected


def test_unknown_behind_caps_reverse_speed():
    g = _grid(fill=-1)
    g[:, : int((0.0 - ORIGIN[0]) / RES)] = -1  # everything behind x=0 unknown
    g[:, int((0.0 - ORIGIN[0]) / RES) :] = 0  # ahead observed and free
    r = _check(g, vx=-0.4)
    assert r.vx == pytest.approx(-P.reverse_unknown_speed)
    assert r.reason == "reversing into unobserved space"
    assert _check(g, vx=0.4).vx == pytest.approx(0.4)


def test_unknown_ahead_is_allowed():
    g = _grid(fill=-1)
    assert _check(g, vx=0.4).vx == pytest.approx(0.4)


def test_cells_under_start_footprint_are_ignored():
    g = _grid()
    _mark(g, 0.0, 0.0)  # a return under the body (leg, noise)
    assert _check(g, vx=0.3).vx == pytest.approx(0.3)


def test_strafe_into_wall_is_stopped():
    g = _grid()
    for x in np.arange(-1.0, 1.0, RES):
        _mark(g, x, 0.27)  # left side of the inflated footprint is at 0.205 m: under 0.05 m of room
    assert _check(g, vy=0.3).vy == 0.0
    assert _check(g, vy=-0.3).vy == pytest.approx(-0.3)


def test_turn_in_place_near_corner_is_slowed():
    g = _grid()
    _mark(g, 0.30, 0.30)  # just outside the front-left corner, inside its turning circle
    r = _check(g, wz=1.0)
    assert 0.0 <= r.wz < 1.0
    assert _check(g, wz=-1.0).wz < 0  # turning away still allowed in some measure


def test_pose_and_yaw_are_respected():
    g = _grid()
    for x in np.arange(-1.0, 1.0, RES):
        _mark(g, x, 0.60)  # wall north of the robot
    facing_north = (0.0, 0.0, math.pi / 2)
    assert _check(g, vx=0.5, pose=facing_north).vx < 0.5
    assert _check(g, vx=0.5).vx == pytest.approx(0.5)  # facing east: wall is beside, not ahead


def test_output_never_exceeds_input_and_keeps_sign():
    rng = np.random.default_rng(0)
    g = _grid()
    for _ in range(300):
        _mark(g, rng.uniform(-3, 3), rng.uniform(-3, 3))
    for _ in range(200):
        vx, vy, wz = rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.3), rng.uniform(-1, 1)
        r = _check(g, vx, vy, wz, pose=(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-3, 3)))
        for a, b in ((vx, r.vx), (vy, r.vy), (wz, r.wz)):
            assert abs(b) <= abs(a) + 1e-9
            assert a * b >= 0
        assert 0.0 <= r.scale <= 1.0


def test_off_grid_counts_as_unknown():
    g = np.zeros((10, 10), dtype=np.int8)  # 0.5 m map around the origin corner
    r = check_twist(-0.4, 0.0, 0.0, (0.2, 0.2, 0.0), g, (0.0, 0.0), RES, P)
    assert r.vx == pytest.approx(-P.reverse_unknown_speed)
