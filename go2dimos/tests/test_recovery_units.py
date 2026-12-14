"""go2dimos.recovery units: geometry checks and the step machine on a fake host (no hub, no DimOS).
Run: .venv-cam/bin/python -m pytest -q go2dimos/tests/test_recovery_units.py"""
import math
import threading
import time

import numpy as np
import pytest

from go2dimos import recovery as R

RES = 0.05


def hallway(width=1.0, length=6.0, block_x=None, rear_x=None, unknown_behind=False):
    """Grid [y, x], origin (-2, -1): free floor, walls at +-width/2, optional wall-to-wall block / rear box."""
    h, w = int(2.0 / RES), int(length / RES)
    g = np.zeros((h, w), np.int8)
    ys = -1.0 + (np.arange(h) + 0.5) * RES
    xs = -2.0 + (np.arange(w) + 0.5) * RES
    g[np.abs(ys) >= width / 2, :] = 100
    if block_x is not None:
        g[:, np.abs(xs - block_x) < 0.1] = 100
    if rear_x is not None:
        g[:, np.abs(xs - rear_x) < 0.05] = 100
    if unknown_behind:
        g[np.ix_(np.abs(ys) < width / 2, xs < -0.4)] = -1
    return g, (-2.0, -1.0), RES


def test_config_hard_caps(monkeypatch):
    monkeypatch.setenv("GO2DIMOS_RECOVER_BACKUP_M", "2.0")
    monkeypatch.setenv("GO2DIMOS_RECOVER_BACKUP_V", "0.5")
    monkeypatch.setenv("GO2DIMOS_RECOVER_TOTAL_S", "120")
    c = R.RecoveryConfig()
    assert c.backup_m == 0.3 and c.backup_v == 0.15 and c.total_s == 20.0


def test_rotation_clear_in_hallway_and_blocked_at_the_nose():
    cm = hallway(1.0)
    assert R.rotation_clear(cm, (0.0, 0.0, 0.0), math.radians(30))[0]
    assert R.rotation_clear(cm, (0.0, 0.0, 0.0), math.radians(-60))[0]
    # 0.7 m hallway: the nose (0.35 m) + 5 cm margin reaches the wall at 90 deg
    assert not R.rotation_clear(hallway(0.7), (0.0, 0.0, 0.0), math.radians(90))[0]
    # something right at the nose: the front corner swings toward it, no turn
    g, o, r = hallway(1.0)
    xs = -2.0 + (np.arange(g.shape[1]) + 0.5) * RES
    g[:, (xs > 0.37) & (xs < 0.40)] = 100  # cell centre 0.375: its edge 0.35 = the nose
    ok, why = R.rotation_clear((g, o, r), (0.0, 0.0, 0.0), math.radians(30))
    assert not ok and "into the turn" in why


def test_rear_clear_costmap():
    assert R.rear_clear_costmap(hallway(1.0), (0.0, 0.0, 0.0), 0.3, 0.15)[0]
    ok, why = R.rear_clear_costmap(hallway(1.0, rear_x=-0.6), (0.0, 0.0, 0.0), 0.3, 0.15)
    assert not ok and "behind" in why
    ok, why = R.rear_clear_costmap(hallway(1.0, unknown_behind=True), (0.0, 0.0, 0.0), 0.3, 0.15)
    assert not ok and "unseen" in why


def test_rear_clear_hub_verdicts():
    good = {"ok": True, "fresh": True, "stop_back_m": 0.45, "brake": {"active": False, "dir": "back", "nearest_m": None}}
    assert R.rear_clear_hub(good, 0.3)[0]
    assert not R.rear_clear_hub(None, 0.3)[0]
    assert not R.rear_clear_hub({"ok": False, "reason": "brake off"}, 0.3)[0]
    assert not R.rear_clear_hub({**good, "brake": {"dir": "unknown", "nearest_m": None}}, 0.3)[0]
    assert not R.rear_clear_hub({**good, "fresh": False}, 0.3)[0]
    assert not R.rear_clear_hub({**good, "brake": {"dir": "back", "nearest_m": 0.6}}, 0.3)[0]  # needs 0.75
    assert R.rear_clear_hub({**good, "brake": {"dir": "back", "nearest_m": 0.8}}, 0.3)[0]
    # tight mode: the hub's reverse stop is 0.30 m
    assert R.rear_clear_hub({**good, "stop_back_m": 0.3, "brake": {"dir": "back", "nearest_m": 0.65}}, 0.3)[0]


def test_turn_clear_hub():
    ok = {"ok": True, "fresh": True, "brake": {}, "pts": [[0.0, 0.55], [1.0, 0.55]]}  # hallway wall 0.5 m left
    pose = (0.0, 0.0, 0.0)
    assert R.turn_clear_hub(ok, pose, math.radians(30))[0]
    low = {**ok, "pts": [[0.42, -0.1]]}  # a shoe 5 cm off the nose, right side: a left turn swings into it
    assert not R.turn_clear_hub(low, pose, math.radians(-30))[0]
    assert not R.turn_clear_hub({**ok, "pts": [[0.0, 0.25]]}, pose, math.radians(30))[0]
    assert not R.turn_clear_hub(None, pose, 0.5)[0] and not R.turn_clear_hub({"ok": False}, pose, 0.5)[0]
    assert not R.turn_clear_hub({**ok, "fresh": False}, pose, 0.5)[0]
    assert not R.turn_clear_hub({"ok": True, "fresh": True}, pose, 0.5)[0]  # old hub: no points


def test_turning_back_away_from_a_close_wall_is_allowed():
    # dog turned +30 deg in a 1.0 m hallway: its rear-right corner sits ~0.19 m off the wall; turning back to 0
    # moves every corner away from it, so it is allowed; turning further is not
    wall = [[x, -0.525] for x in np.arange(-1.0, 1.0, 0.05)] + [[x, 0.525] for x in np.arange(-1.0, 1.0, 0.05)]
    pose = (0.0, 0.0, math.radians(30))
    assert R.rotation_clear_pts(np.array(wall), pose, math.radians(-30))[0]
    pose = (0.0, 0.3, math.radians(30))  # pushed toward the left wall: further left turn = nose into it
    assert not R.rotation_clear_pts(np.array(wall), pose, math.radians(40))[0]


def test_turn_refused_when_hub_sees_something_low():
    h = FakeHost([], cm=hallway(1.0, block_x=1.5),
                 probe={"ok": True, "fresh": True, "stop_back_m": 0.45, "brake": {"dir": "back", "nearest_m": None},
                        "pts": [[0.0, 0.2], [0.0, -0.2], [-0.4, 0.0], [0.4, 0.0]]})  # low things all round
    rec = make(h)
    rec.begin("planner gave up")
    wait_idle(rec)
    assert "blocked: hub: obstacle" in h.failed[0], h.failed[0]
    assert not [m for m in h.moves if m[3] != 0.0]


def test_blocked_spot_and_way_width():
    cm = hallway(1.0, block_x=1.5)
    path = [[x, 0.0] for x in np.arange(0.0, 3.0, 0.1)]
    spot = R.blocked_spot(cm, path, (0.0, 0.0, 0.0), 0.45)
    assert spot and 1.1 < spot[0] < 1.5, spot
    pytest.importorskip("scipy")
    assert R.way_width(cm, (0.0, 0.0), (3.0, 0.0)) == 0.0 or R.way_width(cm, (0.0, 0.0), (3.0, 0.0)) < 0.1
    w = R.way_width(hallway(1.0), (0.0, 0.0), (3.0, 0.0))
    assert 0.85 <= w <= 1.0, w


class FakeHost:
    """Scripted host: replans answer from `plans` (True/False per call); moves integrate a kinematic pose."""
    name = "DimOS"

    def __init__(self, plans, cm=None, controller="DimOS", probe=None):
        self.plans, self.cm = list(plans), cm or hallway(1.0)
        self.p = [0.0, 0.0, 0.0]
        self.state = {"controller": controller, "link": True, "estop": False, "stop": False, "fallen": False,
                      "brake": {"active": False, "dir": None, "nearest_m": None}}
        self.moves, self.statuses, self.failed, self.replans = [], [], None, 0
        self.probe = probe if probe is not None else {"ok": True, "fresh": True, "stop_back_m": 0.45, "pts": [],
                                                       "brake": {"active": False, "dir": "back", "nearest_m": None}}
        self.rec = None
        self.t = time.monotonic()

    def _integrate(self):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        if self.moves:
            vx, vy, wz = self.moves[-1][1:]
            self.p[0] += math.cos(self.p[2]) * vx * dt
            self.p[1] += math.sin(self.p[2]) * vx * dt
            self.p[2] = R.wrap(self.p[2] + wz * dt)

    def pose(self):
        self._integrate()
        return tuple(self.p)

    def hub_state(self):
        return self.state

    def move(self, vx, vy, wz):
        self._integrate()
        if self.state["controller"] != "DimOS":
            return False
        self.moves.append((time.monotonic(), vx, vy, wz))
        return True

    def replan(self):
        self.replans += 1
        ok = self.plans.pop(0) if self.plans else False
        threading.Timer(0.05, lambda: self.rec.plan_result(True) if ok else self.rec.begin("again")).start()

    def costmap(self):
        return self.cm

    def brake_probe(self, *a, **kw):
        return self.probe

    def robot_width(self):
        return 0.45

    def goal(self):
        return (3.0, 0.0)

    def last_path(self):
        return [[x, 0.0] for x in np.arange(0.0, 3.0, 0.1)]

    def status(self, status, reason, extra):
        self.statuses.append((status, reason))

    def finish_failed(self, reason, extra):
        self.failed = (reason, extra)


def fast_cfg(**kw):
    return R.RecoveryConfig(**{"wait_s": 0.2, "settle_s": 0.05, "plan_timeout_s": 0.5, **kw})


def make(host, **kw):
    rec = R.Recovery(host, fast_cfg(**kw))
    host.rec = rec
    return rec


def wait_idle(rec, t=15):
    end = time.monotonic() + t
    while rec.active and time.monotonic() < end:
        time.sleep(0.02)
    assert not rec.active


def test_second_wait_finds_path_no_motion():
    h = FakeHost([False, True])
    rec = make(h)
    assert rec.begin("planner gave up")
    wait_idle(rec)
    assert h.failed is None and h.replans == 2 and not h.moves
    assert [s for s, _ in h.statuses] == ["blocked", "blocked"]


def test_all_steps_then_fail_with_spot():
    h = FakeHost([], cm=hallway(1.0, block_x=1.5))
    rec = make(h)
    rec.begin("planner gave up")
    wait_idle(rec)
    reason, extra = h.failed
    assert reason.startswith("blocked at (1."), reason
    assert "rescan: ok" in reason and "back-up: ok" in reason, reason
    assert h.replans == 5  # 3 waits + rescan + back-up
    turns = [m for m in h.moves if m[3] != 0.0]
    backs = [m for m in h.moves if m[1] < 0.0]
    assert turns and all(abs(m[3]) == 0.5 for m in turns)
    assert backs and all(m[1] == -0.15 and m[3] == 0.0 for m in backs)
    assert h.moves[-1][1:] == (0.0, 0.0, 0.0)  # ends with a stop
    assert -0.36 < h.p[0] < -0.25 and abs(h.p[2]) < math.radians(6), h.p
    assert extra["blocked_at"] and extra["recovery"]["step"] == "failed"


def test_abort_mid_wait_stops_everything():
    h = FakeHost([], cm=hallway(1.0, block_x=1.5))
    rec = make(h, wait_s=1.0)
    rec.begin("planner gave up")
    time.sleep(0.3)
    rec.abort("pilot")
    wait_idle(rec, 2)
    assert h.failed is None and not h.moves


def test_abort_mid_turn_stops_motion():
    h = FakeHost([], cm=hallway(1.0, block_x=1.5))
    rec = make(h)
    rec.begin("planner gave up")
    end = time.monotonic() + 5
    while not h.moves and time.monotonic() < end:
        time.sleep(0.01)
    rec.abort("stop")
    t_abort = time.monotonic()
    wait_idle(rec, 2)
    assert h.failed is None
    late = [m for m in h.moves if m[0] > t_abort + 0.15 and any(m[1:])]
    assert not late, late
    assert h.moves[-1][1:] == (0.0, 0.0, 0.0)


def test_no_control_means_no_motion():
    h = FakeHost([], controller="iPhone")  # Plan mode / a pilot drives: the hub never gave DimOS control
    rec = make(h)
    rec.begin("planner gave up")
    wait_idle(rec)
    assert not h.moves and "no rescan/back-up" in h.failed[0]


def test_latched_stop_mid_recovery_ends_motion():
    h = FakeHost([], cm=hallway(1.0, block_x=1.5))
    rec = make(h)
    rec.begin("planner gave up")
    end = time.monotonic() + 5
    while not h.moves and time.monotonic() < end:
        time.sleep(0.01)
    h.state["stop"] = True
    t = time.monotonic()
    wait_idle(rec)
    assert not [m for m in h.moves if m[0] > t + 0.15 and any(m[1:])]


def test_backup_refused_when_hub_says_unknown():
    h = FakeHost([], cm=hallway(1.0, block_x=1.5),
                 probe={"ok": True, "fresh": True, "stop_back_m": 0.45, "pts": [],
                        "brake": {"dir": "unknown", "nearest_m": None}})
    rec = make(h)
    rec.begin("planner gave up")
    wait_idle(rec)
    assert "back-up: refused: hub brake: rear unknown" in h.failed[0]
    assert not [m for m in h.moves if m[1] < 0]


def test_backup_stops_when_hub_brake_engages():
    h = FakeHost([], cm=hallway(1.0, block_x=1.5))
    rec = make(h)
    rec.begin("planner gave up")
    end = time.monotonic() + 10
    while not [m for m in h.moves if m[1] < 0] and time.monotonic() < end:
        time.sleep(0.01)
    h.state["brake"] = {"active": True, "dir": "back", "nearest_m": 0.46, "factor": 0.0, "stopped": True}
    wait_idle(rec)
    assert "stopped by the hub brake" in h.failed[0], h.failed[0]


def test_backup_goes_on_while_the_brake_only_slows_it():
    """12-13 10:57: rear free 0.95 m, the brake ramped the reverse to 91 % (active, not stopped): the back-up gave up
    at 0.00 m. Only `stopped` ends it now."""
    h = FakeHost([], cm=hallway(1.0, block_x=1.5))
    rec = make(h)
    h.state["brake"] = {"active": True, "dir": "back", "nearest_m": 0.95, "factor": 0.91, "stopped": False}
    rec.begin("planner gave up")
    wait_idle(rec)
    assert not any("stopped by the hub brake" in f for f in h.failed), h.failed
    assert [m for m in h.moves if m[1] < 0]


def test_brake_info_stopped_only_within_the_stop_distance():
    import numpy as np

    from go2hub import brake as B
    b = B.Brake()
    b.pose, b.fresh, b.now = {"x": 0.0, "y": 0.0, "yaw": 0.0}, True, 0.0
    b.grid.occupied_points = lambda now, x, y, r: np.array([[-0.35 - 0.08 - 0.95, 0.0]])
    b.grid.unknown_points = lambda now, x, y, r: np.zeros((0, 2))
    b.limit(-0.15, 0.0, 0.0)
    assert b.info.active and not b.info.stopped and 0.5 < b.info.factor < 1.0, b.info
    b.grid.occupied_points = lambda now, x, y, r: np.array([[-0.35 - 0.08 - 0.30, 0.0]])
    b.limit(-0.15, 0.0, 0.0)
    assert b.info.stopped and b.info.as_dict()["stopped"] is True


def test_time_cap():
    h = FakeHost([], cm=hallway(1.0, block_x=1.5))
    rec = R.Recovery(h, R.RecoveryConfig(wait_s=2.0, total_s=3.0, plan_timeout_s=0.5))
    h.rec = rec
    t0 = time.monotonic()
    rec.begin("planner gave up")
    wait_idle(rec, 8)
    assert time.monotonic() - t0 < 4.5
    assert "time cap" in h.failed[0]


def test_episode_cap_per_goal():
    h = FakeHost([True, True, True, True])
    rec = make(h, max_episodes=2)
    for _ in range(2):
        assert rec.begin("gave up")
        wait_idle(rec)
    assert rec.begin("gave up") is False  # third give-up on the same goal fails at once
    rec.new_goal()
    assert rec.begin("gave up")
    wait_idle(rec)


def test_planner_width_changes_inflation_at_runtime():
    dimos = pytest.importorskip("dimos.navigation.replanning_a_star.global_planner")
    from dimos.core.global_config import GlobalConfig
    from dimos.msgs.nav_msgs.OccupancyGrid import OccupancyGrid
    from dimos.msgs.geometry_msgs.Vector3 import Vector3
    from go2dimos.planner import set_planner_width

    gp = dimos.GlobalPlanner(GlobalConfig().model_copy(update={"robot_width": 0.45, "robot_rotation_diameter": 0.8}))
    g, (ox, oy), res = hallway(0.48)  # 0.48 m hallway: no path at 0.45 x 1.1, a path at 0.36 x 1.1
    from dimos.msgs.geometry_msgs.Pose import Pose
    og = OccupancyGrid(grid=g, resolution=res, origin=Pose(position=[ox, oy, 0.0]))
    gp.handle_global_costmap(og)
    start, goal = Vector3(0.0, 0.0, 0.0), Vector3(3.0, 0.0, 0.0)
    assert gp._find_wide_path(goal, start) is None
    assert set_planner_width(gp, 0.36) == 0.36
    assert gp._local_planner._global_config.robot_width == 0.36
    assert gp._find_wide_path(goal, start) is not None
    assert set_planner_width(gp, 0.2) is None  # below the body width: refused
