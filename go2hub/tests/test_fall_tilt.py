"""Fall check vs tricks (2026-12-11 incident: Heart (MCF 1036) rears onto the hind legs; 1.9 s later the hub read
roll -172.6 deg, pitch -78.3 deg, called it a fall and damped the dog mid-trick).

1. Every trick (not basic / setting) suspends the fall check >= 10 s; a real fall still fires after the window.
2. Tilt = angle between body z and world up from the quaternion (w,x,y,z), not max(|roll|, |pitch|)."""
import asyncio
import math
import types

import pytest

from go2hub import actions, fakecap, fall, server
from go2hub.fall import FallConfig, FallDetector
from go2hub.link import ReplayLink
from go2hub.server import Hub


def quat(roll_deg, pitch_deg, yaw_deg=0.0):
    """ZYX Euler (deg) -> w,x,y,z."""
    r, p, y = (math.radians(v) / 2 for v in (roll_deg, pitch_deg, yaw_deg))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy]


def sport(roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, bh=0.31, q=True):
    imu = {"rpy": [math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)]}
    if q:
        imu["quaternion"] = quat(roll_deg, pitch_deg, yaw_deg)
    return {"imu_state": imu, "body_height": bh, "mode": 1, "position": [0, 0, 0.3], "velocity": [0, 0, 0]}


@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    return str(fakecap.write(tmp_path_factory.mktemp("cap") / "fake.cap", seconds=4))


CFG = FallConfig(tilt_deg=60, tilt_s=0.3, height_m=0.12, recover_grace_s=6.0)


# --- tilt metric -------------------------------------------------------------------------------------------------
def test_level_with_any_yaw_is_zero_tilt():
    for yaw in (0, 90, 179, -135):
        assert fall.tilt(sport(yaw_deg=yaw))[0] == pytest.approx(0, abs=1e-6)


def test_pure_pitch_and_roll():
    assert math.degrees(fall.tilt(sport(pitch_deg=-78))[0]) == pytest.approx(78, abs=0.01)
    assert math.degrees(fall.tilt(sport(roll_deg=45))[0]) == pytest.approx(45, abs=0.01)
    assert math.degrees(fall.tilt(sport(roll_deg=180))[0]) == pytest.approx(180, abs=0.01)


def test_gimbal_lock_incident_reading():
    """The incident's Euler pair is the flipped form of pitch ~-101.7 deg with roll ~7.4 deg: the body was reared
    just past vertical, not on its back. Quaternion and cos(r)cos(p) agree; on_back (>120 deg) is False."""
    d = sport(roll_deg=-172.6, pitch_deg=-78.3, yaw_deg=40)
    tq, src = fall.tilt(d)
    assert src == "quat"
    tr = fall.tilt_from_rpy(math.radians(-172.6), math.radians(-78.3))
    assert math.degrees(tq) == pytest.approx(math.degrees(tr), abs=0.01) == pytest.approx(101.6, abs=0.2)
    # same attitude written the other way round (roll +180, pitch 180 - p, yaw +180)
    alt = quat(-172.6 + 180, -180 + 78.3, 40 + 180)
    assert math.degrees(fall.tilt_from_quat(alt)) == pytest.approx(101.6, abs=0.2)
    s = FallDetector(CFG).stance(d)
    assert s["on_back"] is False and s["quat"] is not None and s["tilt_deg"] == pytest.approx(101.6, abs=0.2)


def test_reared_78_deg_reads_78_not_euler_max():
    """Body pitched -78 deg with +-10 deg roll (the attitude the incident's Euler pair suggests at a glance):
    quaternion tilt ~78 deg, under the 120 deg on-back line."""
    for r in (10.0, -10.0):
        t = math.degrees(fall.tilt_from_quat(quat(r, -78.0, 30.0)))
        assert t == pytest.approx(math.degrees(math.acos(math.cos(math.radians(r)) * math.cos(math.radians(78)))),
                                  abs=0.01)
        assert 78 <= t < 79


def test_zero_or_missing_quaternion_falls_back_to_rpy():
    d = sport(roll_deg=75, q=False)
    assert fall.tilt(d)[1] == "rpy" and math.degrees(fall.tilt(d)[0]) == pytest.approx(75, abs=0.01)
    d["imu_state"]["quaternion"] = [0, 0, 0, 0]  # what the dog sends while booting (live.log, error_code 1002)
    assert fall.tilt(d)[1] == "rpy"
    assert fall.tilt({"imu_state": {"quaternion": [0, 0, 0, 0], "rpy": [float("nan"), 0, 0]}}) is None


def test_quaternion_tilt_drives_the_detector():
    trace = [sport()] * 10 + [sport(roll_deg=-172.6, pitch_deg=-78.3)] * 10
    det = FallDetector(CFG)
    hits = [r for i, d in enumerate(trace) if (r := det.update(d, i * 0.05))]
    assert len(hits) == 1 and hits[0]["tilt_src"] == "quat" and hits[0]["tilt_deg"] == pytest.approx(101.6, abs=0.2)


# --- grace per action --------------------------------------------------------------------------------------------
def test_every_trick_has_at_least_10_s_grace():
    for c in actions.CATALOG:
        if c.category in ("basic", "setting"):
            assert c.grace_s == c.fall_grace_s, c.name
        else:
            assert c.grace_s >= 10.0, c.name
    assert actions.BY_NAME["heart"].grace_s == 10.0
    assert actions.BY_NAME["wallow"].grace_s == 12.0  # longer values kept
    assert actions.BY_NAME["balance"].grace_s == 0.0 and actions.BY_NAME["speed_level"].grace_s == 0.0


class Clock:
    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t

    def time(self):
        return self.t


def _hub(cap, monkeypatch):
    clk = Clock()
    for mod in (server, actions):
        monkeypatch.setattr(mod, "time", types.SimpleNamespace(monotonic=clk.monotonic, time=clk.time,
                                                                 sleep=lambda s: None))
    hub = Hub(mode="replay", brake=False)
    hub.link = ReplayLink(cap, hub)
    return hub, clk


def _run(hub, clk, trace, dt=0.05):
    for d in trace:
        hub._check_fall(d)
        clk.t += dt


def heart_trace():
    """Standing, rear up to pitch -80 deg on the hind legs (roll noise, Euler flips through the branch) for 3 s, back."""
    up = [sport(pitch_deg=-10 * i) for i in range(1, 9)]
    hold = [sport(roll_deg=(-172.6 if i % 2 else 3.0), pitch_deg=(-78.3 if i % 2 else -80.0)) for i in range(60)]
    down = [sport(pitch_deg=-80 + 10 * i) for i in range(9)]
    return [sport()] * 4 + up + hold + down + [sport()] * 20


def test_heart_trace_no_trigger_in_grace(cap, monkeypatch):
    hub, clk = _hub(cap, monkeypatch)
    hub.actions.grace_until = clk.t + actions.BY_NAME["heart"].grace_s  # what handle("heart") sets
    tr = heart_trace()
    assert len(tr) * 0.05 < 10
    _run(hub, clk, tr)
    assert not hub.safety.fallen


def test_heart_without_grace_would_have_fired(cap, monkeypatch):
    """Sanity: the trace itself is over the threshold (true tilt ~80-102 deg)."""
    hub, clk = _hub(cap, monkeypatch)
    _run(hub, clk, heart_trace())
    assert hub.safety.fallen


def test_real_fall_during_grace_fires_after_grace(cap, monkeypatch):
    hub, clk = _hub(cap, monkeypatch)
    hub.actions.grace_until = clk.t + actions.BY_NAME["heart"].grace_s
    _run(hub, clk, [sport()] * 20 + [sport(roll_deg=160)] * 170)  # falls at 1 s, on its back to 9.5 s
    assert not hub.safety.fallen
    _run(hub, clk, [sport(roll_deg=160)] * 14)  # to 10.2 s: grace ended at 10 s, 0.3 s of tilt not seen yet
    assert not hub.safety.fallen
    _run(hub, clk, [sport(roll_deg=160)] * 8)  # to 10.6 s
    assert hub.safety.fallen and hub.safety.fall["on_back"] is True
    assert hub.safety.fall["tilt_deg"] == pytest.approx(160, abs=0.1)


def test_heart_through_the_action_path_sets_10_s(cap, monkeypatch):
    """handle() applies grace_s (not the raw fall_grace_s, which is 0 for heart)."""
    hub, clk = _hub(cap, monkeypatch)
    cid = "c1"
    hub.safety.clients[cid] = types.SimpleNamespace(name="t", role="pilot")
    hub.safety.controller = cid
    hub.safety.link = True
    spawned = []
    hub.actions._spawn = lambda coro: (spawned.append(coro), coro.close())
    hub.actions.handle(cid, {"name": "heart"})
    assert hub.actions.grace_until == pytest.approx(clk.t + 10.0)
    assert hub.actions.fall_check_suspended()
    clk.t += 10.01
    assert not hub.actions.fall_check_suspended()
