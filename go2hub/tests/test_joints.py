"""state.joints / joints_age / rpy (contract: docs/PROTOCOL.md "joints"): parse, staleness, sim + fakecap."""
import time

from go2hub import capfile, fakecap
from go2hub.link import read_joints, view_state_topics
from go2hub.server import JOINTS_STALE_S, Hub
from go2hub.simlink import SIM_CALF, SIM_THIGH, sim_joints


def _low(q):
    return {"bms_state": {"soc": 77}, "motor_state": [{"q": v, "temperature": 30} for v in q]}


def test_read_joints():
    q = [0.01 * i for i in range(12)]
    assert read_joints(_low(q)) == [round(v, 4) for v in q]
    assert read_joints({"motor_state": [{"q": 0.0}] * 11}) is None          # fewer than 12
    assert read_joints({"motor_state": [{"q": 0.0}] * 11 + [{"q": float("nan")}]}) is None
    assert read_joints({"motor_state": [{"temperature": 30}] * 12}) is None  # no q
    assert read_joints({"bms_state": {"soc": 50}}) is None
    assert read_joints(None) is None
    # 20 motors on the wire (LowState_ has 20 slots): first 12 only
    assert len(read_joints({"motor_state": [{"q": 0.1}] * 20})) == 12


def test_state_msg_joints_and_age():
    hub = Hub(mode="replay", brake=False)
    st = hub.state_msg()
    assert st["joints"] is None and st["joints_age"] is None and st["rpy"] is None
    q = sim_joints(0.0, 0.0)
    hub.on_topic(time.time(), "rt/lf/lowstate", _low(q))
    hub.on_topic(time.time(), "rt/lf/sportmodestate", {"position": [0, 0, 0.3], "imu_state": {"rpy": [0.1, -0.2, 1.0]}})
    st = hub.state_msg()
    assert st["joints"] == q and 0 <= st["joints_age"] < 0.5
    assert st["rpy"] == [0.1, -0.2, 1.0]
    assert hub.battery == 77
    # a lowstate without motor_state keeps the last joints; stale -> null, age still reported
    hub.on_topic(time.time(), "rt/lf/lowstate", {"bms_state": {"soc": 76}})
    assert hub.state_msg()["joints"] == q
    hub.joints_t -= JOINTS_STALE_S + 1
    st = hub.state_msg()
    assert st["joints"] is None and st["joints_age"] > JOINTS_STALE_S
    # full-rate rt/lowstate also feeds joints
    hub.on_topic(time.time(), "rt/lowstate", _low([0.2] * 12))
    assert hub.state_msg()["joints"] == [0.2] * 12


def test_sim_joints_stand_and_trot():
    stand = sim_joints(1.3, 0.0)
    assert stand == [0.0, SIM_THIGH, SIM_CALF] * 4
    a, b = sim_joints(0.5, 0.5), sim_joints(0.5 + 3.14159, 0.5)
    assert a != stand
    # diagonal pairs move together: FR == RL, FL == RR
    assert a[0:3] == a[9:12] and a[3:6] == a[6:9] and a[0:3] != a[3:6]
    assert abs(a[1] - b[4]) < 1e-3  # FL is FR half a cycle later
    for i in range(12):  # inside the Menagerie joint ranges
        lo, hi = [(-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776)][i % 3]
        assert lo <= a[i] <= hi


def test_fakecap_carries_joints(tmp_path):
    p = fakecap.write(tmp_path / "f.cap", seconds=1, video=False)
    lows = [o["data"] for _, kind, o in capfile.read(str(p))
            if kind == capfile.TOPIC and o["topic"] == "rt/lf/lowstate"]
    assert len(lows) >= 9 and all(read_joints(d) for d in lows)


def test_viewcap_roundtrip_joints():
    q = sim_joints(0.7, 0.4)
    topics = dict(view_state_topics({"pose": {"x": 0, "y": 0, "z": 0.3, "yaw": 0}, "battery_pct": 60, "joints": q}))
    assert read_joints(topics["rt/lf/lowstate"]) == q
