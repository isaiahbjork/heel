"""Stop (tap) vs kill (estop) and hub fall auto-kill (PROTOCOL.md "Stop vs kill, and fall auto-kill")."""
import asyncio
import json
import math
from pathlib import Path

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from go2hub import capfile, fakecap
from go2hub.fall import FallConfig, FallDetector
from go2hub.link import ReplayLink, view_state_topics
from go2hub.server import Hub

GARAGE = Path(__file__).resolve().parents[1] / "captures" / "view-20261210-171537.cap"


def sport(roll_deg=0.0, pitch_deg=0.0, bh=0.31, mode=1):
    return {"imu_state": {"rpy": [math.radians(roll_deg), math.radians(pitch_deg), 0.0]}, "body_height": bh,
            "mode": mode, "position": [0, 0, 0.3], "velocity": [0, 0, 0]}


def feed(det, trace, dt=0.05, t0=0.0):
    """trace: list of sportmodestate dicts at 20 Hz; returns [(t, record)] for triggers."""
    out = []
    for i, d in enumerate(trace):
        r = det.update(d, t0 + i * dt)
        if r:
            out.append((round(t0 + i * dt, 2), r))
    return out


CFG = FallConfig(tilt_deg=60, tilt_s=0.3, height_m=0.12, recover_grace_s=6.0)


def test_roll_past_60_for_0_3_s_triggers_once():
    trace = [sport()] * 10 + [sport(roll_deg=75)] * 20
    hits = feed(FallDetector(CFG), trace)
    assert len(hits) == 1 and hits[0][1]["reason"] == "tilt" and hits[0][1]["roll_deg"] == pytest.approx(75, abs=0.1)
    assert hits[0][0] == pytest.approx(0.5 + 0.3, abs=0.06)


def test_short_tilt_spike_does_not_trigger():
    trace = [sport()] * 10 + [sport(pitch_deg=70)] * 5 + [sport()] * 10  # 0.25 s
    assert feed(FallDetector(CFG), trace) == []


def test_pitch_triggers_and_threshold_is_configurable():
    trace = [sport(pitch_deg=50)] * 20
    assert feed(FallDetector(CFG), trace) == []
    assert len(feed(FallDetector(FallConfig(tilt_deg=45, tilt_s=0.3)), trace)) == 1


def test_no_trigger_during_recovery_grace():
    det = FallDetector(CFG)
    det.commanded("RecoveryStand", 0.0)
    assert feed(det, [sport(roll_deg=120)] * 40) == []  # 2 s of rolling while getting up
    assert len(feed(det, [sport(roll_deg=120)] * 10, t0=6.5)) == 1


def test_height_collapse_while_standing_triggers_but_lie_down_does_not():
    trace = [sport(bh=0.31)] * 10 + [sport(bh=0.08)] * 5
    hits = feed(FallDetector(CFG), trace)
    assert len(hits) == 1 and hits[0][1]["reason"] == "height"
    det = FallDetector(CFG)
    det.commanded("StandDown", 0.4)
    assert feed(det, trace) == []


def test_stance_report_warns_when_not_upright():
    det = FallDetector(CFG)
    assert det.stance_report(sport())["warning"] is None
    assert "not upright" in det.stance_report(sport(roll_deg=170))["warning"]


@pytest.mark.skipif(not GARAGE.exists(), reason="live garage capture is local only (gitignored)")
def test_garage_recording_has_no_false_trigger():
    """30 s of a person driving the dog indoors (hub state: body height, mode; the recording has no roll/pitch)."""
    det, hits, n = FallDetector(CFG), [], 0
    for ts, kind, obj in capfile.read(GARAGE):
        if kind == capfile.TOPIC and obj.get("topic") == "hub/state":
            for topic, data in view_state_topics(obj["data"]):
                if topic == "rt/lf/sportmodestate":
                    n += 1
                    r = det.update(data, ts)
                    if r:
                        hits.append(r)
    assert n > 200 and hits == []


# hub level ------------------------------------------------------------------
@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    return str(fakecap.write(tmp_path_factory.mktemp("cap") / "fake.cap", seconds=4))


async def _hub(cap):
    hub = Hub(mode="replay", brake=False)
    hub.link = ReplayLink(cap, hub)
    srv = TestServer(hub.app())
    await srv.start_server()
    hub.start_loops()
    task = asyncio.create_task(hub.link.run_forever())
    await asyncio.sleep(0.3)
    return hub, srv, task


async def _close(hub, srv, task):
    task.cancel()
    await hub.stop_loops()
    await srv.close()


def test_stop_keeps_standing_and_latches(cap):
    async def go():
        hub, srv, task = await _hub(cap)
        async with aiohttp.ClientSession() as http:
            ws = await http.ws_connect(srv.make_url("/ws"))
            viewer = await http.ws_connect(srv.make_url("/ws"))
            await ws.send_str(json.dumps({"t": "hello", "name": "phone", "role": "pilot"}))
            await viewer.send_str(json.dumps({"t": "hello", "name": "cockpit", "role": "viewer"}))
            await ws.send_str(json.dumps({"t": "take_control"}))
            await ws.send_str(json.dumps({"t": "move", "vx": 0.2, "vy": 0, "wz": 0}))
            await asyncio.sleep(0.1)
            hub.link.sent.clear()
            await viewer.send_str(json.dumps({"t": "stop"}))  # any client
            await asyncio.sleep(0.1)
            names = [n for _, n, _ in hub.link.sent]
            assert "StopMove" in names and "Damp" not in names
            assert hub.state_msg()["stop"] is True and hub.health()["stop"] is True
            await ws.send_str(json.dumps({"t": "move", "vx": 0.2, "vy": 0, "wz": 0}))
            await asyncio.sleep(0.1)
            assert "Move" not in [n for _, n, _ in hub.link.sent]
            await ws.send_str(json.dumps({"t": "clear_estop"}))
            await ws.send_str(json.dumps({"t": "move", "vx": 0.2, "vy": 0, "wz": 0}))
            await asyncio.sleep(0.1)
            assert hub.state_msg()["stop"] is False and "Move" in [n for _, n, _ in hub.link.sent]
            await ws.close()
            await viewer.close()
        await _close(hub, srv, task)
    asyncio.run(go())


def test_fall_kills_without_any_client_and_recovery_clears(cap):
    async def go():
        hub, srv, task = await _hub(cap)
        task.cancel()  # we are the dog now: only our tilted sportmodestate stream
        await asyncio.sleep(0.05)
        hub.link.connected = True
        hub.link.sent.clear()
        for _ in range(12):  # 0.6 s rolled over, no WS client connected
            hub.on_topic(0, "rt/lf/sportmodestate", sport(roll_deg=100))
            await asyncio.sleep(0.05)
        names = [n for _, n, _ in hub.link.sent]
        assert names[:2] == ["StopMove", "Damp"]
        st = hub.state_msg()
        assert st["fallen"] is True and st["fall"]["reason"] == "tilt" and hub.health()["fallen"] is True
        async with aiohttp.ClientSession() as http:
            ws = await http.ws_connect(srv.make_url("/ws"))
            await ws.send_str(json.dumps({"t": "hello", "name": "phone", "role": "pilot"}))
            await ws.send_str(json.dumps({"t": "take_control"}))
            hub.on_topic(0, "rt/lf/sportmodestate", sport(roll_deg=100))  # keep the link fresh (lying flipped)
            await asyncio.sleep(0.1)
            hub.link.sent.clear()
            await ws.send_str(json.dumps({"t": "move", "vx": 0.2, "vy": 0, "wz": 0}))
            await ws.send_str(json.dumps({"t": "action", "name": "stand"}))
            await asyncio.sleep(0.1)
            assert [n for _, n, _ in hub.link.sent] == []  # moves and other actions refused while fallen
            hub.on_topic(0, "rt/lf/sportmodestate", sport(roll_deg=100))
            await ws.send_str(json.dumps({"t": "action", "name": "recovery"}))
            await asyncio.sleep(0.1)
            assert [n for _, n, _ in hub.link.sent] == ["RecoveryStand"]
            assert hub.state_msg()["fallen"] is False
            for _ in range(12):  # getting up rolls the body: no new trigger in the grace window
                hub.on_topic(0, "rt/lf/sportmodestate", sport(roll_deg=100))
                await asyncio.sleep(0.05)
            assert "Damp" not in [n for _, n, _ in hub.link.sent]
            assert hub.state_msg()["fallen"] is False
            await ws.close()
        await _close(hub, srv, task)
    asyncio.run(go())
