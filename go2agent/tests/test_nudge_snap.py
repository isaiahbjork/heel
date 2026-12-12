"""go2agent3: `nudge` (small hub moves under the brake, no DimOS goal) and goal snapping to open space (>= 1 m from
recorded obstacles, else the most open point). Sim hub + fake planner + FakeClaude: no API calls, no real dog."""
import asyncio
import json
import math

import numpy as np

from go2agent import locate
from go2agent.fakeclaude import FakeClaude, Reply, last_results, tool
from go2agent.tests.test_agent_sim import Rig, until


def _occ(cells):
    occ = np.zeros((200, 200), bool)  # 5 cm, origin (-5, -5)
    for x, y in cells:
        occ[int((y + 5) / 0.05), int((x + 5) / 0.05)] = True
    return locate.Occ(occ, 0.05, -5.0, -5.0)


def _wall_x(x, y0, y1):
    return [(x, y) for y in np.arange(y0, y1, 0.05)]


def _wall_y(y, x0, x1):
    return [(x, y) for x in np.arange(x0, x1, 0.05)]


def _near(occ, x, y):
    jj, ii = np.nonzero(occ.occ)
    return float(np.hypot(occ.ox + (ii + 0.5) * 0.05 - x, occ.oy + (jj + 0.5) * 0.05 - y).min())


# snap: pure geometry ------------------------------------------------------------------------------------------
def test_snap_moves_a_goal_off_a_wall_into_open_space():
    occ = _occ(_wall_x(1.0, -3, 3))
    s = locate.snap_goal((0.8, 0.0), occ, None)
    assert s["ok_1m"] and s["clear_m"] >= 1.0 and s["asked_clear_m"] < 0.3, s
    assert _near(occ, s["x"], s["y"]) >= 1.0 and s["moved_m"] <= 1.0 + 1e-6
    # an already open goal stays where it was asked
    s = locate.snap_goal((-2.0, 0.0), occ, None)
    assert s["moved_m"] == 0 and s["x"] == -2.0


def test_snap_in_a_hallway_takes_the_middle_and_says_so():
    occ = _occ(_wall_y(0.45, -3, 3) + _wall_y(-0.45, -3, 3))
    s = locate.snap_goal((0.0, 0.3), occ, None)
    assert not s["ok_1m"] and abs(s["y"]) <= 0.06 and s["clear_m"] >= 0.4, s


def test_snap_respects_known_floor_and_approach_side():
    occ = _occ(_wall_x(-1.5, -3, 3))
    floor = {(i, j) for i in range(-10, 30) for j in range(-10, 10)}  # known floor x -1..3, y -1..1 (0.1 cells)
    s = locate.snap_goal((-0.9, 0.0), occ, floor)
    assert s["x"] >= -1.0 and -1.0 <= s["y"] <= 1.0, s  # never onto unknown floor
    # approach: target at (3, 0), dog at (0, 0), stop 1 m -> stays >= 0.8 m from the target, on the dog's side
    occ = _occ(_wall_x(3.6, -3, 3))
    s = locate.snap_goal((2.0, 0.0), occ, None, radius=0.5, target=(3.0, 0.0), min_target_d=0.8, dog=(0.0, 0.0))
    assert s["x"] < 3.0 and math.hypot(s["x"] - 3.0, s["y"]) >= 0.8 - 1e-6, s


def test_snap_without_map_keeps_the_goal():
    assert locate.snap_goal((1.0, 1.0), None, None) is None


# nudge on the sim dog --------------------------------------------------------------------------------------------
async def _linked(r):
    assert await until(lambda: r.hub.link_ok(), 10)
    await asyncio.sleep(0.3)
    return r


def _script(*steps):
    out = []

    def script(i, messages, kw):
        if i:
            out.append(last_results(messages))
        if i < len(steps):
            return Reply(tool("nudge", **steps[i]))
        return Reply(tool("report", text="done"))
    return script, out


def test_nudge_moves_then_turns_and_releases_control():
    script, res = _script({"forward_m": 0.3}, {"turn_deg": 90}, {"forward_m": -0.2, "left_m": 0.0})

    async def go():
        r = await _linked(await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(script)))
        try:
            await r.pilot.send(t="agent_task", text="scoot forward a bit then turn left", id="n1", chat="chat-N")
            assert await until(lambda: r.pilot.events("done"), 25)
            a, b, c = (json.loads(x[0]) for x in res)
            assert a["ok"] and abs(a["moved_m"]["forward"] - 0.3) < 0.06, a
            assert b["ok"] and abs(b["turned_deg"] - 90) < 8, b
            assert c["ok"] and abs(c["moved_m"]["forward"] + 0.2) < 0.06, c
            x, y, yaw = r.dog()
            assert abs(x - 0.3) < 0.08 and abs(y + 0.2) < 0.08 and abs(math.degrees(yaw) - 90) < 8, (x, y, yaw)
            assert r.hub.safety.controller is None  # control back to none after each nudge
        finally:
            await r.close()
    asyncio.run(go())


def test_nudge_is_stopped_by_the_brake_and_refused_in_plan_only():
    # box face 0.7 m ahead: body front 0.35 + 8 cm clearance -> 0.27 m free, brake stop 0.35 m -> no forward motion
    script, res = _script({"forward_m": 0.4}, {"forward_m": -0.3})

    async def go():
        r = await _linked(await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [{"x": 0.9, "y": 0.0, "w": 0.4, "h": 1.0,
                                                                     "height": 0.5}]},
                              client=FakeClaude(script), brake=True))
        try:
            await asyncio.sleep(1.0)  # LiDAR frames into the brake grid
            await r.pilot.send(t="agent_task", text="get closer", id="n2", chat="chat-B")
            assert await until(lambda: r.pilot.events("done"), 25)
            a, b = (json.loads(x[0]) for x in res)
            assert not a["ok"] and "brake" in a["reason"] and a["moved_m"]["forward"] < 0.08, a
            assert b["ok"] and abs(b["moved_m"]["forward"] + 0.3) < 0.07, b  # backing away is free
        finally:
            await r.close()
    asyncio.run(go())


def test_nudge_aborted_by_a_stick_touch():
    script, res = _script({"forward_m": 0.4})

    async def go():
        r = await _linked(await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(script)))
        try:
            await r.pilot.send(t="agent_task", text="forward", id="n3", chat="chat-S")
            assert await until(lambda: r.hub.safety.controller == r.hub.agent.cid, 10)
            await asyncio.sleep(0.4)
            await r.pilot.send(t="move", vx=0.0, vy=0.0, wz=0.0)
            assert await until(lambda: r.pilot.events("cancelled"), 5)
            await asyncio.sleep(0.5)
            x, _, _ = r.dog()
            assert x < 0.3, x  # stopped well short of 0.4 m
            assert r.hub.safety.controller != r.hub.agent.cid
        finally:
            await r.close()
    asyncio.run(go())


def test_go_to_snaps_the_goal_and_shows_it():
    """Goal asked 0.3 m from a wall: the goal sent (and the viewpoint shown) is >= 1 m from it."""
    def script(i, messages, kw):
        if i == 0:
            return Reply(tool("go_to", x=2.2, y=0.0))
        script.res = last_results(messages)
        return Reply(tool("report", text="there"))

    async def go():
        r = await _linked(await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [{"x": 2.6, "y": 0.0, "w": 0.2, "h": 3.0,
                                                                     "height": 0.6}]},
                              client=FakeClaude(script), brake=True))
        try:
            await asyncio.sleep(1.0)
            assert r.hc.grid
            await r.pilot.send(t="agent_task", text="go to the wall", id="g1", chat="chat-G")
            assert await until(lambda: r.pilot.events("done"), 30)
            vp = r.pilot.events("viewpoints")[0]["viewpoints"][0]
            assert vp.get("asked") == [2.2, 0.0] and vp["x"] <= 2.5 - 1.0 + 0.06 and vp["clear_m"] >= 0.95, vp
            g = r.pilot.events("goal")[0]
            assert (g["x"], g["y"]) == (vp["x"], vp["y"])
            assert "goal moved" in " ".join(script.res), script.res
        finally:
            await r.close()
    asyncio.run(go())
