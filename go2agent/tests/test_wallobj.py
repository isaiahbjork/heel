"""wallobj + ledger on a synthetic side yard: two long walls, an end wall with a gate, a bin at the house wall, a
barrel at the block wall, a can in the gate corner (the 12-18 yard, as the hub's local obstacle grid would show it)."""
import math

import numpy as np

from go2agent import locate, wallobj
from go2agent.ledger import Ledger

RES = 0.05


def yard(noise=0):
    """8 x 8 m grid, origin (0, 0). Corridor x 2.0..5.0, end wall at y 7.0. Returns Occ."""
    g = np.zeros((160, 160), bool)

    def box(x0, y0, x1, y1):
        g[int(y0 / RES):int(y1 / RES) + 1, int(x0 / RES):int(x1 / RES) + 1] = True

    def ring(cx, cy, r):  # what the LiDAR sees of a round thing: its outline
        for a in np.linspace(0, math.tau, 40):
            g[int((cy + r * math.sin(a)) / RES), int((cx + r * math.cos(a)) / RES)] = True
    box(1.95, 0.5, 2.05, 7.0)   # house wall (west), with its footing ledge
    box(2.05, 0.5, 2.12, 7.0)
    box(5.0, 0.5, 5.08, 7.0)    # block wall (east)
    box(2.0, 7.0, 5.08, 7.08)   # end wall + gate
    g[int(4.2 / RES):int(4.9 / RES), int(2.0 / RES):int(2.1 / RES)] = False  # the stretch of wall the bin hides
    ring(2.75, 4.55, 0.3)       # blue bin, 0.35 m off the house wall
    ring(4.6, 4.0, 0.28)        # barrel, 0.1 m off the block wall
    ring(4.55, 6.5, 0.3)        # black can in the gate corner
    if noise:
        rng = np.random.default_rng(1)
        for _ in range(noise):
            g[rng.integers(20, 140), rng.integers(40, 100)] = True
    return locate.Occ(g, RES, 0.0, 0.0)


def near(objs, x, y, r=0.5):
    return [o for o in objs if math.hypot(o["x"] - x, o["y"] - y) <= r]


def test_finds_the_three_things_and_their_open_ends():
    occ = yard()
    objs = wallobj.find(occ, 3.5, 4.5, 4.0)
    assert len(objs) == 3, [(o["x"], o["y"]) for o in objs]
    b = near(objs, 2.75, 4.55)[0]
    opens = [e for e in b["ends"] if not e["closed"]]
    assert len(opens) == 2 and 0.2 <= b["gap"] <= 0.45
    for e in opens:  # lens 0.2 m off the house wall, about 1 m out along it, looking back along the wall
        assert abs(e["spot"][0] - 2.3) < 0.15 and abs(abs(e["spot"][1] - 4.55) - 1.3) < 0.25
        assert abs(abs(e["yaw"]) - 90) <= 3
    can = near(objs, 4.55, 6.5)[0]
    assert can["corner"]
    oc = [e for e in can["ends"] if not e["closed"]]
    assert 1 <= len(oc) <= 2  # along the block wall from the south, along the gate wall from the west
    assert all(not locate.Occ.at(occ, *e["spot"]) for o in objs for e in o["ends"] if not e["closed"])


def test_noise_specks_and_bare_walls_make_no_objects():
    occ = yard(noise=25)
    objs = wallobj.find(occ, 3.5, 4.5, 4.0)
    assert len(objs) == 3
    bare = locate.Occ(np.zeros((160, 160), bool), RES, 0.0, 0.0)
    bare.occ[10:150, 40:42] = True
    bare.occ[10:150, 100:102] = True
    assert wallobj.find(bare, 3.5, 4.0, 4.0) == []


def test_ledger_line_shots_both_ends_then_done():
    occ = yard()
    led = Ledger()
    new = led.merge(wallobj.find(occ, 3.5, 4.5, 4.0), 0.0)
    assert len(new) == 3 and led.current(3.5, 4.5) is None  # seen in passing: nothing holds the dog yet
    # a front photo of the bin from the middle of the passage: starts it, counts for nothing
    r = led.on_photo(3.6, 4.5, math.pi, 1, "ultrawide", 1.0)
    b = r["near"]
    assert b is not None and abs(b["x"] - 2.75) < 0.3 and not r["hits"] and r["why"]
    assert "off the wall" in r["why"] or "away from the wall" in r["why"]
    assert led.current(3.6, 4.5) is b and len(Ledger.line_up(b)) == 2
    # lens against the house wall south of the bin, looking north along it
    r = led.on_photo(2.3, 3.4, math.pi / 2, 2, "ultrawide", 2.0)
    assert [o for o, _e in r["hits"]] == [b] and not r["completed"] and len(Ledger.line_up(b)) == 1
    # the same from the north end
    r = led.on_photo(2.3, 5.7, -math.pi / 2, 3, "ultrawide", 3.0)
    assert r["completed"] == [b] and not Ledger.missing(b)
    # re-detection keeps the shots
    led.merge(wallobj.find(occ, 3.0, 5.0, 4.0), 4.0)
    assert not Ledger.missing(b) and len(led.objs) == 3


def test_agent_glue_photo_feedback_judge_note_and_gates():
    """The agent side end to end with a hub that serves the local grid: no notes from the agent anywhere."""
    import asyncio
    import base64
    import json
    import time
    import zlib

    from go2agent.agent import Agent, Task

    occ = yard()
    st = np.where(occ.occ.T, 2, 1).astype(np.uint8)  # hub layout: [i, j] = (x, y)
    pose = {"x": 3.6, "y": 4.5, "yaw": math.pi}

    class Hub:
        state, grid, dimos = {}, None, {}

        async def request(self, kind, answer, timeout, **msg):
            if kind == "local_grid":
                return {"ok": True, "res": RES, "n": 160, "ox": 0.0, "oy": 0.0, "pose": pose,
                        "b64": base64.b64encode(zlib.compress(st.tobytes())).decode()}
            return None

        async def get_json(self, *a, **k):
            return None

    async def main():
        a = Agent.__new__(Agent)
        a.hub = Hub()
        a.pose = lambda: dict(pose)
        a.plan_only = lambda: False
        a.client = lambda: None  # no judge: the line shots decide
        t = Task(id=1, text="find the hammer", profile="search")
        t.t0, t.limit_min = time.time(), 20.0
        a.task, a.runner = t, asyncio.get_running_loop().create_future()

        def shoot(x, y, yaw, fid):
            pose.update(x=x - 0.3 * math.cos(yaw), y=y - 0.3 * math.sin(yaw), yaw=yaw)  # lens 0.3 m ahead of the body
            a._shot(t, fid, "ultrawide")
            t.walls_scan_t = 0.0
            return a._wall_photo(t, fid, "ultrawide")
        # arriving next to the bin: the harness lists what stands at the walls, without any note from the agent
        await a._wall_arrive(t)
        assert len(t.walls.objs) == 3 and t.notes and "THINGS AT A WALL HERE" in t.notes[-1][0]["text"]
        txt = await shoot(3.3, 4.5, math.pi, 11)  # front photo of the bin
        assert "NOT a line shot" in txt and "still needs a photo down the wall line" in txt
        bin_ = t.walls.current(pose["x"], pose["y"])
        assert bin_ is not None and abs(bin_["x"] - 2.75) < 0.3
        # it may not leave, may not call it searched, may not report the hammer missing
        assert "not moving away" in await a._leave_check(t, [{"x": 3.5, "y": 0.4}])
        c, err = a._res(await a.tool_map_note(t, "blue bin", "searched", x=2.75, y=4.55, note="looks clear"))
        assert err and "NOT searched yet" in c and "line-up" in c
        r = await a.tool_report(t, "Hammer not found.")
        assert isinstance(r, tuple) and r[1] and "thing(s) at a wall" in r[0]
        notes = json.loads(await a.tool_map_notes(t))
        assert notes["things_at_walls"]["to_do"][0]["line_up_missing"]
        # the two line shots
        txt = await shoot(2.3, 3.4, math.pi / 2, 12)
        assert "LINE SHOT counted" in txt and "south" in txt
        txt = await shoot(2.3, 5.7, -math.pi / 2, 13)
        assert "LINE SHOT counted" in txt and "judge" in txt
        for _ in range(50):
            if bin_["status"] == "done":
                break
            await asyncio.sleep(0.02)
        assert bin_["status"] == "done" and "WALL THING DONE" in t.notes[-1][0]["text"]
        pose.update(x=3.4, y=4.3)
        assert await a._leave_check(t, [{"x": 3.5, "y": 0.4}]) is None
    asyncio.run(main())


def test_hub_local_grid_reaches_the_finder():
    """The wire: the hub's obstacle memory (go2hub.memgrid, [i, j] = (x, y)) -> agenthook.local_grid -> the agent's
    decode -> wallobj.find. One LiDAR frame of a wall with a bin in front of it, seen from 1.5 m."""
    import asyncio
    import time
    import types

    from go2agent.agent import Agent
    from go2hub import agenthook, memgrid

    pose = {"x": 3.5, "y": 4.5, "z": 0.31, "yaw": math.pi}
    pts = []
    for y in np.arange(1.5, 7.5, 0.02):       # wall at x = 2.0
        for z in (0.1, 0.25, 0.4):
            pts.append((2.0, y, z))
    for a in np.linspace(-1.9, 1.9, 60):       # the bin's face toward the dog, 0.35 m off the wall
        for z in (0.1, 0.3, 0.45):
            pts.append((2.65 + 0.3 * math.cos(a), 4.5 + 0.3 * math.sin(a), z))
    for x in np.arange(2.2, 5.0, 0.1):         # floor hits
        for y in np.arange(2.0, 7.0, 0.1):
            pts.append((x, y, 0.0))
    g = memgrid.MemGrid()
    now = time.monotonic()
    g.integrate(np.array(pts, float), pose, 0.0, now)
    hub = types.SimpleNamespace(brake=types.SimpleNamespace(grid=g), _brake_update=lambda: None,
                                current_pose=lambda: (pose, True))
    ans = agenthook.AgentHook.local_grid(types.SimpleNamespace(hub=hub))
    assert ans["ok"] and ans["n"] == 160

    class Hub:
        async def request(self, kind, answer, timeout, **msg):
            return ans
    a = Agent.__new__(Agent)
    a.hub = Hub()
    occ, _raw = asyncio.run(a._local_occ())
    assert occ.at(2.0, 3.0) and occ.at(2.0, 6.0) and not occ.at(3.5, 3.0)   # the wall is where it was put
    objs = wallobj.find(occ, pose["x"], pose["y"], 3.5)
    assert len(objs) == 1 and abs(objs[0]["x"] - 2.5) < 0.35 and abs(objs[0]["y"] - 4.5) < 0.2, objs
    assert sum(not e["closed"] for e in objs[0]["ends"]) == 2


def test_pointing_at_a_map_pixel_gives_that_spot():
    """go_to(frame=<map_image>, px=[u, v]): the pixel of the rendered map back to odom metres."""
    import asyncio

    from go2agent import mapimg
    from go2agent.agent import Agent, Task

    pose = {"x": 2.0, "y": -1.0, "yaw": 0.3}
    _png, meta = mapimg.render(pose)
    a = Agent.__new__(Agent)
    a.hub = type("H", (), {"grid": None})()
    t = Task(id=1, text="x")
    t.frames[7] = {"kind": "map", "map": {"x0": meta["x0"], "y0": meta["y0"], "x1": meta["x1"], "y1": meta["y1"],
                                          "ppm": meta["px_per_m"], "margin": mapimg.MARGIN}}
    wx, wy = 3.5, 1.25  # a spot 1.5 m east and 2.25 m north of the dog
    u = mapimg.MARGIN + (wx - meta["x0"]) * meta["px_per_m"]
    v = mapimg.MARGIN + (meta["y1"] - wy) * meta["px_per_m"]
    pt, err = asyncio.run(a._point(t, 7, [u, v]))
    assert err is None and abs(pt["x"] - wx) < 0.03 and abs(pt["y"] - wy) < 0.03 and pt["src"] == "map"
    pt, err = asyncio.run(a._point(t, 7, [5, 5]))          # in the margin
    assert pt is None and "outside the drawn map" in err
    pt, err = asyncio.run(a._point(t, 99, [100, 100]))     # not a frame it was shown
    assert pt is None and "not an image shown" in err
