"""go2harness (real runs 2026-12-12): gap check, perimeter sweep, legs only at unseen floor, auto Tight at a
narrow gap, face, timeline, no step caps + cost cap, hub agent_tight. No network, no API calls, no real dog."""
import asyncio
import json
import math

import numpy as np

from go2agent import agent as agentmod
from go2agent import locate
from go2agent.agent import Agent
from go2agent.fakeclaude import FakeClaude, Reply, last_results, text, tool
from go2agent.tests.test_units import StubHub
from go2hub import simcam


def _occ_from(points, x0=-1.0, y0=-1.0, w=260, h=220):
    occ = np.zeros((h, w), bool)
    for x, y in points:
        occ[int((y - y0) / 0.05), int((x - x0) / 0.05)] = True
    return locate.Occ(occ, 0.05, x0, y0)


def _wall_with_gap(gap_lo, gap_hi, x=3.0):
    return _occ_from([(x, y) for y in np.arange(-0.9, 8.9, 0.05) if not (gap_lo < y < gap_hi)])


# gap_check -----------------------------------------------------------------------------------------------------------
def test_gap_check_classifies_the_1219_gap():
    """16:19: DimOS gave up at a ~0.40 m gap the dog then walked through. A 0.42 m opening fits Tight, not normal."""
    g = locate.gap_check((1.0, 3.6), (5.0, 4.3), _wall_with_gap(3.79, 4.21))
    assert not g["fits_normal"] and g["fits_tight"] and g["fits_body"], g
    assert abs(g["center"][0] - 3.0) < 0.1 and abs(g["center"][1] - 4.0) < 0.1
    assert abs(g["heading_deg"]) <= 10  # square through a wall along y: heading east
    assert g["approach"][0] < 3.0 < g["exit"][0]
    narrow = locate.gap_check((1.0, 4.0), (5.0, 4.0), _wall_with_gap(3.86, 4.14))
    assert not narrow["fits_tight"] and not narrow["fits_body"] and narrow["width_m"] < 0.37, narrow
    open_ = locate.gap_check((1.0, 4.0), (5.0, 4.0), _wall_with_gap(2.0, 6.0))
    assert open_["open"], open_


# perimeter -------------------------------------------------------------------------------------------------------------
def test_perimeter_sweeps_the_walls_not_the_bin_nearest_first():
    fl = {(i, j) for i in range(0, 100) for j in range(0, 80)}  # 10 x 8 m yard, 0.1 m cells
    fl -= {(i, j) for i in range(45, 50) for j in range(35, 40)}  # a bin in the middle
    pts = [(x, -0.05) for x in np.arange(-0.1, 10.1, 0.05)] + [(x, 8.05) for x in np.arange(-0.1, 10.1, 0.05)]
    pts += [(-0.05, y) for y in np.arange(-0.1, 8.1, 0.05)] + [(10.05, y) for y in np.arange(-0.1, 8.1, 0.05)]
    pts += [(x, y) for x in np.arange(4.5, 5.0, 0.05) for y in np.arange(3.5, 4.0, 0.05)]
    r = locate.perimeter_viewpoints(None, (5.0, 6.0), _occ_from(pts), floor=fl, see_m=3.0)
    vps = r["viewpoints"]
    assert r["covered_frac"] >= 0.9 and len(vps) >= 4, r
    for v in vps:  # every viewpoint near an outer wall, never parked by the bin in the middle
        edge = min(v["x"], 10 - v["x"], v["y"], 8 - v["y"])
        assert 0.6 <= edge <= 1.7, v
        # it faces outward (toward the wall it covers), not into the yard centre
        fx, fy = math.cos(math.radians(v["face_deg"])), math.sin(math.radians(v["face_deg"]))
        assert fx * (v["x"] - 5.0) + fy * (v["y"] - 4.0) > 0, v
    first = vps[0]
    assert math.hypot(first["x"] - 5.0, first["y"] - 6.0) <= min(math.hypot(v["x"] - 5.0, v["y"] - 6.0) for v in vps) + 1.0


# legs: only where the floor runs out ----------------------------------------------------------------------------------
def test_known_floor_route_drives_through_unknown_edge_pauses():
    path = [[x * 0.1, 0.0] for x in range(0, 121)]
    floor_all = {(i, j) for i in range(-5, 130) for j in range(-5, 5)}
    rc = locate.route_check(path, (12.0, 0.0), None, floor_all)
    assert len(rc["legs"]) >= 3
    assert Agent._leg_or_stop(None, {"sure": False}, rc) is None  # 16:23 patio: 8 pauses for nothing
    floor_half = {(i, j) for i in range(-5, 70) for j in range(-5, 5)}
    rc = locate.route_check(path, (12.0, 0.0), None, floor_half)
    # heelbench 12-14: exploring drives on into never-seen floor (no pause at the edge) ...
    assert Agent._leg_or_stop(None, {"sure": False}, rc) is None
    # ... and with GO2AGENT_EXPLORE_UNSEEN=0 the old pause at the unknown edge is back
    import go2agent.agent as am
    old, am.EXPLORE_UNSEEN = am.EXPLORE_UNSEEN, False
    try:
        leg = Agent._leg_or_stop(None, {"sure": False}, rc)
    finally:
        am.EXPLORE_UNSEEN = old
    assert leg is not None and leg["why"] in ("unknown edge", "max") and leg["x"] <= 7.1, rc["legs"]


def test_explore_goal_into_unseen_floor_is_not_pulled_back():
    """heelbench 12-14: frontier goals were snapped 0.4-1 m back onto seen floor, so the dog crept edge to edge."""
    floor = {(i, j) for i in range(-10, 20) for j in range(-10, 10)}  # seen floor x -1..2
    walls = locate.Occ(np.zeros((200, 200), bool), 0.05, -5.0, -5.0)  # nothing seen in the way
    s = locate.snap_goal((4.0, 0.0), walls, floor, dog=(0.0, 0.0), walls=walls, explore=True)
    assert s is not None and s.get("unseen") and abs(s["x"] - 4.0) < 1e-6, s
    s = locate.snap_goal((4.0, 0.0), walls, floor, dog=(0.0, 0.0), walls=walls, explore=False)
    assert s is None or s["x"] <= 2.0, s  # without explore: stays on seen floor
    wall = np.zeros((200, 200), bool)
    wall[:, int((3.0 + 5) / 0.05)] = True  # a seen wall at x = 3 between the dog and the goal
    walled = locate.Occ(wall, 0.05, -5.0, -5.0)
    s = locate.snap_goal((4.0, 0.0), walled, floor, dog=(0.0, 0.0), walls=walled, explore=True)
    assert s is None or not s.get("unseen"), s  # never through a seen wall


# agent against a stub hub ------------------------------------------------------------------------------------------
class Hub2(StubHub):
    """Stub hub that answers goals, agent_tight, agent_nudge and memory queries."""

    def __init__(self, gap_w=0.40):
        super().__init__()
        self.state.update(dimos={"ok": True}, tight=False)
        self.gap_w, self.goals, self.tights, self.nudges = gap_w, [], [], []
        self.frames, self.mem_hits, self.queries = [], [], []

    async def request(self, kind, answer, timeout, /, **m):
        if kind == "goal":
            self.goals.append((m["x"], m["y"], self.state["tight"]))
            self.dimos_seq += 1
            if self.state["tight"]:
                self.dimos = {"status": "arrived", "goal": {"x": m["x"], "y": m["y"]}}
                self.state["pose"] = {"x": m["x"], "y": m["y"], "yaw": 0.0}
            else:
                self.dimos = {"status": "failed", "goal": {"x": m["x"], "y": m["y"]},
                              "reason": f"blocked at (1.0, 0.0): the way is at most {self.gap_w:.2f} m wide here, the "
                                        "planner needs 0.50 m (Tight mode plans for 0.40 m). Tried: ..."}
            return {"ok": True}
        if kind == "agent_tight":
            self.tights.append(m["on"])
            self.state["tight"] = bool(m["on"])
            return {"ok": True, "tight": self.state["tight"]}
        if kind == "agent_nudge":
            self.nudges.append(m)
            p = self.state["pose"]
            p["yaw"] = math.remainder(p["yaw"] + m["dyaw"], 2 * math.pi)
            return {"ok": True, "moved": [0, 0], "turned": m["dyaw"]}
        if kind == "memory_query":
            self.queries.append(m)
            return {"hits": self.mem_hits}
        return None

    async def get_json(self, path, timeout=5):
        if path.startswith("/memory/frames"):
            src = "watch" if "src=watch" in path else None
            fr = [f for f in self.frames if not src or str(f.get("src", "")).startswith(src)]
            return {"frames": fr}
        return None

    async def get_bytes(self, path, timeout=5):
        if path.startswith("/memory/frame/"):
            return simcam.render((0, 0, 0), [])
        return None


async def _run(hub, script, text_="go through there", **kw):
    ag = Agent(hub, client=FakeClaude(script), **kw)
    _run.n = getattr(_run, "n", 0) + 1
    await ag.start("h1", text_, chat=f"harness-{_run.n}")
    for _ in range(400):
        if not ag.working():
            break
        await asyncio.sleep(0.02)
    return ag


def test_no_path_at_a_gap_that_fits_switches_tight_on_and_retries():
    async def go():
        hub = Hub2(gap_w=0.40)
        res = {}

        def script(i, m, k):
            if i == 0:
                return Reply(tool("go_to", x=3.0, y=0.0, sure=True))
            res["go_to"] = " ".join(last_results(m))
            return Reply(tool("report", text="through"))
        ag = await _run(hub, script)
        assert hub.tights == [True], hub.tights
        assert [g[2] for g in hub.goals] == [False, True], hub.goals  # same goal again, with Tight on
        assert '"result": "arrived"' in res["go_to"] and "tight mode: switched ON" in res["go_to"], res
        assert hub.events("done")
        assert any("tight mode" in (e.get("text") or "") for e in hub.events("say"))
        first = ag._client.calls[0]["messages"][0]["content"][0]["text"]
        assert "no step or viewpoint limit" in first and "Budgets" not in first, first
    asyncio.run(go())


def test_no_path_at_a_gap_narrower_than_the_body_says_so():
    async def go():
        hub = Hub2(gap_w=0.25)
        res = {}

        def script(i, m, k):
            if i == 0:
                return Reply(tool("go_to", x=3.0, y=0.0, sure=True))
            res.setdefault("go_to", " ".join(last_results(m)))  # a 2nd call answers the escape reminder
            return Reply(tool("report", text="no way"))
        await _run(hub, script)
        assert hub.tights == [] and len(hub.goals) == 1
        out = json.loads(res["go_to"].split("\n")[0])
        assert out["result"] == "no path" and "narrower than the body" in out["next"], out
    asyncio.run(go())


def test_face_turns_to_a_map_heading_in_90_deg_steps():
    async def go():
        hub = Hub2()
        res = {}

        def script(i, m, k):
            if i == 0:
                return Reply(tool("face", yaw_deg=-150))
            res["face"] = " ".join(last_results(m))
            return Reply(tool("report", text="facing"))
        await _run(hub, script)
        out = json.loads(res["face"])
        assert out["ok"] and abs(out["facing_deg"] - (-150)) <= 6, out
        assert all(abs(n["dyaw"]) <= math.radians(90) + 1e-6 for n in hub.nudges) and len(hub.nudges) == 2
        assert hub.nudges[0]["dyaw"] < 0  # -150 from 0: turn right (CW), the short way
    asyncio.run(go())


def test_timeline_orders_sightings_from_every_camera():
    async def go():
        hub = Hub2()
        now = __import__("time").time()
        hub.mem_hits = [
            {"frame": 11, "x": -9.0, "y": 2.0, "yaw": 0.0, "pose_frame": "odom", "t": now - 600, "src": "dog", "score": 0.30},
            {"frame": 12, "x": -9.5, "y": 1.0, "yaw": 1.0, "pose_frame": "odom", "t": now - 300, "src": "rider-back", "score": 0.31},
            {"frame": 9, "x": 0.0, "y": 0.0, "t": now - 9000, "src": "dog", "score": 0.31},  # outside the window
        ]
        hub.frames = [{"frame": 13, "t": now - 120, "src": "watch:watch-side-yard", "fixed": True, "camera": "Side yard",
                       "label": "person", "desc": "person in a dark hoodie walking to the gate", "x": None, "y": None},
                      {"frame": 14, "t": now - 60, "src": "watch:watch-side-yard", "fixed": True, "camera": "Side yard",
                       "label": "cat", "desc": "cat", "x": None, "y": None}]
        res = {}

        def script(i, m, k):
            if i == 0:
                return Reply(tool("timeline", text="person near the gate", since_min=60))
            res["tl"] = last_results(m)[0]
            res["n_img"] = sum(1 for r in m[-1]["content"] if r.get("type") == "tool_result"
                               for b in (r["content"] if isinstance(r["content"], list) else []) if b.get("type") == "image")
            return Reply(tool("report", text="14:02"))
        ag = await _run(hub, script, text_="when did someone last pass the gate?")
        out = json.loads(res["tl"])
        rows = out["sightings_oldest_first"]
        assert [r["frame"] for r in rows] == [11, 12, 13], rows  # time order; cat event and the old frame left out
        assert rows[0]["dog_at"]["x"] == -9.0 and "Side yard" in rows[2]["camera"] and "hoodie" in rows[2]["what"]
        q = hub.queries[0]
        assert q["since"] < q["until"] and q["k"] >= 20
        assert res["n_img"] == 3
    asyncio.run(go())


def test_cost_cap_asks_for_a_report_then_ends(monkeypatch):
    monkeypatch.setattr(agentmod, "MAX_COST_USD", 0.001)

    async def go():
        hub = Hub2()
        ag = await _run(hub, lambda i, m, k: Reply(tool("places")))
        msgs = ag._client.calls[-1]["messages"]
        assert any(isinstance(b, dict) and "Safety cap reached" in b.get("text", "") for mm in msgs
                   if mm["role"] == "user" for b in mm["content"])
        assert "safety cap" in hub.events("failed")[0]["text"]
        assert len(ag._client.calls) == 1 + agentmod.CAP_GRACE_CALLS
    asyncio.run(go())


def test_unlimited_by_default_many_viewpoints():
    async def go():
        hub = Hub2()
        hub.state["tight"] = True  # goals arrive

        def script(i, m, k):
            return Reply(tool("go_to", x=float(i + 1), y=0.0, sure=True)) if i < 12 else Reply(tool("report", text="x"))
        ag = await _run(hub, script)
        assert len(hub.goals) == 12 and hub.events("done"), hub.events()
        assert ag.max_viewpoints is None and ag.max_calls is None
    asyncio.run(go())


# hub side: agent_tight is task-scoped ---------------------------------------------------------------------------------
def test_hub_agent_tight_only_in_a_task_and_off_at_the_end():
    from go2agent.tests.test_agent_sim import Rig, until
    seen = {}

    def script(i, m, k):
        if i == 0:
            return Reply(tool("set_tight", on=True))
        seen["res"] = " ".join(last_results(m))
        return Reply(tool("report", text="through"))

    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(script))
        try:
            assert not r.hub.tight
            r.hub.agent._agent_tight(r.hub.agent.cid, {"on": True, "id": "x"})  # no task armed: refused
            assert not r.hub.tight
            await r.pilot.send(t="agent_task", text="squeeze through", id="T1")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 30), r.pilot.events()
            assert '"tight": true' in seen["res"], seen
            assert await until(lambda: not r.hub.tight, 5)  # the task ended: Tight off again
        finally:
            await r.close()
    asyncio.run(go())
