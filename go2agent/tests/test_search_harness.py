"""Search harness (12-17): go_to routes, frames by place, the notebook's "searched" check, the search profile."""
import asyncio
import json
import math

from go2agent.agent import GATE_MAX, Task
from go2agent.fakeclaude import FakeClaude, Reply, text, tool
from go2agent.tests.test_agent_sim import Rig, until
from go2agent.tools import PROFILES, SEARCH_TOOL_NAMES, SYSTEM_SEARCH, TOOL_NAMES


def _texts(messages):
    out = []
    for m in messages:
        if m["role"] != "user" or not isinstance(m["content"], list):
            continue
        for b in m["content"]:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text":
                out.append(b["text"])
            elif b.get("type") == "tool_result":
                c = b["content"]
                out += [c] if isinstance(c, str) else [x.get("text", "") for x in c if isinstance(x, dict)]
    return "\n".join(out)


def _names(messages):
    return [b.get("name") for m in messages if m["role"] == "assistant" for b in m["content"]
            if isinstance(b, dict) and b.get("type") == "tool_use"]


def _route_script(i, messages, kw):
    seen, names = _texts(messages), _names(messages)
    if "go_to" not in names:
        return Reply(text("Survey route."), tool("go_to", x=1.5, y=0.0, then=[{"x": 1.5, "y": 1.5}, {"x": 0.0, "y": 1.5}]))
    if "ROUTE ENDED:" not in seen:
        return Reply(tool("wait", max_s=20))
    if "frames_at" not in names:
        return Reply(tool("frames_at", camera="dog"))
    return Reply(tool("report", text="route done"))


def test_route_drives_through_the_waypoints_without_a_model_call_per_leg():
    async def go():
        fc = FakeClaude(_route_script)
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=fc)
        try:
            await r.pilot.send(t="agent_task", text="find the screwdriver in the yard", id="r1", profile="search")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 120), r.pilot.events()
            assert not r.pilot.events("failed"), r.pilot.events()
            seen = _texts(fc.calls[-1]["messages"])
            assert "ROUTE ENDED: 3 of 3 waypoints reached" in seen, seen[-1500:]
            x, y, _ = r.dog()
            assert math.hypot(x - 0.0, y - 1.5) < 0.6, (x, y)
            goals = [e for e in r.pilot.events("goal")]
            assert len(goals) == 3, goals  # one per waypoint, sent by the harness
            assert _names(fc.calls[-1]["messages"]).count("go_to") == 1  # one model call started all three legs
            assert "Stored dog frames along the last" in seen, seen[-800:]
            # the search profile: its own prompt and tool subset
            kw = fc.calls[0]
            assert kw["system"][0]["text"] == SYSTEM_SEARCH
            assert [t["name"] for t in kw["tools"]] == [n for n in TOOL_NAMES if n in SEARCH_TOOL_NAMES]
            assert r.hub.link.collided is False and r.hub.safety.controller is None
        finally:
            await r.close()
    asyncio.run(go())


def _drop_script(i, messages, kw):
    names = _names(messages)
    if "go_to" not in names:
        return Reply(tool("go_to", x=3.0, y=0.0, then=[{"x": 3.0, "y": 3.0}, {"x": 0.0, "y": 3.0}]))
    if "face" not in names:
        return Reply(tool("face", yaw_deg=90))
    if "wait" not in names:
        return Reply(tool("wait", max_s=3))
    return Reply(tool("report", text="stopped the route"))


def test_a_move_by_the_model_drops_the_rest_of_the_route(monkeypatch):
    monkeypatch.setattr("go2agent.agent.GO_TO_HOLD_S", 0.5)  # non-blocking go_to: the model acts while the dog drives

    async def go():
        fc = FakeClaude(_drop_script)
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=fc)
        try:
            await r.pilot.send(t="agent_task", text="find the screwdriver in the yard", id="r2")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 60), r.pilot.events()
            assert not r.pilot.events("failed"), r.pilot.events()
            seen = _texts(fc.calls[-1]["messages"])
            assert "ROUTE ENDED:" not in seen
            assert len(r.pilot.events("goal")) == 1  # the queued waypoints never went out
            await asyncio.sleep(1.5)
            x, y, _ = r.dog()
            assert y < 1.0, (x, y)  # it did not carry on to (3, 3)
            assert r.hub.safety.controller is None
        finally:
            await r.close()
    asyncio.run(go())


def test_searched_needs_close_photos_from_two_sides():
    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(_drop_script))
        try:
            a, t = r.agent, Task("g1", "find the hammer")
            shot = lambda x, y, yaw_deg, **k: t.shots.append({"x": x, "y": y, "yaw": math.radians(yaw_deg), "fid": len(t.shots) + 1,
                                                              "tilt": 0.0, "lens": "wide", "t": 0.0, **k})
            # nothing near: refused, the entry stays on the list as seen
            c, err = a._res(await a.tool_map_note(t, "blue bin", "searched", x=2.0, y=0.0))
            assert err and "NOT searched yet" in c and "no photo" in c, c
            assert [(n["name"], n["status"]) for n in t.notebook] == [("blue bin", "seen")]
            # a far photo and one that looked the other way do not count
            shot(-0.2, 0.0, 0)      # 2.2 m away
            shot(1.2, 0.0, 180)     # close but facing away
            c, err = a._res(await a.tool_map_note(t, "blue bin", "searched", x=2.0, y=0.0))
            assert err and "nearest photo of it was from 2.2 m" in c, c
            t.gate.clear()
            # two close photos from the same (west) side: still one side
            shot(1.0, 0.0, 0)
            shot(1.1, 0.3, -15, tilt=15.0)
            c, err = a._res(await a.tool_map_note(t, "blue bin", "searched", x=2.0, y=0.0))
            assert err and "one side (from the west" in c and "two sides" in c, c
            assert "Spots for the missing view" in c and "[from the east]" in c, c
            # the far end: accepted
            shot(2.9, 0.1, 180)
            c, err = a._res(await a.tool_map_note(t, "blue bin", "searched", x=2.0, y=0.0, note="both ends, nothing"))
            assert not err and json.loads(c)["saved"]["status"] == "searched", c
            notes = json.loads(await a.tool_map_notes(t))
            assert notes["notes"][0]["close_views_from"] == ["east", "west"] and notes["next_close_looks"] == []
            # another object: after GATE_MAX refusals "searched" is taken, flagged partial
            shot(5.0, 4.0, 90)
            for k in range(GATE_MAX):
                c, err = a._res(await a.tool_map_note(t, "barrel", "searched", x=5.0, y=5.0))
                assert err, c
            c, err = a._res(await a.tool_map_note(t, "barrel", "searched", x=5.0, y=5.0))
            assert not err and "partial" in json.loads(c)["saved"], c
            # an area needs a photo that looked at it; a seen object shows up as still to do; report asks once
            c, err = a._res(await a.tool_map_note(t, "north strip", "searched", kind="area", x=-6.0, y=6.0))
            assert err and "none of your photos" in c, c
            c, err = a._res(await a.tool_map_note(t, "grill", "seen", x=1.0, y=-3.0))
            assert not err and json.loads(c)["objects_not_searched"] == ["grill"], c
            c, err = a._res(await a.tool_report(t, "hammer not found"))
            assert err and "grill" in c and "not reported yet" in c, c
        finally:
            await r.close()
    asyncio.run(go())


def test_profiles():
    system, tools = PROFILES["search"]
    names = [t["name"] for t in tools]
    assert set(names) == set(SEARCH_TOOL_NAMES) and len(names) == 24
    assert "WALK THE WALLS" in system and "WATCH DISPATCH" not in system and "memory_search" not in system
    full, all_tools = PROFILES[""]
    assert "WALK THE WALLS" in full and "6. WATCH DISPATCH" in full and len(all_tools) == len(TOOL_NAMES) == 39


def _wall_agent(pose):
    """An Agent shell with a ledger holding the synthetic side yard of test_wallobj (bin at the house wall)."""
    import time

    from go2agent import wallobj
    from go2agent.agent import Agent, Task
    from go2agent.tests.test_wallobj import yard
    a = Agent.__new__(Agent)
    a.pose = lambda: pose
    a.plan_only = lambda: False

    async def no_scan(t, why, keep=False):
        return None
    a._wall_scan = no_scan
    t = Task(id=1, text="find", profile="search")
    t.t0 = time.time()
    t.walls.merge(wallobj.find(yard(), 3.5, 4.5, 4.0), time.time())
    return a, t


def test_leaving_a_started_wall_thing_is_refused_even_in_short_hops():
    """12-18: the agent photographed the bins from the front, drove off and called them checked."""
    import asyncio
    import math
    import time
    pose = {"x": 3.6, "y": 4.5, "yaw": math.pi}
    a, t = _wall_agent(pose)
    run = asyncio.run
    go = lambda x, y, *more: run(a._leave_check(t, [{"x": x, "y": y}, *more]))  # noqa: E731
    assert go(3.5, 0.6) is None                      # nothing started yet: passing by is free
    r = t.walls.on_photo(3.6, 4.5, math.pi, 1, "ultrawide", time.time())  # a front photo of the bin starts it
    b = r["near"]
    assert go(2.3, 3.3) is None and go(2.3, 5.8) is None   # its two line-up spots
    assert go(4.2, 3.0) is None                      # backing off for room
    why = go(3.5, 0.6, )                             # ~4 m away: refused, with the spots
    assert why and "not moving away" in why and "go_to(2.28" in why
    assert "not moving away" in go(3.0, 4.0, {"x": 3.5, "y": 0.5})   # a route waypoint far away: refused too
    pose.update(x=3.5, y=1.2)                        # crept out 3.4 m with nudges
    assert "not moving away" in go(3.5, 0.3)         # another hop further out
    assert go(3.0, 3.0) is None                      # back toward it
    # both line shots: free again
    t.walls.on_photo(2.3, 3.4, math.pi / 2, 2, "ultrawide", time.time())
    r = t.walls.on_photo(2.3, 5.7, -math.pi / 2, 3, "ultrawide", time.time())
    assert r["completed"] == [b]
    b["status"] = "done"
    assert go(3.5, 0.4) is None


def test_hold_is_never_a_deadlock():
    import asyncio
    import math
    import time
    from go2agent import agent as ag
    pose = {"x": 3.6, "y": 4.5, "yaw": math.pi}
    a, t = _wall_agent(pose)
    b = t.walls.on_photo(3.6, 4.5, math.pi, 1, "ultrawide", time.time())["near"]
    b["engaged"] = time.time() - ag.HOLD_MAX_S - 1   # it has been at it long enough
    res = [asyncio.run(a._leave_check(t, [{"x": 3.5, "y": 0.4}])) for _ in range(ag.HOLD_MAX_REFUSALS)]
    assert res[0] and res[-1] is None and b["status"] == "unfinished"

