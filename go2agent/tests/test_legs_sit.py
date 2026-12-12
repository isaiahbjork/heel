"""Trips in legs + route check, sit -> RiseSit, hub drain before a restart, thinking blocks
from an older prompt. Sim hub + fake planner + FakeClaude: no API calls, no real dog."""
import asyncio
import json
import math

import numpy as np

from go2agent import locate
from go2agent.agent import _strip_thinking
from go2agent.fakeclaude import FakeClaude, Reply, last_results, text, tool
from go2agent.tests.test_agent_sim import Rig, until


def _line(x0, y0, x1, y1, step=0.1):
    n = int(math.hypot(x1 - x0, y1 - y0) / step)
    return [[x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n] for k in range(n + 1)]


def _floor_box(x0, x1, y0, y1):
    return {(i, j) for i in range(int(math.floor(x0 / 0.1)), int(math.floor(x1 / 0.1)) + 1)
            for j in range(int(math.floor(y0 / 0.1)), int(math.floor(y1 / 0.1)) + 1)}


# route_check: pure geometry -------------------------------------------------------------------------------------
def test_straight_trip_cut_into_legs_of_at_most_4_m():
    path = _line(0, 0, 9, 0)
    rc = locate.route_check(path, (9, 0), None, None)
    assert rc["suspect"] is None and rc["path_m"] == 9.0 and rc["detour"] == 1.0
    legs = rc["legs"]
    assert [g["why"] for g in legs][-1] == "goal" and (legs[-1]["x"], legs[-1]["y"]) == (9.0, 0.0)
    steps = [legs[0]["along_m"]] + [b["along_m"] - a["along_m"] for a, b in zip(legs, legs[1:])]
    assert all(s <= 4.0 + 0.11 for s in steps) and len(legs) == 3, legs


def test_corner_ends_a_leg_and_short_stub_runs_on():
    path = _line(0, 0, 3, 0) + _line(3, 0, 3, 3)[1:]
    rc = locate.route_check(path, (3, 3), None, None)
    assert rc["legs"][0]["why"] == "corner" and abs(rc["legs"][0]["x"] - 3.0) < 0.15 and abs(rc["legs"][0]["y"]) < 0.15
    rc = locate.route_check(_line(0, 0, 4.5, 0), (4.5, 0), None, None)
    assert len(rc["legs"]) == 1 and rc["legs"][0]["why"] == "goal"  # 4 m + a 0.5 m stub: one leg


def test_patio_case_detour_through_unseen_floor_is_suspect():
    """12-12 11:16: dog at (-8.4, 5.6), goal (-8.4, -3.9) 9.5 m south behind a closed gate; DimOS routed ~30 m around
    through never-seen floor (its A* treats unknown as free). Model: a wall across the direct way, a U-shaped path."""
    occ = np.zeros((400, 400), bool)  # origin (-15, -10), 5 cm
    occ[int((1.0 + 10) / 0.05), :int((-4 + 15) / 0.05)] = True  # wall y = 1 from x -15 to -4
    o = locate.Occ(occ, 0.05, -15.0, -10.0)
    path = _line(-8.4, 5.6, 2.0, 5.6) + _line(2.0, 5.6, 2.0, -3.9)[1:] + _line(2.0, -3.9, -8.4, -3.9)[1:]
    floor = _floor_box(-10, -3, 2, 7) | _floor_box(-10, -3, -6, 0)  # only near the start and near the goal seen
    rc = locate.route_check(path, (-8.4, -3.9), o, floor)
    assert rc["straight_blocked"] and rc["detour"] > 2.5 and rc["unknown_frac"] > 0.35, rc
    assert "detour" in rc["suspect"] and "never saw" in rc["suspect"]
    assert rc["legs"][0]["why"] in ("unknown edge", "max") and rc["legs"][0]["along_m"] <= 4.1


# sim: a long go_to to a target that is not sure pauses at each leg ---------------------------------------------
def test_long_go_to_runs_in_legs_and_continues_without_using_viewpoints():
    st = {"res": []}

    def script(i, messages, kw):
        if i:
            st["res"].append(" ".join(last_results(messages)))
        if i < 4 and (i == 0 or "leg reached" in st["res"][-1]):
            return Reply(tool("go_to", x=6.5, y=0.0))
        return Reply(tool("report", text="there"))

    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(script))
        try:
            await r.pilot.send(t="agent_task", text="go over there", id="L1")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 120), r.pilot.events()
            assert "leg reached" in st["res"][0], st["res"]
            first = json.loads(st["res"][0].split("\n")[0])
            assert 1.4 <= first["pose"]["x"] <= 4.6 and first["remaining_m"] > 1.0, first
            assert any('"result": "arrived"' in x for x in st["res"]), st["res"]
            vps = r.pilot.events("viewpoints")[-1]["viewpoints"]
            assert sum(1 for v in vps if v.get("leg")) >= 1 and sum(1 for v in vps if not v.get("leg")) == 1, vps
            x, _, _ = r.dog()
            assert x > 5.8, x
        finally:
            await r.close()
    asyncio.run(go())


def test_sure_target_drives_in_one_go(monkeypatch):
    """Over known floor (the sim map only covers what the LiDAR saw so far: treat all floor as known here)."""
    monkeypatch.setattr(locate, "floor_known", lambda cloud, res=0.1: None)
    st = {"res": []}

    def script(i, messages, kw):
        if i:
            st["res"].append(" ".join(last_results(messages)))
        return Reply(tool("go_to", x=6.5, y=0.0, sure=True)) if i == 0 else Reply(tool("report", text="there"))

    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(script))
        try:
            await r.pilot.send(t="agent_task", text="go to the tagged spot", id="L2")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 90), r.pilot.events()
            assert '"result": "arrived"' in st["res"][0], st["res"]
        finally:
            await r.close()
    asyncio.run(go())


# sit -> RiseSit ---------------------------------------------------------------------------------------------------
def test_sit_then_stand_uses_rise_sit_and_go_to_restands_with_it():
    st = {"res": []}
    steps = [lambda: tool("pose", name="sit"), lambda: tool("pose", name="stand"), lambda: tool("pose", name="sit"),
             lambda: tool("go_to", x=0.8, y=0.0), lambda: tool("report", text="done")]

    st["k"] = 0

    def script(i, messages, kw):
        if i:
            res = " ".join(last_results(messages))
            if "no dog link" in res:  # the sim's 20 Hz state stalled on a busy Mac (hub link_ok): same step again
                return Reply(steps[st["k"] - 1]())
            st["res"].append(res)
        st["k"] += 1
        return Reply(steps[st["k"] - 1]()) if st["k"] <= len(steps) else Reply(text("x"))

    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(script))
        assert await until(lambda: r.hub.link_ok(), 10)
        await asyncio.sleep(0.3)
        sent = []
        orig = r.hub.link.sport_request

        async def rec(api_id, parameter, timeout=5.0):
            sent.append(api_id)
            return await orig(api_id, parameter, timeout)
        r.hub.link.sport_request = rec
        try:
            await r.pilot.send(t="agent_task", text="look up", id="S1")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 60), r.pilot.events()
            assert r.pilot.events("done"), r.pilot.events()
            assert "camera points" in st["res"][0], st["res"]
            assert sent.count(1009) == 2 and sent.count(1010) == 2, sent  # Sit, RiseSit, Sit, RiseSit (before go_to)
            names = [n for _, n, _ in r.hub.link.sent]
            assert "StandUp" not in names, names
            assert "arrived" in st["res"][3], st["res"]
            assert r.hub.agent.posed is None
        finally:
            await r.close()
    asyncio.run(go())


# hub drain ---------------------------------------------------------------------------------------------------------
def test_drain_refuses_new_tasks_and_reports_busy():
    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []},
                              client=FakeClaude(lambda i, m, k: Reply(tool("look_around")) if i < 40
                                                else Reply(tool("report", text="x"))))
        try:
            assert await until(lambda: r.hub.link_ok(), 10)
            d = r.hub.agent.drain(30)
            assert d["draining"] and not d["busy"], d
            await r.pilot.send(t="agent_task", text="look", id="D1", chat="c1")
            assert await until(lambda: r.pilot.events("failed"), 5), [m for m in r.pilot.msgs if m.get("t") != "state"][-8:]
            assert "restarting" in r.pilot.events("failed")[0]["text"]
            assert not r.hub.agent.armed
            r.hub.agent.drain(0)
            await r.pilot.send(t="agent_task", text="look", id="D2", chat="c2")
            assert await until(lambda: r.hub.agent.armed, 5)
            assert r.hub.agent.drain(30)["busy"]  # a live task: the deploy must keep waiting
            r.hub.agent.drain(0)
            async with r.session.post(str(r.srv.make_url("/agent/drain")), params={"s": "0"}) as resp:
                assert resp.status == 200 and (await resp.json())["busy"]
        finally:
            await r.close()
    asyncio.run(go())


# thinking blocks bound to an older prompt ----------------------------------------------------------------------------
def test_strip_thinking_keeps_the_open_tool_turn_first():
    th = {"type": "thinking", "thinking": "x", "signature": "s"}
    msgs = [{"role": "user", "content": [{"type": "text", "text": "a"}]},
            {"role": "assistant", "content": [dict(th), {"type": "tool_use", "id": "1", "name": "report", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "ok"}]},
            {"role": "assistant", "content": [dict(th), {"type": "tool_use", "id": "2", "name": "places", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "2", "content": "ok"}]}]
    assert _strip_thinking(msgs) == 1 and msgs[3]["content"][0]["type"] == "thinking"
    assert _strip_thinking(msgs) == 0
    assert _strip_thinking(msgs, keep_last=False) == 1 and all(b["type"] != "thinking" for m in msgs for b in m["content"])


# goals across a fence (12-12 11:37, chat 8a0c173e "Check if the lock is on the gate") ------------------------------
def _fence_occ(x=-1.0, y0=-3.0, y1=3.0):
    occ = np.zeros((200, 200), bool)  # 5 cm, origin (-5, -5)
    for y in np.arange(y0, y1, 0.05):
        occ[int((y + 5) / 0.05), int((x + 5) / 0.05)] = True
    return locate.Occ(occ, 0.05, -5.0, -5.0)


def test_snap_of_a_goal_on_the_fence_stays_on_the_dogs_side():
    """The asked point was an old photo's pose right at the fence (asked clear 0.15 m); the snap went 1 m along it and
    DimOS planned the long way round. With the dog known, a goal sitting on an obstacle snaps to the dog's side."""
    f = _fence_occ()
    s = locate.snap_goal((-1.05, 0.2), f, None, dog=(0.0, 0.0), walls=f)
    assert s["x"] > -1.0 and locate.wall_between(f, (0.0, 0.0), (s["x"], s["y"])) is None, s
    assert abs(locate.wall_between(f, (0.0, 0.0), (-1.6, 0.0)) - 1.0) <= 0.06
    assert locate.wall_between(f, (0.0, 0.0), (-0.5, 0.0)) is None


def test_go_to_across_a_fence_is_not_sent_and_frames_of_an_older_hub_run_are_dropped():
    """Reproduces 11:37: the dog faces the fence 1 m off; Claude asks go_to an old memory frame's pose 1.6 m away on
    the far side. The agent refuses before any goal reaches the hub. Also: the chat holds frame 614 from the hub run
    before a restart; the new run's ids start at 1, so 614 is no longer citable."""
    st = {"res": []}
    steps = [lambda: tool("camera_zoom", frame=614, x=10, y=10, w=100, h=100),
             lambda: tool("go_to", x=-1.6, y=0.0),
             lambda: tool("report", text="the gate is behind the fence; best view is from here")]

    def script(i, messages, kw):
        if i:
            st["res"].append(" ".join(last_results(messages)))
        return Reply(steps[i]()) if i < len(steps) else Reply(text("x"))

    async def go():
        fence = {"x": -1.0, "y": 0.0, "w": 0.1, "h": 6.0, "height": 1.2}
        r = await Rig().start({"start": [0.0, 0.0, math.pi], "boxes": [fence]}, client=FakeClaude(script))
        try:
            ok = False
            for _ in range(60):  # the hub map needs a few LiDAR frames of the fence
                c = await r.hc.get_json("/map/cloud?max=80000", 5.0)
                w = locate.occupancy(c, None, h_lo=locate.WALL_LO)
                if w is not None and locate.wall_between(w, (0.0, 0.0), (-1.6, 0.0)) is not None:
                    ok = True
                    break
                await asyncio.sleep(0.2)
            assert ok, "sim map never showed the fence"
            r.agent.chats.load("chat-F")["frames"][614] = {
                "kind": "camera", "live": False, "t": 1.0, "pose": {"x": -1.6, "y": 0.0, "yaw": 0.0}, "w": 768,
                "h": 432, "src": "memory", "task": "old"}  # saved before the restart: no session
            await r.pilot.send(t="agent_task", text="check if the lock is on the gate", id="F1", chat="chat-F")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 40), r.pilot.events()
            assert "not a camera frame shown" in st["res"][0], st["res"]
            assert "not sent: across a wall" in st["res"][1], st["res"]
            assert not r.pilot.events("goal") and r.hub.goal_id == 0, r.pilot.events("goal")  # nothing reached the hub
        finally:
            await r.close()
    asyncio.run(go())
