"""Grounded finds (go2ground): a found must cite a LIVE frame of this task + the object's pixel; the position comes from
a LiDAR cast (or the camera ground plane) from that frame's pose; a memory-only claim becomes "seen earlier" and the
agent goes to confirm. Plus: Stop / Kill / stick / Cancel / fall end the task at once and nothing the agent sends
afterwards moves the dog. Sim hub + fake planner + FakeClaude: no API calls, no real dog."""
import asyncio
import json
import math
import re
import time

import numpy as np
import pytest

from go2agent import locate
from go2agent.agent import Agent, Task
from go2agent.detector import CAM_H, HFOV
from go2agent.fakeclaude import FakeClaude, Reply, last_results, live_frames, text, tool
from go2agent.tests.test_agent_sim import Rig, until

CRATE = {"x": 2.6, "y": 0.0, "w": 0.3, "h": 0.3, "height": 0.5, "color": [70, 90, 140]}  # no detector colour word


# locate: pure geometry ---------------------------------------------------------------------------------------
def _wall_occ(x_wall=3.0):
    occ = np.zeros((200, 200), bool)  # 5 cm, origin (-5, -5): covers -5..5
    i = int((x_wall + 5) / 0.05)
    occ[:, i] = True
    return locate.Occ(occ, 0.05, -5.0, -5.0)


def test_locate_lidar_ground_rough():
    W, H = 640, 360
    occ = _wall_occ(3.0)
    r = locate.locate({"x": 0, "y": 0, "yaw": 0}, 320, 180, W, H, occ)  # centre column, at the horizon
    assert r["src"] == "lidar" and abs(r["x"] - 3.0) < 0.06 and abs(r["y"]) < 0.01, r
    # 20 deg left of the axis: the ray hits the wall at y = (3 - 0.3) * tan(20)
    fx = (W / 2) / math.tan(HFOV / 2)
    u = W / 2 - fx * math.tan(math.radians(20))
    r = locate.locate({"x": 0, "y": 0, "yaw": 0}, u, 180, W, H, occ)
    assert abs(r["y"] - 2.7 * math.tan(math.radians(20))) < 0.06 and r["bearing_deg"] == pytest.approx(20, abs=0.1)
    # a low object on the floor 1.2 m in front of the camera, wall behind at 3 m: ground plane wins
    v = H / 2 + fx * CAM_H / 1.2
    r = locate.locate({"x": 0, "y": 0, "yaw": 0}, 320, v, W, H, occ)
    assert r["src"] == "ground" and abs(r["x"] - 1.5) < 0.05 and r["lidar_m"] == pytest.approx(2.7, abs=0.06), r
    # the yaw and position of the frame's pose are used (not the dog's pose now)
    r = locate.locate({"x": 0, "y": -2, "yaw": math.pi / 2}, 320, 180, W, H, locate.Occ(np.zeros((200, 200), bool), 0.05, -5, -5))  # no hit, no floor px
    assert r is None
    r = locate.locate({"x": 0, "y": -2, "yaw": math.pi / 2}, 320, 180, W, H, None, rough=(0.1, 1.0))
    assert r["src"] == "rough" and r["x"] == 0.1


def test_locate_occupancy_from_cloud_ground_z_in_M():
    import base64
    T = {"x": 1.0, "y": 0.0, "z": 0.5, "yaw": 0.0}  # odom = M - (1, 0, 0.5)
    pts = [[4.0, y, z] for y in np.arange(-1, 1, 0.05) for z in (0.6, 0.8, 1.0)]  # M wall at x 4, floor z 0.5
    pts += [[x, 0.0, 0.5] for x in np.arange(1, 4, 0.05)]  # floor points
    cloud = {"count": len(pts), "T_M_odom": T, "ground_z": 0.5,
             "data": base64.b64encode(np.array(pts, "<f2").tobytes()).decode()}
    occ = locate.occupancy(cloud)
    assert occ.at(3.0, 0.0) and not occ.at(2.0, 0.0)  # the wall at odom x 3; the floor is not an obstacle


# report validation (no hub) ---------------------------------------------------------------------------------------
class _Hub:
    state, grid, dimos, dimos_seq, handlers = {}, None, None, 0, []

    def pose(self):
        return {"x": 0.0, "y": 0.0, "yaw": 0.0}

    async def send(self, **m):
        self.sent.append(m)
        return True

    async def get_json(self, *a, **k):
        return None


def test_report_rejects_unshown_map_and_memory_frames():
    async def go():
        hub = _Hub()
        hub.sent, hub.handlers = [], []
        ag = Agent(hub, client=FakeClaude(lambda *a: Reply(text("x"))))
        t = ag.task = Task("r1", "find the crate")
        now = time.time()
        t.frames = {5: {"kind": "map", "live": True, "t": now, "pose": None, "w": 900, "h": 900, "src": "map_image"},
                    7: {"kind": "camera", "live": False, "t": now - 300, "pose": {"x": 0, "y": 0, "yaw": 0},
                        "w": 480, "h": 270, "src": "memory"},
                    9: {"kind": "camera", "live": True, "t": now - 600, "pose": {"x": 0, "y": 0, "yaw": 0},
                        "w": 640, "h": 360, "src": "camera_frames"}}
        out = []
        for found in ({"x": 1, "y": 2}, {"frame": 3, "px": [1, 1]}, {"frame": 5, "px": [1, 1]},
                      {"frame": 9, "px": [320, 200]}, {"frame": 7, "px": [240, 200], "x": 2.0, "y": 0.0}):
            out.append(await ag.tool_report(t, "Found it", found=found))
        assert all(o[1] is True for o in out), out  # every one refused, task not finished
        assert "frame" in out[0][0] and "not shown" in out[1][0] and "map image" in out[2][0]
        assert "old" in out[3][0]
        assert "REJECTED" in out[4][0] and "MEMORY" in out[4][0] and "go_to(" in out[4][0]
        seen = [m for m in hub.sent if m.get("kind") == "seen"]
        assert len(seen) == 1 and seen[0]["memory"] is True and seen[0]["frame"] == 7, seen
        assert not [m for m in hub.sent if m.get("kind") in ("found", "done")]
    asyncio.run(go())


# sim: memory-only claim -> "seen earlier" -> go -> confirm live ---------------------------------------------------
GO_RE = re.compile(r"go_to\((-?[\d.]+), (-?[\d.]+), stop_m=1.0\)")


class MemoryThenConfirm:
    """Claude that first claims a find from memory (as in the 16:50 run), then does it right."""

    def __init__(self):
        self.step, self.mem_fid, self.live = 0, None, None

    def __call__(self, i, messages, kw):
        res = last_results(messages) if i else []
        self.step += 1
        if self.step == 1:
            return Reply(tool("memory_search", text="crate"))
        if self.step == 2:
            m = re.search(r"h1: frame (\d+): MEMORY[^,]*, [^,]*, (\d+)x(\d+) px", " ".join(res))
            assert m, res
            self.mem_fid = int(m.group(1))
            w, h = int(m.group(2)), int(m.group(3))  # the crate is dead ahead in that photo: image centre
            return Reply(text("Found it."), tool("report", text="Found it: the crate is right there.",
                                                   found={"frame": self.mem_fid, "px": [w // 2, h // 2]}))
        if self.step == 3:
            m = GO_RE.search(" ".join(res))
            assert m and "REJECTED" in res[0], res
            return Reply(text("Seen earlier; going to check."),
                         tool("go_to", x=float(m.group(1)), y=float(m.group(2)), stop_m=1.0))
        if self.step == 4:
            return Reply(tool("camera_frames", n=1))
        if self.step == 5:
            lf = live_frames(messages)[-1]
            self.live = lf["frame_id"]
            # "Claude points at the crate in the picture": its column from the frame's pose (what the image shows)
            p = lf["pose"]
            cx = p["x"] + 0.30 * math.cos(math.radians(p["yaw_deg"]))
            cy = p["y"] + 0.30 * math.sin(math.radians(p["yaw_deg"]))
            b = math.atan2(CRATE["y"] - cy, CRATE["x"] - cx) - math.radians(p["yaw_deg"])
            b = (b + math.pi) % (2 * math.pi) - math.pi
            assert abs(b) < math.radians(30), (p, math.degrees(b))  # in view after the approach
            fx = 320 / math.tan(HFOV / 2)
            self.px = [round(320 - fx * math.tan(b)), 180]
            return Reply(tool("locate", frame=self.live, px=self.px))
        if self.step == 6:
            d = json.loads(res[0])
            return Reply(tool("report", text=f"Found the crate, {d['dist_m']} m ahead.",
                              found={"frame": self.live, "px": self.px}))
        return Reply(text("done"))


def test_memory_claim_becomes_seen_earlier_then_live_confirm():
    async def go():
        script = MemoryThenConfirm()
        fc = FakeClaude(script)
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [CRATE]}, client=fc)
        try:
            # memory: a tagged place "crate" photographed from the start pose, facing the crate
            assert await until(lambda: r.hub.jpeg is not None and r.hub.map.summary().get("points", 1), 5)
            await asyncio.sleep(1.0)  # a few LiDAR frames into the map
            await r.pilot.send(t="tag_place", name="crate")
            assert await until(lambda: [m for m in r.pilot.msgs if m.get("t") == "place_result"], 5)
            # then the dog is moved away and turned (like a person moving it before the task)
            r.hub.link.pose[:] = [0.0, 1.5, math.pi]
            await asyncio.sleep(1.0)
            await r.pilot.send(t="agent_task", text="go find the crate", id="g1")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 90), r.pilot.events()
            assert not r.pilot.events("failed"), r.pilot.events()
            seen = [e for e in r.pilot.events("seen") if e.get("memory")]
            assert len(seen) == 1 and seen[0]["frame"] == script.mem_fid, r.pilot.events("seen")
            assert "earlier" in seen[0]["text"]
            # memory frame pose (0,0,0): LiDAR cast along +x hits the crate's near face
            assert abs(seen[0]["x"] - (CRATE["x"] - CRATE["w"] / 2)) < 0.3 and abs(seen[0]["y"]) < 0.3, seen[0]
            found = r.pilot.events("found")
            assert len(found) == 1, r.pilot.events()
            f = found[0]
            assert f["frame"] == f["found"]["frame"] == script.live != script.mem_fid  # the photo = the cited live frame
            assert f["found"]["src"] == "lidar"
            assert math.hypot(f["found"]["x"] - CRATE["x"], f["found"]["y"] - CRATE["y"]) < 0.3, f["found"]
            x, y, _ = r.dog()
            assert abs(f["found"]["dist_m"] - math.hypot(f["found"]["x"] - x, f["found"]["y"] - y)) < 0.2
            assert await r.hc.get_bytes(f"/memory/frame/{f['frame']}.jpg")
            assert r.hub.link.collided is False
        finally:
            await r.close()
    asyncio.run(go())


# Stop override --------------------------------------------------------------------------------------------------
def _drive_far(i, messages, kw):
    if len(messages) == 1:
        return Reply(text("Going."), tool("go_to", x=-3.0, y=0.0))
    return Reply(tool("report", text="stopped"))


FALL = {"reason": "tilt", "tilt_deg": 80.0, "tilt_src": "test", "on_back": False, "roll_deg": 80.0, "pitch_deg": 0.0,
        "quat": [1, 0, 0, 0], "body_height": 0.1, "mode": 0}


@pytest.mark.parametrize("how", ["stop", "kill", "stick", "cancel", "fall"])
def test_stop_kill_stick_cancel_fall_override_the_agent(how):
    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(_drive_far))
        try:
            await r.pilot.send(t="agent_task", text="go to the far wall", id=how)
            assert await until(lambda: (r.pilot.state().get("dimos") or {}).get("status") == "driving"
                               and r.hub.safety.controller == r.hub.planner, 10)
            assert await until(lambda: math.hypot(*r.dog()[:2]) > 0.05, 8)
            assert r.hub.agent.armed
            t0 = time.monotonic()
            if how == "stop":
                await r.pilot.send(t="stop")
            elif how == "kill":
                await r.pilot.send(t="estop")
            elif how == "stick":
                await r.pilot.send(t="move", vx=0.0, vy=0.0, wz=0.0)
            elif how == "cancel":
                await r.pilot.send(t="agent_cancel")
            else:
                r.hub.fall_det.update = lambda data, now: dict(FALL)  # the next sport state reads as a fall
            assert await until(lambda: r.pilot.events("cancelled"), 3), r.pilot.events()
            assert time.monotonic() - t0 < 1.5  # at once
            want = {"stop": "stop", "kill": "estop", "stick": "pilot", "cancel": "cancel", "fall": "fall"}[how]
            assert r.pilot.events("cancelled")[-1]["reason"] in (want, {"estop": "kill"}.get(want, want)), \
                r.pilot.events("cancelled")
            assert r.hub.agent.armed is False
            assert await until(lambda: (r.pilot.state().get("dimos") or {}).get("status") in ("idle", "failed"), 3)
            assert r.hub.safety.controller != r.hub.planner
            await asyncio.sleep(0.8)  # the dog settles
            p0 = list(r.dog())
            # anything the agent sends now (late, in flight, or a hung agent) is refused and moves nothing
            g = await r.hc.request("goal", "goal_result", 3.0, x=-3.0, y=0.0)
            tr = await r.hc.request("agent_turn", "agent_turn_result", 3.0, dyaw=1.0)
            assert g and g["ok"] is False and tr and tr["ok"] is False, (g, tr)
            await r.hc.send(t="move", vx=0.5, vy=0.0, wz=0.0)  # never allowed for the agent at all
            await asyncio.sleep(1.5)
            p1 = r.dog()
            assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.02 and abs(p1[2] - p0[2]) < 0.02, (p0, p1)
            assert (r.pilot.state().get("dimos") or {}).get("status") != "driving"
            assert not r.pilot.events("done")
        finally:
            r.hub.fall_det.__dict__.pop("update", None)
            await r.close()
    asyncio.run(go())


# no path: told plainly, never retried --------------------------------------------------------------------------
def test_no_path_goal_is_explained_and_not_retried():
    seen = {}

    def script(i, messages, kw):
        res = last_results(messages) if i else []
        if i == 0:
            return Reply(tool("go_to", x=30.0, y=0.0))  # the fake planner: > 25 m = "no path"
        if i == 1:
            seen["first"] = json.loads(res[0])
            return Reply(tool("go_to", x=30.2, y=0.1))  # the same spot again
        if i == 2:
            seen["second"] = res[0]
            return Reply(tool("report", text="cannot get there"))
        return Reply(text("done"))

    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [CRATE]}, client=FakeClaude(script))
        try:
            await asyncio.sleep(1.0)  # LiDAR into the map
            await r.pilot.send(t="agent_task", text="go to the far corner", id="n1")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 30), r.pilot.events()
            f = seen["first"]
            assert f["result"] == "no path" and f["planner"] == "no path" and "do NOT retry" in f["meaning"], f
            sug = f["reachable_near"]
            assert sug and math.hypot(sug[0], sug[1]) < 3.3, f  # on known floor near the dog, not at 30 m
            assert "not sent" in seen["second"] and "NO PATH" in seen["second"], seen["second"]
            assert len([e for e in r.pilot.events("goal")]) == 1  # the retry never reached DimOS
        finally:
            await r.close()
    asyncio.run(go())


# chats: follow-ups continue the conversation, persisted, listed --------------------------------------------------
def test_chat_follow_up_continues_and_persists(tmp_path, monkeypatch):
    monkeypatch.setenv("GO2AGENT_CHATS", str(tmp_path / "chats"))
    seen = []

    def script(i, messages, kw):
        seen.append([m["role"] for m in messages])
        last = messages[-1]["content"]
        txt = " ".join(b.get("text", "") for b in last if isinstance(b, dict) and b.get("type") == "text")
        if "Follow-up" in txt:
            return Reply(tool("report", text="second answer"))
        if i % 2 == 0 and len(messages) == 1:
            return Reply(tool("places"))
        return Reply(tool("report", text="first answer"))

    async def go():
        from go2agent import chats as cs
        fc = FakeClaude(script)
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=fc)
        r.agent.chats = cs.Chats(tmp_path / "chats")
        try:
            await r.pilot.send(t="agent_task", text="where is the door?", id="c1", chat="chat-A")
            assert await until(lambda: r.pilot.events("done"), 10)
            assert await until(lambda: (r.pilot.state().get("agent") or {}).get("status") == "idle", 3)
            n1 = len(fc.calls)
            await r.pilot.send(t="agent_task", text="it's not there", id="c2", chat="chat-A")
            assert await until(lambda: len(r.pilot.events("done")) == 2, 10)
            # the follow-up call saw the whole first conversation (append-only), ending in one user turn
            cur = fc.calls[n1]["messages"]  # (the live list: it grew after the call; `seen` has the roles at call time)
            assert cur[0]["content"][0]["text"].startswith("Task from the user: where is the door?")
            assert seen[n1] == ["user", "assistant", "user", "assistant", "user"], seen[n1]
            # every event carries the chat id; a task without chat gets its own fresh one
            assert all(e.get("chat") == "chat-A" for e in r.pilot.events()), r.pilot.events()
            await r.pilot.send(t="agent_task", text="new question", id="c3")
            assert await until(lambda: len(r.pilot.events("done")) == 3, 10)
            assert r.pilot.events("done")[-1]["chat"] == "task-c3"
            assert seen[-1] == ["user"] or seen[-2] == ["user"], seen[-2:]  # fresh conversation
            # history for the app, from disk via the hub
            await r.pilot.send(t="agent_chats")
            assert await until(lambda: [m for m in r.pilot.msgs if m.get("t") == "agent_chats"], 3)
            rows = [m for m in r.pilot.msgs if m.get("t") == "agent_chats"][-1]["chats"]
            assert [x["chat"] for x in rows] == ["task-c3", "chat-A"], rows
            a = rows[1]
            assert a["title"] == "where is the door?" and isinstance(a["updated"], float) and a["n"] >= 4, a
            await r.pilot.send(t="agent_chat_get", chat="chat-A")
            assert await until(lambda: [m for m in r.pilot.msgs if m.get("t") == "agent_chat"], 3)
            ev = [m for m in r.pilot.msgs if m.get("t") == "agent_chat"][-1]
            kinds = [e["kind"] for e in ev["events"]]
            assert ev["chat"] == "chat-A" and kinds[0] == "user" and kinds.count("user") == 2 and kinds.count("done") == 2
            assert ev["events"][0]["text"] == "where is the door?" and all("thumb" not in e for e in ev["events"])
            # restart: a new store instance (empty cache) continues the same conversation from disk
            r.agent.chats = cs.Chats(tmp_path / "chats")
            n2 = len(fc.calls)
            await r.pilot.send(t="agent_task", text="try the kitchen", id="c4", chat="chat-A")
            assert await until(lambda: len(r.pilot.events("done")) == 4, 10)
            assert len(seen[n2]) == 7, seen[n2]
        finally:
            await r.close()
    asyncio.run(go())


def test_prune_images_and_close_dangling():
    from go2agent import chats as cs
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "x"}}
    msgs = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": [dict(img)]}]}
            for i in range(20)]
    assert cs.prune_images(msgs) == 12
    left = [b for m in msgs for r in m["content"] for b in r["content"] if b["type"] == "image"]
    assert len(left) == 8 and msgs[-1]["content"][0]["content"][0]["type"] == "image"
    assert cs.prune_images(msgs) == 0  # under the threshold: untouched (cache stays valid)
    m2 = [{"role": "user", "content": [{"type": "text", "text": "x"}]},
          {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "report", "input": {}},
                                            {"type": "tool_use", "id": "b", "name": "look_around", "input": {}}]}]
    cs.close_dangling(m2, "cancelled")
    assert [r["tool_use_id"] for r in m2[-1]["content"]] == ["a", "b"] and m2[-1]["content"][1]["is_error"]
    assert cs.safe_id("../etc") != "../etc" and cs.safe_id("A1-b_c.d") == "A1-b_c.d" and cs.safe_id("") is None


# zoom / pose / tilt --------------------------------------------------------------------------------------------
def test_zoom_pose_tilt_and_restand_before_go_to():
    st = {}

    def script(i, messages, kw):
        res = last_results(messages) if i else []
        steps = [
            lambda: tool("camera_frames", n=1),
            lambda: tool("camera_zoom", frame=live_frames(messages)[-1]["frame_id"], x=200, y=100, w=240, h=160),
            lambda: tool("pose", name="lie_down"),
            lambda: tool("tilt", pitch_deg=35),
            lambda: tool("go_to", x=0.8, y=0.0),
            lambda: tool("report", text="done"),
        ]
        if i == 1:
            st["frame"] = live_frames(messages)[-1]["frame_id"]
        if i == 2:
            st["zoom"] = res
        if i >= 3:
            st.setdefault("res", []).append(res[0])
        return Reply(steps[i]()) if i < len(steps) else Reply(text("x"))

    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [CRATE]}, client=FakeClaude(script))
        sent = []
        orig = r.hub.link.sport_request

        async def rec(api_id, parameter, timeout=5.0):
            sent.append((api_id, parameter))
            return await orig(api_id, parameter, timeout)
        r.hub.link.sport_request = rec
        try:
            assert await until(lambda: r.hub.jpeg is not None, 5)  # the sim camera is up
            await r.pilot.send(t="agent_task", text="look closely", id="z1")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 40), r.pilot.events()
            assert r.pilot.events("done"), r.pilot.events()
            # zoom: a new stored frame (kind zoom), its text names the parent and the magnification
            zt = [x for x in st["zoom"] if "zoom frame" in x][0]
            zid = int(re.search(r"zoom frame (\d+) of frame (\d+)", zt).group(1))
            assert int(re.search(r"of frame (\d+)", zt).group(1)) == st["frame"]
            assert r.hub.memory.store.by_id(zid)["kind"] == "zoom"
            zres = [e for e in r.pilot.events("tool") if e.get("tool") == "camera_zoom" and e.get("phase") == "result"]
            assert zres[0]["frames"] == [zid]
            # pose: StandDown went out, the agent held control; tilt clamped to 20 deg (Euler); go_to stood up first
            names = [n for _, n, _ in r.hub.link.sent]
            assert "StandDown" in names and "StandUp" in names, names
            assert names.index("StandUp") > names.index("StandDown")
            eul = [p for a, p in sent if isinstance(p, dict) and set(p) == {"x", "y", "z"}]  # Euler wire: y = pitch
            assert eul and abs(eul[0]["y"] - math.radians(20)) < 1e-3, sent
            assert '"result": "arrived"' in st["res"][2] or "arrived" in st["res"][2], st["res"]
            assert r.hub.agent.posed is None
        finally:
            await r.close()
    asyncio.run(go())


def test_tilt_cancel_levels_body_but_stop_moves_nothing():
    async def go():
        for how in ("cancel", "stop"):
            r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []},
                                  client=FakeClaude(lambda i, m, k: Reply(tool("tilt", pitch_deg=10)) if i == 0 else
                                                    Reply(tool("camera_frames", n=1)) if i < 30 else Reply(text("x")),
                                                    delay=0.3))
            sent = []
            orig = r.hub.link.sport_request

            async def rec(api_id, parameter, timeout=5.0):
                sent.append(parameter)
                return await orig(api_id, parameter, timeout)
            r.hub.link.sport_request = rec
            try:
                await r.pilot.send(t="agent_task", text="look down", id=how)
                assert await until(lambda: r.hub.agent.posed == "euler", 10)
                assert r.hub.safety.controller == r.hub.agent.cid  # held while tilted
                n0 = len(sent)
                await r.pilot.send(t="agent_cancel" if how == "cancel" else "stop")
                assert await until(lambda: r.pilot.events("cancelled"), 3)
                await asyncio.sleep(0.5)
                assert r.hub.agent.posed is None and r.hub.safety.controller is None
                lev = [p for p in sent[n0:] if isinstance(p, dict) and p == {"x": 0.0, "y": 0.0, "z": 0.0}]
                if how == "cancel":
                    assert lev, sent  # levelled before handing back
                else:
                    assert not sent[n0:], sent  # Stop: nothing else goes to the dog
                # plan only refuses pose / tilt (agent side) and the hub refuses an agent action without a task
                rr = await r.hc.request("agent_action", "agent_action_result", 3.0, name="lie_down")
                assert rr and rr["ok"] is False
            finally:
                await r.close()
    asyncio.run(go())


def test_locate_on_zoom_frame_maps_back_to_parent():
    async def go():
        hub = _Hub()
        hub.sent, hub.handlers = [], []
        ag = Agent(hub, client=FakeClaude(lambda *a: Reply(text("x"))))
        t = ag.task = Task("z", "x")
        now = time.time()
        t.frames = {4: {"kind": "camera", "live": True, "t": now, "pose": {"x": 0, "y": 0, "yaw": 0}, "w": 1024,
                        "h": 576, "src": "camera_frames"},
                    5: {"kind": "zoom", "live": True, "t": now, "pose": {"x": 0, "y": 0, "yaw": 0}, "w": 1024,
                        "h": 512, "src": "camera_zoom", "parent": 4, "box": (400, 300, 256, 128)}}
        direct, _ = await ag._locate(t, 4, [400 + 100 * 0.25, 300 + 400 * 0.25])
        zoomed, _ = await ag._locate(t, 5, [100, 400])
        assert direct["src"] == "ground" and (zoomed["x"], zoomed["y"]) == (direct["x"], direct["y"])
        assert zoomed["frame"] == 5 and zoomed["zoom_of"] == 4
    asyncio.run(go())
