"""go2agent end to end on the sim dog: hub (--sim, in process, real WS) + fake planner (go2dimos/fake_planner.py with
--drive --move: it really drives the sim dog with `move`) + the agent with a FakeClaude (no API calls).

Camera: the sim renders frames from the dog pose (go2hub/simcam.py), so an orange box in the world shows up in the
camera only when the dog looks at it. The search scene hides the box behind a grey wall from the start pose, so the
first look_around sees nothing and the local detector catches it while driving to the first viewpoint.
"""
import asyncio
import json
import math
from types import SimpleNamespace as NS

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from go2agent.agent import Agent
from go2agent.fakeclaude import FakeClaude, Reply, ScriptedSearch, text, tool
from go2agent.hubclient import HubClient
from go2dimos import fake_planner
from go2hub.server import Hub
from go2hub.simlink import SimLink

ORANGE = [235, 120, 25]
BALL = {"x": 4.0, "y": 0.0, "w": 0.22, "h": 0.22, "height": 0.22, "color": ORANGE}
WALL = {"x": 1.5, "y": 0.0, "w": 0.2, "h": 2.0, "height": 0.6}


class Pilot:
    def __init__(self, ws):
        self.ws, self.msgs = ws, []
        self.task = asyncio.create_task(self._rx())

    async def _rx(self):
        async for m in self.ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                self.msgs.append(json.loads(m.data))

    async def send(self, **kw):
        await self.ws.send_str(json.dumps(kw))

    def events(self, kind=None):
        return [m for m in self.msgs if m.get("t") == "agent_event" and (kind is None or m.get("kind") == kind)]

    def state(self):
        s = [m for m in self.msgs if m.get("t") == "state"]
        return s[-1] if s else {}


async def until(cond, timeout, step=0.1):
    end = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < end:
        if cond():
            return True
        await asyncio.sleep(step)
    return False


class Rig:
    async def start(self, world, drive=True, client=None, key_path=None, look_steps=5, brake=False):
        self.hub = Hub(mode="sim", brake=brake)
        self.hub.link = SimLink(world, self.hub)
        self.srv = TestServer(self.hub.app())
        await self.srv.start_server()
        self.hub.start_loops()
        self.tasks = [asyncio.create_task(self.hub.link.run_forever())]
        fake_planner.FAKE_DRIVE, fake_planner.MOVE = drive, True
        url = str(self.srv.make_url("/ws"))
        self.tasks.append(asyncio.create_task(fake_planner.amain(NS(hub=url, arrive_s=8.0, take_control=False,
                                                                   blocked_after=None))))
        self.hc = HubClient(str(self.srv.make_url("")).rstrip("/"))
        self.agent = Agent(self.hc, client=client, key_path=key_path, look_steps=look_steps)
        self.stop = asyncio.Event()
        self.tasks += [asyncio.create_task(self.hc.run(self.stop)), asyncio.create_task(self.agent.run(self.stop))]
        self.session = aiohttp.ClientSession()
        ws = await self.session.ws_connect(url)
        self.pilot = Pilot(ws)
        await self.pilot.send(t="hello", name="iPhone", role="pilot")
        assert await until(lambda: self.hub.planner and self.hub.agent.cid and self.hc.state.get("pose"), 10)
        return self

    async def close(self):
        self.stop.set()
        await self.pilot.ws.close()
        await self.session.close()
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.hub.stop_loops()
        await self.srv.close()
        fake_planner.FAKE_DRIVE = fake_planner.MOVE = False

    def dog(self):
        return self.hub.link.pose  # world = odom in these worlds


def test_search_finds_orange_box_behind_wall():
    async def go():
        fc = FakeClaude(ScriptedSearch("orange ball", viewpoints=[(2.0, 2.0), (0.0, -2.0)]))
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [WALL, BALL]}, client=fc)
        try:
            await r.pilot.send(t="agent_task", text="find the orange ball, it's somewhere in the backyard", id="a1")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 90), r.pilot.events()
            ev = r.pilot.events()
            kinds = [e["kind"] for e in ev]
            assert not r.pilot.events("failed"), ev
            seen = r.pilot.events("seen")
            assert seen and seen[0].get("thumb"), kinds  # paused by the drive-time detector, with a thumbnail
            found = r.pilot.events("found")
            assert found, kinds
            f = found[0]["found"]
            assert math.hypot(f["x"] - BALL["x"], f["y"] - BALL["y"]) < 0.3, f  # LiDAR cast: on the box
            x, y, _ = r.dog()
            d = math.hypot(x - BALL["x"], y - BALL["y"])
            assert 0.6 < d < 1.8, (x, y, d)  # approached to ~1 m (+ the box half-size, the estimate error)
            assert f["here"] is (f["dist_m"] <= 1.5), f  # the app hides "Go here" when the dog is already there
            assert "viewpoints" in kinds and "goal" in kinds and "tool" in kinds
            vp = r.pilot.events("viewpoints")[0]["viewpoints"][0]
            assert {"x", "y", "yaw", "n"} <= set(vp), vp
            assert (r.pilot.state().get("agent") or {}).get("model") == "claude-opus-5-5"
            # seen/found photos went into the camera memory: the app loads them by frame id
            fid = found[0].get("frame")
            assert isinstance(fid, int) and isinstance(seen[0].get("frame"), int), (fid, seen[0].get("frame"))
            jpg = await r.hc.get_bytes(f"/memory/frame/{fid}.jpg")
            assert jpg and jpg[:2] == b"\xff\xd8"
            assert r.hub.link.collided is False
            # the look_around at the start pose (box hidden by the wall) turned the dog through the hub
            tools = [e.get("tool") for e in r.pilot.events("tool") if e.get("phase") == "start"]
            assert tools[:4] == ["detect", "map_image", "look_around", "go_to"], tools
            # every image Claude got is on its tool's result event as memory frame ids (same call id as the start)
            res = {e["call"]: e for e in r.pilot.events("tool") if e.get("phase") == "result"}
            starts = [e for e in r.pilot.events("tool") if e.get("phase") == "start"]
            assert all(s["call"] in res for s in starts if s["tool"] != "report"), (starts, res)
            by_tool = {}
            for s_ in starts:
                if s_["tool"] == "report":
                    continue
                by_tool.setdefault(s_["tool"], []).append(res[s_["call"]].get("frames") or [])
            assert len(by_tool["map_image"][0]) == 1 and len(by_tool["look_around"][0]) >= 1, by_tool
            assert len(by_tool["camera_frames"][-1]) == 1, by_tool
            mid = by_tool["map_image"][0][0]
            assert r.hub.memory.store.by_id(mid).get("kind") == "map"
            # the found photo is the frame Claude cited (the live camera_frames frame), not a later camera grab
            loc = [b for m in fc.calls[-1]["messages"] if m["role"] == "assistant" for b in m["content"]
                   if b.get("name") == "locate"][-1]["input"]
            assert fid == f["frame"] == loc["frame"] == by_tool["camera_frames"][-1][0], (fid, f, loc, by_tool)
            assert f["src"] == "lidar" and isinstance(f["dist_m"], float), f
            # every model call sent the cached system prompt and the tools
            kw = fc.calls[0]
            assert kw["model"] == "claude-opus-5-5" and kw["thinking"]["type"] == "adaptive"
            assert kw["output_config"] == {"effort": "medium"}
            assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
            from go2agent.tools import TOOL_NAMES
            assert [t["name"] for t in kw["tools"]] == TOOL_NAMES  # every tool, stable order (prompt cache)
            assert {"map_image", "camera_frames", "look_around", "go_to", "memory_search", "tag_place", "places",
                    "detect", "stop", "locate", "camera_zoom", "pose", "tilt", "clearance", "nudge", "report",
                    "set_tight", "gap_check", "perimeter", "face", "timeline"} <= set(TOOL_NAMES)
            # images went in as base64 blocks inside tool results
            imgs = [b for m in fc.calls[-1]["messages"] if m["role"] == "user" and isinstance(m["content"], list)
                    for res in m["content"] if isinstance(res, dict) and res.get("type") == "tool_result"
                    for b in (res["content"] if isinstance(res["content"], list) else []) if b.get("type") == "image"]
            assert len(imgs) >= 5
            assert await until(lambda: (r.pilot.state().get("agent") or {}).get("status") == "idle", 3)
            assert r.hub.safety.controller is None
        finally:
            await r.close()
    asyncio.run(go())


def _drive_forever(i, messages, kw):
    if len(messages) == 1:  # a new task
        return Reply(text("Going."), tool("go_to", x=-3.0, y=0.0))
    return Reply(tool("report", text="stopped"))


def test_cancel_and_stick_touch_end_the_task():
    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(_drive_forever))
        try:
            for how in ("cancel", "stick"):
                n0 = len(r.pilot.events("cancelled"))
                await r.pilot.send(t="agent_task", text="go to the far wall", id=how)
                assert await until(lambda: (r.pilot.state().get("dimos") or {}).get("status") == "driving"
                                   and r.hub.safety.controller == r.hub.planner, 10), (how, [(e["id"], e["kind"], e.get("text")) for e in r.pilot.events()], r.pilot.state().get("dimos"), r.hub.safety.controller_name())
                assert await until(lambda: math.hypot(*r.dog()[:2]) > 0.05, 8)  # the dog is moving
                if how == "cancel":
                    await r.pilot.send(t="agent_cancel")
                else:
                    await r.pilot.send(t="move", vx=0.0, vy=0.0, wz=0.0)  # stick touch: R1 takeover
                assert await until(lambda: len(r.pilot.events("cancelled")) > n0, 5), r.pilot.events()
                ev = r.pilot.events("cancelled")[-1]
                assert ev["id"] == how and ev["reason"] == ("cancel" if how == "cancel" else "pilot"), ev
                assert await until(lambda: (r.pilot.state().get("dimos") or {}).get("status") == "idle", 3)
                assert await until(lambda: (r.pilot.state().get("agent") or {}).get("status") == "idle", 3)
                assert r.hub.safety.controller in (None, r.hub.agent.cid) or how == "stick"
                if how == "stick":
                    assert r.hub.safety.controller_name() == "iPhone"
                    await r.pilot.send(t="release_control")
                assert not r.pilot.events("done")
                await asyncio.sleep(0.5)
        finally:
            await r.close()
    asyncio.run(go())


def test_stop_latch_ends_the_task():
    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(_drive_forever))
        try:
            await r.pilot.send(t="agent_task", text="go", id="s1")
            assert await until(lambda: (r.pilot.state().get("dimos") or {}).get("status") == "driving", 10)
            await r.pilot.send(t="stop")
            assert await until(lambda: r.pilot.events("cancelled"), 5)
            assert r.pilot.events("cancelled")[-1]["reason"] == "stop"
        finally:
            await r.close()
    asyncio.run(go())


def test_plan_only_mode_never_moves_the_dog():
    async def go():
        fc = FakeClaude(ScriptedSearch("orange ball", viewpoints=[(2.0, 2.0), (0.0, -2.0)]))
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [WALL, BALL]}, drive=False, client=fc)
        try:
            await r.pilot.send(t="agent_task", text="find the orange ball", id="p1")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 30), r.pilot.events()
            assert r.pilot.events("done"), r.pilot.events()
            assert len(r.pilot.events("goal")) == 2  # both viewpoints planned and shown
            x, y, yaw = r.dog()
            assert math.hypot(x, y) < 0.01 and abs(yaw) < 0.01  # never moved, never turned
            assert not [s for t, s, p in r.hub.link.sent if s == "Move"]
            res = " ".join(str(b) for m in fc.calls[-1]["messages"] for b in (m["content"] if isinstance(m["content"], list) else []))
            assert "plan only" in res
        finally:
            await r.close()
    asyncio.run(go())


def test_no_key(tmp_path):
    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=None, key_path=tmp_path / "none")
        try:
            assert await until(lambda: (r.pilot.state().get("agent") or {}).get("status") == "no_key", 5)
            await r.pilot.send(t="agent_task", text="find the ball", id="k1")
            assert await until(lambda: r.pilot.events("failed"), 3)
            assert "no_key" in r.pilot.events("failed")[0]["text"]
            (tmp_path / "none").write_text("sk-test-not-a-real-key\n")  # picked up without a restart
            assert await until(lambda: (r.pilot.state().get("agent") or {}).get("status") == "idle", 5)
        finally:
            await r.close()
    asyncio.run(go())

