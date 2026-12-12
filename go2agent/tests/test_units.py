"""Unit tests: detector, map image, loop edge cases (refusal, max_tokens, API errors, budgets), hub agent hook rules.
No network, no API calls."""
import asyncio
import json
import math
from types import SimpleNamespace as NS

import aiohttp
import anthropic
import httpx2
import pytest
from aiohttp.test_utils import TestServer

from go2agent import detector, mapimg
from go2agent.agent import Agent, read_key
from go2agent.fakeclaude import FakeClaude, Reply, text, tool
from go2agent.tests.test_agent_sim import Pilot, Rig, until
from go2hub import fakecap, simcam
from go2hub.link import ReplayLink
from go2hub.server import Hub


# detector --------------------------------------------------------------------------------------------------
def test_target_from_text():
    t = detector.target_from_text("find the orange ball, it's somewhere in the backyard")
    assert (t.colour, t.shape) == ("orange", "ball")
    assert detector.target_from_text("go to the front door") is None
    assert detector.target_from_text("a violet box").colour == "purple"


def test_detector_bearing_range_and_shape_checks():
    ball = {"x": 3.0, "y": 1.0, "w": 0.22, "h": 0.22, "height": 0.22, "color": [235, 120, 25]}
    j = simcam.render((0.0, 0.0, 0.0), [ball])
    hits = detector.detect(j, detector.target_from_text("orange ball"))
    assert hits
    h = hits[0]
    assert 15 < h.bearing_deg < 25 and h.range_src == "ground"
    x, y = detector.world_xy({"x": 0, "y": 0, "yaw": 0}, h)
    assert math.hypot(x - 2.89, y - 1.0) < 0.4
    assert not detector.detect(j, detector.target_from_text("blue ball"))
    # a long orange plank is not a ball
    plank = {"x": 3.0, "y": 0.0, "w": 0.2, "h": 2.5, "height": 0.1, "color": [235, 120, 25]}
    assert not detector.detect(simcam.render((0.0, 0.0, 0.0), [plank]), detector.target_from_text("orange ball"))


def test_map_image_renders_without_and_with_data():
    png, meta = mapimg.render(None)
    assert png[:4] == b"\x89PNG"
    import base64
    import numpy as np
    a = np.ones((160, 160), np.uint8)
    a[:, 100] = 2
    grid = {"enc": "u8-b64", "res": 0.05, "origin": [-4, -4], "w": 160, "h": 160, "data": base64.b64encode(a.tobytes()).decode()}
    png, meta = mapimg.render({"x": 0, "y": 0, "yaw": 1.0}, grid=grid, places=[{"name": "front door", "x": 2, "y": 3}])
    assert meta["x0"] <= -4 and meta["y1"] >= 3
    from PIL import Image
    import io
    im = Image.open(io.BytesIO(png))
    assert max(im.size) <= 1100  # ~1.3k image tokens


def test_read_key(tmp_path):
    assert read_key(tmp_path / "nope") is None
    p = tmp_path / "k"
    p.write_text("\n")
    assert read_key(p) is None
    p.write_text("sk-x\n")
    assert read_key(p) == "sk-x"


# loop edge cases (agent against a minimal hub stand-in) --------------------------------------------------
class StubHub:
    def __init__(self):
        self.sent, self.handlers, self.state, self.dimos, self.grid = [], [], {"pose": {"x": 0, "y": 0, "yaw": 0}}, None, None
        self.connected = asyncio.Event()
        self.connected.set()
        self.dimos_seq = 0

    async def send(self, **m):
        self.sent.append(m)
        return True

    def pose(self):
        return self.state["pose"]

    async def camera_jpeg(self, w=640):
        return simcam.render((0, 0, 0), [])

    async def get_json(self, path, timeout=5):
        return None

    async def get_bytes(self, path, timeout=5):
        return None

    async def request(self, *a, **k):
        return None

    def events(self, kind=None):
        return [m for m in self.sent if m.get("t") == "agent_event" and (kind is None or m["kind"] == kind)]


async def _run_task(script, **kw):
    hub = StubHub()
    ag = Agent(hub, client=FakeClaude(script), **kw)
    _run_task.n = getattr(_run_task, "n", 0) + 1
    await ag.start("t1", "find the orange ball", chat=f"unit-{_run_task.n}")  # fresh chat per run
    for _ in range(100):
        if not ag.working():
            break
        await asyncio.sleep(0.02)
    return hub, ag


def test_refusal_and_max_tokens_fail_cleanly():
    async def go():
        hub, _ = await _run_task(lambda i, m, k: Reply(stop_reason="refusal"))
        assert "declined" in hub.events("failed")[0]["text"]
        hub, _ = await _run_task(lambda i, m, k: Reply(text("..."), stop_reason="max_tokens"))
        assert "max_tokens" in hub.events("failed")[0]["text"]
    asyncio.run(go())


def test_api_errors_fail_with_reason():
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    def boom(exc):
        def s(i, m, k):
            raise exc
        return s

    async def go():
        resp = httpx2.Response(429, request=req, headers={"retry-after": "1"})
        hub, _ = await _run_task(boom(anthropic.RateLimitError("slow down", response=resp, body=None)))
        assert "rate limit" in hub.events("failed")[0]["text"]
        hub, _ = await _run_task(boom(anthropic.APIConnectionError(request=req)))
        assert "no connection" in hub.events("failed")[0]["text"]
        resp = httpx2.Response(401, request=req)
        hub, ag = await _run_task(boom(anthropic.AuthenticationError("bad key", response=resp, body=None)))
        assert "rejected" in hub.events("failed")[0]["text"]
        resp = httpx2.Response(529, request=req)
        hub, _ = await _run_task(boom(anthropic.APIStatusError("overloaded", response=resp, body=None)))
        assert "529" in hub.events("failed")[0]["text"]
    asyncio.run(go())


def test_call_budget_and_viewpoint_budget():
    async def go():
        # never reports: stops at max_calls, warns on the second-to-last call
        hub, ag = await _run_task(lambda i, m, k: Reply(tool("places")), max_calls=3)
        assert "call budget" in hub.events("failed")[0]["text"]
        assert len(ag._client.calls) == 3
        msgs = ag._client.calls[-1]["messages"]  # the agent's (growing) conversation
        assert any(isinstance(b, dict) and b.get("type") == "text" and "last one" in b.get("text", "")
                   for m in msgs if m["role"] == "user" for b in m["content"])
        # viewpoint budget: go_to refused once used up
        hub, ag = await _run_task(lambda i, m, k: Reply(tool("go_to", x=1, y=1)) if i < 2 else Reply(tool("report", text="x")),
                                  max_viewpoints=0)
        res = ag._client.calls[1]["messages"][2]["content"][0]
        assert res["is_error"] and "budget" in res["content"]
        assert hub.events("done")
    asyncio.run(go())


def test_report_ends_and_skips_later_tools():
    async def go():
        def script(i, m, k):
            if i == 0:  # a "found" with a guessed position and no frame: refused, never a found event
                return Reply(tool("report", text="it is at the fence", found={"x": 1, "y": 2}))
            return Reply(tool("report", text="it is at the fence"), tool("look_around"))
        hub, ag = await _run_task(script)
        res = ag._client.calls[1]["messages"][2]["content"][0]
        assert res["is_error"] and "frame" in res["content"], res
        assert not hub.events("found")
        assert hub.events("done")[0]["text"] == "it is at the fence"
        assert len(ag._client.calls) == 2
        assert not [m for m in hub.sent if m.get("t") == "agent_turn"]
    asyncio.run(go())


# hub hook rules -----------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    return str(fakecap.write(tmp_path_factory.mktemp("cap") / "fake.cap", seconds=4))


def test_hub_agent_rules(cap):
    async def go():
        hub = Hub(mode="replay", brake=False)
        hub.link = ReplayLink(cap, hub)
        srv = TestServer(hub.app())
        await srv.start_server()
        hub.start_loops()
        lt = asyncio.create_task(hub.link.run_forever())
        s = aiohttp.ClientSession()
        try:
            url = str(srv.make_url("/ws"))
            pilot = Pilot(await s.ws_connect(url))
            viewer = Pilot(await s.ws_connect(url))
            await pilot.send(t="hello", name="iPhone", role="pilot")
            await viewer.send(t="hello", name="Mac", role="viewer")
            await asyncio.sleep(0.3)
            # no agent connected
            assert await until(lambda: (pilot.state().get("agent") or {}).get("status") == "off", 3)
            await pilot.send(t="agent_task", text="find the ball", id="x1")
            assert await until(lambda: pilot.events("failed"), 2)
            assert "agent is off" in pilot.events("failed")[0]["text"]
            agent = Pilot(await s.ws_connect(url))
            await agent.send(t="hello", name="Claude", role="agent")
            assert await until(lambda: hub.agent.cid is not None, 2)
            second = Pilot(await s.ws_connect(url))
            await second.send(t="hello", name="Claude2", role="agent")
            assert await until(lambda: [m for m in second.msgs if m.get("t") == "hello_ack"], 2)
            assert [m for m in second.msgs if m.get("t") == "hello_ack"][0]["role"] == "viewer"  # one agent
            # viewer can't task; pilot's task reaches the agent
            await viewer.send(t="agent_task", text="x", id="v1")
            assert await until(lambda: viewer.events("failed"), 2)
            await pilot.send(t="agent_task", text="find the ball", id="p1")
            assert await until(lambda: [m for m in agent.msgs if m.get("t") == "agent_task"], 2)
            # the agent's events and status fan out
            await agent.send(t="agent_status", status="working", task="find the ball", step="go_to", calls=2, viewpoints=[])
            await agent.send(t="agent_event", id="p1", kind="say", text="hi")
            assert await until(lambda: viewer.events("say") and (viewer.state().get("agent") or {}).get("status") == "working", 2)
            # the agent cannot drive or take control or send actions
            await agent.send(t="take_control")
            await agent.send(t="move", vx=0.3, vy=0, wz=0)
            await agent.send(t="action", name="stand")
            await asyncio.sleep(0.3)
            assert hub.safety.controller is None
            assert not [x for x in hub.link.sent if x[1] == "Move"] if hasattr(hub.link, "sent") else True
            # no planner: goal refused with a reason; turn refused (no DimOS in drive)
            await agent.send(t="goal", x=1.0, y=0.0, req="g1")
            await agent.send(t="agent_turn", dyaw=1.0, id="t1")
            assert await until(lambda: [m for m in agent.msgs if m.get("t") == "goal_result"]
                               and [m for m in agent.msgs if m.get("t") == "agent_turn_result"], 2)
            gr = [m for m in agent.msgs if m.get("t") == "goal_result"][0]
            assert gr["ok"] is False and gr["reason"] == "no planner" and gr["req"] == "g1"
            tr = [m for m in agent.msgs if m.get("t") == "agent_turn_result"][0]
            assert tr["ok"] is False and "plan only" in tr["reason"]
            # pilot Stop and Kill end the task at the agent
            await pilot.send(t="stop")
            assert await until(lambda: [m for m in agent.msgs if m.get("t") == "agent_cancel" and m["reason"] == "stop"], 2)
            await pilot.send(t="agent_cancel")
            assert await until(lambda: [m for m in agent.msgs if m.get("t") == "agent_cancel" and m["reason"] == "cancel"], 2)
            # agent gone -> state off + a failed event to everyone
            await agent.ws.close()
            assert await until(lambda: (pilot.state().get("agent") or {}).get("status") == "off", 3)
            assert [e for e in pilot.events("failed") if e["text"] == "agent disconnected"]
        finally:
            await s.close()
            lt.cancel()
            await hub.stop_loops()
            await srv.close()
    asyncio.run(go())


def test_hub_turns_dog_for_look_around_and_pilot_takes_back():
    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(lambda i, m, k: Reply(text("x"))))
        try:
            # no agent task armed: the hub refuses the agent's turns (and goals)
            res = await r.hc.request("agent_turn", "agent_turn_result", 5.0, dyaw=math.radians(72))
            assert res["ok"] is False and "no agent task" in res["reason"], res
            r.hub.agent.armed, r.hub.agent.armed_at = True, float("inf")  # as if a task is live (no idle disarm)
            res = await r.hc.request("agent_turn", "agent_turn_result", 10.0, dyaw=math.radians(72))
            assert res["ok"], res
            assert abs(math.degrees(r.dog()[2]) - 72) < 10
            assert r.hub.safety.controller is None  # released after the turn
            # a stick touch during a turn takes control back at once
            fut = asyncio.create_task(r.hc.request("agent_turn", "agent_turn_result", 10.0, dyaw=math.radians(100)))
            assert await until(lambda: r.hub.safety.controller == r.hub.agent.cid, 2)
            await r.pilot.send(t="move", vx=0.0, vy=0.0, wz=0.0)
            res = await fut
            assert res["ok"] is False
            assert r.hub.safety.controller_name() == "iPhone"
            assert r.hub.agent.armed is False  # the stick touch ended the task
            r.hub.agent.armed, r.hub.agent.armed_at = True, float("inf")
            # someone holds control: refused
            res = await r.hc.request("agent_turn", "agent_turn_result", 5.0, dyaw=1.0)
            assert res["ok"] is False and "holds control" in res["reason"]
        finally:
            await r.close()
    asyncio.run(go())


def test_agentproc_runs_and_stops_a_command(tmp_path):
    async def go():
        from go2hub.agentproc import AgentProc
        import sys
        p = AgentProc(1, mode="on", code="123456", cmd=[sys.executable, "-c", "import os,time; print('code' if os.environ.get('GO2AGENT_CODE') else 'none', flush=True); time.sleep(30)"],
                      log_path=tmp_path / "agent.log", pid_path=tmp_path / "agent.pid")
        p.start()
        assert await until(lambda: p.state == "running" and (tmp_path / "agent.log").read_text().count("code"), 5)
        assert p.info()["mode"] == "on" and "can_drive" not in p.info()
        await p.close()
        assert p.proc is None or p.proc.returncode is not None
        assert "GO2AGENT_CODE" not in __import__("os").environ
    asyncio.run(go())


def test_map_image_places_m_frame_coverage_with_T():
    import base64
    import io
    import numpy as np
    from PIL import Image
    cov = np.zeros((20, 40), np.uint8)  # 0.1 m cells, origin (0, -1) in M: covers M x 0..4, y -1..1
    cov[:, 10:20] = 1  # M x 1..2
    covj = {"res": 0.1, "origin": [0.0, -1.0], "w": 40, "h": 20, "b64": base64.b64encode(cov.tobytes()).decode()}
    T = {"x": 1.0, "y": 0.0, "z": 0.0, "yaw": 0.0}  # M = odom + (1, 0): seen cells are at odom x 0..1
    pts = np.array([[5, 5, 0], [-5, -5, 0]], np.float32) + [1, 0, 0]
    cloud = {"count": 2, "T_M_odom": T, "data": base64.b64encode(pts.astype("<f2").tobytes()).decode()}
    png, meta = mapimg.render({"x": 0, "y": 0, "yaw": 0}, cloud=cloud, coverage=covj)
    im = Image.open(io.BytesIO(png)).convert("RGB")

    def px(x, y):
        return im.getpixel((int(mapimg.MARGIN + (x - meta["x0"]) * meta["px_per_m"]),
                            int(mapimg.MARGIN + (meta["y1"] - y) * meta["px_per_m"])))
    assert px(0.5, 0.5)[1] > px(0.5, 0.5)[0] + 15  # green tint
    assert abs(px(1.5, 0.5)[1] - px(1.5, 0.5)[0]) < 10  # grey


def test_opus_only_and_model_in_status():
    async def go():
        from go2agent import agent as A
        assert A.MODEL == "claude-opus-5-5" and A.FALLBACKS is False
        hub, ag = await _run_task(lambda i, m, k: Reply(tool("report", text="x")))
        kw = ag._client.calls[0]
        assert kw["model"] == "claude-opus-5-5" and "fallbacks" not in kw and "betas" not in kw
        assert all(m.get("model") == "claude-opus-5-5" for m in hub.sent if m.get("t") == "agent_status")
        assert kw["thinking"]["type"] == "adaptive" and kw["output_config"] == {"effort": "medium"}
        assert all(m.get("effort") == "medium" for m in hub.sent if m.get("t") == "agent_status")
    asyncio.run(go())
