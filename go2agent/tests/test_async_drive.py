"""Non-blocking go_to (go2live 12-13: the model keeps thinking while the dog drives): go_to returns "driving",
wait() returns on arrival / a live cue / a Watch sighting / timeout, a live cue reaches Claude with the drive's
progress while the dog keeps driving, a new go_to replaces the goal without a stop, motion tools stop the drive, an
end of turn mid-drive waits instead of finishing, and Stop still ends everything at once. Sim hub + fake planner +
FakeClaude."""
import asyncio
import math
import time

import pytest

from go2agent import agent as agent_mod
from go2agent.fakeclaude import FakeClaude, Reply, text, tool
from go2agent.tests.test_agent_sim import Pilot, Rig, until
from go2agent.tests.test_midtask import _texts, _valid


@pytest.fixture(autouse=True)
def _short_hold(monkeypatch):
    monkeypatch.setattr(agent_mod, "GO_TO_HOLD_S", 0.8)


def _results(content):
    return [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]


def _rtext(b):
    c = b["content"]
    return c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if x.get("type") == "text")


async def _rig(script):
    r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": []}, client=FakeClaude(script))
    for _ in range(50):
        if await r.hc.camera_jpeg(640):
            break
        await asyncio.sleep(0.1)
    return r


def test_go_to_returns_driving_and_wait_gets_the_arrival():
    snap = []

    def script(i, messages, kw):
        snap.append([dict(m, content=list(m["content"])) for m in messages])
        if i == 0:
            return Reply(tool("go_to", x=2.0, y=0.0))
        if i == 1:
            return Reply(tool("camera_frames"), tool("wait", max_s=60))
        return Reply(tool("report", text="arrived"))

    async def go():
        r = await _rig(script)
        try:
            t0 = time.monotonic()
            await r.pilot.send(t="agent_task", text="go to the wall", id="d1")
            assert await until(lambda: len(snap) >= 2, 10)
            assert time.monotonic() - t0 < 6  # go_to did not wait for the ~8 s drive
            first = _rtext(_results(snap[1][-1]["content"])[0])
            assert '"result": "driving"' in first and '"eta_s"' in first, first
            assert (r.pilot.state().get("dimos") or {}).get("status") in ("planning", "driving")
            assert await until(lambda: r.pilot.events("done"), 30), r.pilot.events()
            last = snap[2][-1]["content"]
            res = _results(last)
            assert len(res) == 2 and "drive ended" in _rtext(res[1]), _rtext(res[1])
            txt = " ".join(_texts(last))
            assert "DRIVE ENDED (goal 1" in txt and '"result": "arrived"' in txt, txt
            assert math.hypot(r.dog()[0] - 2.0, r.dog()[1]) < 0.5
            _valid(snap[2])
        finally:
            await r.close()
    asyncio.run(go())


def test_live_cue_cuts_the_wait_short_and_the_dog_keeps_driving():
    snap = []

    def script(i, messages, kw):
        snap.append([dict(m, content=list(m["content"])) for m in messages])
        if i == 0:
            return Reply(tool("go_to", x=3.0, y=0.0))
        if i == 1:
            return Reply(tool("wait", max_s=60))
        return Reply(tool("report", text="person seen"))

    async def go():
        r = await _rig(script)
        state = {}

        async def fake_detect(jpeg):
            t = r.agent.task
            if not t or t.step != "wait":
                return 1280, 720, []
            state.setdefault("dimos", (r.pilot.state().get("dimos") or {}).get("status"))
            return 1280, 720, [{"label": "person", "conf": 0.9, "box": [100, 100, 200, 500]}]
        r.hub.cues.detect = fake_detect
        try:
            await r.pilot.send(t="agent_task", text="find the person who walked past", id="d2")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 30), r.pilot.events()
            last = snap[2][-1]["content"]
            assert "news arrived" in _rtext(_results(last)[0])
            txt = " ".join(_texts(last))
            assert "LIVE CUE" in txt and "DRIVE PROGRESS: goal 1" in txt and "m left" in txt, txt
            assert any(b.get("type") == "image" for b in last)
            assert state["dimos"] == "driving"  # the cue came while the dog drove; nothing stopped it
            _valid(snap[2])
        finally:
            await r.close()
    asyncio.run(go())


def test_new_go_to_replaces_the_goal_without_a_stop():
    snap = []

    def script(i, messages, kw):
        snap.append([dict(m, content=list(m["content"])) for m in messages])
        if i == 0:
            return Reply(tool("go_to", x=3.0, y=0.0))
        if i == 1:
            return Reply(tool("go_to", x=0.0, y=2.0))
        if i == 2:
            return Reply(tool("wait", max_s=60))
        return Reply(tool("report", text="there"))

    async def go():
        r = await _rig(script)
        sent = []
        orig = r.hc.send

        async def spy(**kw):
            sent.append(kw.get("t"))
            return await orig(**kw)
        r.hc.send = spy
        try:
            await r.pilot.send(t="agent_task", text="go there", id="d3")
            assert await until(lambda: r.pilot.events("done"), 40), r.pilot.events()
            second = _rtext(_results(snap[2][-1]["content"])[0])
            assert '"result": "driving"' in second and '"replaced": "goal 1 (3.0, 0.0)"' in second, second
            goals = [m for m in sent if m in ("goal", "cancel_goal")]
            assert goals[:2] == ["goal", "goal"], goals  # no cancel in between: replaced at once
            assert math.hypot(r.dog()[0], r.dog()[1] - 2.0) < 0.5, r.dog()
            assert "DRIVE ENDED (goal 2" in " ".join(_texts(snap[3][-1]["content"]))
        finally:
            await r.close()
    asyncio.run(go())


def test_end_of_turn_mid_drive_waits_and_look_around_stops_the_drive():
    snap = []

    def script(i, messages, kw):
        snap.append([dict(m, content=list(m["content"])) for m in messages])
        if i == 0:
            return Reply(tool("go_to", x=2.0, y=0.0))
        if i == 1:
            return Reply(text("Driving there."))  # no tool: must not end the task mid-drive
        if i == 2:
            return Reply(tool("go_to", x=-2.0, y=0.0))
        if i == 3:
            return Reply(tool("look_around"))
        return Reply(tool("report", text="done"))

    async def go():
        r = await _rig(script)
        try:
            await r.pilot.send(t="agent_task", text="go to the wall", id="d4")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 60), r.pilot.events()
            assert len(snap) == 5 and r.pilot.events("done")[0]["text"] == "done"
            assert "DRIVE ENDED (goal 1" in " ".join(_texts(snap[2][-1]["content"]))
            look = _results(snap[4][-1]["content"])[0]
            assert "was stopped first" in _rtext(look), _rtext(look)
            assert (r.pilot.state().get("dimos") or {}).get("status") != "driving"
        finally:
            await r.close()
    asyncio.run(go())


@pytest.mark.parametrize("how", ["stop", "estop"])
def test_stop_during_a_wait_ends_everything(how):
    def script(i, messages, kw):
        if i == 0:
            return Reply(tool("go_to", x=-3.0, y=0.0))
        return Reply(tool("wait", max_s=60))

    async def go():
        r = await _rig(script)
        try:
            await r.pilot.send(t="agent_task", text="go to the far wall", id="d5")
            assert await until(lambda: r.agent.task is not None and r.agent.task.step == "wait", 10)
            assert await until(lambda: math.hypot(*r.dog()[:2]) > 0.05, 8)
            t0 = time.monotonic()
            await r.pilot.send(t=how)
            assert await until(lambda: r.pilot.events("cancelled"), 3), r.pilot.events()
            assert time.monotonic() - t0 < 1.5
            assert await until(lambda: (r.pilot.state().get("dimos") or {}).get("status") in ("idle", "failed"), 3)
            assert r.agent.task.drive is None and not r.hub.agent.armed
            await asyncio.sleep(0.8)
            p0 = r.dog()
            await asyncio.sleep(1.5)
            p1 = r.dog()
            assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.02
        finally:
            await r.close()
    asyncio.run(go())


def test_watch_update_cuts_the_wait_as_a_sighting():
    snap = []

    def script(i, messages, kw):
        snap.append([dict(m, content=list(m["content"])) for m in messages])
        if i == 0:
            return Reply(tool("go_to", x=3.0, y=0.0))
        if i == 1:
            return Reply(tool("wait", max_s=60))
        return Reply(tool("report", text="They went right."))

    async def go():
        r = await _rig(script)
        ws = await r.session.ws_connect(str(r.srv.make_url("/ws")))
        watch = Pilot(ws)
        await watch.send(t="hello", name="Watch", role="watch")
        try:
            await watch.send(t="agent_task", id="w-e1", chat="watch-e1",
                             text="Watch rule 'nobody in the yard': a person at about (3.0, 0.0)")
            assert await until(lambda: r.agent.task is not None and r.agent.task.step == "wait", 10)
            await watch.send(t="agent_task", id="w-e1-u1", chat="watch-e1", update=True,
                             text="Watch camera 'Back yard': the person of event e1 LEFT its view over the right edge")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 20), r.pilot.events()
            last = snap[2][-1]["content"]
            assert "news arrived" in _rtext(_results(last)[0])
            assert any("NEW WATCH SIGHTING" in t and "right edge" in t for t in _texts(last)), _texts(last)
            assert not any("User, new message" in t for t in _texts(last))
            await asyncio.sleep(0.5)
            assert len(r.pilot.events("done")) == 1
        finally:
            await ws.close()
            await r.close()
    asyncio.run(go())


def test_backfill_never_delays_the_first_model_call():
    snap, times = [], []

    def script(i, messages, kw):
        times.append(time.monotonic())
        snap.append([dict(m, content=list(m["content"])) for m in messages])
        if i == 0:
            return Reply(tool("wait", max_s=30, until="event"))
        return Reply(tool("report", text="seen in memory"))

    async def go():
        r = await _rig(script)
        mem = r.hub.memory
        j = await r.hc.camera_jpeg(1280)
        for k in range(2):  # 2 recent dog frames; the detector takes 2.5 s each
            snap_ = mem._snapshot({"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0})
            await mem._run(lambda s=snap_: mem._store_frame(j, s))

        async def slow_detect(jpeg):
            await asyncio.sleep(2.5)
            return 1280, 720, [{"label": "person", "conf": 0.9, "box": [100, 100, 200, 500]}]
        r.hub.cues.detect = slow_detect
        try:
            t0 = time.monotonic()
            await r.pilot.send(t="agent_task", text="where did the person go?", id="b1")
            assert await until(lambda: times, 5)
            assert times[0] - t0 < 2.0, times[0] - t0  # the 5 s scan is not on the critical path
            assert await until(lambda: r.pilot.events("done"), 20), r.pilot.events()
            last = snap[1][-1]["content"]
            assert "news arrived" in _rtext(_results(last)[0])
            txt = " ".join(_texts(last))
            assert "PAST SIGHTING" in txt and "MEMORY" in txt, txt
            assert any(b.get("type") == "image" for b in last)
        finally:
            await r.close()
    asyncio.run(go())
