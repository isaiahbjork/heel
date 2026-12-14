"""Live person cues from the dog-mounted cameras (go2hub/personcues.py, go2live 12-13): geometry, rate limit, the
agent_cue push to an armed task, memory label; and Watch `update: true` never starts a task."""
import asyncio
import io
import math

from PIL import Image

from go2hub import personcues as pc
from go2hub.server import Hub
from go2hub.tests.test_watch_role import rig, until


def _jpeg(w=1280, h=720):
    b = io.BytesIO()
    Image.new("RGB", (w, h), (90, 90, 90)).save(b, "JPEG")
    return b.getvalue()


def test_bearing_range_and_position():
    W, H = 1280, 720
    pose = {"x": 1.0, "y": 2.0, "yaw": math.radians(90)}
    # centred box on the forward camera: straight ahead
    g = pc.geometry([600, 100, 680, 500], W, H, 70.0, 0.0, pose)
    assert g["bearing_deg"] == 0 and g["heading_deg"] == 90 and g["range_kind"] == "height"
    f = (W / 2) / math.tan(math.radians(35))
    assert abs(g["range_m"] - round(1.7 * f / 400, 1)) < 0.06
    assert abs(g["x"] - 1.0) < 0.06 and g["y"] > 2.0
    # left edge of a 70 deg camera: +35 deg (left)
    g = pc.geometry([0, 100, 0, 500], W, H, 70.0, 0.0, pose)
    assert g["bearing_deg"] == 35
    # the rider's front camera looks BACKWARD: its image centre is 180 deg; its image left is the dog's right
    g = pc.geometry([600, 100, 680, 500], W, H, 70.0, math.pi, pose)
    assert abs(g["bearing_deg"]) == 180 and g["heading_deg"] == -90
    assert abs(g["x"] - 1.0) < 0.06 and g["y"] < 2.0
    g = pc.geometry([0, 100, 0, 500], W, H, 70.0, math.pi, pose)
    assert g["bearing_deg"] == -145
    # cut off at the frame edge: closer than the height range says
    assert pc.geometry([600, 0, 680, 720], W, H, 70.0, 0.0, pose)["range_kind"] == "cut_off"


def test_hfov_per_lens_zoom_and_portrait():
    assert pc.hfov_of("dog", 1280, 720) == 70.0
    assert abs(pc.hfov_of("rider-back", 1920, 1080, {"lens": "ultrawide"}) - 106) < 0.1
    assert pc.hfov_of("rider-back", 1920, 1080, {"lens": "wide", "zoom": 2.0}) < 40
    assert pc.hfov_of("rider-back", 1080, 1920, {"lens": "wide"}) < 45  # portrait: the short side
    assert pc.hfov_of("rider-front", 1280, 720, {"hfov_deg": 80}) == 80


def test_cue_pushed_to_armed_task_rate_limited_and_in_memory(monkeypatch):
    monkeypatch.setattr(pc, "NOTE_S", 1.0)
    monkeypatch.setattr(pc, "DET_HZ", 50.0)

    async def go():
        hub, srv, sess, connect = await rig()
        calls = []

        async def fake_detect(jpeg):
            calls.append(len(jpeg))
            return 1280, 720, [{"label": "person", "conf": 0.8, "box": [600, 100, 680, 500]},
                               {"label": "person", "conf": 0.3, "box": [0, 0, 50, 700]}]
        hub.cues.detect = fake_detect
        try:
            agent = await connect("agent", "go2agent")
            pilot = await connect("pilot", "iPhone")
            j = _jpeg()
            hub.cues.feed("rider-front", j, yaw_off=math.pi, name="rider-x-front")
            await asyncio.sleep(0.1)
            assert calls == [] and not agent.of("agent_cue")  # no task: nothing runs
            await pilot.send(t="agent_task", id="p-1", text="find the person")
            assert await until(lambda: hub.agent.armed)
            for _ in range(10):
                hub.cues.feed("rider-front", j, yaw_off=math.pi, name="rider-x-front")
                await asyncio.sleep(0.03)
            assert await until(lambda: agent.of("agent_cue"))
            c = agent.of("agent_cue")[0]
            assert c["kind"] == "person" and c["src"] == "rider-front" and c["fresh"] is True
            assert abs(c["bearing_deg"]) == 180 and c["frame"] is not None and c["conf"] == 0.8
            assert len(calls) >= 2
            for _ in range(5):
                hub.cues.feed("rider-front", j, yaw_off=math.pi, name="rider-x-front")
                await asyncio.sleep(0.05)
            assert len(agent.of("agent_cue")) == 1  # bursts merged until NOTE_S
            for _ in range(25):
                hub.cues.feed("rider-front", j, yaw_off=math.pi, name="rider-x-front")
                await asyncio.sleep(0.05)
            assert await until(lambda: len(agent.of("agent_cue")) == 2)
            c2 = agent.of("agent_cue")[1]
            assert c2["fresh"] is False and c2["n"] >= 2
            # the cue frame is in memory, labelled
            frames = await hub.memory._run(lambda: hub.memory.frames_out({"labelled": True}, 10))
            assert any(f["frame"] == c["frame"] and f.get("label") == "person" and f["src"] == "rider-front"
                       for f in frames)
            # task over: detection stops
            await pilot.send(t="agent_cancel")
            assert await until(lambda: not hub.agent.armed)
            n = len(calls)
            hub.cues.feed("dog", j)
            await asyncio.sleep(0.2)
            assert len(calls) == n
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_watch_update_never_starts_a_task():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            agent = await connect("agent", "go2agent")
            watch = await connect("watch", "Watch")
            pilot = await connect("pilot", "iPhone")
            await watch.send(t="agent_task", id="w-9-u1", chat="watch-9", text="saw a person again", update=True)
            assert await until(lambda: any(e.get("id") == "w-9-u1" and e["kind"] == "failed"
                                           for e in watch.of("agent_event")))
            assert not agent.of("agent_task") and not hub.agent.armed
            # while Watch's own job runs: forwarded as live news
            await watch.send(t="agent_task", id="w-9", chat="watch-9", text="Watch rule: a person in the yard")
            assert await until(lambda: hub.agent.armed)
            await watch.send(t="agent_task", id="w-9-u2", chat="watch-9", text="left over the right edge", update=True)
            assert await until(lambda: len(agent.of("agent_task")) == 2)
            assert agent.of("agent_task")[1]["watch_update"] is True
            # a person's task: an update is refused, never queued
            await watch.send(t="agent_cancel")
            assert await until(lambda: not hub.agent.armed)
            await pilot.send(t="agent_task", id="p-2", text="go to the door")
            assert await until(lambda: hub.agent.armed)
            await watch.send(t="agent_task", id="w-9-u3", chat="watch-9", text="again", update=True)
            assert await until(lambda: any(e.get("id") == "w-9-u3" and e["kind"] == "failed"
                                           for e in watch.of("agent_event")))
            assert len(agent.of("agent_task")) == 3
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_scene_backfill_labels_recent_frames_once_at_task_start():
    async def go():
        hub, srv, sess, connect = await rig()
        seen = []

        async def fake_detect(jpeg):
            seen.append(1)
            return 1280, 720, [{"label": "person", "conf": 0.8, "box": [600, 100, 680, 500]}]
        hub.cues.detect = fake_detect
        mem = hub.memory
        try:
            j = _jpeg()
            ids = []
            for src in ("dog", "rider-front", "rider-back"):
                snap = mem._snapshot({"x": 1.0, "y": 2.0, "z": 0.0, "yaw": 0.0})
                if src != "dog":
                    snap["src"] = src
                r = await mem._run(lambda s=snap: mem._store_frame(j, s))
                ids.append(r["id"])
            agent = await connect("agent", "go2agent")
            pilot = await connect("pilot", "iPhone")
            await pilot.send(t="agent_task", id="p-1", text="where did the person go?")
            assert await until(lambda: any(c.get("kind") == "backfill" for c in agent.of("agent_cue")), 5)
            bf = next(c for c in agent.of("agent_cue") if c.get("kind") == "backfill")
            assert bf["checked"] == 3 and bf["n"] == 3 and bf["newest"]["frame"] == ids[-1]
            hits = [h for c in agent.of("agent_cue") if c.get("kind") == "backfill_hit" for h in c["hits"]]
            assert [h["frame"] for h in hits] == ids[::-1]  # newest first
            front = next(h for h in hits if h["src"] == "rider-front")
            assert abs(front["bearing_deg"]) == 180  # behind the dog
            frames = await mem._run(lambda: mem.frames_out({"labelled": True}, 10))
            assert {f["frame"] for f in frames} >= set(ids) and all(f.get("label") == "person" for f in frames)
            # the next task: nothing rescanned
            await pilot.send(t="agent_cancel")
            assert await until(lambda: not hub.agent.armed)
            n = len(seen)
            await pilot.send(t="agent_task", id="p-2", text="again")
            await asyncio.sleep(0.4)
            assert len(seen) == n
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_single_frame_person_hits_never_make_a_cue(monkeypatch):
    """12-13 10:57: a bin, a bin wheel and a blue barrel each made a cue from one detection. Now a cue needs the
    person in two consecutive checks, in about the same place."""
    monkeypatch.setattr(pc, "DET_HZ", 50.0)

    async def go():
        hub, srv, sess, connect = await rig()
        k = {"n": 0}

        async def flicker(jpeg):  # person, nothing, person, nothing ... (a detector flicker on a bin)
            k["n"] += 1
            return 1280, 720, ([{"label": "person", "conf": 0.7, "box": [600, 100, 680, 500]}] if k["n"] % 2 else [])
        hub.cues.detect = flicker
        try:
            agent = await connect("agent", "go2agent")
            pilot = await connect("pilot", "iPhone")
            await pilot.send(t="agent_task", id="p-1", text="find the person")
            assert await until(lambda: hub.agent.armed)
            j = _jpeg()
            for _ in range(12):
                hub.cues.feed("dog", j)
                await asyncio.sleep(0.04)
            assert k["n"] >= 6 and not agent.of("agent_cue") and hub.cues.stats.get("rejected", 0) >= 2

            async def jumpy(jpeg):  # a person box every check, but jumping across the frame: not one thing
                k["n"] += 1
                x = 100 if k["n"] % 2 else 1000
                return 1280, 720, [{"label": "person", "conf": 0.7, "box": [x, 100, x + 80, 500]}]
            hub.cues.detect = jumpy
            for _ in range(10):
                hub.cues.feed("dog", j)
                await asyncio.sleep(0.04)
            assert not agent.of("agent_cue")

            async def steady(jpeg):
                return 1280, 720, [{"label": "person", "conf": 0.7, "box": [610, 100, 690, 500]}]
            hub.cues.detect = steady
            for _ in range(6):
                hub.cues.feed("dog", j)
                await asyncio.sleep(0.04)
            assert await until(lambda: agent.of("agent_cue"))
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_camera_view_points_survive_a_hub_restart(tmp_path, monkeypatch):
    from aiohttp.test_utils import TestServer

    import go2hub.server as S

    async def go():
        monkeypatch.setattr(S, "MEM_DIR", tmp_path, raising=False)
        hub = Hub(mode="sim", brake=False)
        hub.camviews.mem_dir = tmp_path
        srv = TestServer(hub.app())
        await srv.start_server()
        import aiohttp
        async with aiohttp.ClientSession() as s:
            r = await (await s.post(srv.make_url("/memory/camviews"),
                                    json={"camera": "watch-back-yard", "x": -6.3, "y": 11.3, "n": 4,
                                          "spread_m": 0.8})).json()
            assert r["ok"] and r["view"]["n"] == 4
        await srv.close()
        hub2 = Hub(mode="sim", brake=False)  # "restart": a new hub, memory wiped, same files
        hub2.camviews.mem_dir = tmp_path
        v = hub2.camviews.views()["watch-back-yard"]
        assert (v["x"], v["y"], v["n"]) == (-6.3, 11.3, 4) and v["age_s"] >= 0
    asyncio.run(go())
