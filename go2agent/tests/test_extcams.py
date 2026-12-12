"""External cameras + Watch rules for the agent (PROTOCOL.md "Watch rules + agent camera access (contract v1.1)"): camera_view,
camera_events, watch_rule / watch_rules / watch_rule_delete, fixed-camera frames citable in camera_zoom and report,
refused by locate, Watch tasks recognised and shown their event snapshot. A fake hub (aiohttp: /ws as role agent with
agent_frame -> memory ids, /cameras, snapshots, /watch/*) + FakeClaude: no API calls, no real hub, no dog."""
import asyncio
import io
import json
import math

from aiohttp import web
from PIL import Image

from go2agent.agent import EXT_KIND, Agent
from go2agent.fakeclaude import FakeClaude, Reply, last_results, text, tool
from go2agent.hubclient import HubClient
from go2agent.tests.test_agent_sim import until


def _jpeg(w=1280, h=720, color=(40, 120, 40)):
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, "JPEG")
    return b.getvalue()


T_M_ODOM = {"x": 1.0, "y": 2.0, "z": 0.0, "yaw": math.pi / 2}  # odom = R(-90) (M - (1, 2))


class FakeHub:
    def __init__(self, cameras=True, watch=True):
        # cam-a calibrated with v1.2 meta (M); cam-b uncalibrated, no meta
        self.cams = [{"id": "cam-a", "name": "side yard", "kind": "usb", "live": True, "fps": 8.0, "w": 1280, "h": 720,
                      "calibrated": True,
                      "meta": {"pose_M": {"x": 1.0, "y": 2.0, "z": 2.5, "yaw": math.pi / 2, "pitch": -0.5},
                               "footprint_M": [[0.0, 4.0], [2.0, 4.0], [3.0, 8.0], [-1.0, 8.0]], "hfov_deg": 78,
                               "zones": [{"id": "gate", "name": "gate", "kind": "include",
                                          "polygon_M": [[0, 7], [1, 7], [1, 8], [0, 8]]}],
                               "rules_active": 1}},
                     {"id": "cam-b", "name": "porch", "kind": "rtsp", "live": False, "fps": None, "w": 1920, "h": 1080,
                      "calibrated": False}] if cameras else []
        self.watch = watch
        self.rules = []
        self.posts = []
        self.deletes = []
        self.auth = []
        self.frames = {}  # memory id -> (jpeg, kind)
        self.next_fid = 100
        self.sent = []  # every WS message from the agent
        self.now = None

    def app(self):
        a = web.Application()
        a.add_routes([web.get("/ws", self.ws), web.get("/cameras", self.cameras),
                      web.get("/cameras/{c}/snapshot.jpg", self.snap), web.get("/cameras/{c}/events/{e}.jpg", self.ev_jpg),
                      web.get("/memory/frame/{f}.jpg", self.mem), web.get("/watch/rules", self.rules_get),
                      web.post("/watch/rules", self.rules_post), web.delete("/watch/rules/{id}", self.rules_del),
                      web.get("/watch/events", self.events)])
        return a

    def state(self):
        return {"t": "state", "pose": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "cameras": self.cams,
                "map": {"T_M_odom": T_M_ODOM}, "memory": {"session": "s1"}}

    async def ws(self, req):
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        async for m in ws:
            msg = json.loads(m.data)
            self.sent.append(msg)
            if msg["t"] == "hello":
                await ws.send_str(json.dumps({"t": "hello_ack", "role": "agent"}))
                await ws.send_str(json.dumps(self.state()))
            elif msg["t"] == "agent_frame":
                import base64
                self.next_fid += 1
                self.frames[self.next_fid] = (base64.b64decode(msg["jpeg"]), msg.get("kind", "camera"))
                await ws.send_str(json.dumps({"t": "agent_frame_result", "req": msg["req"], "frame": self.next_fid}))
        return ws

    async def cameras(self, req):
        return web.json_response({"cameras": self.cams})

    async def snap(self, req):
        if req.match_info["c"] not in [c["id"] for c in self.cams]:
            raise web.HTTPNotFound()
        return web.Response(body=_jpeg(), content_type="image/jpeg")

    async def ev_jpg(self, req):
        return web.Response(body=_jpeg(640, 360, (200, 30, 30)), content_type="image/jpeg")

    async def mem(self, req):
        f = self.frames.get(int(req.match_info["f"]))
        if not f:
            raise web.HTTPNotFound()
        return web.Response(body=f[0], content_type="image/jpeg")

    def _gate(self, req):  # as built on ws/watch-hub: JSON errors
        self.auth.append(req.headers.get("X-Pair-Code"))
        if not self.watch:
            raise web.HTTPNotFound(text=json.dumps({"error": "no Watch"}), content_type="application/json")

    async def rules_get(self, req):
        self._gate(req)
        return web.json_response({"rules": self.rules})

    async def rules_post(self, req):
        self._gate(req)
        body = await req.json()
        self.posts.append(body)
        r = {"id": f"r{len(self.rules) + 1}", "text": body["text"], "labels": ["person"], "cameras": "all",
             "action": body["action"], "active_from": "2026-12-12T09:00", "active_until":
                 body.get("active_until", "2026-12-12T23:59"), "cooldown_s": 300, "created_by": "agent"}
        self.rules.append(r)
        return web.json_response({"rule": r})

    async def rules_del(self, req):
        self._gate(req)
        rid = req.match_info["id"]
        self.deletes.append(rid)
        n = len(self.rules)
        self.rules = [r for r in self.rules if r["id"] != rid]
        if len(self.rules) == n:
            return web.json_response({"error": "no such rule"}, status=404)
        return web.json_response({"ok": True})

    async def events(self, req):
        self._gate(req)
        import time
        now = time.time()
        evs = [{"id": "e2", "camera": "cam-a", "ts": now - 30, "label": "person", "description": "a person by the gate",
                "box": [0.4, 0.3, 0.1, 0.3], "ground": {"x": 1.0, "y": 5.0, "frame": "M"},
                "snapshot": "/cameras/cam-a/events/e2.jpg", "rule": {"id": "r1", "text": "nobody in the yard", "verdict": "yes"}},
               {"id": "e1", "camera": "cam-a", "ts": now - 600, "label": "cat", "description": "a cat", "ground": None,
                "snapshot": "/cameras/cam-a/events/e1.jpg"}]
        since = float(req.query.get("since", 0))
        return web.json_response({"events": [e for e in evs if e["ts"] >= since]})


async def _rig(hub: FakeHub, script, code=None):
    runner = web.AppRunner(hub.app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    hc = HubClient(f"http://127.0.0.1:{port}", code=code)
    stop = asyncio.Event()
    link = asyncio.create_task(hc.run(stop))
    await asyncio.wait_for(hc.connected.wait(), 5)
    await until(lambda: hc.state.get("cameras") is not None, 3)
    client = FakeClaude(script)
    ag = Agent(hc, client=client)

    async def close():
        stop.set()
        if hc.ws is not None:
            await hc.ws.close()
        link.cancel()
        await runner.cleanup()
    return ag, client, hub, close


def _events(hub, kind):
    return [m for m in hub.sent if m.get("t") == "agent_event" and m.get("kind") == kind]


def test_camera_view_zoom_report_frame_and_locate_refused():
    seen = {}

    def script(i, messages, kw):
        if i == 0:
            seen["first"] = messages[0]["content"][0]["text"]
            return Reply(text("Checking the yard camera."), tool("camera_view"))
        if i == 1:
            res = messages[-1]["content"][0]["content"]
            seen["view"] = [b for b in res if b["type"] == "text"][0]["text"]
            seen["fid"] = json.loads(seen["view"][seen["view"].index("{"):])["frame_id"]
            return Reply(tool("camera_zoom", x=400, y=200, w=200, h=120, frame=seen["fid"]))
        if i == 2:
            seen["zoom"] = last_results(messages)[0]
            return Reply(tool("locate", frame=seen["fid"], px=[500, 300]))
        if i == 3:
            seen["locate"] = last_results(messages)[0]
            return Reply(tool("report", text="The yard is empty.", frame=seen["fid"]))
        raise AssertionError(i)

    async def go():
        ag, client, hub, close = await _rig(FakeHub(), script)
        try:
            await ag.start("t1", "is anyone in the side yard?", "c1")
            await until(lambda: not ag.working(), 10)
            # the camera list is in the task message; the tools are always listed (stable cache prefix)
            # M -> odom: T yaw 90 deg at (1, 2): camera at M (1, 2) -> odom (0, 0); M yaw 90 -> odom heading 0 (E)
            assert ("side yard (cam-a): live 8 fps, calibrated, at (0.0, 0.0) 2.5 m up facing E (0 deg), "
                    "sees x 2.0..6.0, y -2.0..2.0, zones gate, 1 rule active") in seen["first"], seen["first"]
            assert "porch (cam-b): NOT live, not calibrated" in seen["first"]
            names = [t["name"] for t in client.calls[0]["tools"]]
            assert {"camera_view", "camera_events", "watch_rule", "watch_rules", "watch_rule_delete"} <= set(names)
            assert client.calls[0]["tools"] == client.calls[-1]["tools"]
            # frame: a memory id (same counter as dog frames), stored as kind extcam, labelled as the camera
            fid = seen["fid"]
            assert fid > 100 and hub.frames[fid][1] == EXT_KIND
            assert "CAMERA 'side yard'" in seen["view"] and "not the dog" in seen["view"]
            info = json.loads(seen["view"][seen["view"].index("{"):])
            assert info["calibrated"] is True and info["live"] is True
            # footprint M -> odom: M (3, 8) -> d (2, 6) -> rotated -90 deg -> (6, -2)
            assert info["footprint"][2] == {"x": 6.0, "y": -2.0} and info["facing"] == "E" and info["hfov_deg"] == 78
            # view downscaled to 1024
            f = ag.task.frames[fid]
            assert f["w"] == 1024 and f["camera"] == "cam-a"
            assert "zoom frame" in seen["zoom"]
            assert "fixed camera" in seen["locate"] and "not the dog" in seen["locate"]
            done = _events(hub, "done")[-1]
            assert done["frame"] == fid and done["camera"] == "cam-a"
            # the tool result event lists the camera frame (the app loads /memory/frame/<id>.jpg)
            res = [m for m in hub.sent if m.get("t") == "agent_event" and m.get("tool") == "camera_view"
                   and m.get("phase") == "result"]
            assert res and res[0]["frames"] == [fid]
        finally:
            await close()
    asyncio.run(go())


def test_camera_events_ground_and_found_on_camera_frame():
    seen = {}

    def script(i, messages, kw):
        if i == 0:
            return Reply(tool("camera_events", since_min=60))
        if i == 1:
            seen["events"] = last_results(messages)
            rows = json.loads(seen["events"][0][seen["events"][0].index("["):])
            seen["rows"] = rows
            fid = rows[0]["frame_id"]
            # a made-up position is refused
            return Reply(tool("report", text="Person at the gate.", found={"frame": fid, "px": [500, 300], "x": 9, "y": 9}))
        if i == 2:
            seen["bad"] = last_results(messages)[0]
            g = seen["rows"][0]["ground_odom"]
            return Reply(tool("report", text="Person at the gate.", found={"frame": seen["rows"][0]["frame_id"],
                                                                         "px": [500, 300], "x": g["x"], "y": g["y"]}))
        raise AssertionError(i)

    async def go():
        ag, client, hub, close = await _rig(FakeHub(), script)
        try:
            await ag.start("t2", "what did the yard camera see?", "c2")
            await until(lambda: not ag.working(), 10)
            rows = seen["rows"]
            assert [r["event"] for r in rows] == ["e2", "e1"]
            # M (1, 5) -> d (0, 3) -> odom (3, 0)
            assert rows[0]["ground_odom"] == {"x": 3.0, "y": 0.0} and rows[0]["rule"]["verdict"] == "yes"
            assert rows[1].get("ground_odom") is None
            assert all("frame_id" in r for r in rows)  # both within the 3 newest -> images
            assert "not a camera event ground point" in seen["bad"]
            found = _events(hub, "found")[-1]
            assert found["found"]["x"] == 3.0 and found["found"]["src"] == "camera" and found["camera"] == "cam-a"
            assert found["frame"] == rows[0]["frame_id"] and found["thumb"]
        finally:
            await close()
    asyncio.run(go())


def test_watch_rules_by_chat_and_auth_header():
    seen = {}

    def script(i, messages, kw):
        if i == 0:
            return Reply(tool("watch_rule", text="nobody should be in the yard today; if someone is, send the dog",
                              action="dispatch"))
        if i == 1:
            seen["rule"] = last_results(messages)[0]
            return Reply(tool("watch_rules"))
        if i == 2:
            seen["rules"] = last_results(messages)[0]
            return Reply(tool("watch_rule_delete", id="r1"))
        if i == 3:
            seen["del"] = last_results(messages)[0]
            return Reply(tool("watch_rule_delete", id="r9"))
        if i == 4:
            seen["del9"] = last_results(messages)[0]
            return Reply(tool("report", text="Rule r1 was set and removed."))
        raise AssertionError(i)

    async def go():
        ag, client, hub, close = await _rig(FakeHub(), script, code="4321")
        try:
            await ag.start("t3", "nobody should be in the yard today, if someone is send the dog to photograph them", "c3")
            await until(lambda: not ag.working(), 10)
            assert hub.posts[0]["action"] == "dispatch" and "active_until" not in hub.posts[0]
            assert '"labels": ["person"]' in seen["rule"] and "ONE line" in seen["rule"]
            assert '"id": "r1"' in seen["rules"]
            assert seen["del"] == "rule r1 deleted" and "no rule 'r9'" in seen["del9"]
            assert set(hub.auth) == {"4321"}
            # no motion of any kind
            assert not [m for m in hub.sent if m.get("t") in ("goal", "agent_turn", "agent_nudge", "agent_action")]
        finally:
            await close()
    asyncio.run(go())


def test_no_cameras_no_watch_clear_answers():
    seen = {}

    def script(i, messages, kw):
        if i == 0:
            seen["first"] = messages[0]["content"][0]["text"]
            return Reply(tool("camera_view"), tool("camera_events"), tool("watch_rules"))
        if i == 1:
            seen["res"] = last_results(messages)
            return Reply(tool("report", text="No cameras."))
        raise AssertionError(i)

    async def go():
        ag, client, hub, close = await _rig(FakeHub(cameras=False, watch=False), script)
        try:
            await ag.start("t4", "show me the yard camera", "c4")
            await until(lambda: not ag.working(), 10)
            assert "External cameras: none" in seen["first"]
            v, e, r = seen["res"]
            assert v == "no external cameras on this hub" and e == "no external cameras on this hub"
            assert "Watch is not connected" in r
        finally:
            await close()
    asyncio.run(go())


def test_watch_task_is_marked_and_gets_its_event_snapshot():
    seen = {}

    def script(i, messages, kw):
        seen["content"] = messages[0]["content"]
        return Reply(text("ok"), tool("report", text="Nobody there now."))

    async def go():
        ag, client, hub, close = await _rig(FakeHub(), script)
        try:
            await ag.start("w-e2", "Watch rule 'nobody in the yard': a person by the gate at (3.0, 0.0) "
                           "/cameras/cam-a/events/e2.jpg. Go photograph it and report.", "watch-e2")
            await until(lambda: not ag.working(), 10)
            c = seen["content"]
            assert c[0]["text"].startswith("Task from Watch")
            assert "CAMERA 'side yard'" in c[1]["text"] and c[2]["type"] == "image"
            assert ag.task.source == "watch"
            ext = [f for f in ag.task.frames.values() if f["kind"] == EXT_KIND]
            assert ext and ext[0]["event"] == "e2"
        finally:
            await close()
    asyncio.run(go())


def test_cameras_tool_lists_all_with_meta_and_map_draws_them():
    seen = {}

    def script(i, messages, kw):
        if i == 0:
            return Reply(tool("cameras"))
        if i == 1:
            seen["cams"] = json.loads(last_results(messages)[0])
            return Reply(tool("camera_view", camera_id="cam-b"))
        if i == 2:
            seen["b"] = last_results(messages)[0]
            return Reply(tool("report", text="ok"))
        raise AssertionError(i)

    async def go():
        ag, client, hub, close = await _rig(FakeHub(), script)
        try:
            await ag.start("t6", "which camera sees the gate?", "c6")
            await until(lambda: not ag.working(), 10)
            a, b = seen["cams"]["cameras"]
            assert a["pos"] == {"x": 0.0, "y": 0.0} and a["height_m"] == 2.5 and a["pitch_deg"] == -29
            assert a["zones"][0]["name"] == "gate" and a["zones"][0]["kind"] == "include" and len(a["zones"][0]["polygon"]) == 4 and a["rules_active"] == 1
            assert a["sees"] == {"x": [2.0, 6.0], "y": [-2.0, 2.0]}
            assert b["id"] == "cam-b" and not b["calibrated"] and "pos" not in b and "footprint" not in b
            assert b["w"] == 1920 and b["kind"] == "rtsp"
            assert "CAMERA 'porch'" in seen["b"]  # any camera id works
        finally:
            await close()
    asyncio.run(go())


def test_placed_tolerates_missing_meta_and_no_alignment():
    from go2agent import extcams
    cam = {"id": "x", "calibrated": True, "meta": {"pose_M": {"x": 1, "y": 2, "yaw": 0.0}, "footprint_M": [[1, 2], [3, 2]]}}
    p = extcams.placed(cam, None)  # map not aligned: nothing placed, no crash
    assert "pos" not in p and "footprint" not in p and p["placement"].startswith("map not aligned")
    p = extcams.placed({"id": "y", "meta": "junk"}, {"x": 0, "y": 0, "yaw": 0})
    assert p["id"] == "y" and p["calibrated"] is False
    assert extcams.compass(90) == "N" and extcams.compass(-45) == "SE" and extcams.compass(180) == "W"


def test_map_image_draws_camera_cone_and_footprint():
    from go2agent import extcams, mapimg
    T = {"x": 0, "y": 0, "yaw": 0}
    cam = extcams.placed({"id": "c", "name": "yard", "calibrated": True,
                          "meta": {"pose_M": {"x": 6, "y": 6, "z": 2, "yaw": math.pi}, "hfov_deg": 60,
                                   "footprint_M": [[1, 4], [4, 4], [4, 8], [1, 8]]}}, T)
    png0, m0 = mapimg.render({"x": 0, "y": 0, "yaw": 0})
    png1, m1 = mapimg.render({"x": 0, "y": 0, "yaw": 0}, cameras=[cam])
    assert m1["x1"] >= 6 and m1["y1"] >= 8  # extent includes the camera and its footprint
    im = Image.open(io.BytesIO(png1)).convert("RGB")
    ppm, M = m1["px_per_m"], mapimg.MARGIN
    px = lambda x, y: (round(M + (x - m1["x0"]) * ppm), round(M + (m1["y1"] - y) * ppm))
    r, g, b = im.getpixel(px(2.5, 6.0))  # inside the footprint: cyan tint over grey
    assert b > r + 15, (r, g, b)
    r, g, b = im.getpixel(px(6, 6))  # camera icon
    assert (r, g, b) == (0, 130, 160)


def test_role_field_decides_the_task_source():
    def script(i, messages, kw):
        return Reply(tool("report", text="ok"))

    async def go():
        ag, client, hub, close = await _rig(FakeHub(), script)
        try:
            await ag._on_msg({"t": "agent_task", "id": "x1", "chat": "c7", "text": "Watch rule 'x': go", "role": "pilot"})
            await until(lambda: not ag.working(), 10)
            assert ag.task.source == "person"  # a person typing "Watch rule" is still a person
            await ag._on_msg({"t": "agent_task", "id": "x2", "chat": "c8", "text": "look at the gate", "role": "watch"})
            await until(lambda: not ag.working(), 10)
            assert ag.task.source == "watch"
            await ag._on_msg({"t": "agent_task", "id": "w-e9", "chat": "watch-e9", "text": "Watch camera saw x"})
            await until(lambda: not ag.working(), 10)
            assert ag.task.source == "watch"  # no role (older hub): by id / chat / text
        finally:
            await close()
    asyncio.run(go())
