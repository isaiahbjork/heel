"""Camera memory (go2hub/memory.py, go2hub/coverage.py; PROTOCOL.md "Memory + agent", lane go2mem).

Unit: coverage geometry, query ranking, store cap. Replay: the real dog recording view-20261210-171537.cap (pose +
LiDAR, no camera in it) with synthetic camera frames injected, real CLIP model: frames stored, coverage grows, a query
finds the orange-ball frames, event-loop lag stays under 100 ms while embedding. Sim: tag/untag/query over the WS and
places persisted with map save/load."""
import asyncio
import io
from PIL import Image
import json
import math
import os
import time
from pathlib import Path

import aiohttp
import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from go2hub import sitemap
from go2hub.coverage import Coverage, occupied_cells
from go2hub.memory import Embedder, Memory, Store, place_score, rank

CAP_NAME = "view-20261210-171537.cap"
CAPS = [Path(__file__).resolve().parents[1] / "captures" / CAP_NAME]  # a local real-dog recording (not in the repo)
CLIP = os.environ.get("GO2HUB_CLIP", "MobileCLIP2-S2:dfndr2b")


def _have_clip():
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.fixture(scope="module")
def embedder():
    if not _have_clip():
        pytest.skip("open_clip/torch not installed in this venv")
    e = Embedder(CLIP)
    if not e.load():
        pytest.skip(f"CLIP weights not available: {e.error}")
    return e


def _img(color=(128, 128, 128), ball=None, seed=0):
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    a = np.clip(np.array(color)[None, None, :] + rng.normal(0, 12, (360, 640, 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    if ball:
        d = ImageDraw.Draw(im)
        d.ellipse((260, 140, 380, 260), fill=ball)
    return im


def _jpeg(im):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return b.getvalue()


# coverage geometry -----------------------------------------------------------------------------------------
def _seen(c: Coverage, x, y) -> bool:
    i, j = math.floor(x / c.res) - c.i0, math.floor(y / c.res) - c.j0
    return 0 <= j < c.seen.shape[0] and 0 <= i < c.seen.shape[1] and bool(c.seen[j, i])


def test_coverage_frustum_open_floor():
    c = Coverage()
    new = c.update(0.0, 0.0, 0.0, np.zeros((0, 2), np.int64))
    assert new > 0 and c.seen_cells() == new
    cam = 0.30  # camera ahead of the body centre
    assert _seen(c, cam + 2.0, 0.0) and _seen(c, cam + 3.9, 0.0)
    assert not _seen(c, cam + 4.3, 0.0)  # beyond 4 m
    assert not _seen(c, -1.0, 0.0)  # behind
    assert not _seen(c, cam + 0.1, 0.0)  # closer than 0.3 m
    a = math.radians(30)
    assert _seen(c, cam + 2 * math.cos(a), 2 * math.sin(a))  # inside the 70 deg HFOV
    a = math.radians(45)
    assert not _seen(c, cam + 2 * math.cos(a), 2 * math.sin(a))  # outside
    # area ~ (70/360) * pi * (4^2 - 0.3^2) = 9.7 m^2 = ~970 cells of 10 cm
    assert 850 < c.seen_cells() < 1100
    # rotated: facing +y now sees +y
    c2 = Coverage()
    c2.update(0.0, 0.0, math.pi / 2, np.zeros((0, 2), np.int64))
    assert _seen(c2, 0.0, 2.5) and not _seen(c2, 2.5, 0.0)


def test_coverage_wall_occludes():
    # a wall 2 m ahead (x = 2.3 .. 2.4 in front of the camera), 0.5 m high, y -3..3
    ys = np.arange(-3, 3, 0.05)
    wall = np.array([[2.35, y, z] for y in ys for z in (0.0, 0.3, 0.5)])
    occ = occupied_cells(wall, ground_z=0.0)
    assert len(occ) > 0
    c = Coverage()
    c.update(0.0, 0.0, 0.0, occ)
    assert _seen(c, 1.5, 0.0)
    assert _seen(c, 2.35, 0.0)  # the wall face itself
    assert not _seen(c, 3.0, 0.0) and not _seen(c, 3.8, 0.0)  # behind the wall
    # floor-only points (z ~ ground) never block
    floor = np.array([[x, y, 0.02] for x in np.arange(0, 4, 0.1) for y in np.arange(-1, 1, 0.1)])
    assert len(occupied_cells(floor, ground_z=0.0)) == 0


def test_coverage_grows_and_pct():
    c = Coverage()
    known = np.array([[i, j] for i in range(-40, 41) for j in range(-40, 41)])  # 8 x 8 m of map
    c.update(0.0, 0.0, 0.0, np.zeros((0, 2), np.int64))
    p1 = c.pct(known)
    c.update(0.0, 0.0, math.pi, np.zeros((0, 2), np.int64))
    p2 = c.pct(known)
    c.update(10.0, 10.0, 0.0, np.zeros((0, 2), np.int64))  # far away: the grid grows, old cells stay
    assert 0 < p1 < p2 < 100
    assert _seen(c, 2.0, 0.0) and _seen(c, -2.0, 0.0) and _seen(c, 12.0, 10.0)
    msg = c.as_msg()
    assert msg["w"] * msg["h"] == len(__import__("base64").b64decode(msg["b64"]))
    assert c.pct(None) is None


# ranking ----------------------------------------------------------------------------------------------
def test_place_score():
    assert place_score("front door", "go to the front door") == 1.0
    assert 0 < place_score("front door", "the door") < 1.0
    assert place_score("front door", "orange ball in the backyard") == 0.0
    assert place_score("fence", "the ball is near the fence") == 1.0


def test_rank_places_first_then_cosine():
    places = [{"name": "front door"}, {"name": "back fence"}]
    emb = np.eye(4, dtype=np.float16)[[0, 1, 2, 3]]
    q = np.array([0.1, 0.9, 0.3, 0.0], np.float32)
    q /= np.linalg.norm(q)
    hits = rank("ball near the back fence", places, [10, 11, 12, 13], emb, q, 4)
    assert hits[0][0] == "place" and hits[0][1]["name"] == "back fence" and hits[0][2] > 1.0
    assert [h[1] for h in hits[1:]] == [1, 2, 0]  # cosine order
    assert len(rank("x", places, [10, 11, 12, 13], emb, q, 2)) == 2
    # no embedder: places only
    assert [h[0] for h in rank("front door", places, [10], None, None, 8)] == ["place"]
    # skipped rows (agent map images) are never hits
    sk = np.array([False, True, False, False])
    assert [h[1] for h in rank("x", [], [10, 11, 12, 13], emb, q, 8, sk)] == [2, 0, 3]


# store cap --------------------------------------------------------------------------------------------
def test_store_cap_drops_oldest_keeps_place_frames(tmp_path):
    st = Store(tmp_path, "session", cap=5).open(wipe=True)
    jpg = _jpeg(_img())
    for i in range(3):
        st.add({"t": i}, jpg, np.eye(8, dtype=np.float32)[i])
    st.places = [{"name": "door", "frame": st.recs[0]["id"]}]  # frame 1 is a place thumbnail
    for i in range(3, 9):
        st.add({"t": i}, jpg, np.eye(8, dtype=np.float32)[i % 8])
    assert len(st.recs) == 5 and len(st.emb) == 5
    ids = [r["id"] for r in st.recs]
    assert ids[0] == 1 and ids[1:] == [6, 7, 8, 9]  # oldest unpinned dropped, the place thumbnail kept
    files = sorted(int(p.stem) for p in st.frames_dir.glob("*.jpg"))
    assert files == sorted(ids)
    # embeddings stay aligned with their frames
    assert np.argmax(st.emb[1].astype(np.float32)) == 5 and np.argmax(st.emb[4].astype(np.float32)) == 0
    st.flush()
    st2 = Store(tmp_path, "session", cap=5).open()
    assert [r["id"] for r in st2.recs] == ids and st2.emb.shape == (5, 8) and st2.next_id == 10


def test_store_without_embedder_then_with(tmp_path):
    st = Store(tmp_path, "m", cap=10).open(wipe=True)
    jpg = _jpeg(_img())
    st.add({"t": 0}, jpg, None)
    assert st.emb is None
    st.add({"t": 1}, jpg, np.ones(4, np.float32) / 2)
    st.add({"t": 2}, jpg, None)
    assert st.emb.shape == (3, 4) and not st.emb[0].any() and st.emb[1].any() and not st.emb[2].any()


# real CLIP ----------------------------------------------------------------------------------------------
def test_clip_ranks_orange_ball(embedder, tmp_path):
    imgs = {"grey": _img((128, 128, 128)), "grass": _img((60, 130, 50), seed=1),
            "ball": _img((60, 130, 50), ball=(255, 120, 0), seed=2), "blue": _img((40, 60, 160), seed=3)}
    names = list(imgs)
    emb = np.stack([embedder.image(imgs[n]) for n in names])
    q = embedder.text("an orange ball")
    hits = rank("an orange ball", [], list(range(len(names))), emb, q, 4)
    assert names[hits[0][1]] == "ball", [(names[h[1]], round(h[2], 3)) for h in hits]


# hub: replay of the real recording + injected camera ----------------------------------------------------
async def _lag_probe(stop, out):
    while not stop.is_set():
        t = time.perf_counter()
        await asyncio.sleep(0.01)
        out.append(time.perf_counter() - t - 0.01)


def test_replay_frames_coverage_query(embedder, tmp_path):
    cap = next((p for p in CAPS if p.exists()), None)
    if cap is None:
        pytest.skip(f"{CAP_NAME} not on this machine")
    from go2hub.link import ReplayLink
    from go2hub.server import Hub

    ball = _jpeg(_img((90, 110, 80), ball=(255, 120, 0), seed=7))
    plain = [_jpeg(_img((110 + 10 * (i % 3), 110, 100), seed=10 + i)) for i in range(6)]

    async def go():
        hub = Hub(mode="replay", brake=True)
        hub.memory = Memory(hub, root=tmp_path / "mem")
        hub.memory.embedder = embedder
        link = ReplayLink(str(cap), hub, loop=False)
        hub.link = link
        srv = TestServer(hub.app())
        await srv.start_server()
        hub.start_loops()
        task = asyncio.create_task(link.run_forever())
        stop, lags, cov = asyncio.Event(), [], []
        probe = asyncio.create_task(_lag_probe(stop, lags))
        try:
            t0 = time.monotonic()
            i = 0
            while time.monotonic() - t0 < 24.0 and not task.done():
                el = time.monotonic() - t0
                hub.on_video(time.time(), ball if 12.0 < el < 15.0 else plain[i % len(plain)])  # camera ~10 fps
                i += 1
                if i % 20 == 0:
                    cov.append(hub.memory.coverage_pct)
                await asyncio.sleep(0.1)
            while hub.memory.pending:
                await asyncio.sleep(0.1)
            stop.set()
            await probe
            s = hub.memory.summary()
            async with aiohttp.ClientSession() as http:
                ws = await http.ws_connect(srv.make_url("/ws"))
                await ws.send_str(json.dumps({"t": "memory_query", "text": "an orange ball", "k": 5, "id": "q1"}))
                res = None
                end = time.monotonic() + 10
                while res is None and time.monotonic() < end:
                    m = await ws.receive(timeout=5)
                    if m.type == aiohttp.WSMsgType.TEXT:
                        d = json.loads(m.data)
                        if d.get("t") == "memory_result":
                            res = d
                r = await http.get(srv.make_url("/memory/coverage"))
                covmsg = await r.json()
                fr = await http.get(srv.make_url(f"/memory/frame/{res['hits'][0]['frame']}.jpg"))
                body = await fr.read()
                lat = await http.get(srv.make_url("/camera/latest.jpg?w=320"))
                lbody = await lat.read()
                await ws.close()
            return s, cov, res, covmsg, fr.status, body, lat.status, lbody, lags, hub.memory
        finally:
            stop.set()
            task.cancel()
            await hub.stop_loops()
            await srv.close()

    s, cov, res, covmsg, st, body, lst, lbody, lags, mem = asyncio.run(go())
    print("memory", s, "coverage", cov, "hits", res["hits"][:3], "max lag ms", round(1000 * max(lags), 1))
    assert s["frames"] >= 10 and s["embedder"] == "ready"
    covs = [c for c in cov if c is not None]
    assert covs and covs[-1] > covs[0] > 0  # coverage grows while the dog moves
    assert covmsg["w"] > 0 and covmsg["frame"] == "M"
    assert res["hits"] and res["reason"] is None and all(h["x"] is not None for h in res["hits"])
    from PIL import Image

    top = Image.open(io.BytesIO(body)).convert("RGB").resize((64, 36))
    a = np.asarray(top, dtype=np.float32)
    assert st == 200
    centre = a[12:24, 26:38]
    assert centre[..., 0].mean() > 180 and centre[..., 2].mean() < 90, "top hit is not an orange-ball frame"
    assert lst == 200 and Image.open(io.BytesIO(lbody)).width == 320
    assert max(lags) < 0.100, f"event loop lag {max(lags) * 1000:.0f} ms while embedding"


# hub: sim dog, places over the WS, persisted with the map -----------------------------------------------
def test_sim_tag_query_save_load(tmp_path, monkeypatch):
    from go2hub.server import Hub
    from go2hub.simlink import SimLink

    monkeypatch.setattr(sitemap, "MAPS_DIR", tmp_path / "maps")

    async def recv(ws, t, timeout=8.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            m = await ws.receive(timeout=end - time.monotonic())
            if m.type == aiohttp.WSMsgType.TEXT:
                d = json.loads(m.data)
                if d.get("t") == t:
                    return d
        raise AssertionError(f"no {t}")

    async def go():
        hub = Hub(mode="sim", brake=True)
        hub.memory = Memory(hub, root=tmp_path / "mem")  # GO2HUB_EMBED=off in tests: no image search here
        hub.link = SimLink({"start": [0.0, 0.0, 0.0], "boxes": [{"x": 3.0, "y": 0.0, "w": 0.4, "h": 2.0}]}, hub)
        srv = TestServer(hub.app())
        await srv.start_server()
        hub.start_loops()
        task = asyncio.create_task(hub.link.run_forever())
        out = {}
        try:
            async with aiohttp.ClientSession() as http:
                ws = await http.ws_connect(srv.make_url("/ws"))
                await ws.send_str(json.dumps({"t": "hello", "name": "t", "role": "pilot"}))
                await asyncio.sleep(0.5)
                await ws.send_str(json.dumps({"t": "take_control"}))
                t0 = time.monotonic()
                while time.monotonic() - t0 < 4.0:  # turn in place: frames every >15 deg, coverage all round
                    await ws.send_str(json.dumps({"t": "move", "vx": 0.0, "vy": 0.0, "wz": 0.8}))
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.6)
                out["mid"] = dict(hub.memory.summary())
                await ws.send_str(json.dumps({"t": "tag_place", "name": "front door"}))
                out["tag"] = await recv(ws, "place_result")
                await ws.send_str(json.dumps({"t": "tag_place", "name": "shed"}))
                await recv(ws, "place_result")
                await ws.send_str(json.dumps({"t": "memory_query", "text": "go to the front door", "id": "q"}))
                out["q"] = await recv(ws, "memory_result")
                out["places"] = await (await http.get(srv.make_url("/memory/places"))).json()
                await ws.send_str(json.dumps({"t": "untag_place", "name": "shed"}))
                out["untag"] = await recv(ws, "place_result")
                await ws.send_str(json.dumps({"t": "map_save", "name": "yard"}))
                out["save"] = await recv(ws, "map_result")
                while hub.memory.pending:
                    await asyncio.sleep(0.05)
                await ws.send_str(json.dumps({"t": "map_new"}))
                await recv(ws, "map_result")
                while hub.memory.pending:
                    await asyncio.sleep(0.05)
                out["after_new"] = await (await http.get(srv.make_url("/memory/places"))).json()
                await ws.send_str(json.dumps({"t": "map_load", "name": "yard"}))
                out["load"] = await recv(ws, "map_result")
                while hub.memory.pending:
                    await asyncio.sleep(0.05)
                out["after_load"] = await (await http.get(srv.make_url("/memory/places"))).json()
                out["state"] = (await recv(ws, "state"))["memory"]
                fid = await hub.memory.add_frame(hub.link._jpg, {"x": 1.0, "y": 2.0, "yaw": 0.5}, source="agent")
                r = await http.get(srv.make_url(f"/memory/frame/{fid}.jpg"))
                full = await r.read()
                small = await (await http.get(srv.make_url(f"/memory/frame/{fid}.jpg?w=100"))).read()
                out["sizes"] = (full == hub.link._jpg, Image.open(io.BytesIO(small)).width)
                out["agent_frame"] = (fid, r.status, hub.memory.store.by_id(fid))
                out["bad_frame"] = await hub.memory.add_frame(b"not a jpeg")
                cov0 = hub.memory.store.cov.as_msg()["b64"]
                mid = await hub.memory.add_frame(hub.link._jpg, {"x": 1.0, "y": 2.0, "yaw": 0.5}, source="agent",
                                                 kind="map")
                r = await http.get(srv.make_url(f"/memory/frame/{mid}.jpg"))
                out["map_frame"] = (mid, r.status, hub.memory.store.by_id(mid),
                                    hub.memory.store.cov.as_msg()["b64"] == cov0)
                await ws.close()
        finally:
            task.cancel()
            await hub.stop_loops()
            await srv.close()
        return out

    o = asyncio.run(go())
    print(json.dumps({k: o[k] for k in ("mid", "state")}))
    assert o["mid"]["frames"] >= 6 and o["mid"]["coverage_pct"] and o["mid"]["coverage_pct"] > 0
    assert o["tag"]["ok"] and o["tag"]["place"]["frame"] is not None
    h = o["q"]["hits"]
    assert h and h[0]["place"] == "front door" and h[0]["x"] is not None
    assert {p["name"] for p in o["places"]} == {"front door", "shed"}
    assert o["untag"]["ok"] and o["save"]["ok"]
    assert (tmp_path / "maps" / "yard.places.json").exists() and (tmp_path / "mem" / "yard" / "index.json").exists()
    assert o["after_new"] == []
    assert o["load"]["ok"] and [p["name"] for p in o["after_load"]] == ["front door"]
    # same hub run: odom still valid even before the loaded map relocalizes; the M pose was written at save
    p = o["after_load"][0]
    assert p["x"] is not None and p["mx"] is not None and p["pose_frame"] == "odom"
    # a later hub run (other session) before relocalizing: M pose, flagged
    from go2hub.memory import Memory as _M
    fake = type("H", (), {"map": type("Mp", (), {"m_from_odom": None})()})()
    mem = _M.__new__(_M)
    mem.hub, mem.session = fake, "other"
    assert mem._xy({"sess": "x", "x": 1, "y": 2, "yaw": 0, "mx": 5.0, "my": 6.0, "myaw": 0.1}) == \
        {"x": 5.0, "y": 6.0, "yaw": 0.1, "pose_frame": "M"}
    assert o["state"]["frames"] >= 6 and o["state"]["places"] == 1 and o["state"]["store"] == "yard"
    fid, status, rec = o["agent_frame"]
    assert isinstance(fid, int) and status == 200 and rec["src"] == "agent" and rec["x"] == 1.0
    assert o["bad_frame"] is None
    assert o["sizes"] == (True, 100)  # stored as sent (no re-encode at <= 1280 px), ?w= downscales
    mid, status, rec, cov_same = o["map_frame"]  # an agent map image: stored + served, no coverage update
    assert isinstance(mid, int) and status == 200 and rec["kind"] == "map" and cov_same


def test_rider_and_watch_frames_into_memory(tmp_path):
    """Rider back/front frames (dog pose, front yaw + pi, src) and a calibrated Watch event (camera pose, ground,
    label) land in the store, and hits say which camera saw them."""
    import cv2

    from go2hub.server import Hub

    async def go():
        hub = Hub(mode="sim", brake=False)
        hub.memory = mem = Memory(hub, root=tmp_path / "mem")
        hub.current_pose = lambda: ({"x": 1.0, "y": 2.0, "z": 0.0, "yaw": 0.5}, True)
        hub.link_ok = lambda: True
        jpg = cv2.imencode(".jpg", np.full((1080, 1920, 3), 90, np.uint8))[1].tobytes()
        mem.on_video(jpg, src="rider-back", mount={"facing": "forward"})
        mem.on_video(jpg, src="rider-front", yaw_off=math.pi, mount={"facing": "backward"})
        mem.on_video(jpg)  # the dog camera keeps its own sampling
        cam = {"id": "watch-yard", "name": "side yard", "calibrated": True,
               "meta": {"pose_M": {"x": 5.0, "y": -1.0, "yaw": 1.0}}}
        ev = {"id": "e1", "ts": time.time(), "label": "cat", "description": "a grey cat by the gate",
              "ground": {"x": 6.0, "y": 0.5, "frame": "M"}}
        fid = await mem.add_fixed(jpg, cam, ev)
        while mem.pending:
            await asyncio.sleep(0.02)
        recs = {r.get("src", "dog"): r for r in mem.store.recs}
        assert set(recs) == {"dog", "rider-back", "rider-front", "watch:watch-yard"}
        assert recs["rider-back"]["yaw"] == 0.5 and recs["rider-back"]["x"] == 1.0
        assert abs(math.remainder(recs["rider-front"]["yaw"] - (0.5 + math.pi), 2 * math.pi)) < 1e-3
        assert recs["rider-front"]["mount"] == {"facing": "backward"}
        w = recs["watch:watch-yard"]
        assert w["fixed"] and w["mx"] == 5.0 and w["label"] == "cat" and fid == w["id"]
        idx = [r["id"] for r in mem.store.recs].index(fid)
        h = mem._hit("frame", idx, 0.5)
        assert h["src"] == "watch:watch-yard" and h["camera"] == "side yard" and h["fixed"] is True
        assert h["desc"] == "a grey cat by the gate" and h["ground"]["x"] == 6.0
        h2 = mem._hit("frame", [r.get("src") for r in mem.store.recs].index("rider-front"), 0.4)
        assert h2["src"] == "rider-front"
    asyncio.run(go())
