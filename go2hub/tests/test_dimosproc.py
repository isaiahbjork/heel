"""DimOS lifecycle (PROTOCOL.md "DimOS lifecycle"): the hub's supervised planner process, the dimos_mode message rules,
and GET /map/cloud for the phone's 3D view. Fake planner commands (no DimOS), replay fake dog."""
import asyncio
import base64
import os
import sys

import aiohttp
import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from go2hub import fakecap
from go2hub.dimosproc import DimosProc
from go2hub.link import ReplayLink
from go2hub.server import Hub
from go2hub.sitemap import SiteMap

from .test_planner import _connect

SLEEPER = [sys.executable, "-c", "import os,sys,time; print('mode', sys.argv[1:], 'code', os.environ.get('GO2DIMOS_CODE'),"
                                 " flush=True); time.sleep(60)"]


def _proc(tmp_path, cmd, **kw):
    return DimosProc(9999, log_path=tmp_path / "dimos.log", pid_path=tmp_path / "dimos.pid", cmd=cmd, **kw)


async def _until(cond, s=5.0):
    end = asyncio.get_running_loop().time() + s
    while not cond():
        if asyncio.get_running_loop().time() > end:
            raise AssertionError("timed out")
        await asyncio.sleep(0.05)


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_starts_logs_pid_and_kills_on_close(tmp_path):
    async def go():
        p = _proc(tmp_path, lambda mode: SLEEPER + [mode], code="123456")
        p.start()
        await _until(lambda: p.state == "running")
        pid = p.proc.pid
        assert (tmp_path / "dimos.pid").read_text().strip() == str(pid)
        await _until(lambda: "code 123456" in (tmp_path / "dimos.log").read_text())
        log = (tmp_path / "dimos.log").read_text()
        assert "mode ['drive']" in log  # with a code the process is always drive-capable; the gate is p.mode
        assert p.mode == "dry" and p.info()["proc_mode"] == "drive"
        assert "123456" not in log.split("go2hub starts DimOS")[1].split("\n")[0]  # code not on the command line
        await p.close()
        assert not _alive(pid)
        assert not (tmp_path / "dimos.pid").exists()
        assert p.info()["state"] in ("stopped", "running")  # task cancelled mid-loop; process is gone
    asyncio.run(go())


def test_restarts_after_crash_with_backoff(tmp_path):
    async def go():
        p = _proc(tmp_path, [sys.executable, "-c", "import sys; sys.exit(3)"], backoff=(0.1, 0.2), stable_s=100)
        p.start()
        await _until(lambda: p.restarts >= 3)
        i = p.info()
        assert i["last_exit"] == 3 and "code 3" in i["last_error"]
        await p.close()
    asyncio.run(go())


def test_plan_drive_is_a_gate_no_restart_and_drive_needs_code(tmp_path):
    async def go():
        nocode = _proc(tmp_path, SLEEPER, mode="drive")
        assert nocode.mode == "dry" and "pairing code" in nocode.last_error
        assert (await nocode.set_mode("drive")) == (False, "the hub has no pairing code: start it with --allow-motion")
        p = _proc(tmp_path, lambda mode: SLEEPER + [mode], code="654321")
        p.start()
        await _until(lambda: p.state == "running")
        first = p.proc.pid
        assert await p.set_mode("drive") == (True, None)  # instant: the same process keeps running
        await asyncio.sleep(0.3)
        assert p.mode == "drive" and p.state == "running" and p.proc.pid == first and _alive(first)
        assert await p.set_mode("dry") == (True, None)
        await asyncio.sleep(0.3)
        assert p.mode == "dry" and p.proc.pid == first
        assert p.restarts == 0
        second = p.proc.pid
        assert await p.set_mode("off") == (True, None)
        await _until(lambda: p.state == "stopped")
        assert not _alive(second) and p.proc is None
        assert await p.set_mode("dry") == (True, None)
        await _until(lambda: p.state == "running")
        await p.close()
    asyncio.run(go())


@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    return str(fakecap.write(tmp_path_factory.mktemp("cap") / "fake.cap", seconds=4))


async def _hub(cap, tmp_path, code="246810"):
    hub = Hub(mode="replay", brake=False, pair_code=code)
    hub.link = ReplayLink(cap, hub)
    hub.dimos_proc = _proc(tmp_path, lambda mode: SLEEPER + [mode], code=code)
    srv = TestServer(hub.app())
    await srv.start_server()
    hub.start_loops()
    hub.dimos_proc.start()
    task = asyncio.create_task(hub.link.run_forever())
    return hub, srv, task


def test_dimos_mode_rules_over_ws(cap, tmp_path):
    async def go():
        hub, srv, task = await _hub(cap, tmp_path)
        async with aiohttp.ClientSession() as http:
            viewer = await _connect(http, srv, "mac", "viewer")
            pilot = await _connect(http, srv, "phone", "pilot", code="246810")
            other = await _connect(http, srv, "ipad", "pilot", code="246810")
            await _until(lambda: hub.dimos_proc.state == "running")
            await _until(lambda: pilot.last_state() and pilot.last_state()["dimos_proc"]["state"] == "running")
            assert pilot.last_state()["dimos_proc"]["mode"] == "dry"
            await viewer.send(t="dimos_mode", mode="off")
            pid = hub.dimos_proc.proc.pid
            await _until(lambda: viewer.of("dimos_mode_result"))
            assert viewer.of("dimos_mode_result")[-1]["ok"] is False
            await pilot.send(t="dimos_mode", mode="drive")  # no confirm
            await _until(lambda: len(pilot.of("dimos_mode_result")) == 1)
            assert pilot.of("dimos_mode_result")[-1]["reason"] == "drive needs confirm"
            await pilot.send(t="dimos_mode", mode="drive", confirm=True)
            await _until(lambda: len(pilot.of("dimos_mode_result")) == 2)
            assert pilot.of("dimos_mode_result")[-1]["ok"] is True  # no control needed: the drive goes with a goal
            assert hub.safety.controller is None
            await _until(lambda: pilot.last_state()["dimos_proc"]["mode"] == "drive"
                         and pilot.last_state()["dimos_proc"]["state"] == "running")
            await other.send(t="dimos_mode", mode="dry")  # back to plan only: any paired pilot
            await _until(lambda: other.of("dimos_mode_result"))
            assert other.of("dimos_mode_result")[-1]["ok"] is True
            assert hub.dimos_proc.mode == "dry"
            assert hub.dimos_proc.proc.pid == pid and hub.dimos_proc.restarts == 0  # never restarted
            async with http.get(srv.make_url("/dimos")) as r:
                assert (await r.json())["mode"] == "dry"
            async with http.get(srv.make_url("/health")) as r:
                assert (await r.json())["dimos_proc"]["mode"] == "dry"
            for c in (viewer, pilot, other):
                await c.ws.close()
        task.cancel()
        await hub.dimos_proc.close()
        await hub.stop_loops()
        await srv.close()
    asyncio.run(go())


def test_map_cloud_layers_and_thinning(cap, tmp_path):
    m = SiteMap()
    rng = np.random.default_rng(1)
    base = rng.uniform([-5, -5, 0], [5, 5, 1.5], (20000, 3))
    m.add_base(base)
    m.add_live(np.array([[0.02, 0.02, 0.3], [0.02, 0.02, 0.6], [1.02, 0.02, 0.3]]))
    pts, lay, res = m.cloud(200000)
    assert res == 0.05 and len(pts) == len(lay)
    assert (lay == 2).sum() == 3  # live columns replace base in those columns
    pts2, lay2, res2 = m.cloud(3000)
    assert len(pts2) <= 3000 and res2 > 0.05 and (lay2 == 2).sum() >= 1  # live kept first

    async def go():
        hub, srv, task = await _hub(cap, tmp_path)
        with hub.map_lock:
            hub.map.add_base(base)
        async with aiohttp.ClientSession() as http:
            await asyncio.sleep(0.5)
            async with http.get(srv.make_url("/map/cloud?max=5000")) as r:
                j = await r.json()
        assert j["count"] <= 5000 and j["localized"] is True and j["T_M_odom"]["yaw"] == 0
        xyz = np.frombuffer(base64.b64decode(j["data"]), "<f2").reshape(-1, 3)
        layer = np.frombuffer(base64.b64decode(j["layer"]), np.uint8)
        assert len(xyz) == len(layer) == j["count"]
        assert abs(xyz[:, 0]).max() <= 5.1
        assert j["layers"]["base"] + j["layers"]["past"] + j["layers"]["live"] == j["count"]
        task.cancel()
        await hub.dimos_proc.close()
        await hub.stop_loops()
        await srv.close()
    asyncio.run(go())


def test_map_cloud_cache_saved_preview_and_web_no_cache(cap, tmp_path, monkeypatch):
    """Cockpit map (go2cockpitmap): answers cached per map version, ?saved= previews a map from disk without loading
    it, bad names refused, /web assets revalidated every load."""
    import go2hub.sitemap as sm
    monkeypatch.setattr(sm, "MAPS_DIR", tmp_path / "maps")
    rng = np.random.default_rng(2)
    saved = SiteMap()
    saved.add_base(rng.uniform([-3, -3, 0], [3, 3, 1], (5000, 3)))
    saved.save("Yard", None)

    async def go():
        hub, srv, task = await _hub(cap, tmp_path)
        calls = []
        orig = SiteMap.cloud
        monkeypatch.setattr(SiteMap, "cloud", lambda self, n=80000: calls.append(n) or orig(self, n))
        async with aiohttp.ClientSession() as http:
            async with http.get(srv.make_url("/map/cloud?max=5000")) as r:
                a = await r.read()
            async with http.get(srv.make_url("/map/cloud?max=5000")) as r:
                b = await r.read()
            assert a == b and len(calls) == 1  # second answer from the cache
            with hub.map_lock:
                hub.map.add_base(rng.uniform([-5, -5, 0], [5, 5, 1], (2000, 3)))  # version bump -> rebuilt
            async with http.get(srv.make_url("/map/cloud?max=5000")) as r:
                await r.read()
            assert len(calls) == 2
            name_before = hub.map.name
            async with http.get(srv.make_url("/map/cloud?saved=Yard&max=200000")) as r:
                j = await r.json()
            assert j["saved_preview"] is True and j["name"] == "Yard" and j["T_M_odom"] is None
            assert j["count"] == j["layers"]["base"] > 1000 and j["ground_z"] is None
            assert hub.map.name == name_before  # nothing loaded on the hub
            async with http.get(srv.make_url("/map/cloud?saved=..%2Fx")) as r:
                assert r.status == 400
            async with http.get(srv.make_url("/map/cloud?saved=Nope")) as r:
                assert r.status == 404
            async with http.get(srv.make_url("/web/lidar.js")) as r:
                assert r.status == 200 and r.headers.get("Cache-Control") == "no-cache"
            async with http.get(srv.make_url("/")) as r:
                assert r.headers.get("Cache-Control") == "no-store"
        task.cancel()
        await hub.dimos_proc.close()
        await hub.stop_loops()
        await srv.close()
    asyncio.run(go())


def test_blocked_while_another_dimos_runs(tmp_path):
    async def go():
        seen = [[(4242, "python -m go2dimos.run --hub http://127.0.0.1:8766")]]
        p = _proc(tmp_path, SLEEPER, others=lambda own: seen[0])
        p.start()
        await _until(lambda: p.state == "blocked")
        assert "pid 4242" in p.info()["last_error"] and p.proc is None
        seen[0] = []
        await p.set_mode("dry")  # wakes the loop (as an app tap would); the other one is gone now
        await _until(lambda: p.state == "running")
        await p.close()
    asyncio.run(go())
