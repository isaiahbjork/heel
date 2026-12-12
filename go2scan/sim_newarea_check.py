"""New-area flow check (go2polish): scan an area the dog has never seen with the phone only, tap a
spot there, send the dog. Sim hub + fake planner, no DimOS, no Simulator, no real dog.

  (from the repo root)
  GO2HUB_CODE_FILE=go2hub/captures/sim_code GO2HUB_DIMOS_CMD=".venv-cam/bin/python -m go2dimos.fake_planner \\
      --hub ws://127.0.0.1:{port}/ws {drive} --need-map --arrive-s 3" \\
      .venv-cam/bin/python -m go2hub --sim go2scan/sim/lot_shed.json --port 8795 --no-bonjour --require-code
  .venv-cam/bin/python go2scan/sim_newarea_check.py --hub http://127.0.0.1:8795 --code-file go2hub/captures/sim_code

Run it once per fresh sim hub (the fake planner keeps the cells of earlier runs, as DimOS keeps its map).
The fake planner's --need-map fails a goal outside every GO2LIDR1 frame it got (DimOS's A* returns no path for a goal
outside its costmap), so "planned" here means the hub fed the phone-only area to the planner.
Steps: (1) phone scans a patch 14 m out (the dog's LiDAR window is 6.4 m) before the dog is placed: not in the map,
state.phone says not aligned, a goal there fails. (2) tag sighting places the dog: the scan lands in /map/cloud
(timed). (3) more scan while aligned streams in (timed). (4) Drive + goal there: planned, control -> DimOS, then
arrived -> control none. Prints PASS/FAIL per step; exit code 1 on any FAIL.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import sys
import time

import aiohttp
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sim_space_setup import odom_to_ar  # noqa: E402  (ScanController.fakeTruth AR frame)


def patch(cx: float, cy: float, half: float = 1.5) -> np.ndarray:
    g = np.mgrid[cx - half:cx + half:0.05, cy - half:cy + half:0.05].reshape(2, -1).T
    floor = np.c_[g, np.zeros(len(g))]
    xx, yy = np.mgrid[cx + 0.6:cx + 1.0:0.05, cy - 0.2:cy + 0.2:0.05]
    box = [np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, z)] for z in np.arange(0.05, 0.6, 0.05)]
    return np.concatenate([floor, *box])


class Client:
    def __init__(self, ws):
        self.ws, self.msgs = ws, []
        self.task = asyncio.create_task(self._rx())

    async def _rx(self):
        async for m in self.ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                self.msgs.append(json.loads(m.data))

    async def send(self, **kw):
        await self.ws.send_str(json.dumps(kw))

    def of(self, t):
        return [m for m in self.msgs if m.get("t") == t]

    def state(self):
        s = self.of("state")
        return s[-1] if s else {}


async def scan(c: Client, pts_odom: np.ndarray, seq0: int) -> int:
    ar = odom_to_ar(pts_odom).astype("<f4")
    for i in range(0, len(ar), 3000):
        part = ar[i:i + 3000]
        await c.send(t="phone_scan", seq=seq0 + i // 3000, n=len(part), enc="f32-b64",
                     data=base64.b64encode(part.tobytes()).decode())
        await asyncio.sleep(0.05)
    return seq0 + len(ar) // 3000 + 1


async def cloud_has(http, hub: str, cx: float, cy: float) -> int:
    """Phone-scan (base layer) points of /map/cloud within 1.5 m of (cx, cy)."""
    async with http.get(hub + "/map/cloud?max=80000") as r:
        j = await r.json()
    if not j.get("count"):
        return 0
    xyz = np.frombuffer(base64.b64decode(j["data"]), dtype="<f2").reshape(-1, 3).astype(np.float32)
    lay = np.frombuffer(base64.b64decode(j["layer"]), dtype=np.uint8)
    near = (np.abs(xyz[:, 0] - cx) < 1.5) & (np.abs(xyz[:, 1] - cy) < 1.5) & (lay == 0)
    return int(near.sum())


async def until(pred, timeout: float, step: float = 0.1):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = await pred()
        if v:
            return time.monotonic() - t0
        await asyncio.sleep(step)
    return None


async def run(a) -> bool:
    code = open(a.code_file).read().strip()
    ok_all = True

    def check(name, ok, detail=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)

    async with aiohttp.ClientSession() as http:
        async with http.get(a.hub + "/sim/status") as r:
            x, y, yaw = (await r.json())["pose"]  # sim hub only: refuses to run against a real dog's hub
        pilot = Client(await http.ws_connect(a.hub + "/ws"))
        await pilot.send(t="hello", name="iPhone check", role="pilot", code=code)
        sc = Client(await http.ws_connect(a.hub + "/ws"))  # the app's scan socket
        await sc.send(t="hello", name="iPhone check scan", role="viewer", lite=True)
        await sc.send(t="align_reset")  # as the app does on opening Scan
        await sc.send(t="phone_scan", reset=True)
        await sc.send(t="map_new")  # fresh map (M = odom), after the reset: reruns must not see the last run's scan
        await asyncio.sleep(1.0)
        await until(lambda: asyncio.sleep(0, (pilot.state().get("dimos") or {}).get("running")), 15)

        # 14+ m out: the dog's LiDAR (6.4 m window) never saw it. A fresh spot per run: the planner keeps what it was
        # sent before (DimOS keeps its map too), so a rerun on the same hub must not reuse the last run's area.
        ay = float(np.random.default_rng().uniform(-9, 9))
        A, B = (14.0 + (ay % 3), ay), (14.0 + (ay % 3), ay + 3.0)
        # (1) scan before the dog is placed
        seq = await scan(sc, patch(*A), 0)
        await asyncio.sleep(1.5)
        ph = pilot.state().get("phone") or {}
        n = await cloud_has(http, a.hub, *A)
        check("1a scan before placing: not in the map", n == 0, f"map base pts near A = {n}")
        check("1b state.phone says not aligned, scan held", ph.get("aligned") is False and ph.get("scan_points", 0) > 0,
              f"phone = {ph}")
        await pilot.send(t="goal", x=A[0], y=A[1])
        t = await until(lambda: asyncio.sleep(0, any(m.get("status") == "failed" for m in pilot.of("dimos")[-5:])), 4)
        fails = [m for m in pilot.of("dimos") if m.get("status") == "failed"]
        check("1c goal in the new area fails before placing", t is not None,
              f"reason = {fails[-1].get('reason') if fails else None}")

        # (2) place the dog: tag on its back (as sim_space_setup)
        centre = np.array([x, y, 0.31 + 0.075])
        h = np.array([math.cos(yaw), math.sin(yaw), 0]) * 0.06
        rr = np.array([math.sin(yaw), -math.cos(yaw), 0]) * 0.06
        corners = odom_to_ar(np.array([centre + h - rr, centre + h + rr, centre - h + rr, centre - h - rr]))
        t_tag = time.monotonic()
        for _ in range(8):
            await sc.send(t="phone_tag", id=0, size_m=0.12, corners=corners.round(5).tolist(), ts=0)
            await asyncio.sleep(0.15)
        al = await until(lambda: asyncio.sleep(0, any(m.get("ok") for m in sc.of("phone_align"))), 5)
        check("2a tag aligns phone and dog", al is not None)
        dt = await until(lambda: cloud_has(http, a.hub, *A), 10, 0.25)
        check("2b the earlier scan lands in /map/cloud", dt is not None,
              f"{(time.monotonic() - t_tag):.1f} s after the first tag sighting")

        # (3) keep scanning: new points stream in
        t_scan = time.monotonic()
        await scan(sc, patch(*B), seq)
        dt = await until(lambda: cloud_has(http, a.hub, *B), 10, 0.25)
        check("3 streamed scan shows in /map/cloud within seconds", dt is not None and time.monotonic() - t_scan < 5,
              f"{time.monotonic() - t_scan:.1f} s from the first chunk")

        # (4) Drive + goal in phone-only territory
        await pilot.send(t="dimos_mode", mode="drive", confirm=True)
        await until(lambda: asyncio.sleep(0, pilot.of("dimos_mode_result")), 3)
        r = pilot.of("dimos_mode_result")
        check("4a Drive switch instant, no control needed", r and r[-1]["ok"], f"{r[-1] if r else None}")
        await asyncio.sleep(1.5)  # the hub's map frame reaches the planner (on change, at most 2 Hz)
        n0 = len(pilot.of("dimos"))
        await pilot.send(t="goal", x=A[0] - 0.5, y=A[1])
        await asyncio.sleep(1.0)
        st = [m.get("status") for m in pilot.of("dimos")[n0:]]
        check("4b goal in phone-only territory planned", "driving" in st, f"statuses {st}")
        check("4c control went to DimOS with the goal", pilot.state().get("controller") == "DimOS",
              f"controller = {pilot.state().get('controller')}")
        t = await until(lambda: asyncio.sleep(0, pilot.state().get("controller") is None
                                              and any(m.get("status") == "arrived" for m in pilot.of("dimos")[n0:])), 8)
        check("4d arrived -> control none", t is not None, f"controller = {pilot.state().get('controller')}")

        # (5) Plan only: instant, DimOS still plans (path shown), never gets control
        pid = (pilot.state().get("dimos_proc") or {}).get("pid")
        await pilot.send(t="dimos_mode", mode="dry")
        await asyncio.sleep(0.5)
        n0 = len(pilot.of("dimos"))
        await pilot.send(t="goal", x=A[0] - 1.0, y=A[1])
        await asyncio.sleep(1.0)
        new = pilot.of("dimos")[n0:]
        check("5 Plan only: path shown, dry_run, no control, same DimOS pid",
              any(m.get("status") == "driving" and m.get("path") for m in new)
              and all(m.get("dry_run") is True for m in new) and pilot.state().get("controller") is None
              and (pilot.state().get("dimos_proc") or {}).get("pid") == pid,
              f"statuses {[m.get('status') for m in new]}, controller {pilot.state().get('controller')}, pid {pid}")
        await pilot.send(t="cancel_goal")
        for c in (pilot, sc):
            c.task.cancel()
            await c.ws.close()
    return ok_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hub", default="http://127.0.0.1:8795")
    p.add_argument("--code-file", default="go2hub/captures/sim_code")
    ok = asyncio.run(run(p.parse_args()))
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
