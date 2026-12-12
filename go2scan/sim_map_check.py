"""Two sessions on the sim dog, the whole merged-map loop. Sim only: never a real dog.

Session 1 (odom = world): the phone tag-aligns and scans the lot -> base layer; the dog's LiDAR -> live layer;
map_save "simlot". Hub stopped (as if the day ended).
Session 2 (dog rebooted: odom is a different frame, dog starts elsewhere): map_load; relocalize by ICP (dog
LiDAR vs map, no phone) and by tag (phone back in the saved AR world); DimOS (driving, sim) gets a goal 6 m
away that only the merged map covers; a box drops onto the route mid-run; a box that stood on the route on
day 1 (`day1_only`, in the saved map) is gone on day 2 and must clear from the merged map once the dog sees
its column (no ghost): checked by saving the day-2 map and counting voxels above the floor in its footprint.

  .venv-cam/bin/python go2scan/sim_map_check.py \\
      --dimos-python .venv/bin/python
Writes go2scan/out/sim_map_check.json (+ .png).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

HERE = Path(__file__).resolve().parent
APP = HERE.parent
sys.path.insert(0, str(APP))
sys.path.insert(0, str(HERE))
from sim_obstacle_check import draw, fake_phone  # noqa: E402

OUT = HERE / "out"


def start_hub(py, world_path, port, maps_dir, log):
    env = dict(os.environ, PYTHONPATH=str(APP), GO2HUB_MAPS=str(maps_dir))
    return subprocess.Popen([py, "-u", "-m", "go2hub", "--sim", str(world_path), "--port", str(port), "--host", "127.0.0.1"],
                            cwd=APP, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def stop(p, group=False):
    if p is None or p.poll() is not None:
        return
    (os.killpg(p.pid, signal.SIGTERM) if group else p.send_signal(signal.SIGTERM))
    try:
        p.wait(15)
    except subprocess.TimeoutExpired:
        (os.killpg(p.pid, signal.SIGKILL) if group else p.kill())


async def wait_link(http, url):
    for _ in range(60):
        try:
            async with http.get(url + "/health") as r:
                if (await r.json())["link"]:
                    return
        except aiohttp.ClientError:
            pass
        await asyncio.sleep(0.2)
    raise RuntimeError("hub did not come up")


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

    def last(self, t, **match):
        for m in reversed(self.msgs):
            if m.get("t") == t and all(m.get(k) == v for k, v in match.items()):
                return m
        return None


async def connect(http, url, name, role, **kw):
    c = Client(await http.ws_connect(url + "/ws"))
    await c.send(t="hello", name=name, role=role, **kw)
    return c


def truth_m_from_odom(world1, world2):
    """M = odom1 = Rz(a1) w + t1 (world -> odom1); odom2 = Rz(a2) w + t2. M <- odom2 = (w->odom1) o (odom2->w)."""
    ox1, oy1, a1 = world1.get("odom") or [0, 0, 0]
    ox2, oy2, a2 = world2.get("odom") or [0, 0, 0]
    yaw = a1 - a2
    # odom2 -> world: w = Rz(-a2)(o - t2); world -> odom1: Rz(a1) w + t1
    c, s = math.cos(-a2), math.sin(-a2)
    wx, wy = c * (-ox2) - s * (-oy2), s * (-ox2) + c * (-oy2)  # image of odom2 origin in world
    c1, s1 = math.cos(a1), math.sin(a1)
    return {"x": c1 * wx - s1 * wy + ox1, "y": s1 * wx + c1 * wy + oy1, "yaw": (yaw + math.pi) % (2 * math.pi) - math.pi}


def ghost_check(npz, boxes) -> list[dict]:
    """Voxels above the floor (z > 0.12 m) inside each box footprint in a saved map: per layer and merged
    (past wins over base per column, as in SiteMap.merged)."""
    import numpy as np

    from go2hub.sitemap import cols_of, in_cols, pts_of

    z = np.load(npz)
    base, past = z["base"].astype(np.int64), z["past"].astype(np.int64)
    merged = np.union1d(past, base[~in_cols(base, np.unique(cols_of(past)))])
    out = []
    for b in boxes:
        row = {"box": [b["x"], b["y"]]}
        for layer, k in (("base", base), ("past", past), ("merged", merged)):
            p = pts_of(k)
            inside = ((abs(p[:, 0] - b["x"]) < b["w"] / 2) & (abs(p[:, 1] - b["y"]) < b["h"] / 2) & (p[:, 2] > 0.12))
            row[layer] = int(inside.sum())
        out.append(row)
    return out


async def run(a) -> dict:
    OUT.mkdir(exist_ok=True)
    maps = OUT / "maps"
    maps.mkdir(exist_ok=True)
    w1 = json.loads(Path(a.world).read_text())
    w2 = dict(w1, start=a.start2, odom=a.odom2, boxes=[b for b in w1["boxes"] if not b.get("day1_only")])
    gone = [b for b in w1["boxes"] if b.get("day1_only")]
    p1, p2 = OUT / "map_world1.json", OUT / "map_world2.json"
    p1.write_text(json.dumps(w1))
    p2.write_text(json.dumps(w2))
    url = f"http://127.0.0.1:{a.port}"
    res: dict = {}
    hub = dimos = None
    try:
        async with aiohttp.ClientSession() as http:
            # ---- session 1: build + save
            hub = start_hub(a.hub_python, p1, a.port, maps, OUT / "map_hub1.log")
            await wait_link(http, url)
            await asyncio.sleep(1.5)  # a few dog LiDAR frames into the live layer
            res["phone1"] = await fake_phone(http, url, w1)
            c = await connect(http, url, "checker", "viewer")
            await asyncio.sleep(0.5)
            await c.send(t="map_save", name="simlot")
            await asyncio.sleep(0.8)
            r = c.last("map_result", op="save")
            st = c.last("map_status")
            if not (r and r["ok"]):
                raise RuntimeError(f"save failed: {r}")
            res["saved"] = {k: st[k] for k in ("base_points", "past_points", "live_points")}
            await c.ws.close()
            stop(hub)
            hub = None

            # ---- session 2: dog rebooted elsewhere, odom differs
            hub = start_hub(a.hub_python, p2, a.port, maps, OUT / "map_hub2.log")
            await wait_link(http, url)
            await asyncio.sleep(1.5)
            c = await connect(http, url, "checker", "pilot")
            await asyncio.sleep(0.3)
            await c.send(t="map_load", name="simlot")
            await asyncio.sleep(0.5)
            truth = truth_m_from_odom(w1, w2)
            res["truth_M_from_odom2"] = {k: round(v, 3) for k, v in truth.items()}

            def err(T):
                return {"pos_m": round(math.hypot(T["x"] - truth["x"], T["y"] - truth["y"]), 3),
                        "yaw_deg": round(math.degrees(abs((T["yaw"] - truth["yaw"] + math.pi) % (2 * math.pi) - math.pi)), 2)}

            # (a) ICP: dog LiDAR vs stored map, no phone
            t0 = time.monotonic()
            await c.send(t="relocalize", method="icp")
            st = None
            while time.monotonic() - t0 < 60:
                await asyncio.sleep(0.5)
                st = c.last("map_status")
                if st and (st["localized"] or (st.get("reason") and st.get("icp"))):
                    break
            res["icp"] = {"localized": st["localized"], "method": st["method"], "reason": st["reason"], "icp": st["icp"],
                          "err": err(st["T_M_odom"]) if st["localized"] else None, "s": round(time.monotonic() - t0, 1)}
            # (b) tag: reload the map (forget the ICP result), phone back in the saved AR world, sees the tag
            await c.send(t="map_load", name="simlot")
            await asyncio.sleep(0.5)
            await c.send(t="phone_world", map="simlot", relocalized=True)
            res["phone2"] = await fake_phone(http, url, w2, scan=False)
            await asyncio.sleep(2.0)
            st = c.last("map_status")
            res["tag"] = {"localized": st["localized"], "method": st["method"], "reason": st["reason"],
                          "err": err(st["T_M_odom"]) if st["localized"] else None}
            if not st["localized"]:
                raise RuntimeError("not localized after tag")

            # ---- DimOS on the merged map: goal far beyond the dog's own window, box dropped on the route
            env = dict(os.environ, PYTHONPATH=str(APP))
            dimos = subprocess.Popen([a.dimos_python, "-u", "-m", "go2dimos.run", "--hub", url, "--drive", "--code", "000000",
                                      "--costmap-dir", str(OUT / "map_costmaps")], cwd=APP, env=env,
                                     stdout=open(OUT / "map_dimos.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 180:
                async with http.get(url + "/health") as r:
                    h = await r.json()
                if h.get("dimos") and h["dimos"].get("status") not in (None, "offline"):
                    break
                if dimos.poll() is not None:
                    raise RuntimeError("DimOS exited")
                await asyncio.sleep(1)
            await asyncio.sleep(4)  # merged-map frame + a few live frames
            gw = w2["goal"]  # goal in WORLD; the phone app would send it in odom2 after its own transform
            ox, oy, oa = w2["odom"]
            gx = math.cos(oa) * gw[0] - math.sin(oa) * gw[1] + ox
            gy = math.sin(oa) * gw[0] + math.cos(oa) * gw[1] + oy
            statuses, trail, injected = [], [], None
            t0 = time.monotonic()
            await c.send(t="goal", x=gx, y=gy)
            inj = w2.get("inject") or {}
            while time.monotonic() - t0 < a.timeout_s:
                async with http.get(url + "/sim/status") as r:
                    s = await r.json()
                trail.append((round(time.monotonic() - t0, 2), *s["pose"]))
                d = c.last("dimos")
                if d and (not statuses or statuses[-1][1] != d.get("status")):
                    statuses.append((round(time.monotonic() - t0, 2), d.get("status"), d.get("reason")))
                if injected is None and s["pose"][0] >= inj.get("when_x", 1.0):
                    b = {"x": s["pose"][0] + inj.get("ahead_m", 1.8), "y": inj.get("y", 0.0), "w": inj.get("w", 0.5),
                         "h": inj.get("h", 1.2), "height": 0.6}
                    async with http.post(url + "/sim/box", json=b) as r:
                        injected = await r.json()
                if statuses and statuses[-1][1] in ("arrived", "failed") and injected is not None:
                    break
                await asyncio.sleep(0.2)
            async with http.get(url + "/sim/status") as r:
                final = await r.json()
            await c.send(t="cancel_goal")
            res.update(goal_world=gw, statuses=statuses, injected=injected, collided=final["collided"],
                       min_clear_m=final["min_clear_m"],
                       goal_dist_m=round(math.hypot(final["pose"][0] - gw[0], final["pose"][1] - gw[1]), 3))
            draw(OUT / "sim_map_check.png", w2, final, trail, [], injected)
            # ---- ghost check: the day-1 box is gone; save the day-2 map and look in its footprint (M = world)
            await c.send(t="map_save", name="simlot_day2")
            await asyncio.sleep(1.0)
            res["ghost"] = ghost_check(maps / "simlot_day2.npz", gone)
            res["saved_day1_had_box"] = ghost_check(maps / "simlot.npz", gone)
    finally:
        stop(dimos, group=True)
        stop(hub)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world", default=str(HERE / "sim/lot_shed.json"))
    p.add_argument("--start2", type=float, nargs=3, default=[0.5, 0.3, 0.2], help="session 2 start (world x y yaw)")
    p.add_argument("--odom2", type=float, nargs=3, default=[-4.0, 7.5, 1.1], help="session 2 odom in the world")
    p.add_argument("--port", type=int, default=8793)
    p.add_argument("--hub-python", default=sys.executable)
    p.add_argument("--dimos-python", default=str(APP / ".venv/bin/python"))
    p.add_argument("--timeout-s", type=float, default=90)
    a = p.parse_args()
    res = asyncio.run(run(a))
    (OUT / "sim_map_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
