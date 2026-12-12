"""DimOS + hub on the sim dog: a box drops onto the planned route mid-run. Checks that DimOS replans around it
(or stops), the hub brake backs it up, and the dog never touches the box. Sim only: no real dog, ever.

  .venv-cam/bin/python go2scan/sim_obstacle_check.py \\
      --dimos-python .venv/bin/python

Writes go2scan/out/sim_obstacle_<world>.json (+ .png: trail, boxes, the paths DimOS published).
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


async def run(a) -> dict:
    world = json.loads(Path(a.world).read_text())
    hub_url = f"http://127.0.0.1:{a.port}"
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(APP))
    hub_log = open(out / "sim_hub.log", "w")
    hub = subprocess.Popen([a.hub_python, "-u", "-m", "go2hub", "--sim", a.world, "--port", str(a.port),
                            "--host", "127.0.0.1"] + (["--no-brake"] if a.no_brake else []),
                           cwd=APP, env=env, stdout=hub_log, stderr=subprocess.STDOUT)
    dim_log = open(out / "sim_dimos.log", "w")
    dimos = None
    res: dict = {"world": Path(a.world).name, "brake": not a.no_brake}
    try:
        async with aiohttp.ClientSession() as http:
            for _ in range(50):
                try:
                    async with http.get(hub_url + "/health") as r:
                        if (await r.json())["link"]:
                            break
                except aiohttp.ClientError:
                    pass
                await asyncio.sleep(0.2)
            dimos = subprocess.Popen([a.dimos_python, "-u", "-m", "go2dimos.run", "--hub", hub_url, "--drive",
                                      "--code", "000000", "--costmap-dir", str(out / "sim_costmaps")],
                                     cwd=APP, env=env, stdout=dim_log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            t_start = time.monotonic()
            while time.monotonic() - t_start < a.boot_s:
                async with http.get(hub_url + "/health") as r:
                    h = await r.json()
                if h.get("dimos") and h["dimos"].get("status") not in (None, "offline"):
                    break
                if dimos.poll() is not None:
                    raise RuntimeError("DimOS exited, see go2scan/out/sim_dimos.log")
                await asyncio.sleep(1.0)
            else:
                raise RuntimeError("DimOS did not come up in %.0f s" % a.boot_s)
            res["dimos_boot_s"] = round(time.monotonic() - t_start, 1)
            await asyncio.sleep(a.settle_s)  # let the costmap fill from a few LiDAR frames
            if a.phone:
                res["phone"] = await fake_phone(http, hub_url, world)
                await asyncio.sleep(4.0)  # >= one prior frame into DimOS's map

            ws = await http.ws_connect(hub_url + "/ws")
            statuses, paths = [], []

            async def rx():
                async for m in ws:
                    if m.type == aiohttp.WSMsgType.TEXT:
                        d = json.loads(m.data)
                        if d.get("t") == "dimos":
                            if not statuses or statuses[-1][1] != d.get("status"):
                                statuses.append((round(time.monotonic() - t0, 2), d.get("status"), d.get("reason")))
                            p = d.get("path") or []
                            if p and (not paths or paths[-1][1] != p):
                                paths.append((round(time.monotonic() - t0, 2), p))
            t0 = time.monotonic()
            rxt = asyncio.create_task(rx())
            await ws.send_str(json.dumps({"t": "hello", "name": "tester", "role": "pilot"}))
            await asyncio.sleep(0.3)
            gx, gy = world["goal"]
            await ws.send_str(json.dumps({"t": "goal", "x": gx, "y": gy}))
            injected, trail = None, []
            inj = world.get("inject") or {}
            while time.monotonic() - t0 < a.timeout_s:
                async with http.get(hub_url + "/sim/status") as r:
                    st = await r.json()
                trail.append((round(time.monotonic() - t0, 2), *st["pose"]))
                if injected is None and st["pose"][0] >= inj.get("when_x", 1.0):
                    # drop the box on the straight line to the goal, ahead of the dog
                    box = {"x": st["pose"][0] + inj.get("ahead_m", 1.8), "y": inj.get("y", 0.0),
                           "w": inj.get("w", 0.5), "h": inj.get("h", 1.2), "height": 0.6}
                    async with http.post(hub_url + "/sim/box", json=box) as r:
                        injected = await r.json()
                    injected["t"] = round(time.monotonic() - t0, 2)
                    injected["dog_x"] = st["pose"][0]
                if statuses and statuses[-1][1] in ("arrived", "failed") and injected is not None:
                    break
                await asyncio.sleep(0.2)
            async with http.get(hub_url + "/sim/status") as r:
                final = await r.json()
            rxt.cancel()
            await ws.send_str(json.dumps({"t": "cancel_goal"}))
            await ws.close()
            res.update(phone_used=a.phone, goal=[gx, gy], injected=injected, final=final, statuses=statuses,
                       n_paths=len(paths), trail_max_abs_y=round(max(abs(p[2]) for p in trail), 3),
                       goal_dist_m=round(math.hypot(final["pose"][0] - gx, final["pose"][1] - gy), 3),
                       collided=final["collided"], min_clear_m=final["min_clear_m"], elapsed_s=round(time.monotonic() - t0, 1))
            draw(out / f"sim_obstacle_{Path(a.world).stem}{'_nobrake' if a.no_brake else ''}{'_phone' if a.phone else ''}.png", world, final, trail, paths, injected)
    finally:
        if dimos is not None and dimos.poll() is None:
            os.killpg(dimos.pid, signal.SIGTERM)  # its own session: only what we started
            try:
                dimos.wait(15)
            except subprocess.TimeoutExpired:
                os.killpg(dimos.pid, signal.SIGKILL)
        hub.send_signal(signal.SIGTERM)
        try:
            hub.wait(10)
        except subprocess.TimeoutExpired:
            hub.kill()
    return res


# a synthetic phone: ARKit frame = the sim WORLD rotated/shifted by this (the hub must recover it from the tag);
# in a session where odom == world this is also the phone-to-odom truth
GT_YAW, GT_T = math.radians(-73.0), (1.9, 4.4, -0.35)


def _odom_to_ar(o):
    import numpy as np

    c, s = math.cos(GT_YAW), math.sin(GT_YAW)
    p = (np.asarray(o, dtype=np.float64) - GT_T) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


async def fake_phone(http, hub_url, world, scan=True) -> dict:
    """Tag sightings on the still sim dog -> alignment; then a phone scan of the whole lot (floor + the boxes
    present at start, NOT the box injected later) -> prior map for DimOS."""
    import base64

    import numpy as np

    ws = await http.ws_connect(hub_url + "/ws")
    got = []

    async def rx():
        async for m in ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                d = json.loads(m.data)
                if d.get("t") == "phone_align":
                    got.append(d)
    task = asyncio.create_task(rx())
    await ws.send_str(json.dumps({"t": "hello", "name": "sim phone scan", "role": "viewer", "lite": True}))
    async with http.get(hub_url + "/sim/status") as r:
        x, y, yaw = (await r.json())["pose"]
    centre = np.array([x, y, 0.31 + 0.075])
    h = np.array([math.cos(yaw), math.sin(yaw), 0]) * 0.06
    rr = np.array([math.sin(yaw), -math.cos(yaw), 0]) * 0.06
    corners = _odom_to_ar(np.array([centre + h - rr, centre + h + rr, centre - h + rr, centre - h - rr]))
    for _ in range(7):
        await ws.send_str(json.dumps({"t": "phone_tag", "id": 0, "size_m": 0.12, "corners": corners.tolist(), "ts": 0}))
        await asyncio.sleep(0.15)
    lo = np.array(world.get("lot_min", [-1.0, -3.0])); hi = np.array(world.get("lot_max", [9.0, 3.0]))
    g = np.mgrid[lo[0]:hi[0]:0.05, lo[1]:hi[1]:0.05].reshape(2, -1).T + 0.025
    pts = [np.c_[g, np.zeros(len(g))]]
    for b in world.get("boxes", []):
        if b.get("at_s", 0) > 0:
            continue
        xx, yy = np.mgrid[b["x"] - b["w"] / 2:b["x"] + b["w"] / 2:0.05, b["y"] - b["h"] / 2:b["y"] + b["h"] / 2:0.05]
        for z in np.arange(0.05, b.get("height", 0.6), 0.1):
            pts.append(np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, z)])
    ar = _odom_to_ar(np.concatenate(pts)).astype("<f4") if scan else np.zeros((0, 3), "<f4")
    for i in range(0, len(ar), 3000):
        c = ar[i:i + 3000]
        await ws.send_str(json.dumps({"t": "phone_scan", "seq": i // 3000, "n": len(c), "enc": "f32-b64",
                                      "data": base64.b64encode(c.tobytes()).decode()}))
    await asyncio.sleep(0.5)
    task.cancel()
    await ws.close()
    ok = [d for d in got if d.get("ok")]
    if not ok:
        raise RuntimeError(f"phone alignment failed: {got[-1] if got else 'no phone_align'}")
    T = ok[-1]["T"]
    return {"align": T, "yaw_err_deg": round(math.degrees(abs((T["yaw"] - GT_YAW + math.pi) % (2 * math.pi) - math.pi)), 3),
            "t_err_m": round(math.hypot(T["x"] - GT_T[0], T["y"] - GT_T[1]), 4), "scan_points_sent": int(len(ar))}


def draw(path, world, final, trail, paths, injected, scale=80):
    from PIL import Image, ImageDraw

    xs = [p[1] for p in trail] + [world["goal"][0], 0]
    ys = [p[2] for p in trail] + [world["goal"][1], 0]
    for b in final["boxes"]:
        xs += [b["x"] - b["w"] / 2, b["x"] + b["w"] / 2]
        ys += [b["y"] - b["h"] / 2, b["y"] + b["h"] / 2]
    x0, x1, y0, y1 = min(xs) - 1, max(xs) + 1, min(ys) - 1.5, max(ys) + 1.5
    W, H = int((x1 - x0) * scale), int((y1 - y0) * scale)
    im = Image.new("RGB", (W, H), (24, 26, 30))
    d = ImageDraw.Draw(im)
    P = lambda x, y: ((x - x0) * scale, H - (y - y0) * scale)  # noqa: E731
    for b in final["boxes"]:
        d.rectangle([P(b["x"] - b["w"] / 2, b["y"] + b["h"] / 2), P(b["x"] + b["w"] / 2, b["y"] - b["h"] / 2)],
                    fill=(200, 70, 60) if injected and abs(b["x"] - injected["x"]) < 1e-6 else (120, 120, 120))
    for i, (_, p) in enumerate(paths):
        if len(p) > 1:
            g = 90 + int(120 * i / max(1, len(paths) - 1))
            d.line([P(*q) for q in p], fill=(60, g, 200), width=2)
    d.line([P(p[1], p[2]) for p in trail], fill=(240, 220, 80), width=3)
    gx, gy = world["goal"]
    d.ellipse([P(gx - 0.12, gy + 0.12), P(gx + 0.12, gy - 0.12)], outline=(80, 220, 120), width=3)
    d.text((8, 8), f"trail yellow, DimOS paths blue (light = later), injected box red; collided={final['collided']} "
                   f"min clear {final['min_clear_m']} m", fill=(230, 230, 230))
    im.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world", default=str(HERE / "sim/lot_crossing.json"))
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--hub-python", default=sys.executable)
    p.add_argument("--dimos-python", default=str(APP / ".venv/bin/python"))
    p.add_argument("--no-brake", action="store_true", help="hub brake off: DimOS alone must avoid the box")
    p.add_argument("--phone", action="store_true", help="align a synthetic phone by tag and send its scan as the prior")
    p.add_argument("--boot-s", type=float, default=150)
    p.add_argument("--settle-s", type=float, default=4)
    p.add_argument("--timeout-s", type=float, default=90)
    a = p.parse_args()
    a.world = str(Path(a.world).resolve())
    res = asyncio.run(run(a))
    out = HERE / "out" / f"sim_obstacle_{Path(a.world).stem}{'_nobrake' if a.no_brake else ''}{'_phone' if a.phone else ''}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "final"}, indent=1))


if __name__ == "__main__":
    main()
