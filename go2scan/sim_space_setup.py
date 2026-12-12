"""Sim setup for the phone's 3D Map screen (go2view3d): a fake phone in the iPhone app's Simulator AR frame
(ScanController.fakeTruth) tag-aligns on the sim dog, scans the lot (floor + boxes) into the merged map's base layer,
saves it as a map, and optionally reloads it so the dog is NOT placed (the app's "Place dog" card).

  .venv-cam/bin/python go2scan/sim_space_setup.py \\
      --hub http://127.0.0.1:8792 --world go2scan/sim/lot_shed.json --name simapp [--unplace]

Sim hub only (needs /sim/status). Never point it at a real dog's hub.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math

import aiohttp
import numpy as np

# ScanController.fakeTruth (ios/Sources/Scan/ScanController.swift): odom = Rz(yaw) * P + t, P = (AR.x, -AR.z, AR.y)
FT = dict(x=1.5, y=-0.7, z=0.2, yaw=0.9)


def odom_to_ar(o: np.ndarray) -> np.ndarray:
    c, s = math.cos(FT["yaw"]), math.sin(FT["yaw"])
    d = np.asarray(o, np.float64) - np.array([FT["x"], FT["y"], FT["z"]])
    p = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], axis=-1)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def lot_points(world: dict) -> np.ndarray:
    lo, hi = np.array(world["lot_min"]), np.array(world["lot_max"])
    g = np.mgrid[lo[0]:hi[0]:0.05, lo[1]:hi[1]:0.05].reshape(2, -1).T + 0.025
    pts = [np.c_[g, np.zeros(len(g))]]
    for b in world.get("boxes", []):
        if b.get("at_s", 0) > 0:
            continue
        xx, yy = np.mgrid[b["x"] - b["w"] / 2:b["x"] + b["w"] / 2:0.05, b["y"] - b["h"] / 2:b["y"] + b["h"] / 2:0.05]
        for z in np.arange(0.05, b.get("height", 0.6), 0.05):
            pts.append(np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, z)])
    return np.concatenate(pts)


async def run(a) -> None:
    world = json.loads(open(a.world).read())
    async with aiohttp.ClientSession() as http:
        ws = await http.ws_connect(a.hub + "/ws")
        got: list[dict] = []

        async def rx():
            async for m in ws:
                if m.type == aiohttp.WSMsgType.TEXT:
                    got.append(json.loads(m.data))
        task = asyncio.create_task(rx())
        await ws.send_str(json.dumps({"t": "hello", "name": "sim space setup", "role": "viewer", "lite": True}))
        await ws.send_str(json.dumps({"t": "align_reset"}))
        await ws.send_str(json.dumps({"t": "phone_scan", "reset": True}))
        async with http.get(a.hub + "/sim/status") as r:
            x, y, yaw = (await r.json())["pose"]
        centre = np.array([x, y, 0.31 + 0.075])
        h = np.array([math.cos(yaw), math.sin(yaw), 0]) * 0.06
        rr = np.array([math.sin(yaw), -math.cos(yaw), 0]) * 0.06
        corners = odom_to_ar(np.array([centre + h - rr, centre + h + rr, centre - h + rr, centre - h - rr]))
        for _ in range(8):
            await ws.send_str(json.dumps({"t": "phone_tag", "id": 0, "size_m": 0.12, "corners": corners.round(5).tolist(),
                                          "ts": 0}))
            await asyncio.sleep(0.15)
        ar = odom_to_ar(lot_points(world)).astype("<f4")
        for i in range(0, len(ar), 3000):
            c = ar[i:i + 3000]
            await ws.send_str(json.dumps({"t": "phone_scan", "seq": i // 3000, "n": len(c), "enc": "f32-b64",
                                          "data": base64.b64encode(c.tobytes()).decode()}))
        await asyncio.sleep(1.5)
        al = [m for m in got if m.get("t") == "phone_align" and m.get("ok")]
        print("aligned", bool(al), al[-1]["T"] if al else None, "scan points", len(ar))
        await ws.send_str(json.dumps({"t": "map_save", "name": a.name}))
        await asyncio.sleep(1.0)
        print("save", [m for m in got if m.get("t") == "map_result"][-1:])
        if a.unplace:
            await ws.send_str(json.dumps({"t": "map_load", "name": a.name}))
            await asyncio.sleep(1.0)
            st = [m for m in got if m.get("t") == "map_status"]
            print("load", [m for m in got if m.get("t") == "map_result"][-1:], "localized",
                  st[-1]["localized"] if st else None)
        task.cancel()
        await ws.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hub", default="http://127.0.0.1:8792")
    p.add_argument("--world", default="go2scan/sim/lot_shed.json")
    p.add_argument("--name", default="simapp")
    p.add_argument("--unplace", action="store_true", help="reload the saved map: dog not placed")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
