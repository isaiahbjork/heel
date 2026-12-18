"""Sidecar for record.py: dog velocity (vx forward, vy left, wz turn), pose, rpy, tight, brake, controller ~5 Hz
from the hub ws state -> <dir>/state.jsonl. Stops when <dir>/STOP exists."""
import asyncio, json, sys, time
from pathlib import Path
import aiohttp
D = Path(sys.argv[1])

async def main():
    out = open(D / "state.jsonl", "a", buffering=1)
    grid = open(D / "grid.jsonl", "a", buffering=1)
    last = last_grid = 0.0
    async with aiohttp.ClientSession() as s:
        while not (D / "STOP").exists():
            try:
                async with s.ws_connect("http://127.0.0.1:8766/ws", heartbeat=10) as ws:
                    await ws.send_json({"t": "hello", "name": "demo-state", "role": "viewer", "lite": False})  # lite clients get no grid
                    async for m in ws:
                        if (D / "STOP").exists():
                            return
                        d = json.loads(m.data) if m.type == aiohttp.WSMsgType.TEXT else {}
                        if d.get("t") == "grid" and time.time() - last_grid >= 2.0:  # the 8 m obstacle window
                            last_grid = time.time()
                            grid.write(json.dumps({"ts": round(last_grid, 2), **d}) + "\n")
                            continue
                        if d.get("t") != "state" or time.time() - last < 0.2:
                            continue
                        last = time.time()
                        out.write(json.dumps({"ts": round(last, 2), **{k: d.get(k) for k in (
                            "pose", "vel", "rpy", "tight", "brake", "controller", "stance", "body_height")}}) + "\n")
            except Exception:
                await asyncio.sleep(1)
asyncio.run(main())
