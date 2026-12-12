"""Record what a hub viewer sees (state JSON + LiDAR frames + grid), read-only:
connects as a viewer to a running hub, sends nothing but hello(viewer).

  .venv-cam/bin/python -m go2hub.viewcap --seconds 30
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp

from . import capfile


async def main(a):
    out = Path(a.out or Path(__file__).parent / "captures" / time.strftime("view-%Y%m%d-%H%M%S.cap"))
    w = capfile.Writer(out)
    n = {"state": 0, "lidar": 0, "grid": 0}
    async with aiohttp.ClientSession() as s:
        ws = await s.ws_connect(a.url)
        await ws.send_json({"t": "hello", "name": "viewcap", "role": "viewer"})
        end = time.time() + a.seconds
        while time.time() < end:
            try:
                m = await ws.receive(timeout=1)
            except asyncio.TimeoutError:
                continue
            ts = time.time()
            if m.type == aiohttp.WSMsgType.TEXT:
                j = json.loads(m.data)
                if j.get("t") in ("state", "grid"):
                    w.topic(ts, "hub/" + j["t"], j)
                    n[j["t"]] += 1
            elif m.type == aiohttp.WSMsgType.BINARY:
                w.hublidar(ts, m.data)
                n["lidar"] += 1
            else:
                break
        await ws.close()
    w.close()
    print("wrote", out, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8766/ws")
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--out")
    asyncio.run(main(p.parse_args()))
