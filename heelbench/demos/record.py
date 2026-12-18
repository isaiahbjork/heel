"""Record a manual demo: dog pose (odom, from the hub ws state) ~2 Hz + a rider-back 1280 px snapshot every 1.5 s.
    .venv-cam/bin/python heelbench/demos/record.py <dir>     (stops when <dir>/STOP exists)"""
import asyncio, json, sys, time
from pathlib import Path
import aiohttp
D = Path(sys.argv[1]); H = "http://127.0.0.1:8766"

async def main():
    log = open(D / "path.jsonl", "a", buffering=1)
    async with aiohttp.ClientSession() as s:
        st = {"pose": None, "ctrl": None}

        async def ws_loop():
            while not (D / "STOP").exists():
                try:
                    async with s.ws_connect(H + "/ws", heartbeat=10) as ws:
                        await ws.send_json({"t": "hello", "name": "demo-recorder", "role": "viewer", "lite": True})
                        async for m in ws:
                            if m.type != aiohttp.WSMsgType.TEXT:
                                continue
                            d = json.loads(m.data)
                            if d.get("t") == "state":
                                st["pose"] = d.get("pose") or st["pose"]
                                st["ctrl"] = d.get("controller", st["ctrl"])
                            if (D / "STOP").exists():
                                return
                except Exception:
                    await asyncio.sleep(1)
        asyncio.create_task(ws_loop())
        n, last = 0, 0.0
        while not (D / "STOP").exists():
            rec = {"t": round(time.time(), 2), "pose": st["pose"], "controller": st["ctrl"]}
            if time.time() - last > 1.5:
                last = time.time()
                try:
                    async with s.get(H + "/cameras/rider-rider-back/snapshot.jpg?max_w=1280", timeout=aiohttp.ClientTimeout(total=4)) as r:
                        if r.status == 200:
                            n += 1
                            (D / "frames" / f"{n:04d}.jpg").write_bytes(await r.read())
                            rec["frame"] = n
                except Exception as e:
                    rec["frame_err"] = str(e)[:60]
            log.write(json.dumps(rec) + "\n")
            await asyncio.sleep(0.5)

asyncio.run(main())
