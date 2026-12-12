"""Send one goal relative to the dog's current pose as a pilot, print DimOS status/path for a few seconds.
  .venv-cam/bin/python go2dimos/goal_client.py ws://127.0.0.1:8795/ws --dx 0 --dy -2 --secs 15
Sends no move. Takes FREE control only when --take (needed for the goal when another pilot holds control)."""
import argparse, asyncio, json, time
import aiohttp


async def main(a):
    async with aiohttp.ClientSession() as s, s.ws_connect(a.url) as ws:
        await ws.send_str(json.dumps({"t": "hello", "name": "goal-test", "role": "pilot",
                                      **({"code": a.code} if a.code else {})}))
        pose, sent, end = None, False, time.time() + a.secs
        last = None
        while time.time() < end:
            try:
                m = await ws.receive(timeout=1)
            except asyncio.TimeoutError:
                continue
            if m.type != aiohttp.WSMsgType.TEXT:
                continue
            d = json.loads(m.data)
            if d["t"] == "state":
                pose = d["pose"]
                if not sent and d.get("dimos"):
                    g = (pose["x"] + a.dx, pose["y"] + a.dy)
                    await ws.send_str(json.dumps({"t": "goal", "x": g[0], "y": g[1]}))
                    print(f"goal sent {g[0]:.2f},{g[1]:.2f} from pose {pose['x']:.2f},{pose['y']:.2f}", flush=True)
                    sent = True
            elif d["t"] == "dimos":
                key = (d["status"], d.get("reason"), len(d.get("path") or []))
                if key != last:
                    print("dimos", *key, "dry_run" if d.get("dry_run") else "", flush=True)
                    last = key
        if a.cancel:
            await ws.send_str(json.dumps({"t": "cancel_goal"}))
            await asyncio.sleep(0.5)


p = argparse.ArgumentParser()
p.add_argument("url")
p.add_argument("--dx", type=float, default=0.0)
p.add_argument("--dy", type=float, default=-2.0)
p.add_argument("--secs", type=float, default=15)
p.add_argument("--code")
p.add_argument("--cancel", action="store_true")
asyncio.run(main(p.parse_args()))
