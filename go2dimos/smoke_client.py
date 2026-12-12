"""Smoke: a pilot sends a goal, a move (guarded) and a cancel through the hub; prints what comes back."""
import asyncio, json, sys
import aiohttp

async def main(url):
    async with aiohttp.ClientSession() as s, s.ws_connect(url) as ws:
        await ws.send_str(json.dumps({"t": "hello", "name": "phone", "role": "pilot"}))
        await ws.send_str(json.dumps({"t": "take_control"}))
        seen = []
        async def rx(secs):
            end = asyncio.get_running_loop().time() + secs
            while (left := end - asyncio.get_running_loop().time()) > 0:
                try:
                    m = await asyncio.wait_for(ws.receive(), left)
                except asyncio.TimeoutError:
                    break
                if m.type != aiohttp.WSMsgType.TEXT:
                    continue
                d = json.loads(m.data)
                if d["t"] == "dimos":
                    seen.append(("dimos", d["status"], len(d["path"])))
                elif d["t"] == "state":
                    seen.append(("state", d.get("controller"), json.dumps(d.get("dimos")), d.get("guard_src")))
                else:
                    seen.append((d["t"],))
        await rx(0.5)
        await ws.send_str(json.dumps({"t": "goal", "x": 2.0, "y": 1.0}))
        await rx(1.0)
        for _ in range(5):
            await ws.send_str(json.dumps({"t": "move", "vx": 0.5, "vy": 0, "wz": 0}))
            await asyncio.sleep(0.05)
        await rx(0.4)
        await ws.send_str(json.dumps({"t": "cancel_goal"}))
        await rx(0.5)
        last = None
        for x in seen:
            if x != last:
                print(x)
            last = x

asyncio.run(main(sys.argv[1]))
