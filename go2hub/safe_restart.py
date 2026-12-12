"""Wait until the live hub is safe to restart, then hold new agent tasks off until it is killed.

    .venv-cam/bin/python -m go2hub.safe_restart [--port 8766] [--calm 4] [--every 5] [--timeout 1200] [--drain 90]

Prints "idle HH:MM:SS" and exits 0 when: nobody holds control and the agent is not working for `calm` checks in a row,
then POST /agent/drain (the hub refuses new agent tasks for `drain` s and answers busy in the same step) says busy
false. If a task slipped in between, it ends the drain (s=0) and keeps waiting. Exit 1 on timeout (nothing drained).

Why: a deploy once waited for idle with 20 s of viewer polling, then killed the hub 60 ms after
the user sent the next agent task; the task was lost and the app showed the agent disconnected. Kill the hub right
after this exits 0; the drain ends by itself after `drain` s if no restart follows.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import aiohttp


async def _state(s: aiohttp.ClientSession, base: str) -> dict:
    async with s.ws_connect(f"{base}/ws", timeout=5) as ws:
        await ws.send_str(json.dumps({"t": "hello", "name": "safe_restart", "role": "viewer"}))
        async for m in ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                d = json.loads(m.data)
                if d.get("t") == "state":
                    return d
    return {}


def calm(st: dict) -> bool:
    return (st.get("agent") or {}).get("status") != "working" and st.get("controller") is None


async def main(a) -> int:
    base = f"http://127.0.0.1:{a.port}"
    end = time.monotonic() + a.timeout
    n = 0
    async with aiohttp.ClientSession() as s:
        while time.monotonic() < end:
            try:
                st = await _state(s, base)
            except (aiohttp.ClientError, asyncio.TimeoutError):
                st = {}
            n = n + 1 if st and calm(st) else 0
            if n >= a.calm:
                async with s.post(f"{base}/agent/drain", params={"s": str(a.drain)}) as r:
                    d = await r.json()
                if d.get("ok") and not d.get("busy") and d.get("controller") is None:
                    print("idle", time.strftime("%H:%M:%S"), flush=True)
                    return 0
                async with s.post(f"{base}/agent/drain", params={"s": "0"}):
                    pass
                n = 0
            await asyncio.sleep(a.every)
    print("timeout", flush=True)
    return 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--calm", type=int, default=4)
    p.add_argument("--every", type=float, default=5.0)
    p.add_argument("--timeout", type=float, default=1200.0)
    p.add_argument("--drain", type=float, default=90.0)
    sys.exit(asyncio.run(main(p.parse_args())))
