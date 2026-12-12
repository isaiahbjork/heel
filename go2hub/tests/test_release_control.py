"""Leaving Drive releases control (release_control); goals work with no controller (paired pilot ->
DimOS gets control with the goal); Stop / Kill work without control."""
import asyncio

import aiohttp

from .test_planner import _close, _connect, _hub, cap  # noqa: F401


def test_release_then_goal_without_control(cap):  # noqa: F811
    async def go():
        hub, srv, task = await _hub(cap, pair_code="111222")
        async with aiohttp.ClientSession() as http:
            dimos = await _connect(http, srv, "DimOS", "planner", code="111222")
            phone = await _connect(http, srv, "phone", "pilot", code="111222")
            mac = await _connect(http, srv, "mac", "viewer")
            await asyncio.sleep(0.3)
            assert hub.safety.controller is None  # nobody takes control by connecting
            await phone.send(t="take_control")
            await asyncio.sleep(0.2)
            assert hub.health()["controller"] == "phone"
            await mac.send(t="release_control")  # not the controller: ignored
            await asyncio.sleep(0.2)
            assert hub.health()["controller"] == "phone"
            await phone.send(t="move", vx=0.2, vy=0, wz=0)
            await phone.send(t="release_control")
            await asyncio.sleep(0.2)
            assert hub.health()["controller"] is None and not hub.safety.moving
            await dimos.send(t="dimos", status="idle", goal=None, path=[], dry_run=False, guard=False)
            await asyncio.sleep(0.1)
            await phone.send(t="goal", x=2.0, y=0.5)  # no controller: a paired pilot's goal hands control to DimOS
            await asyncio.sleep(0.2)
            assert dimos.of("goal")[-1]["x"] == 2.0
            assert hub.health()["controller"] == "DimOS"
            await dimos.send(t="dimos", status="driving", goal={"x": 2.0, "y": 0.5}, path=[], dry_run=False)
            await mac.send(t="stop")  # Stop from a viewer with no control
            await asyncio.sleep(0.2)
            assert hub.safety.stopped and dimos.of("cancel_goal")[-1]["reason"] == "stop"
            await _close(hub, srv, task, dimos, phone, mac)
    asyncio.run(go())
