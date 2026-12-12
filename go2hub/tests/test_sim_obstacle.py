"""A NEW obstacle appears on the dog's route mid-run (sim dog, PROTOCOL.md "Sim dog"): the hub brake must stop the dog
before contact, for a pilot's stick and for a planner driving blind toward its goal. The DimOS replanning run
is go2scan/sim_obstacle_check.py (needs the DimOS venv)."""
import asyncio
import math

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from go2hub.server import Hub
from go2hub.simlink import SimLink, clearance
from go2hub.tests.test_planner import Rec


async def _sim_hub(world):
    hub = Hub(mode="sim", brake=True)
    hub.link = SimLink(world, hub)
    srv = TestServer(hub.app())
    await srv.start_server()
    hub.start_loops()
    task = asyncio.create_task(hub.link.run_forever())
    return hub, srv, task


def test_clearance_geometry():
    box = {"x": 1.0, "y": 0.0, "w": 0.4, "h": 0.4}
    assert clearance((0.0, 0.0, 0.0), box) == pytest.approx(1.0 - 0.2 - 0.35, abs=0.02)
    assert clearance((0.6, 0.0, 0.0), box) == 0.0
    assert clearance((0.0, 0.0, math.pi / 2), box) == pytest.approx(1.0 - 0.2 - 0.155, abs=0.02)


@pytest.mark.parametrize("role", ["pilot", "planner"])
def test_injected_obstacle_stops_the_dog(role):
    async def go():
        hub, srv, task = await _sim_hub({"start": [0.0, 0.0, 0.0], "boxes": []})
        async with aiohttp.ClientSession() as http:
            ws = await http.ws_connect(srv.make_url("/ws"))
            c = Rec(ws)
            await c.send(t="hello", name="driver", role=role)
            await asyncio.sleep(0.4)
            if role == "planner":  # the planner gets control only with a pilot's goal (PROTOCOL.md "Control rules v2")
                await c.send(t="dimos", status="driving", goal={"x": 5, "y": 0}, path=[], dry_run=False)
                pw = Rec(await http.ws_connect(srv.make_url("/ws")))
                await pw.send(t="hello", name="phone", role="pilot")
                await asyncio.sleep(0.2)
                await pw.send(t="goal", x=5.0, y=0.0)
                await asyncio.sleep(0.2)
            else:
                await c.send(t="take_control")
            injected = None
            t0 = asyncio.get_running_loop().time()
            while asyncio.get_running_loop().time() - t0 < 7.0:
                el = asyncio.get_running_loop().time() - t0
                if injected is None and el > 1.5:
                    # a box drops onto the route 1.6 m ahead of the moving dog
                    x = hub.link.pose[0] + 1.6
                    async with http.post(srv.make_url("/sim/box"), json={"x": x, "y": 0.0, "w": 0.4, "h": 0.6}) as r:
                        injected = await r.json()
                await c.send(t="move", vx=0.5, vy=0.0, wz=0.0)  # keeps pushing forward the whole time
                await asyncio.sleep(1 / 15)
            async with http.get(srv.make_url("/sim/status")) as r:
                st = await r.json()
            await ws.close()
        task.cancel()
        await hub.stop_loops()
        await srv.close()
        return injected, st

    injected, st = asyncio.run(go())
    print("sim result", role, st)
    assert injected is not None
    assert st["moves"] > 50
    assert not st["collided"], st
    assert st["min_clear_m"] > 0.1, st  # brake: zero speed at <= 0.35 m free path, 1.5 m/s^2 decel in the sim
    assert st["pose"][0] > 1.0  # it did drive before the box appeared
    assert abs(st["vel"][0]) < 0.02  # and it is stopped now
