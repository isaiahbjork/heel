"""clearance (go2agent2): distances for the Claude agent from the brake's obstacle memory. Synthetic walls through the
real Brake/MemGrid, then the sim dog end to end (sim LiDAR -> brake grid -> hub -> agent tool over WS). No real dog."""
import asyncio
import json
import math

import pytest
from aiohttp.test_utils import TestServer

from go2hub import brake as B
from go2hub import clearance
from go2hub.server import Hub
from go2hub.simlink import SimLink
from go2hub.tests.test_brake import P0, around, brake_with, wall_x, wall_y


def test_compute_walls_front_and_left():
    import numpy as np
    b = brake_with(np.vstack((around(), wall_x(1.5, -1.0, 1.0), wall_y(0.6, -1.0, 0.6))))
    c = clearance.compute(b.grid, P0, now=100.0)
    assert c["ok"]
    # front: wall at x 1.5 -> body front 0.35 + clearance 0.08: ~1.07 free, brake stops 0.35 before that
    assert c["front"]["free_m"] == pytest.approx(1.5 - B.HALF_LEN - B.CLEAR, abs=0.06), c["front"]
    assert c["front"]["drive_m"] == pytest.approx(c["front"]["free_m"] - B.STOP_M, abs=0.01)
    assert c["front"]["nearest_m"] == pytest.approx(1.5 - B.HALF_LEN, abs=0.06)
    # left: wall at y 0.6 -> 0.6 - 0.155 - 0.08
    assert c["left"]["free_m"] == pytest.approx(0.6 - B.HALF_WID - B.CLEAR, abs=0.06), c["left"]
    assert c["left"]["nearest_m"] == pytest.approx(0.6 - B.HALF_WID, abs=0.06)
    assert c["right"]["free_m"] is None and c["back"]["free_m"] is None  # nothing within 3 m
    assert c["back"]["drive_m"] is None
    # turned 60 deg left the body runs into the left wall sooner than straight ahead
    h = c["headings"]
    assert h["+60"] < h["+30"] < h["0"] < h["-30"] and h["-60"] is None, h
    # 0.6 m from the centre to the wall: DimOS can turn in place (needs 0.40 m radius)
    assert c["turn_in_place"]["ok"] and c["turn_in_place"]["clear_radius_m"] == pytest.approx(0.6, abs=0.06)
    assert c["nearest"]["dir"] == "left"
    assert c["brake"]["stop_m"] == B.STOP_M and c["tight"] is False


def test_compute_tight_spot_no_turn_and_tight_numbers():
    import numpy as np
    b = brake_with(np.vstack((around(), wall_y(0.32, -1.0, 1.0), wall_y(-0.32, -1.0, 1.0))))
    B.set_tight(True)
    try:
        c = clearance.compute(b.grid, P0, now=100.0, tight=True)
        assert c["tight"] and c["brake"]["stop_m"] == 0.15 and c["brake"]["side_clearance_m"] == 0.03
        assert c["dimos"]["body_width_m"] == 0.36
    finally:
        B.set_tight(False)
    assert not c["turn_in_place"]["ok"] and c["turn_in_place"]["clear_radius_m"] == pytest.approx(0.32, abs=0.06)
    assert c["left"]["free_m"] == pytest.approx(0.32 - B.HALF_WID - 0.03, abs=0.06)
    assert c["front"]["free_m"] is None  # a corridor: straight ahead is open


def test_compute_without_lidar():
    assert clearance.compute(B.Brake().grid, P0)["ok"] is False


def test_sim_scene_through_the_hub_and_the_agent_tool():
    """Sim dog at (0, 0) facing +x, a box 1.5 m ahead (0.4 m deep): front free ~ 1.5 - 0.2 - 0.35 - 0.08."""
    from go2agent.agent import Agent, Task
    from go2agent.hubclient import HubClient
    from go2agent.tests.test_agent_sim import until

    async def go():
        hub = Hub(mode="sim", brake=True)
        hub.link = SimLink({"start": [0.0, 0.0, 0.0], "boxes": [{"x": 1.5, "y": 0.0, "w": 0.4, "h": 0.4, "height": 0.5}]},
                           hub)
        srv = TestServer(hub.app())
        await srv.start_server()
        hub.start_loops()
        tasks = [asyncio.create_task(hub.link.run_forever())]
        hc = HubClient(str(srv.make_url("")).rstrip("/"))
        ag = Agent(hc, client=object())
        stop = asyncio.Event()
        tasks.append(asyncio.create_task(hc.run(stop)))
        try:
            assert await until(lambda: hub.agent.cid and hc.state.get("pose") and hub.brake.grid.ox is not None
                               and hc.grid, 10)
            await asyncio.sleep(0.5)
            t = Task("c1", "how much room?")
            out, err = await ag.tool_clearance(t), False
            if isinstance(out, tuple):
                out, err = out[0], out[1]
            assert not err, out
            c = json.loads(out)
            want = 1.5 - 0.2 - B.HALF_LEN - B.CLEAR
            assert c["front"]["free_m"] == pytest.approx(want, abs=0.08), c["front"]
            assert c["front"]["drive_m"] == pytest.approx(c["front"]["free_m"] - B.STOP_M, abs=0.01)
            assert c["turn_in_place"]["ok"] and c["back"]["free_m"] is None
            assert c["headings"]["+60"] is None or c["headings"]["+60"] > c["headings"]["0"]
            # camera centre column: LiDAR range from the camera (0.30 m ahead) to the box face (1.3 m)
            r = ag._center_range(ag.pose())
            assert r == pytest.approx(1.5 - 0.2 - 0.30, abs=0.08), r
        finally:
            stop.set()
            for k in tasks:
                k.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await hub.stop_loops()
            await srv.close()
    asyncio.run(go())
