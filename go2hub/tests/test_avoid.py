"""Obstacle-avoid routing, switch gating, state field."""
import asyncio
import json

import aiohttp
from aiohttp.test_utils import TestServer

from go2hub import fakecap
from go2hub.config import sport_table
from go2hub.link import AVOID_TOPIC, SPORT_TOPIC, ReplayLink, parse_enable, route
from go2hub.server import Hub

CMDS = sport_table("normal")


def test_route_sport():
    assert route("Move", {"x": 0.1, "y": 0, "z": 0.2}, CMDS, "sport") == [(SPORT_TOPIC, 1008, {"x": 0.1, "y": 0, "z": 0.2})]
    assert route("ApiControl", {"on": True}, CMDS, "sport") == []


def test_route_avoid():
    assert route("Move", {"x": 0.1, "y": 0.0, "z": 0.2}, CMDS, "avoid") == [
        (AVOID_TOPIC, 1003, {"x": 0.1, "y": 0.0, "yaw": 0.2, "mode": 0})]
    assert [w[:2] for w in route("StopMove", None, CMDS, "avoid")] == [(AVOID_TOPIC, 1003), (SPORT_TOPIC, 1003)]
    assert route("ApiControl", {"on": True}, CMDS, "avoid") == [(AVOID_TOPIC, 1004, {"is_remote_commands_from_api": True})]
    assert route("AvoidSwitch", {"enable": False}, CMDS, "sport") == [(AVOID_TOPIC, 1001, {"enable": False})]
    assert route("Damp", None, CMDS, "avoid") == [(SPORT_TOPIC, 1001, None)]


def test_parse_enable():
    assert parse_enable({"data": json.dumps({"enable": True})}) is True
    assert parse_enable({"code": 0, "data": {"enable": False}}) is False
    assert parse_enable({"data": "x"}) is None


def test_auto_move_via():
    link = ReplayLink("x", None)
    assert link.move_via == "sport"
    link.avoid = True
    assert link.move_via == "avoid"
    link.move_via_opt = "sport"
    assert link.move_via == "sport"


def _hub(cap, code=None, avoid=True):
    hub = Hub(mode="replay", pair_code=code, brake=False)
    link = ReplayLink(cap, hub, avoid=avoid)
    hub.link = link
    return hub, link


def test_wire_avoid(tmp_path):
    cap = str(fakecap.write(tmp_path / "f.cap", seconds=3))

    async def go(code):
        hub, link = _hub(cap, code)
        srv = TestServer(hub.app())
        await srv.start_server()
        hub.start_loops()
        task = asyncio.create_task(link.run_forever())
        try:
            async with aiohttp.ClientSession() as http:
                ws = await http.ws_connect(srv.make_url("/ws"))
                await ws.send_json({"t": "hello", "name": "phone", "role": "pilot", "code": code})
                await asyncio.sleep(0.3)
                link.wire.clear()  # drop the link-up StopMove
                await ws.send_json({"t": "take_control"})
                await ws.send_json({"t": "move", "vx": 0.2, "vy": 0, "wz": 0})
                await asyncio.sleep(0.5)  # lease expires
                await ws.send_json({"t": "set_avoid", "enable": False})
                await asyncio.sleep(0.2)
                h = await (await http.get(srv.make_url("/health"))).json()
                await ws.close()
                await asyncio.sleep(0.1)
                return link, h
        finally:
            task.cancel()
            await hub.stop_loops()
            await srv.close()

    link, h = asyncio.run(go("246810"))
    w = [x[:2] for x in link.wire]
    assert w[0] == (AVOID_TOPIC, 1004)  # take control -> UseRemoteCommandFromApi(true)
    assert w[1] == (AVOID_TOPIC, 1003) and link.wire[1][2]["x"] == 0.2  # move via avoid MOVE
    k = w.index((SPORT_TOPIC, 1003))  # lease expiry: avoid MOVE 0 then sport StopMove
    assert w[k - 1] == (AVOID_TOPIC, 1003) and link.wire[k - 1][2]["x"] == 0.0
    assert (AVOID_TOPIC, 1001) in w and link.avoid is False and h["avoid"] is False
    # after the switch went off, auto routes by sport: release goes nowhere on the avoid topic
    assert h["move_via"] == "sport"

    # no pairing (code not required): set_avoid refused
    link, h = asyncio.run(go(None))
    assert (AVOID_TOPIC, 1001) not in [x[:2] for x in link.wire] and h["avoid"] is True


def test_route_joystick():
    from go2hub.link import JOY_FULL, JOY_TOPIC, joy

    (t, api, p), = route("Move", {"x": 0.5, "y": 0.3, "z": 1.0}, CMDS, "joystick")
    assert t == JOY_TOPIC and api is None
    assert p == {"lx": round(-0.3 / JOY_FULL["vy"], 4), "ly": round(0.5 / JOY_FULL["vx"], 4),
                 "rx": round(1.0 / JOY_FULL["wz"], 4), "ry": 0.0, "keys": 0}
    assert joy(9, -9, -9) == {"lx": 1.0, "ly": 1.0, "rx": -1.0, "ry": 0.0, "keys": 0}
    stop = route("StopMove", None, CMDS, "joystick")
    assert stop[0] == (JOY_TOPIC, None, joy(0, 0, 0)) and stop[1][:2] == (SPORT_TOPIC, 1003)
    assert route("ApiControl", {"on": True}, CMDS, "joystick") == []
