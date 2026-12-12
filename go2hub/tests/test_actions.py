"""Actions catalog (go2hub/actions.py): table coverage, routing, the allow-list
and reply codes through the wire against the replay fake dog."""
import asyncio
import json

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from go2hub import actions, fakecap
from go2hub.link import ReplayLink
from go2hub.server import Hub

ALIASES = {("FingerHeart", "Heart"), ("Handstand", "HandStand")}


def test_every_table_name_is_covered():
    t = actions.tables()
    assert len(t["normal"]) == 49 and len(t["mcf"]) == 43
    covered_n = {c.normal for c in actions.CATALOG} | set(actions.INTERNAL) | actions.QUERIES
    covered_m = {c.mcf for c in actions.CATALOG} | set(actions.INTERNAL) | actions.QUERIES
    assert set(t["normal"]) - covered_n == set()
    assert set(t["mcf"]) - covered_m == set()
    for c in actions.CATALOG:
        assert c.normal is None or c.normal in t["normal"], c.name
        assert c.mcf is None or c.mcf in t["mcf"], c.name
        assert c.category in actions.CATEGORIES and c.risk in actions.RISKS
        assert c.normal or c.mcf


def test_shared_ids_mean_the_same_thing():
    """Fallback to the other table's id is safe only if no id means two different things."""
    t = actions.tables()
    inv_m = {}
    for k, v in t["mcf"].items():
        inv_m.setdefault(v, set()).add(k)
    for k, v in t["normal"].items():
        for km in inv_m.get(v, ()):
            assert k == km or (k, km) in ALIASES, (v, k, km)


def test_risk_levels():
    danger = {c.name for c in actions.CATALOG if c.risk == "danger"}
    assert danger == {"front_flip", "back_flip", "left_flip", "right_flip", "handstand", "back_stand", "stand_out",
                      "standup_1050"}
    for n in ("stand", "lie_down", "sit_down", "hello", "stretch", "dance1", "dance2", "pose", "speed_level",
              "body_height"):
        assert actions.BY_NAME[n].risk == "safe"
    for n in ("static_walk", "trot_run", "front_jump", "front_pounce", "free_jump"):
        assert actions.BY_NAME[n].risk == "caution"


def test_params_build():
    c = actions.BY_NAME["speed_level"]
    assert c.build({"level": 1})[0] == {"data": 1}
    assert c.build(None)[0] == {"data": 0}
    with pytest.raises(ValueError):
        c.build({"level": 5})
    with pytest.raises(ValueError):
        c.build({"level": True})
    with pytest.raises(ValueError):
        c.build({"nope": 1})
    assert actions.BY_NAME["body_height"].build({"height": -0.1})[0] == {"data": -0.1}
    with pytest.raises(ValueError):
        actions.BY_NAME["body_height"].build({"height": 0.2})
    assert actions.BY_NAME["euler"].build({"pitch": 0.2})[0] == {"x": 0.0, "y": 0.2, "z": 0.0}
    assert actions.BY_NAME["front_flip"].build(None)[0] == {"data": True}
    assert actions.BY_NAME["hello"].build(None)[0] is None
    assert actions.BY_NAME["handstand"].build({"on": False})[0] == {"data": False}


@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    return str(fakecap.write(tmp_path_factory.mktemp("cap") / "fake.cap", seconds=4))


async def _start(cap):
    hub = Hub(mode="replay", brake=False)
    link = ReplayLink(cap, hub)
    hub.link = link
    srv = TestServer(hub.app())
    await srv.start_server()
    hub.start_loops()
    task = asyncio.create_task(link.run_forever())
    return hub, link, srv, task


async def _results(ws, seconds):
    out = []
    end = asyncio.get_running_loop().time() + seconds
    while (left := end - asyncio.get_running_loop().time()) > 0:
        try:
            m = await ws.receive(timeout=left)
        except asyncio.TimeoutError:
            break
        if m.type == aiohttp.WSMsgType.TEXT:
            d = json.loads(m.data)
            if d["t"] == "action_result":
                out.append(d)
    return out


def test_actions_over_ws(cap, monkeypatch):
    monkeypatch.setenv("GO2HUB_REPLAY_REJECT", "dance2:3205")

    async def go():
        hub, link, srv, task = await _start(cap)
        try:
            async with aiohttp.ClientSession() as http:
                phone = await http.ws_connect(srv.make_url("/ws"))
                viewer = await http.ws_connect(srv.make_url("/ws"))
                await phone.send_json({"t": "hello", "name": "phone", "role": "pilot"})
                await viewer.send_json({"t": "hello", "name": "watch", "role": "viewer"})
                await asyncio.sleep(0.3)

                # nobody in control: refused
                await phone.send_json({"t": "action", "name": "hello", "id": 1})
                r = await _results(phone, 0.3)
                assert r[-1]["status"] == "refused" and r[-1]["reason"] == "not in control" and r[-1]["id"] == 1

                await phone.send_json({"t": "take_control"})
                await asyncio.sleep(0.1)
                link.sent.clear()

                # safe trick: running then done (code 0, MCF id), broadcast to the viewer too
                await phone.send_json({"t": "action", "name": "hello"})
                r = await _results(phone, 0.5)
                assert [x["status"] for x in r] == ["running", "done"]
                assert r[-1]["code"] == 0 and r[-1]["api_id"] == 1016 and r[-1]["table"] == "mcf"
                rv = await _results(viewer, 0.1)
                assert rv and rv[-1]["name"] == "hello"
                assert link.wire[-1] == ("rt/api/sport/request", 1016, None)

                # MCF-only id
                await phone.send_json({"t": "action", "name": "trot_run"})
                r = await _results(phone, 0.5)
                assert r[-1]["status"] == "done" and r[-1]["api_id"] == 1062

                # normal-only command: sent with the normal id, fake MCF dog says 3203 -> unsupported
                await phone.send_json({"t": "action", "name": "wiggle_hips"})
                r = await _results(phone, 0.5)
                assert r[-1]["status"] == "rejected" and r[-1]["code"] == 3203 and r[-1]["api_id"] == 1033
                lst = await (await http.get(srv.make_url("/actions"))).json()
                by = {i["name"]: i for i in lst["items"]}
                assert by["wiggle_hips"]["supported"] is False and by["hello"]["supported"] is True
                assert by["front_flip"]["supported"] is None and lst["table"] == "mcf"
                assert lst["pinned"] == ["stand", "lie_down", "sit_down"]
                assert by["wiggle_hips"]["last"]["code"] == 3203

                # forced refusal code (dog busy etc.): rejected but not greyed out
                await phone.send_json({"t": "action", "name": "dance2"})
                r = await _results(phone, 0.5)
                assert r[-1]["status"] == "rejected" and r[-1]["code"] == 3205
                lst = await (await http.get(srv.make_url("/actions"))).json()
                assert {i["name"]: i for i in lst["items"]}["dance2"]["supported"] is None

                # danger needs confirm
                n = len(link.wire)
                await phone.send_json({"t": "action", "name": "back_flip"})
                r = await _results(phone, 0.3)
                assert r[-1]["status"] == "refused" and r[-1]["reason"] == "confirm required"
                assert len(link.wire) == n
                await phone.send_json({"t": "action", "name": "back_flip", "confirm": True})
                r = await _results(phone, 0.5)
                assert r[-1]["status"] == "done" and link.wire[-1] == ("rt/api/sport/request", 2043, {"data": True})
                assert hub.actions.fall_check_suspended()

                # toggle: handstand on needs confirm, off does not; state tracked
                await phone.send_json({"t": "action", "name": "handstand", "params": {"on": True}, "confirm": True})
                await _results(phone, 0.4)
                assert hub.actions.toggles["handstand"] is True
                hub.actions.grace_until = 0
                assert hub.actions.fall_check_suspended()  # while the handstand is on
                hub.actions.toggle_t["handstand"] -= 31
                assert not hub.actions.fall_check_suspended()  # not forever
                hub.actions.toggle_t["handstand"] += 31
                await phone.send_json({"t": "action", "name": "handstand", "params": {"on": False}})
                r = await _results(phone, 0.4)
                assert r[-1]["status"] == "done" and hub.actions.toggles["handstand"] is False

                # bad params: refused, nothing sent
                n = len(link.wire)
                await phone.send_json({"t": "action", "name": "speed_level", "params": {"level": 9}})
                r = await _results(phone, 0.3)
                assert r[-1]["status"] == "refused" and len(link.wire) == n
                await phone.send_json({"t": "action", "name": "speed_level", "params": {"level": -1}})
                r = await _results(phone, 0.4)
                assert r[-1]["status"] == "done" and link.wire[-1][2] == {"data": -1}

                # legacy names still work through the hub's own path
                link.sent.clear()
                await phone.send_json({"t": "action", "name": "stand"})
                await phone.send_json({"t": "action", "name": "sit"})
                await phone.send_json({"t": "action", "name": "lie_down"})
                r = await _results(phone, 0.3)
                assert [x["status"] for x in r] == ["sent"] * 3
                assert [x for _, x, _ in link.sent] == ["StandUp", "StandDown", "StandDown"]

                # a move in progress is stopped first
                link.sent.clear()
                await phone.send_json({"t": "move", "vx": 0.2, "vy": 0, "wz": 0})
                await asyncio.sleep(0.05)
                await phone.send_json({"t": "action", "name": "stretch"})
                await asyncio.sleep(0.3)
                names = [x for _, x, _ in link.sent]
                assert "StopMove" in names and names[-1] == "api:1017" and not hub.safety.moving

                # viewer: refused
                await viewer.send_json({"t": "action", "name": "hello"})
                r = await _results(viewer, 0.3)
                assert r[-1]["status"] == "refused"

                # kill latched: refused (recovery too, clear first)
                await viewer.send_json({"t": "estop"})
                await asyncio.sleep(0.1)
                for name in ("hello", "recovery"):
                    await phone.send_json({"t": "action", "name": name})
                    r = await _results(phone, 0.3)
                    assert r[-1]["status"] == "refused" and "kill" in r[-1]["reason"]
                await phone.send_json({"t": "clear_estop"})

                # stop / fallen latches (go2dimos lane's fields), read by getattr
                await asyncio.sleep(0.1)
                hub.safety.fallen = True
                await phone.send_json({"t": "action", "name": "hello"})
                r = await _results(phone, 0.3)
                assert r[-1]["status"] == "refused" and r[-1]["reason"].startswith("fallen")
                await phone.send_json({"t": "action", "name": "recovery"})
                r = await _results(phone, 0.3)
                assert r[-1]["status"] == "sent"
                hub.safety.fallen = False
                await phone.send_json({"t": "stop"})
                await asyncio.sleep(0.1)
                assert hub.safety.stopped
                await phone.send_json({"t": "action", "name": "hello"})
                r = await _results(phone, 0.3)
                assert r[-1]["reason"] == "stop is latched"
                for name in ("stand", "lie_down", "sit_down"):  # repositioning stays allowed while stopped
                    await phone.send_json({"t": "action", "name": name})
                    r = await _results(phone, 0.4)
                    assert r[-1]["status"] in ("sent", "done"), (name, r[-1])
                await phone.send_json({"t": "clear_estop"})

                # unknown name
                await phone.send_json({"t": "action", "name": "fly"})
                r = await _results(phone, 0.3)
                assert r[-1]["status"] == "refused" and r[-1]["reason"] == "unknown action"
                await phone.close()
                await viewer.close()
        finally:
            task.cancel()
            await hub.stop_loops()
            await srv.close()
    asyncio.run(go())


def test_real_link_read_only_blocks_actions():
    from go2hub.link import RealLink

    class Sink:
        def on_link(self, up):
            pass

    link = RealLink("192.0.2.1", None, Sink(), allow_motion=False)
    out = asyncio.run(link.sport_request(1016, None))
    assert out["status"] == "blocked" and link.blocked == 1


def test_fall_check_skipped_while_suspended(cap):
    async def go():
        hub = Hub(mode="replay", brake=False)
        hub.link = ReplayLink(cap, hub)
        tilted = {"imu_state": {"rpy": [1.4, 0.0, 0.0]}, "body_height": 0.3, "mode": 1}
        hub.actions.grace_until = 1e12  # a flip was just commanded
        for _ in range(20):
            hub._check_fall(tilted)
            await asyncio.sleep(0.03)
        assert not hub.safety.fallen
        hub.actions.grace_until = 0  # flip over, still on its back: the fall check fires
        for _ in range(20):
            hub._check_fall(tilted)
            await asyncio.sleep(0.03)
        assert hub.safety.fallen
    asyncio.run(go())
