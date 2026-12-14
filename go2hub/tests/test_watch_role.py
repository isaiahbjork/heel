"""Role "watch" (external task source, e.g. a Watch camera): agent_task + cancel of its own task, nothing else."""
import asyncio
import json

import aiohttp
from aiohttp.test_utils import TestServer

from go2hub.server import Hub


class Client:
    def __init__(self, ws):
        self.ws, self.msgs = ws, []
        self.task = asyncio.create_task(self._rx())

    async def _rx(self):
        async for m in self.ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                self.msgs.append(json.loads(m.data))

    async def send(self, **kw):
        await self.ws.send_str(json.dumps(kw))

    def of(self, t):
        return [m for m in self.msgs if m.get("t") == t]


async def until(cond, timeout=3.0):
    end = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < end:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return False


async def rig():
    hub = Hub(mode="sim", brake=False)
    srv = TestServer(hub.app())
    await srv.start_server()
    sess = aiohttp.ClientSession()
    url = str(srv.make_url("/ws"))

    async def connect(role, name):
        c = Client(await sess.ws_connect(url))
        await c.send(t="hello", role=role, name=name)
        assert await until(lambda: c.of("hello_ack"))
        return c
    return hub, srv, sess, connect


def test_watch_sends_task_and_is_fenced():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            agent = await connect("agent", "go2agent")
            watch = await connect("watch", "Watch")
            pilot = await connect("pilot", "iPhone")
            assert watch.of("hello_ack")[0]["role"] == "watch"
            # nothing but tasks: a move / take_control / goal / stop from the camera does nothing
            for m in ({"t": "take_control"}, {"t": "move", "vx": 0.5, "vy": 0, "wz": 0}, {"t": "goal", "x": 1, "y": 1},
                      {"t": "estop"}, {"t": "action", "name": "hello"}, {"t": "map_new"}):
                await watch.send(**m)
            await asyncio.sleep(0.2)
            assert hub.safety.controller is None and not hub.safety.estop
            # a task goes to the agent, from the camera
            await watch.send(t="agent_task", id="w-1", chat="watch-1", text="Watch camera saw a cat at (5.0, 2.0)")
            assert await until(lambda: agent.of("agent_task"))
            at = agent.of("agent_task")[0]
            assert at["id"] == "w-1" and at["from"] == "Watch" and at["role"] == "watch" and "cat" in at["text"]
            assert hub.agent.armed and hub.agent.task_src is not None
            # a newer sighting while Watch's own job runs (they moved to another camera): live news for that job
            await watch.send(t="agent_task", id="w-2", chat="watch-2", text="Watch camera Back yard saw a person")
            assert await until(lambda: len(agent.of("agent_task")) == 2)
            up = agent.of("agent_task")[1]
            assert up["id"] == "w-2" and up["watch_update"] is True and up["role"] == "watch"
            assert hub.agent.armed and hub.agent.task_id == "w-1"
            # events reach the camera
            await agent.send(t="agent_event", id="w-1", kind="say", text="walking over")
            assert await until(lambda: any(e.get("kind") == "say" for e in watch.of("agent_event")))
            # the camera can cancel its own task
            await watch.send(t="agent_cancel")
            assert await until(lambda: agent.of("agent_cancel"))
            assert not hub.agent.armed
            # but not a person's task
            await pilot.send(t="agent_task", id="p-1", text="go to the door")
            assert await until(lambda: len(agent.of("agent_task")) == 3)
            assert agent.of("agent_task")[2]["role"] == "pilot"
            # a camera never queues into a person's task
            await watch.send(t="agent_task", id="w-3", chat="watch-3", text="again")
            assert await until(lambda: any(e.get("id") == "w-3" and e["kind"] == "failed" for e in watch.of("agent_event")))
            assert len(agent.of("agent_task")) == 3
            await watch.send(t="agent_cancel")
            assert await until(lambda: any("own task" in (e.get("text") or "") for e in watch.of("agent_event")))
            assert hub.agent.armed and len(agent.of("agent_cancel")) == 1
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())


def test_watch_needs_the_pairing_code_when_required():
    async def go():
        hub, srv, sess, connect = await rig()
        try:
            hub.safety.pair_code = "123456"
            w = await connect("watch", "Watch")
            assert w.of("hello_ack")[0]["role"] == "viewer"
            await w.send(t="agent_task", id="w-9", text="x")
            assert await until(lambda: any(e["kind"] == "failed" for e in w.of("agent_event")))
            c = Client(await sess.ws_connect(str(srv.make_url("/ws"))))
            await c.send(t="hello", role="watch", name="Watch", code="123456")
            assert await until(lambda: c.of("hello_ack"))
            assert c.of("hello_ack")[0]["role"] == "watch"
        finally:
            await sess.close()
            await srv.close()
    asyncio.run(go())
