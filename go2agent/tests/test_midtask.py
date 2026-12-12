"""Mid-task messages (go2agent2): The user writes again in the SAME chat while a task runs -> the hub forwards it as a
follow-up (not "busy"), the agent echoes it (agent_event kind "user", queued) and Claude gets it right after the current
tool call, as user text next to the tool_results (history stays valid and append-only). Sim hub + fake planner +
FakeClaude: no API calls, no real dog."""
import asyncio

from go2agent.fakeclaude import FakeClaude, Reply, text, tool
from go2agent.tests.test_agent_sim import Rig, until


def _valid(messages):
    """Roles alternate from user; every assistant tool_use is answered by a tool_result in the next user message,
    tool_results first."""
    assert messages[0]["role"] == "user"
    for a, b in zip(messages, messages[1:]):
        assert a["role"] != b["role"], [m["role"] for m in messages]
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        ids = [b["id"] for b in m["content"] if b.get("type") == "tool_use"]
        if not ids:
            continue
        nxt = messages[k + 1]["content"]
        got = [b["tool_use_id"] for b in nxt if b.get("type") == "tool_result"]
        assert got == ids, (ids, got)
        kinds = [b["type"] for b in nxt]
        assert kinds[:len(ids)] == ["tool_result"] * len(ids), kinds


async def _rig(script, delay=0.0):
    """Sim rig with a live camera (the sim renders frames a moment after start)."""
    r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [{"x": 2.0, "y": 0.0, "w": 0.3, "h": 0.3, "height": 0.5}]},
                          client=FakeClaude(script, delay=delay))
    for _ in range(50):
        if await r.hc.camera_jpeg(640):
            break
        await asyncio.sleep(0.1)
    return r


def _texts(content):
    return [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]


def test_message_while_working_is_delivered_after_the_running_tool():
    snap = []

    def script(i, messages, kw):
        snap.append([dict(m, content=list(m["content"])) for m in messages])
        if i == 0:  # a slow tool (4 frames, ~1.2 s) then a second call in the same turn
            return Reply(text("Looking."), tool("camera_frames", n=4), tool("places"))
        return Reply(tool("report", text="Stopped as asked; I saw the floor."))

    async def go():
        r = await _rig(script)
        try:
            await r.pilot.send(t="agent_task", text="what's around you?", id="m1", chat="chat-M")
            assert await until(lambda: r.agent.task is not None and r.agent.task.step == "camera_frames", 10)
            await r.pilot.send(t="agent_task", text="stop and tell me what you see", id="m2", chat="chat-M")
            assert await until(lambda: r.pilot.events("done"), 15)
            # echo, no "busy" refusal
            u = r.pilot.events("user")
            assert u and u[0]["msg"] == "m2" and u[0]["queued"] is True and u[0]["chat"] == "chat-M", u
            assert u[0]["text"] == "stop and tell me what you see"
            assert not r.pilot.events("failed"), r.pilot.events("failed")
            # call 2 saw: camera_frames result (ran fully), places NOT run, then the user's text, all in one user turn
            m = snap[1]
            last = m[-1]["content"]
            assert [b["type"] for b in last][:2] == ["tool_result", "tool_result"]
            assert not last[0].get("is_error") and any(x.get("type") == "image" for x in last[0]["content"])
            assert last[1]["is_error"] and "the user sent a message" in last[1]["content"]
            assert any("stop and tell me what you see" in t and "msg m2" in t for t in _texts(last)), last
            _valid(m)
            _valid(r.agent.chats.load("chat-M")["messages"])
            # one task, one done; the hub is disarmed after it
            assert len(r.pilot.events("done")) == 1 and r.pilot.events("done")[0]["id"] == "m1"
            assert await until(lambda: not r.hub.agent.armed, 3)
            # stored in the chat history (for agent_chat_get)
            kinds = [e["kind"] for e in r.agent.chats.events("chat-M")] if hasattr(r.agent.chats, "events") else None
            if kinds is not None:
                assert kinds.count("user") == 2
        finally:
            await r.close()
    asyncio.run(go())


def test_message_during_a_model_call_without_tools_keeps_the_task_going():
    snap = []

    def script(i, messages, kw):
        snap.append([dict(m, content=list(m["content"])) for m in messages])
        if i == 0:
            return Reply(text("I think it's the kitchen."))  # end_turn, no tools
        return Reply(tool("report", text="Checked the hall instead."))

    async def go():
        r = await _rig(script, delay=0.8)
        try:
            await r.pilot.send(t="agent_task", text="where's the ball?", id="k1", chat="chat-K")
            assert await until(lambda: r.agent.task is not None and r.agent.task.step == "thinking", 5)
            await r.pilot.send(t="agent_task", text="check the hall", id="k2", chat="chat-K")
            assert await until(lambda: r.pilot.events("done"), 10)
            assert len(snap) == 2 and any("check the hall" in t for t in _texts(snap[1][-1]["content"]))
            assert r.pilot.events("done")[0]["text"] == "Checked the hall instead."
            _valid(snap[1])
        finally:
            await r.close()
    asyncio.run(go())


def test_message_after_the_last_tool_becomes_the_next_task_and_rearms_the_hub():
    snap = []

    def script(i, messages, kw):
        snap.append([dict(m, content=list(m["content"])) for m in messages])
        if i == 0:
            return Reply(tool("report", text="first answer"))
        return Reply(tool("report", text="second answer"))

    async def go():
        r = await _rig(script)
        orig = r.agent.tool_report
        sent = {}

        async def report_then_message(t, **a):  # the message lands while report runs (race: too late for Claude)
            if not sent:
                sent[1] = True
                await r.pilot.send(t="agent_task", text="and the garage?", id="g2", chat="chat-G")
                assert await until(lambda: r.agent.task.inbox, 3)
            return await orig(t, **a)
        r.agent.tool_report = report_then_message
        try:
            await r.pilot.send(t="agent_task", text="is the door open?", id="g1", chat="chat-G")
            assert await until(lambda: len(r.pilot.events("done")) == 2, 10)
            d = r.pilot.events("done")
            assert [e["id"] for e in d] == ["g1", "g2"] and all(e["chat"] == "chat-G" for e in d)
            # the second task continued the same conversation with the queued text
            assert any("and the garage?" in t and "Follow-up" in t for t in _texts(snap[1][-1]["content"]))
            _valid(snap[1])
            # the hub re-armed for g2 while it ran (its goals would be accepted), then disarmed
            assert await until(lambda: not r.hub.agent.armed, 3)
            assert "g2" not in r.hub.agent.followups
        finally:
            await r.close()
    asyncio.run(go())


def test_other_chat_while_working_is_busy_and_cancel_drops_queued():
    def script(i, messages, kw):
        return Reply(tool("camera_frames", n=4))

    async def go():
        r = await _rig(script)
        try:
            await r.pilot.send(t="agent_task", text="look", id="b1", chat="chat-B")
            assert await until(lambda: r.agent.task is not None and r.agent.task.step == "camera_frames", 10)
            await r.pilot.send(t="agent_task", text="other thing", id="x1", chat="chat-X")
            assert await until(lambda: r.pilot.events("failed"), 3)
            assert "another chat" in r.pilot.events("failed")[0]["text"]
            await r.pilot.send(t="agent_task", text="also this", id="b2", chat="chat-B")
            assert await until(lambda: r.pilot.events("user"), 3)
            assert "b2" in r.hub.agent.followups
            await r.pilot.send(t="agent_cancel")
            assert await until(lambda: r.pilot.events("cancelled"), 5)
            assert not r.hub.agent.followups and not r.hub.agent.armed
            await asyncio.sleep(0.5)
            assert r.agent.task.inbox == [] or not r.agent.working()  # nothing starts after a Cancel
            assert not r.agent.working()
        finally:
            await r.close()
    asyncio.run(go())
