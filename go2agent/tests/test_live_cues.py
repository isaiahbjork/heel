"""Live cue text and which tasks want person cues (go2live 12-13)."""
import asyncio

from go2agent.agent import _cue_text, _wants_people
from go2agent.fakeclaude import Reply, tool
from go2agent.tests.test_agent_sim import Pilot, until
from go2agent.tests.test_midtask import _rig, _texts, _valid


def _results(content):
    return [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]


def test_cue_text_bearing_now_and_cut_off():
    c = {"src": "rider-front", "ts": 0, "conf": 0.8, "bearing_deg": 180, "heading_deg": -90, "range_m": 2.5,
         "range_kind": "cut_off", "x": 1.0, "y": -0.5, "fresh": True, "n": 3, "people": 2}
    s = _cue_text(c, {"x": 1.0, "y": 2.0, "yaw": 0.0})
    assert "LIVE CUE" in s and "looks BACKWARD" in s and "-90 deg from its heading now" in s
    assert "face(yaw_deg=-90)" in s and "or closer" in s and "3 detections merged" in s and "2 people" in s


def test_wants_people():
    T = type("T", (), {})
    t = T()
    t.source, t.text = "person", "go to the gate"
    assert not _wants_people(t)
    t.text = "find the person who walked by"
    assert _wants_people(t)
    t.source, t.text = "watch", "Watch rule 'no cats': a cat"
    assert _wants_people(t)

# the drive / wait behaviour with cues and Watch updates: tests/test_async_drive.py


def test_prompt_allows_the_trespass_warning_only_on_watch_jobs():
    import re

    from go2agent.tools import SYSTEM, TOOLS
    # the lead's wording (5403963cc): only a Watch security job gets the firm warning
    assert "Watch security job: once you have a clear photo of the person, say ONE firm warning" in SYSTEM
    assert "never claim police are coming unless the rule text says police were called" in SYSTEM
    assert SYSTEM.count("private \\\nproperty") + SYSTEM.count("private property") == 1  # said in one place only
    say = next(x for x in TOOLS if x["name"] == "say")["description"]
    assert "Watch security job's trespass warning" in say and "never threatening" in say
    assert not re.search(r"\d{1,2}:\d{2}:\d{2}", SYSTEM)  # cache-stable: no per-task text


def test_say_guard_on_watch_jobs():
    import asyncio

    from go2agent.agent import Agent, Task

    class Hub:
        handlers = []
        said = []

        async def http_json(self, method, path, body):
            self.said.append(body["text"])
            return 200, {"riders": 1}

    a = Agent(Hub(), client=object())
    w = Task("w-1", "Watch rule 'nobody in the yard': a person at (1, 2)", source="watch")

    async def go():
        assert (await a.tool_say(w, "Police are on their way."))[1] is True  # not in the rule text: refused
        assert "said" in await a.tool_say(w, "This is private property. Please leave now.")
        assert "said" in await a.tool_say(w, "This is private property. Please leave now.")
        assert (await a.tool_say(w, "Leave now."))[1] is True  # third line: refused
        p = Task("p-1", "tell the guy at the gate hello", source="person")
        for _ in range(3):
            assert "said" in await a.tool_say(p, "Hello!")  # a person's task: no watch-job limit
        c = Task("w-2", "Watch rule 'intruder, police were called': person", source="watch")
        assert "said" in await a.tool_say(c, "Police have been called. Please leave now.")
    asyncio.run(go())


def test_backfill_done_note_is_one_short_line():
    from go2agent.agent import _backfill_text
    s = _backfill_text({"window_min": 20, "checked": 40, "n": 3,
                        "newest": {"t": 0, "src": "rider-front", "frame": 9}})
    assert s.startswith("Backfill done: 3 person frames in the last 20 min (newest at ") and "looks BACKWARD" in s
    assert _backfill_text({"window_min": 20, "checked": 5, "n": 0, "newest": None}).startswith(
        "Backfill done: 0 person frames in the last 20 min;")
