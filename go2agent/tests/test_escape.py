"""go2escape 12-13: a stuck drive gets an escape before a "shut in" report; frontiers / open sectors let the agent
explore a thin map instead of stalling; look_around carries the clearance all round. Sim hub + fake planner +
FakeClaude."""
import asyncio
import json
import math

from go2agent.fakeclaude import FakeClaude, Reply, last_results, text, tool
from go2agent.tests.test_agent_sim import Rig, until

CRATE = {"x": 2.0, "y": 1.5, "w": 0.4, "h": 0.4, "height": 0.4}


def test_report_after_no_path_asks_for_an_escape_once():
    seen = {}

    def script(i, messages, kw):
        res = last_results(messages) if i else []
        if i == 0:
            return Reply(tool("go_to", x=30.0, y=0.0))  # the fake planner: > 25 m = "no path"
        if i == 1:
            return Reply(tool("report", text="shut in"))
        if i == 2:
            seen["nag"] = res[0]
            return Reply(tool("report", text="shut in, no way out"))
        return Reply(text("done"))

    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [CRATE]}, client=FakeClaude(script))
        try:
            await asyncio.sleep(1.0)
            await r.pilot.send(t="agent_task", text="go to the far corner", id="e1")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 30), r.pilot.events()
            assert "Escape first" in seen["nag"] and "look_around" in seen["nag"], seen["nag"]
            assert r.pilot.events("done")[0]["text"] == "shut in, no way out"  # the second report goes through
        finally:
            await r.close()
    asyncio.run(go())


def test_escape_steps_then_report_goes_through_and_look_around_has_clearance():
    seen = {}

    def script(i, messages, kw):
        res = last_results(messages) if i else []
        if i == 0:
            return Reply(tool("go_to", x=30.0, y=0.0))
        if i == 1:
            return Reply(tool("set_tight", on=True), tool("look_around"))
        if i == 2:
            seen["look"] = res
            return Reply(tool("nudge", forward_m=0.2))
        if i == 3:
            return Reply(tool("report", text="tried, no way"))
        return Reply(text("done"))

    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [CRATE]}, client=FakeClaude(script), brake=True)
        try:
            await asyncio.sleep(1.0)
            await r.pilot.send(t="agent_task", text="go to the far corner", id="e2")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 60), r.pilot.events()
            assert r.pilot.events("done")[0]["text"] == "tried, no way"
            clear = [x for x in seen["look"] if x.startswith("Clearance all round now")]
            assert clear, seen["look"]
            sectors = json.loads(clear[0].split("widest first: ", 1)[1])
            assert len(sectors) == 12 and {"bearing_deg", "free_m", "heading_deg"} <= set(sectors[0])
        finally:
            await r.close()
    asyncio.run(go())


def test_thin_map_agent_explores_a_frontier_instead_of_reporting():
    seen = {}

    def script(i, messages, kw):
        res = last_results(messages) if i else []
        if i == 0:
            return Reply(tool("frontiers"))
        if i == 1:
            fr = json.loads(res[0])
            seen["fr"] = fr
            if fr.get("frontiers"):
                tgt = fr["frontiers"][0]
                return Reply(tool("go_to", x=tgt["x"], y=tgt["y"]))
            o = fr["open_sectors"][0]
            a = math.radians(o["heading_deg"])
            return Reply(tool("go_to", x=round(2.0 * math.cos(a), 2), y=round(2.0 * math.sin(a), 2)))
        if i == 2:
            seen["go"] = res[0]
            return Reply(tool("report", text="explored"))
        return Reply(text("done"))

    async def go():
        r = await Rig().start({"start": [0.0, 0.0, 0.0], "boxes": [CRATE]}, client=FakeClaude(script))
        try:
            await asyncio.sleep(1.0)
            await r.pilot.send(t="agent_task", text="the back yard camera saw someone: find them", id="e3")
            assert await until(lambda: r.pilot.events("done") or r.pilot.events("failed"), 60), r.pilot.events()
            fr = seen["fr"]
            assert fr.get("frontiers") or fr.get("open_sectors"), fr
            assert '"result": "arrived"' in seen["go"], seen["go"]
            assert math.hypot(*r.dog()[:2]) > 1.0  # it drove out instead of reporting from the start point
        finally:
            await r.close()
    asyncio.run(go())


def test_camera_view_estimate_falls_back_to_the_hub_store_and_saves_new_ones():
    from go2agent.agent import Agent, Task

    class Hub:
        handlers = []
        posted = []
        frames = []

        async def get_json(self, path, timeout=5.0):
            if path.startswith("/memory/camviews"):
                return {"views": {"watch-back-yard": {"x": -6.3, "y": 11.3, "n": 4, "spread_m": 0.8, "age_s": 2700}}}
            return {"frames": self.frames}

        async def http_json(self, method, path, body=None, timeout=20.0):
            self.posted.append((path, body))
            return 200, {"ok": True}

    h = Hub()
    a = Agent(h, client=object())

    async def go():
        v = await a._cam_view_estimate(Task("w-1", "x"), "watch-back-yard")  # memory wiped: none
        assert (v["x"], v["y"], v["n"]) == (-6.3, 11.3, 4) and "kept across hub restarts" in v["how"]
        assert not h.posted
        h.frames = [{"t": 100.0, "label": "dog", "x": -7.0, "y": -0.3, "pose_frame": "odom"}]
        v = await a._cam_view_estimate(Task("w-2", "x"), "watch-side-yard")
        assert v["n"] == 1 and h.posted and h.posted[0][0] == "/memory/camviews"
        assert h.posted[0][1]["camera"] == "watch-side-yard"
    asyncio.run(go())
