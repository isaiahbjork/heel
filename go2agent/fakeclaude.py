"""A stand-in for the Anthropic client (tests, and `python -m go2agent --fake` for app work without a key or cost).
Never calls the network.

`FakeClaude(script)`: `script(i, messages, kwargs) -> Reply` decides each turn. `ScriptedSearch` is a plain search
policy over the real tool results: detect -> map_image -> look_around -> (detector hit? approach 1 m, camera_frames,
report found) else go_to the next viewpoint of a fixed list -> look_around ... -> report not found. It reads the
tool results the agent produced, so it exercises the same code path as Claude would.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace as NS


def text(t):
    return NS(type="text", text=t)


def tool(name, /, **inp):
    tool._n = getattr(tool, "_n", 0) + 1
    return NS(type="tool_use", id=f"toolu_fake{tool._n}", name=name, input=inp)


class Reply:
    def __init__(self, *blocks, stop_reason=None):
        self.content = list(blocks)
        self.stop_reason = stop_reason or ("tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn")
        self.usage = NS(input_tokens=1200, cache_read_input_tokens=3000, cache_creation_input_tokens=0, output_tokens=150)
        self.stop_details = None


class _Messages:
    def __init__(self, owner):
        self.owner = owner

    async def create(self, **kw):
        o = self.owner
        o.calls.append(kw)
        if o.delay:
            import asyncio
            await asyncio.sleep(o.delay)
        return o.script(len(o.calls) - 1, kw["messages"], kw)


class FakeClaude:
    def __init__(self, script, delay: float = 0.0):
        self.script = script
        self.delay = delay
        self.calls: list[dict] = []
        self.beta = NS(messages=_Messages(self))
        self.messages = self.beta.messages


def last_results(messages) -> list[str]:
    """Text of the tool_result blocks in the last user message."""
    m = messages[-1]
    out = []
    for b in m["content"] if isinstance(m["content"], list) else []:
        if isinstance(b, dict) and b.get("type") == "tool_result":
            c = b.get("content")
            if isinstance(c, str):
                out.append(c)
            else:
                out.extend(x.get("text", "") for x in c or [] if isinstance(x, dict) and x.get("type") == "text")
    return out


def live_frames(messages) -> list[dict]:
    """The JSON of every frame label in the last tool results (camera_frames / look_around / detector hit)."""
    out = []
    for r in last_results(messages):
        if "{" in r and "frame_id" in r:
            try:
                out.append(json.loads(r[r.index("{"):]))
            except ValueError:
                pass
    return out


HIT_RE = re.compile(r"candidate at about \((-?[\d.]+), (-?[\d.]+)\)")


class ScriptedSearch:
    """Search policy for the fake client. viewpoints: [(x, y), ...] tried in order."""

    def __init__(self, target_words: str, viewpoints=((2.0, 0.0), (0.0, 2.0), (-2.0, 0.0), (0.0, -2.0))):
        self.target = target_words
        self.vps = list(viewpoints)
        self.state = "start"
        self.hit = None

    def __call__(self, i, messages, kw):
        res = " ".join(last_results(messages)) if i else ""
        m = HIT_RE.search(res)
        if m and self.state not in ("approach", "check"):
            self.hit = (float(m.group(1)), float(m.group(2)))
            self.state = "approach"
            return Reply(text(f"Looks like the {self.target}. Approaching."),
                         tool("go_to", x=self.hit[0], y=self.hit[1], stop_m=1.0))
        if self.state == "start":
            self.state = "map"
            return Reply(text("Setting the detector and looking at the map."), tool("detect", text=self.target))
        if self.state == "map":
            self.state = "look"
            return Reply(tool("map_image"))
        if self.state == "look":
            self.state = "next"
            return Reply(tool("look_around"))
        if self.state == "next":
            if not self.vps:
                self.state = "done"
                return Reply(tool("report", text=f"Did not find the {self.target} at the viewpoints I tried."))
            x, y = self.vps.pop(0)
            self.state = "look"
            return Reply(text(f"Next viewpoint ({x}, {y})."), tool("go_to", x=x, y=y, plan=[{"x": a, "y": b} for a, b in self.vps]))
        if self.state == "approach":
            self.state = "check"
            return Reply(tool("camera_frames", n=1))
        if self.state == "check":
            fr = live_frames(messages)
            fid, px = None, None
            for f in reversed(fr):
                if f.get("detector"):
                    b = f["detector"][0]["bbox"]
                    fid, px = f["frame_id"], [round((b[0] + b[2]) / 2), round(b[3])]
                    break
            if fid is None:
                self.state = "done"
                return Reply(tool("report", text=f"Lost the {self.target} after the approach."))
            self.state = "locate"
            self.cite = (fid, px)
            return Reply(tool("locate", frame=fid, px=px))
        if self.state == "locate":
            self.state = "done"
            m = json.loads(last_results(messages)[0])
            fid, px = self.cite
            return Reply(tool("report", text=f"Found the {self.target}, {m['dist_m']} m from the dog.",
                              found={"frame": fid, "px": px}))
        return Reply(text("done"))


def demo_script(task_text: str):
    """`--fake`: a ScriptedSearch for whatever the task names."""
    return ScriptedSearch(task_text)
