"""The agent: one task at a time from the hub (`agent_task`), a Claude tool loop, events out (`agent_event`).

Loop: messages.create (claude-opus-5-5, adaptive thinking, effort medium, cached system + tools) -> run the
tool_use blocks in order (cancel is checked before every call and tool, and every 0.25-0.5 s inside go_to /
look_around) -> one user message with all tool_results -> again, until `report` or end_turn or a budget runs out.

Ends a task at once: agent_cancel from the hub (pilot Cancel, stick touch / take_control, Stop, Kill), state with
stop / estop / fallen. On any end the agent sends cancel_goal so DimOS stops.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import chats as chatstore
from . import detector, locate, mapimg
from .hubclient import HubClient, resize_jpeg
from .tools import SYSTEM, TOOLS

log = logging.getLogger("go2agent")

MODEL = "claude-opus-5-5"  # one model for every call (planning, ranking, confirmation)
EFFORT = os.environ.get("GO2AGENT_EFFORT", "medium")
KEY_PATH = Path(os.environ.get("GO2AGENT_KEY_FILE", str(Path.home() / ".anthropic_api_key")))
# Server-side refusal fallback would re-run a declined request on ANOTHER model: off, so every call stays on MODEL.
FALLBACKS = False
MAX_VIEWPOINTS = int(os.environ.get("GO2AGENT_MAX_VIEWPOINTS", "8"))
MAX_CALLS = int(os.environ.get("GO2AGENT_MAX_CALLS", "20"))
LOOK_STEPS = 5
HIT_SCORE = 0.45  # detector score that pauses a drive
FULL_W = 1280  # camera frames are fetched and stored at the source resolution (Go2 front camera 1280x720)
VIEW_W = 1024  # what Claude sees: ~790 image tokens per 1024x576 frame (640x360 was ~310)
HERE_M = 1.5  # found within this of the dog: found.here true (the app hides "Go here")
LIVE_MAX_S = 120.0  # a frame older than this is not "in view now", even if this task took it
PLANNER_NAME = os.environ.get("GO2AGENT_PLANNER_NAME", "DimOS")


def read_key(path: Path = None) -> str | None:
    """The Anthropic key from ~/.anthropic_api_key (None when absent/empty). Never logged."""
    path = path or KEY_PATH
    try:
        k = path.read_text().strip()
    except OSError:
        return None
    if not k:
        return None
    try:
        if path.stat().st_mode & 0o077:
            log.warning("%s is readable by others: chmod 600 it", path)
    except OSError:
        pass
    return k


def make_client(key: str):
    import anthropic

    return anthropic.AsyncAnthropic(api_key=key, max_retries=3, timeout=180.0)


def _b64(b: bytes) -> str:
    return base64.standard_b64encode(b).decode()


def img_block(data: bytes, media="image/jpeg") -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": _b64(data)}}


def thumb(jpeg: bytes, w: int = 640) -> str:
    return _b64(resize_jpeg(jpeg, w, quality=80))


class Cancelled(Exception):
    pass


@dataclass
class Task:
    id: object
    text: str
    chat: str = ""
    target: detector.Target | None = None
    calls: int = 0
    step: str = ""
    viewpoints: list = field(default_factory=list)  # visited / sent: {x, y, n}
    planned: list = field(default_factory=list)  # Claude's remaining ranked list
    mem_hits: list = field(default_factory=list)
    paused_at: list = field(default_factory=list)  # (x, y) of detector hits already shown to Claude
    found: dict | None = None
    last_frame: bytes | None = None  # the latest camera frame as Claude sees it (VIEW_W)
    last_full: bytes | None = None  # the same frame at full resolution (stored in memory, used by camera_zoom)
    seen_frame: bytes | None = None  # frame of the last detector hit
    seen_fid: object = None  # its camera-memory frame id
    goal_active: bool = False
    usage: dict = field(default_factory=lambda: {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0})
    cancel_reason: str | None = None
    t0: float = field(default_factory=time.time)  # task start (epoch)
    # every image Claude was shown in this task, by frame id (memory id; negative = local, hub without memory):
    # {kind: "camera"|"map", live: bool (taken by this task) , t: epoch taken, pose: {x,y,yaw}|None, w, h, jpeg?, src}
    frames: dict = field(default_factory=dict)
    tool_frames: list = field(default_factory=list)  # ids shown by the running tool (-> its tool event)
    located: dict = field(default_factory=dict)  # frame id -> last locate() result
    local_id: int = 0
    failed_goals: list = field(default_factory=list)  # (x, y) DimOS could not plan to
    memory_claims: list = field(default_factory=list)
    posed: str | None = None  # the body pose the agent set (lie_down / sit / tilt); None = standing
    inbox: list = field(default_factory=list)  # (msg id, text): the user's messages in this chat while the task runs


class Agent:
    def __init__(self, hub: HubClient, client=None, key_path: Path | None = None, max_viewpoints=MAX_VIEWPOINTS,
                 max_calls=MAX_CALLS, look_steps=LOOK_STEPS, chats: "chatstore.Chats | None" = None):
        self.hub = hub
        self._client = client  # injected (tests: fake); else built from the key file
        self.key_path = key_path or KEY_PATH
        self.max_viewpoints, self.max_calls, self.look_steps = max_viewpoints, max_calls, look_steps
        self.task: Task | None = None
        self.runner: asyncio.Task | None = None
        self.status = "idle"
        self.reason: str | None = None
        self.chats = chats if chats is not None else chatstore.Chats()
        hub.handlers.append(self._on_msg)

    # key / status --------------------------------------------------------------------------------------
    def client(self):
        if self._client is not None:
            return self._client
        key = read_key(self.key_path)
        if key is None:
            return None
        self._client = make_client(key)
        return self._client

    def _base_status(self) -> str:
        if self._client is None and read_key(self.key_path) is None:
            return "no_key"
        return "idle"

    async def push_status(self) -> None:
        t = self.task
        if t is not None and self.runner is not None and not self.runner.done():
            st = {"status": "working", "model": MODEL, "effort": EFFORT, "id": t.id, "task": t.text[:200], "step": t.step,
                  "calls": t.calls, "viewpoints": _vps(t), "chat": t.chat, "queued": len(t.inbox)}
        else:
            self.status = self._base_status()
            st = {"status": self.status, "model": MODEL, "effort": EFFORT, "task": None, "step": None, "calls": 0, "viewpoints": [], "chat": None,
                  "reason": "put the Anthropic key in ~/.anthropic_api_key on the Mac" if self.status == "no_key" else None}
        await self.hub.send(t="agent_status", **st)

    async def run(self, stop: asyncio.Event | None = None) -> None:
        """Status heartbeat (1 Hz); the hub link runs separately (HubClient.run)."""
        while stop is None or not stop.is_set():
            await self.hub.connected.wait()
            await self.push_status()
            await asyncio.sleep(1.0)

    # hub messages ----------------------------------------------------------------------------------------
    async def _on_msg(self, m: dict) -> None:
        t = m.get("t")
        if t == "agent_task":
            if self.working() and self.task is not None and chatstore.safe_id(m.get("chat")) == self.task.chat:
                await self.followup(m.get("id"), str(m.get("text") or ""))
            else:
                await self.start(m.get("id"), str(m.get("text") or ""), m.get("chat"))
        elif t == "agent_cancel":
            self.cancel(m.get("reason") or "cancel")
        elif t == "state" and self.working():
            if m.get("estop"):
                self.cancel("kill")
            elif m.get("fallen"):
                self.cancel("fall")
            elif m.get("stop"):
                self.cancel("stop")

    def working(self) -> bool:
        return self.runner is not None and not self.runner.done()

    async def event(self, kind: str, text: str | None = None, **kw) -> None:
        tid = self.task.id if self.task else kw.pop("id", None)
        chat = self.task.chat if self.task else kw.pop("chat", None)
        msg = {"t": "agent_event", "id": tid, "kind": kind, "chat": chat}
        if text is not None:
            msg["text"] = text[:600]
        msg.update({k: v for k, v in kw.items() if v is not None})
        if chat:
            self.chats.add_event(chat, dict(msg, ts=time.time()))
        await self.hub.send(**msg)

    async def start(self, tid, text: str, chat=None, echoed: bool = False) -> None:
        cid = chatstore.safe_id(chat) or chatstore.safe_id(f"task-{tid}")
        if self.working():
            await self.hub.send(t="agent_event", id=tid, chat=cid, kind="failed",
                                text="busy with another task: cancel it first")
            return
        if self.client() is None:
            await self.hub.send(t="agent_event", id=tid, chat=cid, kind="failed",
                                text="no_key: put the Anthropic API key in ~/.anthropic_api_key on the Mac (chmod 600)")
            await self.push_status()
            return
        self.task = Task(tid, text.strip(), chat=cid)
        self.task.target = detector.target_from_text(text)
        c = self.chats.load(cid)
        if not c["title"]:
            c["title"] = text.strip()[:60]
        if not echoed:  # a queued message is in the chat already (its echo event)
            self.chats.add_event(cid, {"t": "agent_event", "id": tid, "chat": cid, "kind": "user",
                                       "text": text.strip()[:2000], "ts": time.time()})
        self.task.frames = c["frames"]  # frames shown earlier in this chat stay citable (age rules still apply)
        for f in self.task.frames.values():
            if f.get("live") and f.get("task") != tid:
                f["live"] = f.get("t", 0) > time.time() - LIVE_MAX_S  # an older task's frame is not "now" any more
        self.runner = asyncio.create_task(self._run(self.task))
        await self.push_status()

    async def followup(self, mid, text: str) -> None:
        """The user wrote again in the running chat: queue it; Claude gets it right after the current tool call (as user
        text next to the tool_results), or as the next task in this chat if the task ends first."""
        t = self.task
        text = text.strip()
        if not text:
            return
        t.inbox.append((mid, text))
        log.info("message for task %s while working (msg %s): %s", t.id, mid, text[:200])
        ev = {"t": "agent_event", "id": t.id, "msg": mid, "chat": t.chat, "kind": "user", "text": text[:2000],
              "queued": True}
        self.chats.add_event(t.chat, dict(ev, ts=time.time()))
        await self.hub.send(**ev)
        await self.push_status()

    def _take_inbox(self, t: Task) -> list:
        """Queued messages as user text blocks (cleared)."""
        out = [{"type": "text", "text": f"User, new message while you work (msg {mid}): {txt}\n"
                "Read it now: adapt the plan, answer it, or stop, as it asks."} for mid, txt in t.inbox]
        if t.inbox:
            log.info("delivered %d message(s) to Claude", len(t.inbox))
        t.inbox.clear()
        return out

    def cancel(self, reason: str) -> None:
        if self.working() and self.task is not None:
            if self.task.cancel_reason is None:
                self.task.cancel_reason = reason
                log.info("task %s cancelled: %s", self.task.id, reason)
            self.runner.cancel()

    def check(self) -> None:
        if self.task is not None and self.task.cancel_reason:
            raise Cancelled(self.task.cancel_reason)

    # the loop ------------------------------------------------------------------------------------------
    def _first_message(self, t: Task) -> str:
        st = self.hub.state
        pose = st.get("pose") or {}
        plan_only = self.plan_only()
        dimos = st.get("dimos")
        lines = [f"Task from the user: {t.text}", "",
                 f"Dog pose: x {pose.get('x', 0):.2f}, y {pose.get('y', 0):.2f}, yaw {math.degrees(pose.get('yaw', 0)):.0f} deg.",
                 "Mode: " + ("PLAN ONLY (the dog will not move; plan and show viewpoints)" if plan_only else "DRIVE (the dog moves)")
                 + ("" if dimos else "; DimOS planner is NOT connected, go_to will fail"),
                 f"Budgets: {self.max_viewpoints} viewpoints, {self.max_calls} model calls.",
                 f"Local detector target: {t.target.label() if t.target else 'none (no simple colour in the task)'}."]
        return "\n".join(lines)

    async def _create(self, client, messages):
        kw = dict(model=MODEL, max_tokens=16000,
                  system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                  tools=TOOLS, messages=messages,
                  thinking={"type": "adaptive", "display": "summarized"},
                  output_config={"effort": EFFORT},
                  cache_control={"type": "ephemeral"})  # auto: caches the growing conversation too
        if FALLBACKS:
            kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return await client.beta.messages.create(**kw)

    async def _run(self, t: Task) -> None:
        import anthropic

        client = self.client()
        c = self.chats.load(t.chat)
        messages = c["messages"]  # this chat's conversation, appended to (cached prefix stays valid)
        follow = bool(messages)
        if follow:
            n = chatstore.prune_images(messages)
            if n:
                log.info("chat %s: %d old images dropped", t.chat, n)
        first = {"type": "text", "text": ("Follow-up from the user in the same chat (earlier turns above).\n" if follow else "")
                 + self._first_message(t)}
        if messages and messages[-1].get("role") == "user":
            messages[-1]["content"] = list(messages[-1]["content"]) + [first]
        else:
            messages.append({"role": "user", "content": [first]})
        try:
            while True:
                self.check()
                if t.calls >= self.max_calls:
                    await self._finish("failed", f"call budget used ({self.max_calls} calls); no report")
                    return
                t.step = "thinking"
                t.calls += 1
                await self.push_status()
                try:
                    resp = await self._create(client, messages)
                except anthropic.AuthenticationError:
                    self._client = None
                    await self._finish("failed", "the API key was rejected: check ~/.anthropic_api_key")
                    return
                except anthropic.PermissionDeniedError as e:
                    await self._finish("failed", f"API permission denied: {e.message}"[:300])
                    return
                except anthropic.BadRequestError as e:
                    log.error("bad request: %s", e.message)
                    await self._finish("failed", f"API rejected the request: {e.message}"[:300])
                    return
                except anthropic.RateLimitError:
                    await self._finish("failed", "API rate limit: try again in a minute")
                    return
                except anthropic.APIStatusError as e:
                    await self._finish("failed", f"API error {e.status_code}: try again")
                    return
                except (anthropic.APITimeoutError, anthropic.APIConnectionError):
                    await self._finish("failed", "no connection to the Claude API (the Mac's internet?)")
                    return
                u = getattr(resp, "usage", None)
                if u is not None:
                    t.usage["input"] += getattr(u, "input_tokens", 0) or 0
                    t.usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
                    t.usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
                    t.usage["output"] += getattr(u, "output_tokens", 0) or 0
                    log.info("call %d: in %s cache_read %s cache_write %s out %s stop %s", t.calls,
                             getattr(u, "input_tokens", None), getattr(u, "cache_read_input_tokens", None),
                             getattr(u, "cache_creation_input_tokens", None), getattr(u, "output_tokens", None),
                             resp.stop_reason)
                if resp.stop_reason == "refusal":
                    sd = getattr(resp, "stop_details", None)
                    await self._finish("failed", f"Claude declined this task ({getattr(sd, 'category', None) or 'refusal'})")
                    return
                if resp.stop_reason == "max_tokens":
                    await self._finish("failed", "Claude's answer was cut off (max_tokens)")
                    return
                messages.append({"role": "assistant", "content": [chatstore.block_dict(b) for b in resp.content]})
                uses = []
                for b in resp.content:
                    if b.type == "thinking" and getattr(b, "thinking", ""):
                        await self.event("thinking", b.thinking.strip()[:300])
                    elif b.type == "text" and b.text.strip():
                        log.info("say: %s", b.text.strip()[:300])
                        await self.event("say", b.text.strip())
                    elif b.type == "tool_use":
                        uses.append(b)
                if not uses:
                    if t.inbox:  # the user wrote while Claude was answering: keep going with that message
                        messages.append({"role": "user", "content": self._take_inbox(t)})
                        continue
                    await self._finish("done", self._last_text(resp) or "done")
                    return
                results, finished = [], False
                for b in uses:
                    self.check()
                    if finished:
                        results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                        "content": "not run: the task already ended with report"})
                        continue
                    if t.inbox:  # a message arrived: deliver it now, skip the rest of this turn's calls
                        results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                        "content": "not run: the user sent a message (below); call it again if still "
                                                   "wanted"})
                        continue
                    content, err, finished = await self._tool(t, b.name, dict(b.input or {}), call=b.id)
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": content, "is_error": err})
                if finished:
                    return
                results += self._take_inbox(t)
                if t.calls == self.max_calls - 1:
                    results.append({"type": "text", "text": "Budget: your next model call is the last one. Call report now."})
                messages.append({"role": "user", "content": results})
        except (asyncio.CancelledError, Cancelled):
            reason = t.cancel_reason or "cancelled"
            await self._stop_goal()
            await self.event("cancelled", f"Stopped ({reason}).", reason=reason)
            log.info("task %s ended: cancelled (%s); usage %s", t.id, reason, t.usage)
        except Exception as e:  # never leave the dog with a goal on an agent bug
            log.exception("task %s crashed", t.id)
            await self._stop_goal()
            await self.event("failed", f"agent error: {type(e).__name__}: {e}"[:300])
        finally:
            t.step = "done"
            self.runner = None
            chatstore.close_dangling(messages, f"task ended ({t.cancel_reason or 'stopped'})")
            self.chats.save(t.chat)
            await self.push_status()
            if t.inbox and not t.cancel_reason and self.task is t:
                # the task ended (report) before the message reached Claude: it becomes the next task in this chat
                mid = t.inbox[-1][0]
                text = "\n".join(x for _, x in t.inbox)
                t.inbox.clear()
                await self.start(mid, text, t.chat, echoed=True)

    @staticmethod
    def _last_text(resp) -> str:
        return " ".join(b.text.strip() for b in resp.content if b.type == "text" and b.text.strip())

    async def _finish(self, kind: str, text: str, **kw) -> None:
        t = self.task
        await self._stop_goal()
        await self.event(kind, text, usage=dict(t.usage) if t else None, calls=t.calls if t else None, **kw)
        log.info("task %s ended: %s: %s; calls %s usage %s", t.id if t else None, kind, text[:160],
                 t.calls if t else None, t.usage if t else None)

    async def _stop_goal(self) -> None:
        t = self.task
        if t is not None and t.goal_active:
            t.goal_active = False
            await self.hub.send(t="cancel_goal")

    # mode helpers ----------------------------------------------------------------------------------------
    def plan_only(self) -> bool:
        st = self.hub.state
        dp = st.get("dimos_proc") or {}
        if dp.get("mode") in ("dry", "off"):
            return True
        d = st.get("dimos") or {}
        return d.get("dry_run") is True

    def pose(self) -> dict:
        p = self.hub.pose() or {}
        return {"x": float(p.get("x", 0.0)), "y": float(p.get("y", 0.0)), "yaw": float(p.get("yaw", 0.0))}

    # tools -----------------------------------------------------------------------------------------------
    async def _tool(self, t: Task, name: str, a: dict, call=None):
        """-> (content, is_error, finished). Events: `tool` phase "start" before, phase "result" after with `frames`
        = the memory ids of every image this call put in front of Claude (same `call` = the tool_use id)."""
        log.info("tool %s(%s)", name, json.dumps(a, default=str)[:300])
        await self.event("tool", f"{name}({_args(a)})", tool=name, call=call, phase="start")
        t.step = name
        t.tool_frames = []
        await self.push_status()
        fn = getattr(self, "tool_" + name, None)
        if fn is None:
            out = (f"unknown tool {name}", True, False)
        else:
            try:
                out = await fn(t, **a)
            except (Cancelled, asyncio.CancelledError):
                raise
            except TypeError as e:
                out = (f"bad arguments for {name}: {e}", True, False)
            except Exception as e:
                log.exception("tool %s failed", name)
                out = (f"{name} failed: {type(e).__name__}: {e}", True, False)
        if not isinstance(out, tuple):
            out = (out, False, False)
        content, err, finished = out[0], out[1], out[2] if len(out) > 2 else False
        frames = [f for f in t.tool_frames if isinstance(f, int) and f > 0]
        log.info("tool %s -> %s%s", name, "error: " + str(content)[:200] if err else "ok",
                 f" frames {frames}" if frames else "")
        if not finished:
            await self.event("tool", None, tool=name, call=call, phase="result", ok=not err, frames=frames)
        return content, err, finished

    async def _frame(self, t: Task) -> bytes | None:
        full = await self.hub.camera_jpeg(FULL_W)
        if not full:
            return None
        view = await asyncio.to_thread(resize_jpeg, full, VIEW_W, 85)
        t.last_frame, t.last_full = view, full
        return view

    @staticmethod
    def _size(jpeg: bytes) -> tuple[int, int]:
        from PIL import Image
        try:
            return Image.open(io.BytesIO(jpeg)).size
        except Exception:
            return 640, 360

    async def _shown(self, t: Task, jpeg: bytes, pose: dict | None, *, live: bool = True, kind: str = "camera",
                     src: str = "camera", fid=None, taken: float | None = None) -> int:
        """An image Claude is about to see: store it in the hub memory (unless it already is one: fid given) and
        register it for this task. Returns its frame id (negative = local only: the hub has no memory)."""
        full = t.last_full if (jpeg is t.last_frame and kind == "camera") else jpeg
        if fid is None:
            fid = await self._store(full, pose, kind=kind)
        if fid is None:
            t.local_id -= 1
            fid = t.local_id
        w, h = self._size(jpeg) if jpeg else (640, 360)
        t.frames[fid] = {"kind": kind, "live": live, "t": taken if taken is not None else time.time(),
                         "pose": dict(pose) if pose else None, "w": w, "h": h, "src": src,
                         "jpeg": jpeg if (live and kind == "camera") else None, "task": t.id,
                         "full": full if (live and kind == "camera") else None}
        t.tool_frames.append(fid)
        return fid

    def _frame_note(self, t: Task, fid: int) -> str:
        f = t.frames.get(fid) or {}
        age = time.time() - f.get("t", time.time())
        when = "NOW (live, this task)" if f.get("live") else f"MEMORY ({_ago(age)}, {_clock(f.get('t'))})"
        return f"frame {fid}: {when}, {f.get('w')}x{f.get('h')} px"

    def _detect(self, t: Task, jpeg: bytes, pose: dict):
        if t.target is None or not jpeg:
            return []
        out = []
        for h in detector.detect(jpeg, t.target):
            xy = detector.world_xy(pose, h)
            d = h.as_dict()
            if xy:
                d["x"], d["y"] = round(xy[0], 2), round(xy[1], 2)
            out.append(d)
        return out

    async def tool_map_image(self, t: Task):
        cloud = await self.hub.get_json("/map/cloud?max=40000", 10.0)
        cov = await self.hub.get_json("/memory/coverage", 5.0)
        places = await self.hub.get_json("/memory/places", 5.0) or []
        d = self.hub.dimos or {}
        target = None
        if t.found:
            target = {**t.found, "label": "found"}
        elif t.paused_at:
            x, y = t.paused_at[-1]
            target = {"x": x, "y": y, "label": "detector hit"}
        pose = self.pose()
        png, meta = await asyncio.to_thread(
            mapimg.render, pose, grid=self.hub.grid, cloud=cloud, coverage=cov, places=places, hits=t.mem_hits,
            viewpoints=t.viewpoints, planned=[{**p, "n": len(t.viewpoints) + k} for k, p in enumerate(t.planned, 1)],
            path=d.get("path") or [], target=target, ground_z=(cloud or {}).get("ground_z"), title=t.text[:60])
        info = {"dog": {k: round(v, 2) for k, v in pose.items()}, "extent": {k: float(v) for k, v in meta.items()},
                "places": [p.get("name") for p in places][:20], "coverage": cov is not None,
                "map_points": (cloud or {}).get("count", 0), "viewpoints_left": self.max_viewpoints - self._vp_used(t)}
        mid = await self._shown(t, _png_to_jpeg(png), pose, kind="map", src="map_image")
        info["map_frame"] = mid  # a map, not a photo: never cite it as a find
        return [img_block(png, "image/png"), {"type": "text", "text": json.dumps(info)}]

    async def tool_camera_frames(self, t: Task, n: int = 1):
        n = max(1, min(4, int(n)))
        content = []
        for k in range(n):
            self.check()
            j = await self._frame(t)
            if not j:
                return "no camera frame from the hub", True
            pose = self.pose()
            hits = self._detect(t, j, pose)
            fid = await self._shown(t, j, pose, src="camera_frames")
            content.append(img_block(j))
            content.append({"type": "text", "text": self._frame_note(t, fid) + " " +
                            json.dumps({"frame_id": fid, "pose": _r(pose), "center_range_m": self._center_range(pose),
                                        "detector": hits})})
            if k + 1 < n:
                await asyncio.sleep(0.4)
        return content

    async def tool_look_around(self, t: Task):
        content, hit = [], None
        step = 2 * math.pi / self.look_steps
        plan_only = self.plan_only()
        if t.posed and not plan_only:
            why = await self._restand(t)
            if why:
                return f"could not stand up before turning: {why}", True
        for k in range(self.look_steps):
            self.check()
            j = await self._frame(t)
            pose = self.pose()
            hits = self._detect(t, j, pose) if j else []
            if j:
                fid = await self._shown(t, j, pose, src="look_around")
                content.append(img_block(j))
                content.append({"type": "text", "text": self._frame_note(t, fid) + " " + json.dumps(
                    {"frame_id": fid, "heading": k + 1, "yaw_deg": round(math.degrees(pose["yaw"])), "pose": _r(pose),
                     "center_range_m": self._center_range(pose), "detector": hits})})
            good = [h for h in hits if h["score"] >= HIT_SCORE and "x" in h]
            if good:
                hit = good[0]
                await self._seen(t, hit, j, fid=fid)
                break
            if plan_only:
                content.append({"type": "text", "text": "plan only mode: the dog does not turn; one frame only"})
                break
            if k + 1 == self.look_steps:
                break
            r = await self.hub.request("agent_turn", "agent_turn_result", 15.0, dyaw=step)
            self.check()
            if not r or not r.get("ok"):
                why = (r or {}).get("reason") or "no answer from the hub"
                content.append({"type": "text", "text": f"turn refused/stopped: {why}; {k + 1} headings only"})
                break
            await asyncio.sleep(0.3)  # let the camera settle
        if hit:
            content.insert(0, {"type": "text", "text": f"DETECTOR HIT: {t.target.label()} candidate at about "
                               f"({hit['x']}, {hit['y']}), bearing {hit['bearing_deg']} deg, range {hit['range_m']} m "
                               f"({hit['range_src']}) in frame {t.seen_fid}. Confirm on the frame."})
        return content or ("no camera frame from the hub", True)

    async def _restand(self, t: Task) -> str | None:
        r = await self.hub.request("agent_action", "agent_action_result", 5.0, name="stand")
        if not r or not r.get("ok"):
            return (r or {}).get("reason") or "no answer from the hub"
        t.posed = None
        await asyncio.sleep(2.5)  # StandUp takes ~2 s
        self.check()
        return None

    async def tool_pose(self, t: Task, name: str):
        name = {"sit": "sit_down", "lie": "lie_down", "lie_down": "lie_down", "stand": "stand"}.get(str(name).strip())
        if name is None:
            return "name must be stand, sit or lie_down", True
        if self.plan_only():
            return "plan only mode: the dog does not move (no pose change)", True
        r = await self.hub.request("agent_action", "agent_action_result", 5.0, name=name)
        if not r or not r.get("ok"):
            return f"pose refused: {(r or {}).get('reason') or 'no answer from the hub'}", True
        t.posed = None if name == "stand" else name
        await asyncio.sleep(2.5)
        self.check()
        return json.dumps({"pose": name, "note": "the agent holds control while the body is down; go_to and "
                           "look_around stand it up first" if t.posed else "standing"})

    async def tool_tilt(self, t: Task, pitch_deg: float):
        p = max(-20.0, min(20.0, float(pitch_deg)))
        if self.plan_only():
            return "plan only mode: the dog does not move (no tilt)", True
        r = await self.hub.request("agent_action", "agent_action_result", 5.0, name="euler",
                                   params={"pitch": math.radians(p)})
        if not r or not r.get("ok"):
            return f"tilt refused: {(r or {}).get('reason') or 'no answer from the hub'}", True
        t.posed = "tilt" if abs(p) > 0.05 else None
        await asyncio.sleep(1.0)
        self.check()
        return json.dumps({"pitch_deg": p, "note": "body pitched (+ = nose down, UNVERIFIED sign); the camera "
                           "model in locate assumes no pitch, so measure positions level (tilt 0)"})

    async def tool_camera_zoom(self, t: Task, x, y, w, h, frame=None):
        """Digital zoom: crop the FULL-resolution frame (1280x720) around a region given in the frame's pixels as
        you saw it, upscaled to 1024 wide max."""
        from PIL import Image
        if frame is None:
            if not await self._frame(t):
                return "no camera frame from the hub", True
            fid = await self._shown(t, t.last_frame, self.pose(), src="camera_frames")
        else:
            fid = int(frame)
        f = t.frames.get(fid)
        if f is None or f["kind"] != "camera":
            return f"frame {fid} is not a camera frame shown to you in this task", True
        full = f.get("full")
        if full is None and fid > 0:
            full = await self.hub.get_bytes(f"/memory/frame/{fid}.jpg", 4.0)
        if not full:
            return f"frame {fid}: full-resolution image not available", True

        def crop():
            im = Image.open(io.BytesIO(full)).convert("RGB")
            sx = im.width / f["w"]
            x0, y0 = max(0.0, float(x)), max(0.0, float(y))
            x1, y1 = min(float(f["w"]), x0 + max(8.0, float(w))), min(float(f["h"]), y0 + max(8.0, float(h)))
            if x1 - x0 < 8 or y1 - y0 < 8:
                raise ValueError("region outside the frame")
            c = im.crop((round(x0 * sx), round(y0 * sx), round(x1 * sx), round(y1 * sx)))
            k = min(VIEW_W / c.width, VIEW_W / c.height, 8.0)
            c = c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.LANCZOS)
            o = io.BytesIO()
            c.save(o, "JPEG", quality=88)
            return o.getvalue(), (x0, y0, x1 - x0, y1 - y0), c.size
        try:
            jz, box, size = await asyncio.to_thread(crop)
        except ValueError as e:
            return str(e), True
        zid = await self._shown(t, jz, f.get("pose"), live=f["live"], kind="zoom", src="camera_zoom", taken=f["t"])
        t.frames[zid].update(parent=fid, box=box)
        return [img_block(jz), {"type": "text", "text": f"zoom frame {zid} of frame {fid} region "
                                f"{[round(v) for v in box]} ({'NOW' if f['live'] else 'MEMORY'}), {size[0]}x{size[1]} px, "
                                f"x{size[0] / box[2]:.1f}. You may cite zoom frame {zid} with px in it (locate / report)."}]

    def _vp_used(self, t: Task) -> int:
        return sum(1 for v in t.viewpoints if not v.get("approach"))

    async def tool_go_to(self, t: Task, x, y, stop_m: float = 0.0, plan=None):
        x, y, stop_m = float(x), float(y), max(0.0, min(3.0, float(stop_m or 0.0)))
        if not (math.isfinite(x) and math.isfinite(y)):
            return "x, y must be numbers", True
        approach = stop_m > 0
        if not approach and self._vp_used(t) >= self.max_viewpoints:
            return f"viewpoint budget used ({self.max_viewpoints}): report now", True
        if plan is not None:
            t.planned = [{"x": round(float(p["x"]), 2), "y": round(float(p["y"]), 2)} for p in plan[:10]
                         if isinstance(p, dict) and "x" in p and "y" in p]
        t.planned = [p for p in t.planned if math.hypot(p["x"] - x, p["y"] - y) > 0.3]  # this one is no longer planned
        pose = self.pose()
        gx, gy = x, y
        d = math.hypot(x - pose["x"], y - pose["y"])
        if approach:
            if d <= stop_m + 0.15:
                return json.dumps({"result": "already within stop_m", "distance_m": round(d, 2), "pose": _r(pose)})
            k = (d - stop_m) / d
            gx, gy = pose["x"] + (x - pose["x"]) * k, pose["y"] + (y - pose["y"]) * k
        if not self.hub.state.get("dimos"):
            return "no planner: DimOS is not connected to the hub (start it in the app)", True
        if t.posed and not self.plan_only():
            why = await self._restand(t)
            if why:
                return f"could not stand up before driving: {why}", True
        snap = await self._snap(gx, gy, pose, target=(x, y) if approach else None, stop_m=stop_m)
        snap_note = None
        if snap is not None:
            ax, ay = gx, gy
            gx, gy = snap["x"], snap["y"]
            if snap["moved_m"] >= 0.05 or not snap["ok_1m"]:
                snap_note = {"asked": [round(ax, 2), round(ay, 2)], "sent": [gx, gy], "clear_m": snap["clear_m"],
                             "asked_clear_m": snap["asked_clear_m"], "moved_m": snap["moved_m"],
                             "note": ("moved to open space (>= 1 m from recorded obstacles)" if snap["ok_1m"] else
                                      "no point with 1 m clearance nearby (tight spot): sent the most open one; "
                                      "consider clearance() and nudge there")}
                log.info("goal snapped (%.2f, %.2f) -> (%.2f, %.2f) clear %.2f (asked %.2f)", ax, ay, gx, gy,
                         snap["clear_m"], snap["asked_clear_m"])
        for fx, fy in t.failed_goals:
            if math.hypot(gx - fx, gy - fy) < 0.5:
                sug = await self._reachable(gx, gy)
                return (f"not sent: DimOS already found NO PATH to ({fx:.2f}, {fy:.2f}) in this task (unreachable or too "
                        f"narrow). Do not retry it or anything within 0.5 m. "
                        + (f"Reachable point on known floor nearby: ({sug[0]}, {sug[1]})." if sug else
                           "Pick a point on open known floor (white on map_image) nearer the dog.")), True
        n = len(t.viewpoints) + 1
        vyaw = math.atan2(y - pose["y"], x - pose["x"]) if d > 0.05 else pose["yaw"]
        vp = {"x": round(gx, 2), "y": round(gy, 2), "yaw": round(vyaw, 3), "n": n}
        if approach:
            vp["approach"] = True
        if snap_note:
            vp["asked"], vp["clear_m"] = snap_note["asked"], snap_note["clear_m"]
        elif snap is not None:
            vp["clear_m"] = snap["clear_m"]
        t.viewpoints.append(vp)
        await self.event("viewpoints", viewpoints=_vps(t))
        await self.event("goal", f"goal {n}: ({gx:.1f}, {gy:.1f})" + (f", {stop_m:.1f} m short of the target" if approach else ""),
                         x=round(gx, 2), y=round(gy, 2))
        await self.push_status()
        plan_only = self.plan_only()
        seq0 = self.hub.dimos_seq
        r = await self.hub.request("goal", "goal_result", 5.0, x=round(gx, 3), y=round(gy, 3))
        if not r or not r.get("ok"):
            t.viewpoints.pop()
            return f"goal refused: {(r or {}).get('reason') or 'no answer from the hub'}", True
        t.goal_active = True
        if plan_only:
            path = await self._wait_plan(gx, gy, seq0)
            t.goal_active = False
            await self.hub.send(t="cancel_goal")  # plan shown; nothing should stay queued
            return _with_note(json.dumps({"result": "plan only: the dog did not move", "planned_path_points": len(path or []),
                                          "path_m": round(_plen(path), 1) if path else None,
                                          "viewpoints_left": self.max_viewpoints - self._vp_used(t)}), snap_note)
        return _with_note(await self._drive(t, gx, gy, seq0, d, approach), snap_note)

    async def _snap(self, gx, gy, pose, target=None, stop_m=0.0):
        """Goal -> the most open known-floor point within 1 m (locate.snap_goal over the merged map + brake grid).
        Approach goals: within 0.5 m, at least 0.8 stop_m from the target, on the dog's side. None = keep as asked."""
        cloud = await self.hub.get_json("/map/cloud?max=80000", 10.0)
        grid = self.hub.grid

        def calc():
            occ = locate.occupancy(cloud, grid)
            fl = locate.floor_known(cloud)
            if target is not None:
                return locate.snap_goal((gx, gy), occ, fl, radius=0.5, target=target, min_target_d=0.8 * stop_m,
                                        dog=(pose["x"], pose["y"]))
            return locate.snap_goal((gx, gy), occ, fl)
        try:
            return await asyncio.to_thread(calc)
        except Exception:
            log.warning("goal snap failed", exc_info=True)
            return None

    async def _wait_plan(self, gx, gy, seq0, timeout=6.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.check()
            d = self.hub.dimos or {}
            if self.hub.dimos_seq > seq0 and _goal_is(d, gx, gy):
                if d.get("path"):
                    return d["path"]
                if d.get("status") == "failed":
                    return None
            await asyncio.sleep(0.2)
        return None

    async def _drive(self, t: Task, gx, gy, seq0, dist, approach):
        timeout = 30.0 + dist / 0.15
        end = time.monotonic() + timeout
        started = False
        last_det = 0.0
        while True:
            self.check()
            d = self.hub.dimos or {}
            st = d.get("status")
            ours = self.hub.dimos_seq > seq0 and (_goal_is(d, gx, gy) or (st == "failed" and not d.get("goal")))
            if ours and st in ("planning", "driving", "blocked"):
                started = True
            if self.hub.dimos_seq > seq0 and (ours or started):
                if st == "arrived":
                    t.goal_active = False
                    return json.dumps({"result": "arrived", "pose": _r(self.pose()),
                                       "viewpoints_left": self.max_viewpoints - self._vp_used(t)})
                if st == "failed":
                    t.goal_active = False
                    return await self._no_path(t, gx, gy, d.get("reason"))
                if st == "idle" and started:
                    t.goal_active = False
                    return json.dumps({"result": "stopped", "reason": d.get("reason"), "pose": _r(self.pose())}), True
            if time.monotonic() > end:
                await self._stop_goal()
                return json.dumps({"result": "timeout", "pose": _r(self.pose())}), True
            now = time.monotonic()
            if t.target is not None and not approach and now - last_det > 0.6:
                last_det = now
                j = await self._frame(t)
                pose = self.pose()
                for h in self._detect(t, j, pose) if j else []:
                    if h["score"] < HIT_SCORE or "x" not in h:
                        continue
                    if any(math.hypot(h["x"] - px, h["y"] - py) < 1.0 for px, py in t.paused_at):
                        continue  # Claude already saw this one
                    await self._stop_goal()  # pause: DimOS stops, the dog stands
                    fid = await self._shown(t, j, pose, src="detector")
                    await self._seen(t, h, j, fid=fid)
                    return [{"type": "text", "text": f"DETECTOR HIT while driving: drive paused. {t.target.label()} "
                             f"candidate at about ({h['x']}, {h['y']}), bearing {h['bearing_deg']} deg, range "
                             f"{h['range_m']} m ({h['range_src']}). Confirm on the frame; if it is the target, go_to "
                             f"it with stop_m 1.0, else go_to your next viewpoint."},
                            img_block(j), {"type": "text", "text": self._frame_note(t, fid) + " " + json.dumps(
                                {"frame_id": fid, "pose": _r(pose), "hit": h})}]
            await asyncio.sleep(0.25)

    async def _reachable(self, gx, gy):
        cloud = await self.hub.get_json("/map/cloud?max=80000", 10.0)
        p = self.pose()

        def calc():
            return locate.reachable_near((gx, gy), (p["x"], p["y"]), locate.occupancy(cloud, self.hub.grid),
                                         locate.floor_known(cloud))
        return await asyncio.to_thread(calc)

    async def _no_path(self, t: Task, gx, gy, reason):
        """DimOS could not plan to (gx, gy) (live 16:54: "No path found" / "planner gave up" within 20 ms, then the
        agent retried the same spot). Tell Claude plainly and hand it a reachable point."""
        t.failed_goals.append((gx, gy))
        sug = await self._reachable(gx, gy)
        log.info("no path to (%.2f, %.2f): %s; suggestion %s", gx, gy, reason, sug)
        return json.dumps({"result": "no path", "goal": [round(gx, 2), round(gy, 2)], "planner": reason,
                           "meaning": "unreachable or too narrow for the dog from here; do NOT retry this point or "
                                      "one within 0.5 m",
                           "reachable_near": list(sug) if sug else None,
                           "next": "go_to reachable_near (or another point on open known floor, white on map_image, "
                                   "0.5 m+ from obstacles), then look from there",
                           "pose": _r(self.pose())}), True

    async def _store(self, jpeg: bytes, pose: dict | None = None, kind: str = "camera"):
        """Put an image in the hub's camera memory; its frame id (None if the hub has no memory). kind "map" = the
        agent's map image (stored and served, never embedded / searched / counted as coverage)."""
        p = pose or self.pose()
        small = jpeg  # full resolution, as received (the hub takes agent_frame up to 8 MB)
        if len(small) > 4_000_000:
            small = resize_jpeg(jpeg, FULL_W, quality=85)
        msg = dict(jpeg=_b64(small), x=p["x"], y=p["y"], yaw=p["yaw"])
        if kind != "camera":
            msg["kind"] = kind
        r = await self.hub.request("agent_frame", "agent_frame_result", 8.0, **msg)
        return (r or {}).get("frame")

    async def _seen(self, t: Task, hit: dict, jpeg: bytes, fid=None) -> None:
        t.paused_at.append((hit["x"], hit["y"]))
        t.seen_frame = jpeg
        t.seen_fid = fid if fid is not None else await self._store(jpeg)
        await self.event("seen", f"detector: {t.target.label()} candidate at ({hit['x']}, {hit['y']})",
                         x=hit["x"], y=hit["y"], frame=_app_fid(t.seen_fid), thumb=thumb(jpeg), live=True)

    async def tool_memory_search(self, t: Task, text: str):
        r = await self.hub.request("memory_query", "memory_result", 8.0, text=str(text)[:200], k=8)
        if r is None:
            return "memory search not available on this hub (no answer)", True
        hits = [h for h in (r.get("hits") or []) if isinstance(h, dict)]
        t.mem_hits = [{"x": h.get("x"), "y": h.get("y")} for h in hits if h.get("x") is not None][:8]
        content = [{"type": "text", "text": "MEMORY frames: photos from earlier, NOT what the dog sees now. Things "
                    "may have moved since. To claim a find, go there and confirm with a live frame. " + json.dumps(
                        {"hits": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.items()}
                                  for h in hits[:8]]})}]
        for k, h in enumerate(hits[:3], 1):
            fid = h.get("frame")
            if fid is None:
                continue
            j = await self.hub.get_bytes(f"/memory/frame/{fid}.jpg", 4.0)
            if j:
                j = resize_jpeg(j, 768, quality=85)
                pose = None
                if h.get("pose_frame") == "odom" and h.get("x") is not None:
                    pose = {"x": float(h["x"]), "y": float(h["y"]), "yaw": float(h.get("yaw") or 0.0)}
                taken = float(h["t"]) if isinstance(h.get("t"), (int, float)) else t.t0 - 1.0
                await self._shown(t, j, pose, live=False, src="memory", fid=int(fid), taken=taken)
                content.append({"type": "text", "text": f"h{k}: " + self._frame_note(t, int(fid)) +
                                f", taken from ({h.get('x')}, {h.get('y')}), score {h.get('score')}"})
                content.append(img_block(j))
        return content

    def _center_range(self, pose: dict):
        """LiDAR range along the image centre column (camera axis) to the first obstacle in the hub's brake grid
        (low objects included, 60 s memory, ~8 m around the dog); None = nothing within 4 m or no grid."""
        try:
            occ = locate.occupancy(None, self.hub.grid)
        except Exception:
            return None
        if occ is None:
            return None
        yaw = pose["yaw"]
        cx, cy = pose["x"] + detector.CAM_FWD * math.cos(yaw), pose["y"] + detector.CAM_FWD * math.sin(yaw)
        r = occ.cast(cx, cy, yaw, 4.0)
        return None if r is None else round(r, 2)

    async def tool_nudge(self, t: Task, forward_m: float = 0.0, left_m: float = 0.0, turn_deg: float = 0.0):
        dx, dy, dyaw = float(forward_m or 0.0), float(left_m or 0.0), float(turn_deg or 0.0)
        if not all(math.isfinite(v) for v in (dx, dy, dyaw)):
            return "forward_m, left_m, turn_deg must be numbers", True
        if self.plan_only():
            return "plan only mode: the dog does not move (no nudge)", True
        if t.posed:
            why = await self._restand(t)
            if why:
                return f"could not stand up before the nudge: {why}", True
        r = await self.hub.request("agent_nudge", "agent_nudge_result", 15.0, dx=dx, dy=dy, dyaw=math.radians(dyaw))
        self.check()
        if r is None:
            return "no answer from the hub", True
        out = {"ok": bool(r.get("ok")), "reason": r.get("reason"), "moved_m": {"forward": (r.get("moved") or [0, 0])[0],
               "left": (r.get("moved") or [0, 0])[1]}, "turned_deg": round(math.degrees(r.get("turned") or 0.0)),
               "pose": _r(self.pose())}
        if r.get("brake"):
            out["brake"] = r["brake"]
        return json.dumps(out), not r.get("ok")

    async def tool_clearance(self, t: Task):
        r = await self.hub.request("clearance", "clearance_result", 5.0)
        if r is None:
            return "no clearance answer from the hub", True
        if not r.get("ok"):
            return f"clearance not available: {r.get('reason')}", True
        out = {k: v for k, v in r.items() if k not in ("t", "req", "ok")}
        out["pose"] = _r(self.pose())
        out["read"] = ("free_m: straight travel before the body + side clearance touches an obstacle; drive_m: what the "
                       "brake allows before it stops; headings: free_m after turning to that angle (+ = left); null = "
                       "nothing within 3 m")
        return json.dumps(out)

    async def tool_tag_place(self, t: Task, name: str):
        name = str(name).strip()[:40]
        if not name:
            return "name is empty", True
        await self.hub.send(t="tag_place", name=name)
        return json.dumps({"tagged": name, "pose": _r(self.pose())})

    async def tool_places(self, t: Task):
        p = await self.hub.get_json("/memory/places", 5.0)
        if p is None:
            return "places not available on this hub", True
        return json.dumps({"places": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in q.items()
                                        if k in ("name", "x", "y", "yaw")} for q in p]})

    async def tool_detect(self, t: Task, text: str):
        tg = detector.target_from_text(text)
        if tg is None:
            return json.dumps({"detector": "no simple colour in the text: use camera_frames and look yourself"})
        t.target = tg
        j = await self._frame(t)
        pose = self.pose()
        hits = self._detect(t, j, pose) if j else []
        if hits:  # the frame the detector ran on is the evidence: shown to Claude, stored, on the tool event
            fid = await self._shown(t, j, pose, src="detect")
            return [{"type": "text", "text": self._frame_note(t, fid) + " " + json.dumps(
                {"frame_id": fid, "target": tg.label(), "watching_while_driving": True, "hits_now": hits})},
                    img_block(j)]
        return json.dumps({"target": tg.label(), "watching_while_driving": True, "hits_now": []})

    async def tool_stop(self, t: Task):
        t.goal_active = True
        await self._stop_goal()
        return "goal cancelled; the dog stops"

    # grounding -------------------------------------------------------------------------------------------
    async def _occ(self):
        cloud = await self.hub.get_json("/map/cloud?max=80000", 10.0)
        return await asyncio.to_thread(locate.occupancy, cloud, self.hub.grid)

    async def _locate(self, t: Task, frame, px, rough=None):
        """-> (result dict, None) or (None, error text)."""
        try:
            fid = int(frame)
        except (TypeError, ValueError):
            return None, "frame must be the integer frame id of an image you were shown in this task"
        f = t.frames.get(fid)
        if f is None:
            shown = [k for k, v in t.frames.items() if v["kind"] == "camera"]
            return None, f"frame {fid} was not shown to you in this task (camera frames shown: {shown[-12:]})"
        if f["kind"] == "zoom" and f.get("parent") in t.frames:
            try:
                bx, by, bw, bh = f["box"]
                k = bw / f["w"]
                px = [bx + float(px[0]) * k, by + float(px[1]) * k]
            except (TypeError, ValueError, IndexError, KeyError):
                return None, "px must be [u, v] in the zoom frame"
            res, err = await self._locate(t, f["parent"], px, rough)
            if res:
                res["frame"], res["zoom_of"] = fid, f["parent"]
                t.located[fid] = res
            return res, err
        if f["kind"] != "camera":
            return None, f"frame {fid} is the map image, not a photo: cite the camera frame the object is visible in"
        if f.get("pose") is None:
            return None, f"frame {fid} has no usable pose (taken in an earlier hub run, map not relocalized)"
        try:
            u, v = float(px[0]), float(px[1]) if len(px) > 1 and px[1] is not None else None
        except (TypeError, ValueError, IndexError, KeyError):
            return None, "px must be [u, v]: pixel column and row in that frame (u from the left, v from the top)"
        if not (0 <= u <= f["w"]) or (v is not None and not (0 <= v <= f["h"])):
            return None, f"px {px} is outside the {f['w']}x{f['h']} frame"
        res = locate.locate(f["pose"], u, v, f["w"], f["h"], await self._occ(), rough=rough)
        if res is None:
            return None, ("no position: the bearing hits nothing in the LiDAR map within 8 m and the pixel is not on "
                          "the floor below the horizon; give px at the object's bottom where it meets the floor")
        pose = self.pose()
        res["dist_m"] = round(math.hypot(res["x"] - pose["x"], res["y"] - pose["y"]), 2)  # from the dog NOW
        res["frame"] = fid
        res["px"] = [round(u), None if v is None else round(v)]
        res["live"] = bool(f["live"])
        res["age_s"] = round(time.time() - f["t"], 1)
        t.located[fid] = res
        return res, None

    async def tool_locate(self, t: Task, frame, px):
        res, err = await self._locate(t, frame, px)
        if err:
            return err, True
        out = {k: res[k] for k in ("x", "y", "src", "dist_m", "range_m", "bearing_deg", "frame", "live", "age_s")}
        out["note"] = ("position from the LiDAR map (first obstacle on the bearing)" if res["src"] == "lidar" else
                       "position from the camera ground plane (object not in the LiDAR map)")
        out["dist_m_means"] = "distance from the dog's CURRENT pose"
        if not res["live"]:
            out["warning"] = "MEMORY frame: where it was seen earlier, not confirmed now"
        return json.dumps(out)

    async def tool_report(self, t: Task, text: str, found=None, frame=None):
        text = str(text).strip()
        if isinstance(found, dict):
            fid = found.get("frame")
            if fid is None:
                return ("found needs `frame` (the id of the camera frame you were shown where the target is visible) "
                        "and `px` (the pixel of the object in it). Without that, report without found."), True
            rough = (found["x"], found["y"]) if "x" in found and "y" in found else None
            try:
                fid = int(fid)
            except (TypeError, ValueError):
                return "found.frame must be an integer frame id", True
            f = t.frames.get(fid)
            if f is not None and f["kind"] in ("camera", "zoom") and not f["live"]:
                return await self._memory_claim(t, fid, found.get("px"), rough)
            if f is not None and f["kind"] in ("camera", "zoom") and time.time() - f["t"] > LIVE_MAX_S:
                return (f"frame {fid} is {_ago(time.time() - f['t'])} old: take camera_frames (or look_around) now and "
                        f"cite the fresh frame."), True
            if found.get("px") is None:
                return "found needs px [u, v]: the object's pixel in that frame (bottom centre, where it meets the floor)", True
            prev = t.located.get(fid)
            res, err = await self._locate(t, fid, found["px"], rough=rough)
            if err:
                return err, True
            if prev is None:
                # Claude has not seen the measured position yet: make it rewrite its text with real numbers
                return (f"Position measured from frame {fid}: ({res['x']}, {res['y']}) by {res['src']}, "
                        f"{res['dist_m']} m from the dog now. Call report again with the same found and text that "
                        f"uses these numbers (do not guess distances)."), True
            t.found = {"x": res["x"], "y": res["y"], "frame": _app_fid(fid), "src": res["src"], "dist_m": res["dist_m"],
                       "px": res["px"], "taken": f["t"], "here": res["dist_m"] <= HERE_M}
            log.info("found: frame %s px %s -> (%s, %s) %s, %s m from the dog", fid, res["px"], res["x"], res["y"],
                     res["src"], res["dist_m"])
            await self.event("found", text, found=t.found, frame=_app_fid(fid),
                             thumb=thumb(f["jpeg"]) if f.get("jpeg") else None, live=True, taken=f["t"])
            await self._finish("done", text, found=t.found, frame=_app_fid(fid))
            return "reported", False, True
        kw = {}
        if frame is not None:
            try:
                f = t.frames.get(int(frame))
            except (TypeError, ValueError):
                f = None
            if f is None:
                return f"frame {frame} was not shown to you in this task", True
            kw = {"frame": _app_fid(int(frame)), "live": bool(f["live"]), "taken": f["t"]}
        await self._finish("done", text, **kw)
        return "reported", False, True

    async def _memory_claim(self, t: Task, fid: int, px, rough):
        """report(found) citing a MEMORY frame: not a find. Tell the app where it was seen (that photo), and send
        Claude to confirm it live."""
        f = t.frames[fid]
        res = None
        if px is not None:
            res, _ = await self._locate(t, fid, px, rough=rough)
        where = (f" near ({res['x']}, {res['y']}) ({res['src']}, {res['dist_m']} m from the dog now)" if res else
                 (f", photo taken from ({f['pose']['x']:.1f}, {f['pose']['y']:.1f})" if f.get("pose") else ""))
        when = _clock(f["t"])
        if fid not in t.memory_claims:
            t.memory_claims.append(fid)
            await self.event("seen", f"Seen earlier in a memory photo ({when}){where}. Not confirmed yet.",
                             frame=_app_fid(fid), memory=True, taken=f["t"],
                             x=res["x"] if res else None, y=res["y"] if res else None)
        log.info("memory-only found claim rejected: frame %s (%s)%s", fid, when, where)
        go = (f"go_to({res['x']}, {res['y']}, stop_m=1.0)" if res else "go_to the place it was seen (stop_m 1.0)")
        return (f"REJECTED: frame {fid} is a MEMORY frame ({_ago(time.time() - f['t'])}, {when}), not a live view. "
                f"It shows where the target WAS{where}. The user was told it was seen earlier. To claim found: {go}, "
                f"then camera_frames, and report found citing the NEW live frame. If you cannot go (plan only mode, "
                f"budget), report WITHOUT found and say where and when it was seen earlier (frame={fid})."), True


def _with_note(res, note):
    """Add the goal-snap note to a go_to result (str, (str, err) or content list)."""
    if not note:
        return res
    extra = "goal moved: " + json.dumps(note)
    if isinstance(res, tuple):
        return (res[0] + "\n" + extra if isinstance(res[0], str) else res[0], *res[1:])
    if isinstance(res, list):
        return res + [{"type": "text", "text": extra}]
    return res + "\n" + extra


def _app_fid(fid):
    """Frame id for the app: memory ids only (local negative ids have no /memory/frame URL)."""
    return fid if isinstance(fid, int) and fid > 0 else None


def _png_to_jpeg(png: bytes) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(b, "JPEG", quality=88)
    return b.getvalue()


def _ago(s: float) -> str:
    s = max(0.0, float(s))
    if s < 90:
        return f"{s:.0f} s ago"
    if s < 5400:
        return f"{s / 60:.0f} min ago"
    return f"{s / 3600:.1f} h ago"


def _clock(ts) -> str:
    try:
        return time.strftime("%H:%M:%S", time.localtime(float(ts)))
    except (TypeError, ValueError):
        return "unknown time"


def _vps(t: Task) -> list:
    """Viewpoints for the app: {x, y, yaw, n} (+ approach / planned); planned ones have yaw null."""
    n = len(t.viewpoints)
    return [dict(v) for v in t.viewpoints] + [{"x": p["x"], "y": p["y"], "yaw": None, "n": n + k, "planned": True}
                                              for k, p in enumerate(t.planned, 1)]


def _goal_is(d: dict, x, y, tol=0.06) -> bool:
    g = d.get("goal") or {}
    try:
        return abs(float(g["x"]) - x) < tol and abs(float(g["y"]) - y) < tol
    except (KeyError, TypeError, ValueError):
        return False


def _plen(path) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))


def _r(p: dict) -> dict:
    return {"x": round(p["x"], 2), "y": round(p["y"], 2), "yaw_deg": round(math.degrees(p["yaw"]))}


def _args(a: dict) -> str:
    s = ", ".join(f"{k}={v}" for k, v in a.items() if k != "plan")
    return s[:120]
