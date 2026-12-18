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
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import chats as chatstore
from . import detector, extcams, locate, mapimg, wallobj
from .hubclient import HubClient, resize_jpeg
from .ledger import Ledger
from .tools import PROFILES, SYSTEM, TOOLS

log = logging.getLogger("go2agent")

MODEL = "claude-opus-5-5"  # one model for every call (planning, ranking, confirmation)
EFFORT = os.environ.get("GO2AGENT_EFFORT", "medium")
MODELS = ("claude-opus-5-5", "claude-fable-5-2", "google/gemini-helium", "thinkingmachines/inkling-2-mini",
          "thinkingmachines/inkling-2-small")  # a task may pick one (heelbench)
# Non-Claude models go through OpenRouter's Anthropic-style endpoint (same messages, tools and images; Gemini
# caches by itself)
OPENROUTER_URL = "https://openrouter.ai/api"
OPENROUTER_KEY_PATH = Path(os.environ.get("GO2AGENT_OPENROUTER_KEY_FILE", str(Path.home() / ".openrouter_api_key")))
EFFORTS = ("low", "medium", "high", "xhigh", "max")
KEY_PATH = Path(os.environ.get("GO2AGENT_KEY_FILE", str(Path.home() / ".anthropic_api_key")))
# Server-side refusal fallback would re-run a declined request on ANOTHER model: off, so every call stays on MODEL.
FALLBACKS = False


def _opt_int(v):
    """An env limit: unset / empty / "0" / "none" = no limit (None)."""
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


# No artificial limits ("unlimited"). Viewpoints and model calls are unlimited by default (env sets a
# cap for tests / debugging); the only stop is a cost / time safety the user sees live (state.agent.cost_usd,
# elapsed_s) and can end with Stop. At the cap Claude is told to report; 3 calls later the task ends.
MAX_VIEWPOINTS = _opt_int(os.environ.get("GO2AGENT_MAX_VIEWPOINTS"))
MAX_CALLS = _opt_int(os.environ.get("GO2AGENT_MAX_CALLS"))
MAX_COST_USD = float(os.environ.get("GO2AGENT_MAX_COST_USD", "0"))  # 0 = no cap (unlimited; Stop ends a task)
MAX_TASK_MIN = float(os.environ.get("GO2AGENT_MAX_TASK_MIN", "0"))  # 0 = no cap
CAP_GRACE_CALLS = 3
# claude-opus-5-5 list prices, $ per 1M tokens (claude-api skill, cached 2026-11-03): input 4, output 20, cache read
# 0.20, cache write 1.25 x input. Display / safety only.
PRICE = {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0}  # Opus 5.5 $/MTok
PRICES = {"claude-opus-5-5": PRICE,  # cache_write 5-min 1.25x input: UNVERIFIED for Opus 5.5
          "claude-fable-5-2": {"input": 8.0, "output": 40.0, "cache_read": 0.20, "cache_write": 10.0},
          "google/gemini-helium": {"input": 1.5, "output": 7.5, "cache_read": 0.075, "cache_write": 1.5},  # OpenRouter 12-18
          "thinkingmachines/inkling-2-mini": {"input": 0.025, "output": 0.099, "cache_read": 0.012, "cache_write": 0.025},
          "thinkingmachines/inkling-2-small": {"input": 0.15, "output": 0.5, "cache_read": 0.03, "cache_write": 0.15}}
FAR_HIT_M = 6.0  # a drive-time detector hit further than this does not pause the drive (12-12: blue barrels 11 m off)
HIT_SKIP_M = 1.5  # a hit this close to one Claude already rejected does not pause again
LOOK_STEPS = 6  # 60 deg apart: the rider wide lens (~70 deg, UNVERIFIED) overlaps for a full 360
HIT_SCORE = 0.45  # detector score that pauses a drive
# go_to does not block (go2live 12-13: the model keeps thinking while the dog drives): it waits this long for
# a quick outcome (refused, no path, route check, a short hop arriving), then returns "driving" and the drive goes on
# in the background; its end arrives as a note. GO2AGENT_GO_TO_HOLD_S=inf = the old blocking go_to.
GO_TO_HOLD_S = float(os.environ.get("GO2AGENT_GO_TO_HOLD_S", "4"))
RIDER_HFOV = {"wide": 69.0, "ultrawide": 106.0}  # rider phone lenses, long side, degrees (UNVERIFIED, as in personcues)
ROUTE_MAX = 12  # waypoints in one go_to(then=[...])
ROUTE_HOLD_S = 0.3  # a queued route leg returns at once (its end comes through the drive monitor)
# map_note "searched" (12-17: the agent called a bin searched from one spot ~1 m out; the hammer was behind its wheel,
# visible only looking down the wall/bin gap from 0.3 m): an object needs close photos from two sides
VIEW_NEAR_M = 1.3  # a close view: the lens within this of the object's noted position
VIEW_FAR_M = 2.5
VIEW_APART_DEG = 100.0  # two close views this far round the object = two sides (the two ends of a thing at a wall)
GATE_MAX = 2  # refusals per note before "searched" is accepted as partial
# 12-18: things standing at walls are found by the harness in the hub's local obstacle grid (wallobj.py) and kept
# in a ledger (ledger.py); each needs a photo down the wall line from every open end. Nothing hangs on the agent's
# notes: in the 09:15 run it stopped writing them ("noting objects at walls seems to trigger required line-ups").
WALL_SCAN_R = 3.5  # things within this of the dog are looked for at every photo, arrival and go_to
WALL_LEASH = False  # 12-18 14:30 run: the yard had 43 listed things (bushes, clutter, drift duplicates) and the
# go_to leash held the dog at junk (Isaiah: "makes it worse"). The list, the line-shot feedback and the judge stay.
HOLD_MAX_REFUSALS = 3  # the hold on a started thing is released (as unfinished) after this many refused go_to's ...
HOLD_MAX_S = 90.0  # ... and this long on it: a junk find can cost time, never the run
JUDGE_MAX_ROUNDS = 3  # judge refusals per thing before it is released as unfinished
JUDGE_MODEL = os.environ.get("GO2AGENT_JUDGE_MODEL", "claude-opus-5-5")  # "" = off (geometry rule only)
JUDGE_MAX_PHOTOS = 6
JUDGE_TIMEOUT_S = 40.0
LEAVE_R = 4.0  # search: no go_to further than this from a wall object with line shots missing, while near it
LEAVE_LAST_S = 150.0  # ...except in the last 2.5 min
WAIT_MAX_S = 120.0
EXPLORE_UNSEEN = os.environ.get("GO2AGENT_EXPLORE_UNSEEN", "1") != "0"  # drive into never-seen floor without pausing
STALL_S = float(os.environ.get("GO2AGENT_STALL_S", "10"))  # wait() returns early when a drive makes no progress
ETA_V = 0.35  # m/s, rough DimOS cruise for the ETA line (UNVERIFIED)
MOTION_TOOLS = ("look_around", "face", "nudge", "pose", "tilt")  # these stop a running drive first
FULL_W = 1280  # camera frames are fetched and stored at the source resolution (Go2 front camera 1280x720)
VIEW_W = 1024  # what Claude sees: ~790 image tokens per 1024x576 frame (640x360 was ~310)
HERE_M = 1.5  # found within this of the dog: found.here true (the app hides "Go here")
LIVE_MAX_S = 120.0  # a frame older than this is not "in view now", even if this task took it
PLANNER_NAME = os.environ.get("GO2AGENT_PLANNER_NAME", "DimOS")
STAND_WAIT_S = {"stand": 2.5, "rise_sit": 2.5}  # StandUp ~2 s (day-1 runbook); RiseSit UNVERIFIED, same wait
# Trips in legs (a real run: "Meet me on the patio" drove a 25 m detour through unmapped space): a go_to whose
# planned path is longer than LEG_TRIP_M, to a target that is not sure (tagged place / position measured this task),
# pauses at each leg end (corner, <= LEG_M, or the edge of known floor) for Claude to check before continuing.
LEG_TRIP_M = float(os.environ.get("GO2AGENT_LEG_TRIP_M", "5.0"))
SURE_PLACE_M = 0.75  # a goal this close to a tagged place counts as sure
ACROSS_CHECK_M = 4.0  # a goal this close whose straight line from the dog hits a wall is not sent (accept_route to force)
# External fixed cameras (PROTOCOL.md "Watch rules + agent camera access (contract v1.1)"): pulled through the hub's HTTP API.
EXT_KIND = "extcam"  # memory record kind of a fixed-camera image (stored + served, never embedded / searched / coverage)
EXT_EVENTS_MAX = 8  # camera_events: events listed
EXT_EVENT_IMGS = 3  # ... of which this many with their snapshot image
EXT_GROUND_M = 1.5  # report(found) on a fixed-camera frame: x, y within this of a camera event's ground point
EVENT_SNAP_RE = re.compile(r"/cameras/([\w.-]+)/events/([\w.-]+)\.jpg")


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


PEOPLE_RE = re.compile(r"\b(person|people|someone|somebody|anyone|anybody|intruder|visitor|man|woman|kid|child|guy|"
                       r"me|him|her|them|who|follow|chase|track)\b", re.I)


def _wants_people(t) -> bool:
    """Person cues pause a drive and come with their image only in a Watch job or a task about people."""
    return t.source == "watch" or bool(PEOPLE_RE.search(t.text or ""))


def _bf_hit(h: dict) -> str:
    return (f"{_clock(h['t'])} {_cue_cam(h)} frame {h['frame']}, bearing {h.get('bearing_deg')} deg from the dog's "
            f"heading, ~{h.get('range_m')} m" + (f", about ({h['x']}, {h['y']})" if h.get("x") is not None else ""))


def _backfill_text(m: dict) -> str:
    n, nw = int(m.get("n") or 0), m.get("newest")
    s = f"Backfill done: {n} person frame{'s' if n != 1 else ''} in the last {m.get('window_min'):g} min"
    if nw:
        s += f" (newest at {_clock(nw['t'])}, {_cue_cam(nw)})"
    return s + f"; {m.get('checked')} frames checked, labelled person in memory (timeline finds them)."


def _open_sectors(sectors, pose: dict) -> list:
    """Clearance sectors widest first: [{bearing_deg, heading_deg, free_m (null = > 3 m)}]."""
    out = []
    for sct in sectors or []:
        if not isinstance(sct, dict):
            continue
        f = sct.get("free_m")
        b = float(sct.get("bearing_deg") or 0)
        out.append({"bearing_deg": int(b), "free_m": f,
                    "heading_deg": round(math.degrees(math.remainder(pose["yaw"] + math.radians(b), 2 * math.pi)))})
    out.sort(key=lambda x: -(x["free_m"] if x["free_m"] is not None else 99.0))
    return out


def _cue_cam(c: dict) -> str:
    src = str(c.get("src") or "")
    return {"dog": "the dog's front camera", "rider-back": "the rider phone's back camera (looks forward)",
            "rider-front": "the rider phone's front camera (looks BACKWARD)"}.get(src, c.get("camera") or src)


def _cue_text(c: dict, pose: dict) -> str:
    """One live person cue as Claude reads it: where relative to the dog NOW (it may have turned since)."""
    ts = float(c.get("ts") or time.time())
    rel_now = None
    if c.get("heading_deg") is not None:
        rel_now = round(math.degrees(math.remainder(math.radians(c["heading_deg"]) - pose["yaw"], 2 * math.pi)))
    rng = f"~{c.get('range_m')} m" + (" or closer (box cut off by the frame edge)" if c.get("range_kind") == "cut_off"
                                       else " (from the box height, rough)")
    more = f"; {c['n']} detections merged since the last cue" if int(c.get("n") or 1) > 1 else ""
    if int(c.get("people") or 1) > 1:
        more += f"; {c['people']} people in that frame (this is the nearest)"
    return (f"LIVE CUE from the dog's own cameras ({'new' if c.get('fresh') else 'still seen'}): a PERSON on "
            f"{_cue_cam(c)} at {_clock(ts)} ({_ago(time.time() - ts)}), detector {c.get('conf')}. Bearing "
            f"{c.get('bearing_deg')} deg from the dog's heading then (+ = left)"
            + (f", {rel_now} deg from its heading now; face(yaw_deg={c.get('heading_deg')}) turns to it" if rel_now is not None else "")
            + f". Range {rng}; rough position ({c.get('x')}, {c.get('y')}){more}. This is a detector cue, not a "
              "confirmed find: look at the frame.")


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
    notebook: list = field(default_factory=list)  # the agent's own place notebook (map_note), this task
    shots: list = field(default_factory=list)  # deliberate photos: {x, y, yaw (camera), fid, tilt, lens, t}
    gate: dict = field(default_factory=dict)  # map_note name -> times "searched" was refused for missing views
    tilt_deg: float = 0.0
    queue: list = field(default_factory=list)  # go_to(then=[...]): waypoints still to drive after the current goal
    route: dict | None = None  # the running route: {n, done, skipped}
    route_gen: int = 0  # bumped whenever the model moves the dog itself: a queued leg from before is dropped
    go_lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # held while a queued route leg issues its goal
    bg: set = field(default_factory=set)  # route runner tasks (kept referenced)
    frames_cursor: float = 0.0  # frames_at(): the newest stored frame already shown
    profile: str = ""  # "search" = the search prompt + tool subset (heelbench find-items); "" = everything
    limit_min: float | None = None  # time limit when the sender gave one (heelbench)
    model: str = ""  # per task (heelbench picks it); "" = MODEL
    effort: str = ""
    tagged: list = field(default_factory=list)  # tag_place names this task (found items: no more scrubber leads)
    walls: Ledger = field(default_factory=Ledger)  # things standing at walls, kept by the harness (search)
    walls_scan_t: float = 0.0
    walls_miss: int = 0
    walls_off: bool = False  # the hub has no local grid
    walls_told: tuple = ((), 0.0)  # the last THINGS AT A WALL HERE note: ids, time
    judge_usd: float = 0.0  # photo judge calls (Opus), added to the task cost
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
    capped: int = 0  # calls since the cost / time cap was reached
    tight_on: bool = False  # this task turned the hub's Tight mode on (set_tight / auto at a narrow gap)
    # every image Claude was shown in this task, by frame id (memory id; negative = local, hub without memory):
    # {kind: "camera"|"map", live: bool (taken by this task) , t: epoch taken, pose: {x,y,yaw}|None, w, h, jpeg?, src}
    frames: dict = field(default_factory=dict)
    tool_frames: list = field(default_factory=list)  # ids shown by the running tool (-> its tool event)
    located: dict = field(default_factory=dict)  # frame id -> last locate() result
    local_id: int = 0
    failed_goals: list = field(default_factory=list)  # (x, y) DimOS could not plan to
    memory_claims: list = field(default_factory=list)
    posed: str | None = None  # the body pose the agent set (lie_down / sit / tilt); None = standing
    trip: dict | None = None  # a go_to travelled in legs: {x, y, stop_m, legs_done}; same target again = next leg
    inbox: list = field(default_factory=list)  # (msg id, text): the user's messages in this chat while the task runs
    source: str = "person"  # "watch": the task came from a Watch camera rule (role watch), not a person
    ext_grounds: list = field(default_factory=list)  # camera event ground points seen this task: {x, y, camera, event}
    cues: list = field(default_factory=list)  # live person cues from the hub (agent_cue, go2hub/personcues.py), unread
    cue_wake: bool = False  # a fresh cue / Watch update arrived: a running look_around stops for it
    drive: object = None  # asyncio.Task of the background drive (go_to returned "driving"), None = not driving
    drive_info: dict | None = None  # {n, gx, gy, x0, y0, d0, t0} of that drive
    notes: list = field(default_factory=list)  # content-block lists for Claude: drive ended, scene backfill, ...
    wake: asyncio.Event = field(default_factory=asyncio.Event)  # set on any news: ends wait() early
    # the last drive ended stuck (no path / timeout): {look, move, nagged} escape steps since (go2escape 12-13)
    stuck: dict | None = None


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
                  "calls": t.calls, "viewpoints": _vps(t), "chat": t.chat, "queued": len(t.inbox),
                  "cost_usd": round(_cost(t.usage, t.model) + t.judge_usd, 3), "elapsed_s": round(time.time() - t.t0),
                  "cap": {"cost_usd": MAX_COST_USD, "minutes": MAX_TASK_MIN}}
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
        if t == "agent_cue":
            if self.working() and self.task is not None:
                await self.on_cue(m)
        elif t == "agent_task":
            if self.working() and self.task is not None and m.get("watch_update") and self.task.source == "watch":
                await self.followup(m.get("id"), str(m.get("text") or ""), watch=True)
            elif self.working() and self.task is not None and chatstore.safe_id(m.get("chat")) == self.task.chat:
                await self.followup(m.get("id"), str(m.get("text") or ""))
            elif self.working() and self.task is not None and self.task.source == "watch" and m.get("role") == "watch":
                # a new Watch sighting while the dog is already on a Watch job (the intruder moved to another camera):
                # hand it to the running task as live news instead of failing it as "busy"
                await self.followup(m.get("id"), str(m.get("text") or ""), watch=True)
            else:
                await self.start(m.get("id"), str(m.get("text") or ""), m.get("chat"), role=m.get("role"),
                                 model=m.get("model"), effort=m.get("effort"), profile=m.get("profile"))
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

    async def start(self, tid, text: str, chat=None, echoed: bool = False, role=None, model=None, effort=None,
                    profile=None) -> None:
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
        # the hub tags forwarded tasks with role ("watch" | "pilot", ws/watch-hub 8b5c6e73c); older hubs: by id/chat/text
        watch = role == "watch" if role in ("watch", "pilot") else _from_watch(tid, text, cid)
        self.task = Task(tid, text.strip(), chat=cid, source="watch" if watch else "person")
        self.task.limit_min = _deadline_min(text)
        self.task.profile = profile if profile in PROFILES else ""
        self.task.model = model if model in MODELS else MODEL
        self.task.effort = effort if effort in EFFORTS else EFFORT
        log.info("task %s on %s / effort %s / profile %s", tid, self.task.model, self.task.effort,
                 self.task.profile or "full")
        self.task.target = detector.target_from_text(text)
        c = self.chats.load(cid)
        if not c["title"]:
            c["title"] = text.strip()[:60]
        if not echoed:  # a queued message is in the chat already (its echo event)
            self.chats.add_event(cid, {"t": "agent_event", "id": tid, "chat": cid, "kind": "user",
                                       "text": text.strip()[:2000], "ts": time.time()})
        self.task.frames = c["frames"]  # frames shown earlier in this chat stay citable (age rules still apply)
        sess = self._mem_session()
        stale = [k for k, f in self.task.frames.items() if sess and f.get("sess") != sess]
        for k in stale:
            # 12-12: the hub restarted (11:20, 11:40) and its frame ids began at 1 again: an old id now names a
            # different photo (/memory/frame/<id>.jpg) and new frames overwrite old entries. Drop them; Claude
            # re-finds anything it needs with memory_search.
            del self.task.frames[k]
        if stale:
            log.info("chat %s: %d frames from an earlier hub run dropped (ids restart per run)", cid, len(stale))
        for f in self.task.frames.values():
            if f.get("live") and f.get("task") != tid:
                f["live"] = f.get("t", 0) > time.time() - LIVE_MAX_S  # an older task's frame is not "now" any more
        t = self.task
        self.runner = asyncio.create_task(self._run(t))
        t.began = False
        self.runner.add_done_callback(lambda fut, t=t: self._runner_done(fut, t))
        await self.push_status()

    def _runner_done(self, fut, t) -> None:
        """A task cancelled before its coroutine ever ran never reaches _run's handler, so nobody heard it stop
        (12-15: Operator stop right after the task went out left the bench and the app waiting). End it here."""
        if fut.cancelled() and not getattr(t, "began", True):
            async def end():
                reason = t.cancel_reason or "cancelled"
                await self.event("cancelled", f"Stopped ({reason}).", reason=reason)
                log.info("task %s ended: cancelled (%s) before it started", t.id, reason)
                if self.runner is fut:
                    self.runner = None
                t.step = "done"
                await self.push_status()
            asyncio.ensure_future(end())

    async def followup(self, mid, text: str, watch: bool = False) -> None:
        """The user wrote again in the running chat: queue it; Claude gets it right after the current tool call (as user
        text next to the tool_results), or as the next task in this chat if the task ends first."""
        t = self.task
        text = text.strip()
        if not text:
            return
        t.inbox.append((mid, ("[WATCH] " if watch else "") + text))
        if watch:
            t.cue_wake = True  # a newer sighting: a running look_around stops so Claude can re-plan
        t.wake.set()
        log.info("message for task %s while working (msg %s): %s", t.id, mid, text[:200])
        ev = {"t": "agent_event", "id": t.id, "msg": mid, "chat": t.chat, "kind": "user", "text": text[:2000],
              "queued": True}
        self.chats.add_event(t.chat, dict(ev, ts=time.time()))
        await self.hub.send(**ev)
        await self.push_status()

    def _take_inbox(self, t: Task) -> list:
        """Queued messages as user text blocks (cleared)."""
        out = [{"type": "text", "text": (
            f"NEW WATCH SIGHTING while you work (event {mid}), newer than what you are chasing: {txt[8:]}\n"
            "The target moved: re-plan toward this newer sighting now (camera_view that camera, then go), "
            "keep the photos you already have." if txt.startswith("[WATCH] ") else
            f"User, new message while you work (msg {mid}): {txt}\n"
            "Read it now: adapt the plan, answer it, or stop, as it asks.")} for mid, txt in t.inbox]
        if t.inbox:
            log.info("delivered %d message(s) to Claude", len(t.inbox))
        t.inbox.clear()
        return out

    async def on_cue(self, m: dict) -> None:
        """A live person cue from a camera on the dog: queued for Claude (next tool boundary); a fresh one pauses a
        running drive / look_around. Shown in the app as event kind "cue"."""
        t = self.task
        if m.get("kind") == "backfill":  # the hub's scan of recent frames ended: one short note, no wake
            t.notes.append([{"type": "text", "text": _backfill_text(m)}])
            log.info("backfill note: %s", m.get("summary"))
            return
        if m.get("kind") == "backfill_hit":  # past person frames found by that scan: a note (+ image), wakes a wait
            await self._backfill_hits(t, m)
            return
        t.cues.append(m)
        if m.get("fresh") and _wants_people(t):
            t.cue_wake = True
        t.wake.set()
        txt = (f"person on {_cue_cam(m)} at {_clock(m.get('ts') or time.time())}: bearing {m.get('bearing_deg')} deg, "
               f"~{m.get('range_m')} m")
        log.info("cue: %s (frame %s, fresh %s)", txt, m.get("frame"), m.get("fresh"))
        await self.event("cue", txt, frame=m.get("frame"))

    async def _backfill_hits(self, t: Task, m: dict) -> None:
        hits = [h for h in (m.get("hits") or []) if isinstance(h, dict)]
        if not hits:
            return
        lines = "; ".join(_bf_hit(h) for h in hits) + (f"; +{m['more']} more" if m.get("more") else "")
        blocks = [{"type": "text", "text": f"PAST SIGHTING (the task-start scan of the last {m.get('window_min'):g} min of "
                                           f"dog / rider frames found a person; MEMORY, not now): {lines}."}]
        h = hits[0]
        if _wants_people(t) and h.get("frame") is not None:
            j = await self.hub.get_bytes(f"/memory/frame/{h['frame']}.jpg", 4.0)
            if j:
                view = await asyncio.to_thread(resize_jpeg, j, 768, 85)
                w, hh = self._size(view)
                rider = str(h.get("src") or "").startswith("rider")
                fid = int(h["frame"])
                t.frames[fid] = {"kind": EXT_KIND if rider else "camera", "live": False, "t": float(h.get("t") or 0),
                                 "pose": None, "w": w, "h": hh, "src": "backfill", "jpeg": None, "full": None,
                                 "task": t.id, "sess": self._mem_session(), "camera": h.get("src"), "name": _cue_cam(h)}
                blocks += [{"type": "text", "text": self._frame_note(t, fid) + " (the newest of these)"}, img_block(view)]
        t.notes.append(blocks)
        log.info("backfill hits: %s", lines[:200])
        if _wants_people(t):
            t.wake.set()

    async def _take_cues(self, t: Task) -> list:
        """Unread cues -> user blocks: per camera the newest (with how many were merged) and its image."""
        if not t.cues:
            return []
        by: dict = {}
        for c in t.cues:
            k = c.get("src")
            if k in by:
                c = dict(c, n=int(c.get("n") or 1) + int(by[k].get("n") or 1))
            by[k] = c
        t.cues.clear()
        t.cue_wake = False
        pose = self.pose()
        out = []
        for c in sorted(by.values(), key=lambda c: c.get("ts") or 0):
            out.append({"type": "text", "text": _cue_text(c, pose)})
            fid = c.get("frame")
            if not _wants_people(t):  # a task about something else: one line, no image
                continue
            j = await self.hub.get_bytes(f"/memory/frame/{fid}.jpg", 4.0) if fid is not None else None
            if not j:
                continue
            view = await asyncio.to_thread(resize_jpeg, j, 768, 85)
            w, h = self._size(view)
            rider = str(c.get("src") or "").startswith("rider")
            t.frames[int(fid)] = {"kind": EXT_KIND if rider else "camera", "live": True, "t": float(c.get("ts") or time.time()),
                                  "pose": None if rider else c.get("pose"), "w": w, "h": h, "src": "cue",
                                  "jpeg": view, "full": j, "task": t.id, "sess": self._mem_session(),
                                  "camera": c.get("camera"), "name": _cue_cam(c)}
            out += [{"type": "text", "text": self._frame_note(t, int(fid)) + f" (the cue's frame, box {c.get('box')} in "
                                                                              f"{c.get('w')}x{c.get('h')} px)"},
                    img_block(view)]
        log.info("delivered %d cue(s) to Claude", len(by))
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
        head = ("Task from Watch (a fixed camera's rule, not a person; report goes to the user)" if t.source == "watch"
                else "Task from the user")
        lines = [f"{head}: {t.text}", "",
                 f"Dog pose: x {pose.get('x', 0):.2f}, y {pose.get('y', 0):.2f}, yaw {math.degrees(pose.get('yaw', 0)):.0f} deg.",
                 "Mode: " + ("PLAN ONLY (the dog will not move; plan and show viewpoints)" if plan_only else "DRIVE (the dog moves)")
                 + ("" if dimos else "; DimOS planner is NOT connected, go_to will fail"),
                 self._limits_line(t),
                 f"Local detector target: {t.target.label() if t.target else 'none (no simple colour in the task)'}.",
                 _cams_block(st.get("cameras"), (st.get("map") or {}).get("T_M_odom"))]
        return "\n".join(lines)

    def _limits_line(self, t: Task | None = None) -> str:
        dl = _deadline_min(t.text) if t is not None else None
        if dl is not None:
            # one time number only (12-15: with "safety cap ... / 30 min" next to "You have 10 minutes" the agent
            # thought 13.8 min were left at 3:24)
            return (f"Time: the task gives you {dl:g} min; every turn shows the time used and left. That is your only "
                    f"time limit. A ${MAX_COST_USD:g} cost safety cap also applies; the user sees the cost live and can Stop.")
        caps = []
        if self.max_viewpoints is not None:
            caps.append(f"{self.max_viewpoints} viewpoints")
        if self.max_calls is not None:
            caps.append(f"{self.max_calls} model calls")
        return ("Limits: " + (", ".join(caps) if caps else "no step or viewpoint limit") +
                (f"; safety cap ${MAX_COST_USD:g} / {MAX_TASK_MIN:g} min" if (MAX_COST_USD or MAX_TASK_MIN) else "; no cost or time cap") +
                " (the user sees the cost live and can Stop). Work until the task is done.")

    def _over_cap(self, t: Task) -> str | None:
        c, m = _cost(t.usage, t.model) + t.judge_usd, (time.time() - t.t0) / 60.0
        if MAX_COST_USD and c >= MAX_COST_USD:
            return f"${c:.2f} spent (cap ${MAX_COST_USD:g})"
        if MAX_TASK_MIN and m >= MAX_TASK_MIN:
            return f"{m:.0f} min (cap {MAX_TASK_MIN:g} min)"
        return None

    async def _start_views(self, t: Task) -> list:
        """Every camera on the dog with the task (heelbench 12-14: the agent judged a covered AC unit a mesh gate from
        one dark rider view while the dog camera showed a block wall). It orients from these before the first move."""
        out = [{"type": "text", "text": "CAMERAS ON THE DOG RIGHT NOW (orient from these before you plan):"}]
        try:
            dog = await self.tool_camera_frames(t, 1)
            if isinstance(dog, list):
                out += [{"type": "text", "text": "Dog camera (low, faces forward):"}] + dog
            for c in [c for c in await self._cameras() if c.get("kind") == "phone"]:
                meta = c.get("meta") or {}
                facing = str(meta.get("facing") or ("backward" if str(c["id"]).endswith("-front") else "forward"))
                v = await self.tool_camera_view(t, c["id"])
                if isinstance(v, list):
                    out += [{"type": "text", "text": f"Rider {c['id']} (on the dog's back, faces {facing}):"}] + v
        except Exception:
            log.exception("start views")
        return out if len(out) > 1 else []

    async def _first_extra(self, t: Task) -> list:
        """A Watch task names its event snapshot (/cameras/<cam>/events/<id>.jpg): show it with the task (saves a call)."""
        m = EVENT_SNAP_RE.search(t.text)
        if not m:
            return []
        j = await self.hub.get_bytes(m.group(0), 5.0)
        if not j:
            return []
        cam = {"id": m.group(1), "name": _cam_name(self.hub.state.get("cameras"), m.group(1))}
        fid, view = await self._ext_shown(t, j, cam, src="watch_event", event=m.group(2))
        return [{"type": "text", "text": self._frame_note(t, fid) + " (the event snapshot named in the task)"},
                img_block(view)]

    def _router(self):
        """The OpenRouter client (Anthropic SDK pointed at OpenRouter), or None without a key."""
        if getattr(self, "_or_client", None) is None:
            key = read_key(OPENROUTER_KEY_PATH)
            if key is None:
                return None
            import anthropic
            self._or_client = anthropic.AsyncAnthropic(api_key=key, base_url=OPENROUTER_URL, max_retries=3,
                                                       timeout=180.0,
                                                       default_headers={"Authorization": f"Bearer {key}"})
        return self._or_client

    async def _create(self, client, messages, t: Task | None = None):
        model = (t.model if t is not None and t.model else MODEL)
        effort = (t.effort if t is not None and t.effort else EFFORT)
        system, tools = PROFILES.get(t.profile if t is not None else "", (SYSTEM, TOOLS))
        if not model.startswith("claude-"):  # OpenRouter: no Claude-only params (adaptive thinking, effort, betas)
            rc = self._router()
            if rc is None:
                raise RuntimeError(f"no OpenRouter key in {OPENROUTER_KEY_PATH} for {model}")
            return await rc.messages.create(
                model=model, max_tokens=16000, tools=tools, messages=messages,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}])
        kw = dict(model=model, max_tokens=32000 if effort in ("xhigh", "max") else 16000,
                  system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                  tools=tools, messages=messages,
                  thinking={"type": "adaptive", "display": "summarized"},
                  output_config={"effort": effort},
                  cache_control={"type": "ephemeral"})  # auto: caches the growing conversation too
        if FALLBACKS:
            kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return await client.beta.messages.create(**kw)

    async def _run(self, t: Task) -> None:
        t.began = True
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
        try:
            extra = await self._first_extra(t)
        except Exception:  # a missing snapshot never blocks the task
            log.exception("event snapshot for the task")
            extra = []
        if messages and messages[-1].get("role") == "user":
            messages[-1]["content"] = list(messages[-1]["content"]) + [first] + extra
        else:
            messages.append({"role": "user", "content": [first] + extra})
        try:
            if not follow:  # every dog camera with the task; inside the try so a Stop here still ends with an event
                views = await self._start_views(t)
                if views:
                    messages[-1]["content"] = list(messages[-1]["content"]) + views
            while True:
                self.check()
                if self.max_calls is not None and t.calls >= self.max_calls:
                    await self._finish("failed", f"call budget used ({self.max_calls} calls); no report")
                    return
                if t.capped > CAP_GRACE_CALLS:
                    await self._finish("failed", f"safety cap reached ({self._over_cap(t)}); no report. Say \"keep "
                                       "going\" to continue in this chat.")
                    return
                t.step = "thinking"
                t.calls += 1
                await self.push_status()
                try:
                    resp = await self._create(client, messages, t)
                except anthropic.AuthenticationError:
                    self._client = None
                    await self._finish("failed", "the API key was rejected: check ~/.anthropic_api_key")
                    return
                except anthropic.PermissionDeniedError as e:
                    await self._finish("failed", f"API permission denied: {e.message}"[:300])
                    return
                except anthropic.BadRequestError as e:
                    # 12-11 18:12: a follow-up in a chat begun before a deploy that changed SYSTEM / TOOLS -> 400
                    # "Invalid `signature` in `thinking` block ... bound to a different conversation". Earlier turns'
                    # thinking is not needed: drop it from the history and try once more.
                    if "signature" in (e.message or "") and (_strip_thinking(messages) or
                                                             _strip_thinking(messages, keep_last=False)):
                        log.warning("chat %s: thinking blocks from an older prompt dropped after: %s", t.chat,
                                    e.message[:160])
                        t.calls -= 1
                        continue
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
                    while t.drive is not None and not self._has_news(t, False):
                        # Claude ended its turn while the dog drives: an implicit wait, never "done" mid-drive
                        await self._wait_news(t, WAIT_MAX_S, any_cue=False)
                    if self._has_news(t, False):
                        news = self._take_inbox(t) + await self._take_cues(t) + self._take_notes(t)
                        if t.drive is not None:
                            news.append({"type": "text", "text": self._progress_line(t)})
                        messages.append({"role": "user", "content": news})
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
                results += await self._take_cues(t)
                results += self._take_notes(t)
                if len(results) > len(uses) and t.drive is not None:
                    results.append({"type": "text", "text": self._progress_line(t)})
                used = time.time() - t.t0
                dl = _deadline_min(t.text)
                clock = f"Task clock: {_mmss(used)} used"
                if dl is not None:
                    clock += f"; {_mmss(max(0.0, dl * 60 - used))} left of your {_mmss(dl * 60)}"
                results.append({"type": "text", "text": clock + " (min:sec)."})
                if self.max_calls is not None and t.calls == self.max_calls - 1:
                    results.append({"type": "text", "text": "Budget: your next model call is the last one. Call report now."})
                cap = self._over_cap(t)
                if cap:
                    t.capped += 1
                    if t.capped == 1:
                        log.info("task %s: safety cap %s", t.id, cap)
                        results.append({"type": "text", "text": f"Safety cap reached: {cap}. Report now: what you "
                                        "found, where you looked, what is left. The user can say keep going."})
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
            self._route_clear(t)  # no queued waypoint goes out after the task
            await self._drop_drive(t)
            t.step = "done"
            self.runner = None
            chatstore.close_dangling(messages, f"task ended ({t.cancel_reason or 'stopped'})")
            self.chats.save(t.chat)
            await self.push_status()
            t.inbox[:] = [x for x in t.inbox if not x[1].startswith("[WATCH] ")]  # camera news dies with its task
            if t.inbox and not t.cancel_reason and self.task is t:
                # the task ended (report) before the message reached Claude: it becomes the next task in this chat
                mid = t.inbox[-1][0]
                text = "\n".join(x for _, x in t.inbox)
                t.inbox.clear()
                await self.start(mid, text, t.chat, echoed=True, role="pilot")  # a camera never follows up (hub refuses while armed)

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
        halted = None
        if name in MOTION_TOOLS or name in ("go_to", "stop"):
            self._route_clear(t)  # the model moves the dog itself: the rest of a queued route is dropped
            async with t.go_lock:  # a queued leg that is issuing its goal right now finishes (or aborts) first
                pass
        if name in MOTION_TOOLS and t.drive is not None and fn is not None:
            halted = await self._halt_drive(t, name)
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
        if t.stuck is not None and not err:
            if name == "look_around":
                t.stuck["look"] = True
            elif name in ("nudge", "set_tight"):
                t.stuck["move"] = True
        if halted:
            content = [{"type": "text", "text": halted}] + content if isinstance(content, list) else \
                f"{halted}\n{content}"
        frames = [f for f in t.tool_frames if isinstance(f, int) and f > 0]
        log.info("tool %s -> %s%s", name, "error: " + str(content)[:600] if err else "ok",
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

    def _mem_session(self):
        return (self.hub.state.get("memory") or {}).get("session")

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
                         "full": full if (live and kind == "camera") else None, "sess": self._mem_session()}
        t.tool_frames.append(fid)
        return fid

    def _frame_note(self, t: Task, fid: int) -> str:
        f = t.frames.get(fid) or {}
        age = time.time() - f.get("t", time.time())
        when = "NOW (live, this task)" if f.get("live") else f"MEMORY ({_ago(age)}, {_clock(f.get('t'))})"
        if f.get("kind") == EXT_KIND:  # never mistaken for the dog's view
            return (f"frame {fid}: CAMERA '{f.get('name')}' (fixed camera {f.get('camera')}, not the dog), "
                    f"{'NOW' if f.get('live') else when} taken {_clock(f.get('t'))}, {f.get('w')}x{f.get('h')} px")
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
        cams = [c for c in self._placed(self.hub.state.get("cameras") or []) if c.get("pos") or c.get("footprint")]
        mark = {"seen": "todo", "candidate": "?", "searched": "ok", "not_it": "x", "found": "FOUND", "blocked": "blocked"}
        notes = [{"name": f"[{mark.get(n['status'], n['status'])}] {n['name']}"[:24], "x": n["x"], "y": n["y"]}
                 for n in t.notebook]  # your own notebook, drawn like places
        walls = []
        if self._searching(t) and not t.walls_off:  # the harness's list of things at walls, and where to line up
            await self._wall_scan(t, "map")
            walls = [{"id": o["id"], "x": o["x"], "y": o["y"], "len": o.get("len"), "status": o["status"],
                      "lineups": Ledger.line_up(o) if o["status"] == "pending" else []} for o in t.walls.objs]
        png, meta = await asyncio.to_thread(
            mapimg.render, pose, grid=self.hub.grid, cloud=cloud, coverage=cov, places=list(places) + notes,
            hits=t.mem_hits,
            viewpoints=t.viewpoints, planned=[{**p, "n": len(t.viewpoints) + k} for k, p in enumerate(t.planned, 1)],
            path=d.get("path") or [], target=target, ground_z=(cloud or {}).get("ground_z"), title=t.text[:60],
            cameras=cams, walls=walls)
        info = {"dog": {k: round(v, 2) for k, v in pose.items()}, "extent": {k: float(v) for k, v in meta.items()},
                "places": [p.get("name") for p in places][:20], "notebook_drawn": len(notes),
                "coverage": cov is not None,
                "map_points": (cloud or {}).get("count", 0), "viewpoints_left": self._vp_left(t)}
        if cams:
            info["cameras_drawn"] = [c["id"] for c in cams]
        mid = await self._shown(t, _png_to_jpeg(png), pose, kind="map", src="map_image")
        info["map_frame"] = mid  # a map, not a photo: never cite it as a find
        t.frames[mid]["map"] = {"x0": float(meta["x0"]), "y0": float(meta["y0"]), "x1": float(meta["x1"]),
                                "y1": float(meta["y1"]), "ppm": float(meta["px_per_m"]), "margin": mapimg.MARGIN}
        info["point_at_it"] = (f"go_to(frame={mid}, px=[u, v]) sends the dog to the spot at that pixel of this map "
                               "(face and map_note take frame + px too): point at free floor (white)")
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
            self._shot(t, fid, "dog")
            wall = await self._wall_photo(t, fid, "dog") if k == 0 else ""
            content.append(img_block(j))
            content.append({"type": "text", "text": self._frame_note(t, fid) + " " +
                            json.dumps({"frame_id": fid, "pose": _r(pose), "center_range_m": self._center_range(pose),
                                        "detector": hits}) + (" " + wall if wall else "")})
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
            rp = None  # 12-17: a 4K still per heading made each spin ~75 s (5 of 18 min); spins use the dog camera again
            if rp:
                content.append({"type": "text", "text": f"heading {k + 1}/{self.look_steps}, yaw "
                                f"{round(math.degrees(pose['yaw']))} deg: rider 4K still (camera_zoom it for detail)"})
                content += rp
                fid = None
            elif j:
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
            if t.cue_wake:
                t.cue_wake = False
                content.append({"type": "text", "text": f"stopped turning after {k + 1} headings: a live cue "
                                "arrived (below)"})
                break
            r = await self.hub.request("agent_turn", "agent_turn_result", 15.0, dyaw=step)
            self.check()
            if not r or not r.get("ok"):
                why = (r or {}).get("reason") or "no answer from the hub"
                content.append({"type": "text", "text": f"turn refused/stopped: {why}; {k + 1} headings only"})
                break
            await asyncio.sleep(0.3)  # let the camera settle
        cl = await self.hub.request("clearance", "clearance_result", 5.0)
        if cl and cl.get("ok") and cl.get("sectors"):
            content.append({"type": "text", "text": "Clearance all round now (free_m walking straight that way, null "
                            "= > 3 m; bearing from the heading, + left; heading_deg = face() target), widest first: "
                            + json.dumps(_open_sectors(cl["sectors"], self.pose()))})
        if hit:
            content.insert(0, {"type": "text", "text": f"DETECTOR HIT: {t.target.label()} candidate at about "
                               f"({hit['x']}, {hit['y']}), bearing {hit['bearing_deg']} deg, range {hit['range_m']} m "
                               f"({hit['range_src']}) in frame {t.seen_fid}. Confirm on the frame."})
        return content or ("no camera frame from the hub", True)

    @staticmethod
    def _stand_action(t: Task) -> str:
        """Sit 1009 is left with RiseSit 1010; StandUp 1004 is for lying (StandDown) and the default."""
        return "rise_sit" if t.posed == "sit_down" else "stand"

    async def _restand(self, t: Task) -> str | None:
        name = self._stand_action(t)
        r = await self.hub.request("agent_action", "agent_action_result", 5.0, name=name)
        if not r or not r.get("ok"):
            return (r or {}).get("reason") or "no answer from the hub"
        t.posed = None
        await asyncio.sleep(STAND_WAIT_S[name])  # StandUp / RiseSit take ~2 s (UNVERIFIED for RiseSit)
        self.check()
        return None

    async def tool_pose(self, t: Task, name: str):
        name = {"sit": "sit_down", "lie": "lie_down", "lie_down": "lie_down", "stand": "stand"}.get(str(name).strip())
        if name is None:
            return "name must be stand, sit or lie_down", True
        if self.plan_only():
            return "plan only mode: the dog does not move (no pose change)", True
        if name == "stand" and t.posed is None:
            return json.dumps({"pose": "stand", "note": "already standing"})
        if name == "stand":
            why = await self._restand(t)
            if why:
                return f"pose refused: {why}", True
            return json.dumps({"pose": "stand", "note": "standing"})
        if t.posed and t.posed != name:  # sit <-> lie: stand up in between (each pose has its own way back)
            why = await self._restand(t)
            if why:
                return f"pose refused: could not stand up first: {why}", True
        r = await self.hub.request("agent_action", "agent_action_result", 5.0, name=name)
        if not r or not r.get("ok"):
            return f"pose refused: {(r or {}).get('reason') or 'no answer from the hub'}", True
        t.posed = name
        await asyncio.sleep(2.5)
        self.check()
        note = "the agent holds control while the body is down; go_to, look_around and nudge stand it up first"
        if name == "sit_down":
            note = ("sitting on its haunches: the camera points upward. Take camera_frames (and camera_zoom) now, then "
                    "pose(stand). " + note)
        return json.dumps({"pose": "sit" if name == "sit_down" else name, "note": note})

    async def tool_tilt(self, t: Task, pitch_deg: float):
        p = max(-20.0, min(20.0, float(pitch_deg)))
        if self.plan_only():
            return "plan only mode: the dog does not move (no tilt)", True
        r = await self.hub.request("agent_action", "agent_action_result", 5.0, name="euler",
                                   params={"pitch": math.radians(p)})
        if not r or not r.get("ok"):
            return f"tilt refused: {(r or {}).get('reason') or 'no answer from the hub'}", True
        first = abs(p) > 0.05 and abs(t.tilt_deg) <= 0.05
        t.posed = "tilt" if abs(p) > 0.05 else None
        t.tilt_deg = p
        # a first tilt: BalanceStand, 1.5 s, then the pitch (hub agenthook, recipe measured on the dog 12-18)
        await asyncio.sleep(3.3 if first else (1.5 if abs(p) > 0.05 else 1.0))
        self.check()
        rpy = self.hub.state.get("rpy")
        now = round(math.degrees(float(rpy[1])), 1) if isinstance(rpy, list) and len(rpy) == 3 else None
        if now is not None and abs(p) > 5 and abs(now) < abs(p) * 0.5:
            t.tilt_deg = 0.0 if abs(now) < 3 else now
            return (f"the body did not pitch: asked {p} deg, the IMU reads {now} deg. Do not count on the tilt for "
                    "this photo: back up 0.3 m instead so the ground at the object's base is in the picture, or "
                    "try tilt once more."), True
        return json.dumps({"pitch_deg": p, "imu_pitch_deg": now, "note": "body pitched (+ = nose down: 0.26 rad read +14.5 deg on the IMU 12-18; held until tilt(0)); the camera "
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
        if f is None or f["kind"] not in ("camera", EXT_KIND):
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
        if f["kind"] == EXT_KIND:
            t.frames[zid].update(camera=f.get("camera"), name=f.get("name"))
        return [img_block(jz), {"type": "text", "text": f"zoom frame {zid} of frame {fid} region "
                                f"{[round(v) for v in box]} ({'NOW' if f['live'] else 'MEMORY'}), {size[0]}x{size[1]} px, "
                                f"x{size[0] / box[2]:.1f}. You may cite zoom frame {zid} with px in it (locate / report)."}]

    def _vp_left(self, t: Task):
        return "unlimited" if self.max_viewpoints is None else self.max_viewpoints - self._vp_used(t)

    def _vp_used(self, t: Task) -> int:
        return sum(1 for v in t.viewpoints if not v.get("approach") and not v.get("leg"))

    async def _is_sure(self, x, y) -> bool:
        """A tagged place (the user's own label) is a sure target."""
        p = await self.hub.get_json("/memory/places", 5.0) or []
        return any(math.hypot(float(q.get("x", 1e9)) - x, float(q.get("y", 1e9)) - y) <= SURE_PLACE_M
                   for q in p if isinstance(q, dict))

    async def _route(self, path, gx, gy):
        cloud = await self.hub.get_json("/map/cloud?max=80000", 10.0)

        def calc():
            return locate.route_check(path, (gx, gy), locate.occupancy(cloud, None, h_lo=locate.WALL_LO),
                                      locate.floor_known(cloud))
        try:
            return await asyncio.to_thread(calc)
        except Exception:
            log.warning("route check failed", exc_info=True)
            return None

    async def _point(self, t: Task, frame, px):
        """A place given by pointing at an image the agent was shown (12-18: cleaner than reading numbers
        off the grid, and the same idea as SuperSONIC's point-in-the-camera-image targets). A map_image frame: the
        pixel is that spot of the map (its own scale). A photo: what is seen at the pixel (locate: bearing from the
        lens, range from the LiDAR or the ground plane). -> ({x, y, src, cell?}, None) or (None, why not)."""
        try:
            fid, u, v = int(frame), float(px[0]), float(px[1])
        except (TypeError, ValueError, IndexError):
            return None, "pointing needs frame = the id of an image you were shown and px = [u, v] in its pixels"
        f = t.frames.get(fid)
        if f is None:
            return None, f"frame {fid} is not an image shown to you in this task"
        if f["kind"] != "map":
            res, err = await self._locate(t, fid, [u, v])
            if err:
                return None, err
            return {"x": round(res["x"], 2), "y": round(res["y"], 2), "src": res["src"]}, None
        m = f.get("map")
        if not m:
            return None, f"map frame {fid} has no scale stored: call map_image again and point at the new one"
        x = m["x0"] + (u - m["margin"]) / m["ppm"]
        y = m["y1"] - (v - m["margin"]) / m["ppm"]
        if not (m["x0"] <= x <= m["x1"] and m["y0"] <= y <= m["y1"]):
            return None, (f"pixel [{u:.0f}, {v:.0f}] is outside the drawn map (the margin or the legend): the map "
                          f"area runs from pixel {m['margin']} to {m['margin'] + (m['x1'] - m['x0']) * m['ppm']:.0f} "
                          f"across and {m['margin']} to {m['margin'] + (m['y1'] - m['y0']) * m['ppm']:.0f} down")
        out = {"x": round(x, 2), "y": round(y, 2), "src": "map"}
        g = mapimg.grid_cells(self.hub.grid)
        if g is not None:
            a, res, ox, oy = g
            i, j = int(math.floor((x - ox) / res)), int(math.floor((y - oy) / res))
            if 0 <= j < a.shape[0] and 0 <= i < a.shape[1]:
                out["cell"] = ("unknown", "free", "occupied")[min(2, int(a[j, i]))]
        return out, None

    @staticmethod
    def _point_note(frame, px, pt: dict) -> str:
        n = f"pointed at frame {frame} px {list(px)} = ({pt['x']}, {pt['y']})"
        if pt.get("cell") == "occupied":
            n += ": that pixel is on an obstacle (black); the dog stops beside it. Point at white floor next time"
        elif pt.get("cell") == "unknown":
            n += ": that pixel is floor the LiDAR has not seen (grey)"
        elif pt["src"] == "lidar":
            n += ": the thing the LiDAR sees at that pixel; the dog stops short of it"
        return n + "."

    async def tool_go_to(self, t: Task, x=None, y=None, stop_m: float = 0.0, plan=None, sure: bool = False,
                         accept_route: bool = False, then=None, frame=None, px=None):
        """go_to; with then=[{x, y}, ...] a route: the dog drives through every waypoint without a model call in
        between (12-17: "map the entire yard first, fast"; 56 % of a run was the dog waiting on the model).
        The goal and the waypoints are x, y, or a pixel pointed at in an image (frame + px; waypoints: {px})."""
        pointed = ""
        if px is not None:
            pt, why = await self._point(t, frame, px)
            if pt is None:
                return why, True
            x, y = pt["x"], pt["y"]
            pointed = self._point_note(frame, px, pt)
            if pt["src"] == "lidar" and not stop_m:
                stop_m = 0.8  # the pixel is on a thing: stop beside it, not in it
        elif x is None or y is None:
            return "go_to needs x, y or frame + px (a pixel of a map_image or of a photo)", True
        pts = []
        for q in (then if isinstance(then, list) else [])[:ROUTE_MAX]:
            try:
                if isinstance(q, dict) and q.get("px") is not None:
                    pt, why = await self._point(t, q.get("frame", frame), q["px"])
                    if pt is None:
                        return f"waypoint {q['px']}: {why}", True
                    pts.append({"x": pt["x"], "y": pt["y"]})
                    continue
                pts.append({"x": round(float(q["x"]), 2), "y": round(float(q["y"]), 2)})
            except (KeyError, TypeError, ValueError):
                continue
        stay = await self._leave_check(t, [{"x": x, "y": y}] + pts)  # a route must not carry the dog away either
        if stay:
            return stay, True
        if not pts or self.plan_only():
            res = await self._go_to(t, x, y, stop_m=stop_m, plan=plan, sure=sure, accept_route=accept_route)
            return _append(res, pointed) if pointed else res
        t.queue, t.route = pts, {"n": len(pts) + 1, "done": 0, "skipped": []}
        t.planned = [dict(q) for q in pts[:10]]
        res = await self._go_to(t, x, y, stop_m=stop_m, plan=None, sure=sure, accept_route=True)
        c, err = self._res(res)
        note = ((pointed + " " if pointed else "") +
                f"ROUTE: {len(pts)} more waypoint(s) queued {json.dumps(pts) if pointed else ''}; the dog drives "
                "through all of them without stopping and "
                "ROUTE ENDED arrives as a note. Meanwhile: frames_at() (what it just passed), map_note, map_image, "
                "camera_zoom. Any move of yours (go_to, face, nudge, look_around, tilt, stop) drops the rest of the route.")
        if not err and t.drive is not None:
            return _append(c, note)
        # the first leg ended inside the hold (arrived at once, or refused): carry on with the queue
        self._route_leg(t, x, y, c, err)
        self._spawn(t, self._route_next(t, t.route_gen))
        return _append(c, ("first waypoint skipped, the route goes on. " if err else "") + note)

    def _left_s(self, t: Task) -> float | None:
        return None if not t.limit_min else t.limit_min * 60.0 - (time.time() - t.t0)

    async def _leave_check(self, t: Task, pts: list) -> str | None:
        """12-18: the agent took a few photos at the side-yard bins, drove off, and called them checked. Once the
        dog has started on a thing at a wall (a photo of it, or a stop next to it), it does not drive further than
        LEAVE_R from it until its line shots are done, the judge accepted a reason, or the last LEAVE_LAST_S of
        the time. Backing up for room and going round to its other end stay possible; short hops away do not add
        up (the goal must not be further from it than the dog is now). pts: the goal and every route waypoint.
        Never a deadlock: after HOLD_MAX_REFUSALS refusals and HOLD_MAX_S on it, it is released as unfinished."""
        if not WALL_LEASH or not self._searching(t) or t.walls_off:
            return None
        left = self._left_s(t)
        if left is not None and left < LEAVE_LAST_S:
            return None
        p = self.pose()
        await self._wall_scan(t, "go_to")
        o = t.walls.current(p["x"], p["y"])
        if o is None:
            return None
        d_now = math.hypot(o["x"] - p["x"], o["y"] - p["y"])
        far = False
        for q in pts:
            try:
                d_goal = math.hypot(o["x"] - float(q["x"]), o["y"] - float(q["y"]))
            except (KeyError, TypeError, ValueError):
                continue
            if d_goal > max(LEAVE_R, d_now + 0.3) or (d_now > LEAVE_R and d_goal > LEAVE_R):
                far = True
        if not far:
            return None
        o["refused"] += 1
        if o["refused"] >= HOLD_MAX_REFUSALS and time.time() - (o["engaged"] or 0) >= HOLD_MAX_S:
            o["status"] = "unfinished"
            log.info("wall hold released, unfinished: %s", Ledger.label(o))
            return None
        lu = self._lineups(o)
        need = f" The photo judge asked for: {o['need']}." if o["need"] else ""
        return (f"not moving away yet: you started on {Ledger.label(o)} and the strip between it and its wall is "
                f"not photographed down the wall line.{need}"
                + (f" Missing: {lu}." if lu else "")
                + " Do it now: go_to that spot, face that heading (the dog parallel to the wall), set_tight(true), "
                  "nudge(left_m=+-1.0) sideways to the wall until the brake stops you, nudge forward until the "
                  "object is 0.5-1 m ahead, rider_photo(lens=ultrawide); the result says whether it counted. Moves "
                  "near it are allowed. If an end truly cannot be reached, or nothing stands there, take the "
                  "closest photo you can and map_note it blocked (x, y, the reason): the photo judge decides.")

    async def _go_to(self, t: Task, x, y, stop_m: float = 0.0, plan=None, sure: bool = False,
                     accept_route: bool = False, _gen: int | None = None):
        x, y, stop_m = float(x), float(y), max(0.0, min(3.0, float(stop_m or 0.0)))
        if not (math.isfinite(x) and math.isfinite(y)):
            return "x, y must be numbers", True

        def dropped() -> bool:  # a queued route leg whose route the model replaced meanwhile
            return _gen is not None and (_gen != t.route_gen or t.route is None)
        approach = stop_m > 0
        cont = t.trip is not None and math.hypot(x - t.trip["x"], y - t.trip["y"]) < 0.5  # next leg of the same trip
        if not cont:
            t.trip = None
        if self.max_viewpoints is not None and not approach and not cont and self._vp_used(t) >= self.max_viewpoints:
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
        snap, walls = await self._snap(gx, gy, pose, target=(x, y) if approach else None, stop_m=stop_m)
        if dropped():
            return "route dropped", True
        snap_note = None
        if snap is not None:
            ax, ay = gx, gy
            gx, gy = snap["x"], snap["y"]
            if snap["moved_m"] >= 0.05 or not snap["ok_1m"]:
                snap_note = {"asked": [round(ax, 2), round(ay, 2)], "sent": [gx, gy], "clear_m": snap["clear_m"],
                             "asked_clear_m": snap["asked_clear_m"], "moved_m": snap["moved_m"],
                             "note": ("moved to open space (>= 1 m from recorded obstacles). " + GET_CLOSE
                                      if snap["ok_1m"] else
                                      "no point with 1 m clearance nearby (tight spot): sent the most open one. "
                                      + GET_CLOSE)}
                log.info("goal snapped (%.2f, %.2f) -> (%.2f, %.2f) clear %.2f (asked %.2f)", ax, ay, gx, gy,
                         snap["clear_m"], snap["asked_clear_m"])
        straight = math.hypot(gx - pose["x"], gy - pose["y"])
        hit = locate.wall_between(walls, (pose["x"], pose["y"]), (gx, gy))
        if hit is not None and straight <= ACROSS_CHECK_M and not accept_route and not cont:
            # 12-12 11:37: gate in view 1.4 m off, zoom blurry; go_to an old photo's pose 1.6 m away ON the far side
            # of the fence -> DimOS planned the long way round. A near goal behind a wall is never sent unasked.
            log.info("goal (%.2f, %.2f) not sent: wall %.2f m along the %.2f m line from the dog", gx, gy, hit, straight)
            return json.dumps({
                "result": "not sent: across a wall", "goal": [round(gx, 2), round(gy, 2)],
                "straight_m": round(straight, 2), "wall_at_m": hit, "pose": _r(pose),
                "meaning": f"the straight line from the dog to the goal hits a recorded wall/fence {hit} m out: the "
                           "goal is on the other side, and the planner would take the long way round (or fail)",
                "next": "work from this side: nudge / back up for a better angle, pose(sit) for things above the "
                        "camera, camera_zoom; or pick a point on the dog's side (check map_image / clearance). If "
                        "the other side is really where the dog must go, go_to with accept_route true (it then "
                        "drives in legs and stops if the way round is long)"}), True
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
        if cont:
            vp["leg"] = True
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
        replaced = t.drive_info if t.drive is not None else None
        await self._drop_drive(t)  # a new goal replaces the running one at once (DimOS holds one goal)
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
            out = {"result": "plan only: the dog did not move", "planned_path_points": len(path or []),
                   "path_m": round(_plen(path), 1) if path else None,
                   "viewpoints_left": self._vp_left(t)}
            rc = await self._route(path, gx, gy) if path else None
            if rc:
                out["route"] = _route_out(rc)
            return _with_note(json.dumps(out), snap_note)
        sure = bool(sure) or bool(cont and t.trip.get("sure")) or await self._is_sure(x, y)
        accept = bool(accept_route) or bool(cont and t.trip.get("accept"))
        trip = {"x": x, "y": y, "stop_m": stop_m, "sure": sure, "accept": accept,
                "legs_done": t.trip["legs_done"] if cont else 0}
        t.drive_info = {"n": n, "gx": round(gx, 2), "gy": round(gy, 2), "x0": pose["x"], "y0": pose["y"],
                        "d0": max(0.1, straight), "t0": time.monotonic()}
        t.drive = asyncio.create_task(self._drive_bg(t, gx, gy, seq0, d, approach, trip, snap_note))
        drive = t.drive
        t.wake.clear()
        hold = ROUTE_HOLD_S if _gen is not None else (GO_TO_HOLD_S if math.isfinite(GO_TO_HOLD_S) else None)
        await asyncio.wait({drive}, timeout=hold)
        if drive.done():
            if t.drive is drive:
                t.drive, t.drive_info = None, None
            res = drive.result() or ("drive ended", True)
            self._note_stuck(t, res)
            return res
        drive.add_done_callback(lambda f, t=t: self._drive_done(t, f))
        p = self.pose()
        left = math.hypot(gx - p["x"], gy - p["y"])
        out = {"result": "driving", "goal": [round(gx, 2), round(gy, 2)], "goal_n": n, "left_m": round(left, 1),
               "eta_s": round(left / ETA_V), "pose": _r(p),
               "next": "the dog keeps driving; arrival / failure arrives as a note. Meanwhile look and plan "
                       "(camera_frames, camera_view, timeline, memory_search ...) or wait(); a new go_to "
                       "redirects at once; look_around / face / nudge / pose stop the drive first"}
        if replaced:
            out["replaced"] = f"goal {replaced['n']} ({replaced['gx']}, {replaced['gy']})"
        return _with_note(json.dumps(out), snap_note)

    async def _drive_bg(self, t: Task, gx, gy, seq0, d, approach, trip, snap_note):
        """The drive monitor in the background: the old blocking go_to's outcome, or None when cancelled."""
        try:
            res = await self._drive(t, gx, gy, seq0, d, approach, trip)
            res = await self._tight_retry(t, res, gx, gy, d, approach, trip)
        except Cancelled:
            return None
        except asyncio.CancelledError:
            raise
        except Exception as e:  # never leave the dog with a goal on a monitor bug
            log.exception("drive monitor failed")
            await self._stop_goal()
            res = (f"drive monitor failed ({type(e).__name__}): the goal was cancelled", True)
        return _with_note(res, snap_note)

    def _drive_done(self, t: Task, fut) -> None:
        """A background drive ended (arrived, failed, paused at a leg / detector hit, timeout): a note for Claude."""
        if fut.cancelled() or fut.exception() is not None:
            return
        info = t.drive_info if t.drive is fut else None
        if t.drive is fut:
            t.drive, t.drive_info = None, None
        res = fut.result()
        if res is None:
            return
        self._note_stuck(t, res)
        content, err = (res[0], bool(res[1])) if isinstance(res, tuple) else (res, False)
        if t.route is not None:  # a route leg: no note per leg, the next waypoint goes out at once
            self._route_leg(t, info["gx"] if info else None, info["gy"] if info else None, content, err)
            if t.queue:
                self._spawn(t, self._wall_scan(t, "leg"))  # what stands at walls along the route goes on the list
                self._spawn(t, self._route_next(t, t.route_gen))
            else:
                self._route_end(t)
                self._spawn(t, self._wall_arrive(t))
            return
        self._spawn(t, self._wall_arrive(t))
        head = f"DRIVE ENDED (goal {info['n']} ({info['gx']}, {info['gy']}))" if info else "DRIVE ENDED"
        head += " with a problem:" if err else ":"
        blocks = [{"type": "text", "text": head}]
        blocks += content if isinstance(content, list) else [{"type": "text", "text": str(content)}]
        if err and re.search(r"blocked|wide|no path|clear", str(content)):
            blocks.append({"type": "text", "text": GET_CLOSE})  # 12-17: the planner refused bin gaps, the agent left
        t.notes.append(blocks)
        log.info("%s %s", head, str(content)[:200] if not isinstance(content, list) else "(blocks)")
        t.wake.set()

    @staticmethod
    def _note_stuck(t: Task, res) -> None:
        """A drive that ended no path / timeout leaves the task 'stuck' until an escape (look_around + a nudge or
        set_tight) or a later arrival; report() asks for the escape once (go2escape 12-13)."""
        c = res[0] if isinstance(res, tuple) else res
        txt = c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))
        if '"result": "no path"' in txt or '"result": "timeout"' in txt:
            t.stuck = {"look": False, "move": False, "nagged": False}
            log.info("task %s: drive ended stuck", t.id)
        elif '"result": "arrived"' in txt:
            t.stuck = None

    async def _drop_drive(self, t: Task) -> None:
        """Forget the background drive monitor (the goal itself stays: a new goal replaces it, _stop_goal stops it)."""
        d, t.drive, t.drive_info = t.drive, None, None
        if d is not None and not d.done():
            d.cancel()
            try:
                await d
            except BaseException:  # noqa: BLE001 - its own cancel; nothing to report
                pass

    async def _halt_drive(self, t: Task, why: str) -> str | None:
        info = t.drive_info
        if t.drive is None:
            return None
        await self._drop_drive(t)
        await self._stop_goal()
        log.info("drive stopped for %s", why)
        return (f"(the drive to goal {info['n']} ({info['gx']}, {info['gy']}) was stopped first: {why} moves the dog; "
                "go_to it again to carry on)" if info else f"(the running drive was stopped first: {why})")

    def _progress_line(self, t: Task) -> str:
        i = t.drive_info
        if t.drive is None or not i:
            return "The dog is not driving."
        p = self.pose()
        left = math.hypot(i["gx"] - p["x"], i["gy"] - p["y"])
        pct = max(0, min(100, round(100 * (1 - left / i["d0"]))))
        return (f"DRIVE PROGRESS: goal {i['n']} ({i['gx']}, {i['gy']}): {pct}% there, {left:.1f} m left, "
                f"{time.monotonic() - i['t0']:.0f} s driving; dog at ({p['x']:.2f}, {p['y']:.2f}) facing "
                f"{math.degrees(p['yaw']):.0f} deg. It keeps driving unless you go_to elsewhere or stop.")

    def _take_notes(self, t: Task) -> list:
        out = [b for n in t.notes for b in n]
        t.notes.clear()
        return out

    def _has_news(self, t: Task, any_cue: bool) -> bool:
        return bool(t.notes or t.inbox or (t.cues and (any_cue or _wants_people(t))))

    async def _wait_news(self, t: Task, max_s: float, any_cue: bool) -> str:
        end = time.monotonic() + max_s
        p0, moved_at = self.pose(), time.monotonic()
        while True:
            self.check()
            if self._has_news(t, any_cue):
                return "news"
            if t.drive is None and t.route is None and not t.bg and not any_cue:
                return "not driving"
            p = self.pose()
            if p and p0 and math.hypot(p["x"] - p0["x"], p["y"] - p0["y"]) > 0.15:
                p0, moved_at = p, time.monotonic()
            elif (t.drive is not None or t.route is not None) and time.monotonic() - moved_at > STALL_S:
                return "stalled"  # heelbench 12-14: two 30 s waits on a dog that was not moving
            left = end - time.monotonic()
            if left <= 0:
                return "timeout"
            t.wake.clear()
            try:
                await asyncio.wait_for(t.wake.wait(), min(left, 1.0))
            except asyncio.TimeoutError:
                pass

    async def tool_wait(self, t: Task, max_s: float = 30, until: str = "arrive"):
        max_s = max(1.0, min(WAIT_MAX_S, float(max_s or 30)))
        t0 = time.monotonic()
        why = await self._wait_news(t, max_s, any_cue=until == "event")
        if why == "news" and t.drive is None and not t.inbox and not t.cues and \
                any(str(nb[0].get("text", "")).startswith("DRIVE ENDED") for nb in t.notes if nb):
            why = "not driving"
        elif why == "not driving" and until != "event":
            return json.dumps({"result": "nothing to wait for: the dog is not driving", "pose": _r(self.pose())})
        out = {"result": {"news": "news arrived (below)", "timeout": "timeout, still driving" if t.drive is not None else "timeout, no news",
                          "not driving": "the drive ended (below)",
                          "stalled": f"STALLED: the dog has not moved 0.15 m in {STALL_S:.0f} s although the goal is "
                                     "still active. Look (camera_frames, both rider cameras, clearance) and decide: escape, another route or "
                                     "another goal."}[why], "waited_s": round(time.monotonic() - t0, 1)}
        if t.drive is not None:
            out["drive"] = self._progress_line(t)
        return json.dumps(out)

    async def _tight_retry(self, t: Task, res, gx, gy, d, approach, trip):
        """12-12 16:19: DimOS gave up at a 0.40 m gap ("Tight mode plans for 0.40 m") with Tight off; the user had to
        say "keep going" and later switched Tight on by hand. A no-path at a gap the body fits through, with Tight off:
        switch Tight on (task-scoped, the hub turns it off at the end) and send the same goal once more."""
        if not (isinstance(res, tuple) and isinstance(res[0], str) and res[0].startswith('{"result": "no path"')):
            return res
        try:
            info = json.loads(res[0])
        except ValueError:
            return res
        pw = _planner_width(info.get("planner"))
        if pw is None or pw < locate.PLAN_TIGHT_M - 0.05 or self.hub.state.get("tight") or self.plan_only():
            return res
        r = await self._set_tight(t, True)
        if not r or not r.get("ok"):
            info["tight"] = f"could not switch Tight on: {(r or {}).get('reason') or 'no answer'}"
            return json.dumps(info), True
        log.info("narrow gap (%.2f m): tight on, goal (%.2f, %.2f) again", pw, gx, gy)
        await self.event("say", f"Narrow gap (~{pw:.2f} m): switching to tight mode and trying again.")
        t.failed_goals = [g for g in t.failed_goals if math.hypot(g[0] - gx, g[1] - gy) >= 0.05]
        await asyncio.sleep(1.0)  # DimOS picks the new width up from state
        seq0 = self.hub.dimos_seq
        r = await self.hub.request("goal", "goal_result", 5.0, x=round(gx, 3), y=round(gy, 3))
        if not r or not r.get("ok"):
            return res
        t.goal_active = True
        res2 = await self._drive(t, gx, gy, seq0, d, approach, trip)
        return _append(res2, "tight mode: switched ON by the agent for this narrow gap (the planner plans for "
                             "0.40 m); it goes off when the task ends. If it still fails: the gap result says how "
                             "to go through with face + nudge.")

    async def _snap(self, gx, gy, pose, target=None, stop_m=0.0):
        """Goal -> the most open known-floor point within 1 m (locate.snap_goal over the merged map + brake grid).
        Approach goals: within 0.5 m, at least 0.8 stop_m from the target, on the dog's side. None = keep as asked."""
        cloud = await self.hub.get_json("/map/cloud?max=80000", 10.0)
        grid = self.hub.grid

        def calc():
            occ = locate.occupancy(cloud, grid)
            walls = locate.occupancy(cloud, None, h_lo=locate.WALL_LO)
            fl = locate.floor_known(cloud)
            dog = (pose["x"], pose["y"])
            if target is not None:
                s = locate.snap_goal((gx, gy), occ, fl, radius=0.5, target=target, min_target_d=0.8 * stop_m, dog=dog)
            else:
                s = locate.snap_goal((gx, gy), occ, fl, dog=dog, walls=walls, explore=EXPLORE_UNSEEN)
            return s, walls
        try:
            return await asyncio.to_thread(calc)
        except Exception:
            log.warning("goal snap failed", exc_info=True)
            return None, None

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

    async def _drive(self, t: Task, gx, gy, seq0, dist, approach, trip=None):
        timeout = 30.0 + dist / 0.15
        end = time.monotonic() + timeout
        started = False
        last_det = 0.0
        route = None  # route_check of DimOS's first path for this goal
        leg = None  # the leg end the dog pauses at (trips in legs)
        checked = False
        while True:
            self.check()
            d = self.hub.dimos or {}
            st = d.get("status")
            ours = self.hub.dimos_seq > seq0 and (_goal_is(d, gx, gy) or (st == "failed" and not d.get("goal")))
            if ours and st in ("planning", "driving", "blocked"):
                started = True
            if trip is not None and not checked and ours and st in ("driving", "blocked") and len(d.get("path") or []) >= 2:
                checked = True
                path = [list(q) for q in d["path"]]
                route = await self._route(path, gx, gy)
                if route is not None:
                    timeout = max(timeout, 30.0 + route["path_m"] / 0.15)
                    end = time.monotonic() + timeout
                    out = self._leg_or_stop(t, trip, route)
                    if out == "stop":
                        await self._stop_goal()
                        t.trip = dict(trip)
                        log.info("route check: %s", route["suspect"])
                        return json.dumps({
                            "result": "route check: not driven", "route": _route_out(route),
                            "pose": _r(self.pose()),
                            "meaning": "the planner's way there looks wrong: " + route["suspect"],
                            "next": "look at map_image and the camera: is the target right, is the direct way closed? "
                                    "Then either go_to a nearer point you can see on known floor, ask the user in your "
                                    "report, or (only if the route is plausible) repeat this go_to with "
                                    "accept_route true: it then drives in legs"}), True
                    leg = out
            if leg is not None and started and st in ("driving", "blocked"):
                p = self.pose()
                pts = route["_pts"]
                near = min(range(len(pts)), key=lambda k: math.hypot(pts[k][0] - p["x"], pts[k][1] - p["y"]))
                if near >= leg["i"] or math.hypot(leg["x"] - p["x"], leg["y"] - p["y"]) < 0.6:
                    await self._stop_goal()
                    trip["legs_done"] += 1
                    t.trip = dict(trip)
                    left = [{"x": g["x"], "y": g["y"], "why": g["why"]} for g in route["legs"] if g["i"] > leg["i"]]
                    rest = round(route["path_m"] - leg["along_m"], 1)
                    log.info("leg %d reached at (%.2f, %.2f); %.1f m left", trip["legs_done"], p["x"], p["y"], rest)
                    return json.dumps({
                        "result": "leg reached (paused)", "leg": trip["legs_done"], "ended_at": leg["why"],
                        "pose": _r(p), "remaining_m": rest, "next_legs": left[:5], "route": _route_out(route),
                        "next": "check you are heading the right way: camera_frames toward the next leg (and "
                                "clearance / map_image if unsure). Then go_to the same target again to continue "
                                "(no viewpoint used), or change plan."})
            if self.hub.dimos_seq > seq0 and (ours or started):
                if st == "arrived":
                    t.goal_active = False
                    t.trip = None
                    return json.dumps({"result": "arrived", "pose": _r(self.pose()),
                                       "viewpoints_left": self._vp_left(t)})
                if st == "failed":
                    t.goal_active = False
                    return await self._no_path(t, gx, gy, d.get("reason"))
                if st == "idle" and started:
                    t.goal_active = False
                    return json.dumps({"result": "stopped", "reason": d.get("reason"), "pose": _r(self.pose()),
                                       "next": "the planner stopped (someone else's goal or a cancel): check "
                                               "camera_frames, then go_to again or report"}), True
            if time.monotonic() > end:
                await self._stop_goal()
                p = self.pose()
                left = math.hypot(gx - p["x"], gy - p["y"])
                return json.dumps({"result": "timeout", "pose": _r(p), "goal_left_m": round(left, 2),
                                   "next": ("close enough: work from here (face / camera_frames)" if left < 1.2 else
                                            "it did not get there in time: clearance() and gap_check(goal) to see "
                                            "what holds it (a narrow gap: set_tight + nudge through); else a nearer "
                                            "point on known floor")}), True
            now = time.monotonic()
            if t.target is not None and not approach and now - last_det > 0.6:
                last_det = now
                j = await self._frame(t)
                pose = self.pose()
                for h in self._detect(t, j, pose) if j else []:
                    if h["score"] < HIT_SCORE or "x" not in h:
                        continue
                    if (h.get("range_m") or 0) > FAR_HIT_M:
                        continue  # far: the size-based range is poor; the dog gets closer anyway (12-12 barrels 11 m)
                    if any(math.hypot(h["x"] - px, h["y"] - py) < HIT_SKIP_M for px, py in t.paused_at):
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

    @staticmethod
    def _leg_or_stop(t: Task, trip: dict, route: dict):
        """-> "stop" (suspect route, not accepted), the first leg dict to pause at, or None (drive to the goal)."""
        if route["suspect"] and not trip.get("accept"):
            return "stop"
        legs = route["legs"]
        if len(legs) < 2:
            return None
        # 12-12 16:23 "Come to the patio": 8 legs of 3-4 m over known floor, a stop + model call + replan + turn
        # each; the user stopped it. Over floor the LiDAR has seen, drive through (the detector still pauses on a hit);
        # pause only where the route runs into never-seen floor, or a route that is mostly unseen.
        if EXPLORE_UNSEEN:
            # heelbench: pausing at every edge of seen floor made a cold-start search hop 1-3 m at a time.
            # The model keeps looking while the dog drives (non-blocking go_to) and can redirect; the brake stops for
            # real obstacles; a suspect route still stops above.
            return None
        if route["unknown_frac"] >= locate.SUSPECT_UNKNOWN:
            return legs[0]
        if trip.get("sure"):
            return None
        return next((g for g in legs[:-1] if g["why"] == "unknown edge"), None)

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
        out = {"result": "no path", "goal": [round(gx, 2), round(gy, 2)], "planner": reason,
               "meaning": "unreachable or too narrow for the planner from here; do NOT retry this point or one "
                          "within 0.5 m with go_to",
               "reachable_near": list(sug) if sug else None,
               "next": "go_to reachable_near (or another point on open known floor, white on map_image, 0.5 m+ from "
                       "obstacles), then look from there",
               "pose": _r(self.pose())}
        pw = _planner_width(reason)
        if pw is not None and pw > 0:
            gap = await self._gap(gx, gy)
            if gap:
                out["gap"] = gap
            w = max(pw, (gap or {}).get("width_m") or 0.0) if gap and not gap.get("open") else pw
            if w >= locate.GO2_BODY_W + 2 * locate.TIGHT_SIDE_M:
                out["meaning"] = (f"a narrow gap (~{w:.2f} m by LiDAR, +-0.05) on the way: the planner refuses it, "
                                  f"but the Go2 body is {locate.GO2_BODY_W} m wide, so it FITS")
                out["next"] = ("go through it yourself: set_tight(true) if Tight is off; go_to gap.approach "
                               "(sure true); face(yaw_deg=gap.heading_deg) so the body is square to the gap; "
                               "clearance(); nudge(forward_m=0.3) repeatedly (left_m +-0.05 to re-centre when one "
                               "side gets close) until you are past gap.exit; then go_to the goal again. Do not give "
                               "up or ask the user for a gap that fits.")
            else:
                out["next"] = (f"the gap (~{w:.2f} m) is narrower than the body ({locate.GO2_BODY_W} m + 3 cm per "
                               "side): look for another way round on map_image, or work from this side (camera_zoom, "
                               "rider_photo, a better angle). " + out["next"])
        return json.dumps(out), True

    async def _gap(self, gx, gy):
        p = self.pose()
        # walls / bins / fences (>= 0.30 m) + the brake grid: the 0.10 m map layer marks gravel and grass (12-12 live
        # cloud: 6.5k of 11.6k yard cells "occupied" at 0.10, every gap read 0 m)
        cloud = await self.hub.get_json("/map/cloud?max=80000", 10.0)
        occ = await asyncio.to_thread(locate.occupancy, cloud, self.hub.grid, locate.WALL_LO)
        try:
            return await asyncio.to_thread(locate.gap_check, (p["x"], p["y"]), (gx, gy), occ)
        except Exception:
            log.warning("gap check failed", exc_info=True)
            return None

    async def _set_tight(self, t: Task, on: bool):
        r = await self.hub.request("agent_tight", "agent_tight_result", 5.0, on=bool(on))
        if r and r.get("ok") and on:
            t.tight_on = True
        return r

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
        def spot(h):  # where the thing was: a fixed camera's x, y is the CAMERA, so use its event ground point
            if h.get("fixed"):
                g = h.get("ground") if isinstance(h.get("ground"), dict) else None
                return {"x": g["x"], "y": g["y"]} if g and g.get("frame") == "odom" else None
            return {"x": h.get("x"), "y": h.get("y")} if h.get("x") is not None else None
        t.mem_hits = [p for p in (spot(h) for h in hits) if p][:8]
        content = [{"type": "text", "text": "MEMORY frames: photos from earlier, NOT what the dog sees now. Things "
                    "may have moved since. To claim a find, go there and confirm with a live frame. src = the camera "
                    "that took it: dog (the dog's camera), rider-back (phone on the dog, facing forward), rider-front "
                    "(phone on the dog, facing BACKWARD: the thing was behind the dog), watch:<id> (a FIXED camera: "
                    "its x, y is where the CAMERA is, not the thing; ground = where the thing was, when known). "
                    "x, y, yaw of dog / rider hits = where the dog was and which way that camera faced. " + json.dumps(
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
                if h.get("pose_frame") == "odom" and h.get("x") is not None and not h.get("fixed"):
                    pose = {"x": float(h["x"]), "y": float(h["y"]), "yaw": float(h.get("yaw") or 0.0)}
                taken = float(h["t"]) if isinstance(h.get("t"), (int, float)) else t.t0 - 1.0
                await self._shown(t, j, pose, live=False, src="memory", fid=int(fid), taken=taken)
                if h.get("fixed"):
                    g = h.get("ground") or {}
                    where = (f"seen by fixed camera '{h.get('camera')}'" + (f" ({h.get('label')}: {h.get('desc')})" if h.get("desc") else "")
                             + (f", the thing at about ({g.get('x')}, {g.get('y')})" if g.get("frame") == "odom" else ", thing position unknown"))
                else:
                    src = h.get("src") or "dog"
                    cam = {"dog": "dog camera", "rider-back": "rider phone, forward", "rider-front": "rider phone, looking backward"}.get(src, src)
                    where = f"{cam}, taken from ({h.get('x')}, {h.get('y')})"
                content.append({"type": "text", "text": f"h{k}: " + self._frame_note(t, int(fid)) +
                                f", {where}, score {h.get('score')}"})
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
        r = await self.hub.request("agent_nudge", "agent_nudge_result", 25.0, dx=dx, dy=dy, dyaw=math.radians(dyaw))
        self.check()
        if r is None:
            return "no answer from the hub", True
        out = {"ok": bool(r.get("ok")), "reason": r.get("reason"), "moved_m": {"forward": (r.get("moved") or [0, 0])[0],
               "left": (r.get("moved") or [0, 0])[1]}, "turned_deg": round(math.degrees(r.get("turned") or 0.0)),
               "pose": _r(self.pose())}
        if r.get("brake"):
            out["brake"] = r["brake"]
        if not r.get("ok") and "brake" in str(r.get("reason") or ""):
            tight = bool(self.hub.state.get("tight"))
            side = (r.get("brake") or {}).get("dir")
            out["next"] = ("the brake stopped it" + (f" ({side} side close)" if side else "") + ": " +
                           ("" if tight else "if this is a narrow gap the body fits (gap_check), set_tight(true) "
                            "(3 cm side / 0.15 m front) and nudge again; ") +
                           "re-centre with a small left_m (+ = left) away from the close side, or face square to the "
                           "opening first. Do not repeat the same nudge unchanged.")
        went = math.hypot(*(r.get("moved") or [0, 0])[:2]) >= 0.05 or abs(r.get("turned") or 0.0) >= math.radians(5)
        skew = self._wall_skew(t) if not r.get("ok") and "brake" in str(r.get("reason") or "") else None
        if skew:  # 12-18 Fable at the blue bin: 4-15 deg into the house wall, every 1 m nudge stopped after 0.2 m
            out["next"] = skew
            return json.dumps(out), True
        if not r.get("ok") and went and "brake" in str(r.get("reason") or ""):
            out["note"] = "moved part of the way, then the brake held it: that is as close as it goes in this direction"
            return json.dumps(out)
        return json.dumps(out), not r.get("ok")

    def _wall_skew(self, t: Task) -> str | None:
        """Brake stop beside a wall the ledger knows: is the dog angled into it? -> what to do, or None."""
        p = self.pose()
        best = None
        for o in t.walls.objs:
            for e in o.get("ends") or []:
                perp = (p["x"] - e["wx"]) * e["nx"] + (p["y"] - e["wy"]) * e["ny"]
                if not 0.0 < perp < 1.0:
                    continue  # only a wall the dog is right beside
                for sgn in (1, -1):  # the wall direction closest to where the dog faces
                    wy = math.atan2(sgn * e["ey"], sgn * e["ex"])
                    d = math.degrees(math.remainder(p["yaw"] - wy, math.tau))
                    if best is None or abs(d) < abs(best[0]):
                        best = (d, math.degrees(wy), perp)
        if best is None or abs(best[0]) < 3 or abs(best[0]) > 45:
            return None
        d, wy, perp = best
        return (f"the brake stopped it because the dog is angled {abs(d):.0f} deg into the wall beside it (the wall runs "
                f"at heading {wy:.0f}; the dog faces {math.degrees(p['yaw']):.0f}, {perp:.2f} m off it). Do not step "
                f"away from the wall: face(yaw_deg={wy:.0f}) to straighten up parallel to it, then nudge forward again.")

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

    async def tool_frontiers(self, t: Task):
        """Where to explore when the map is thin or nobody knows where a camera looks (go2escape 12-13)."""
        p = self.pose()
        cloud = await self.hub.get_json("/map/cloud?max=80000", 10.0)

        def calc():
            occ = locate.occupancy(cloud, self.hub.grid, h_lo=locate.WALL_LO)
            return locate.frontiers(cloud, (p["x"], p["y"], p["yaw"]), occ)
        try:
            fr = await asyncio.to_thread(calc)
        except Exception:
            log.warning("frontiers failed", exc_info=True)
            fr = None
        out = {"pose": _r(p)}
        if fr:
            out.update(fr)
        cl = await self.hub.request("clearance", "clearance_result", 5.0)
        if cl and cl.get("ok"):
            out["open_sectors"] = _open_sectors(cl.get("sectors"), p)
        if not (fr and fr["frontiers"]):
            out["note"] = ("the LiDAR map has no reachable frontier here (thin or empty map): use open_sectors (the live "
                           "obstacle scan, bearing from the heading, + left): go_to a point 1.5-2.5 m out along the "
                           "widest one toward where you need to go, then frontiers() again: the map grows as you drive")
        out["read"] = ("frontiers = reachable edges of the mapped floor that border never-seen space: x, y (a goal on "
                       "known floor), bearing from the dog's heading (+ left), walk_m, size_m (edge length; big = a "
                       "wide way on). Pick the one toward the likely direction (camera image content, direction of "
                       "travel, timeline), go_to it, look_around there, re-plan.")
        return json.dumps(out)

    async def tool_tag_place(self, t: Task, name: str):
        name = str(name).strip()[:40]
        if not name:
            return "name is empty", True
        await self.hub.send(t="tag_place", name=name)
        t.tagged.append(name.lower())
        return json.dumps({"tagged": name, "pose": _r(self.pose()),
                           "next": "this item is done: do not search for it again; go on with the items still missing"})

    # 12-17: "make a custom memory where it tracks the photos and its own memory of where things are: the tree
    # is here and I already searched it". The CLIP memory_search kept sending it back to vague whole-frame matches.
    # ---- routes: go_to(then=[...]) ------------------------------------------------------------------------
    @staticmethod
    def _res(out):
        """(content, is_error) of an inner tool call."""
        if isinstance(out, tuple):
            return out[0], bool(out[1])
        return out, False

    @staticmethod
    def _spawn(t: Task, coro) -> None:
        tk = asyncio.create_task(coro)
        t.bg.add(tk)
        tk.add_done_callback(t.bg.discard)

    def _route_clear(self, t: Task) -> None:
        if t.queue or t.route is not None:
            log.info("route dropped (%d waypoints left)", len(t.queue))
        t.queue, t.route = [], None
        t.route_gen += 1

    @staticmethod
    def _route_leg(t: Task, x, y, content, err) -> None:
        r = t.route
        if r is None:
            return
        txt = content if isinstance(content, str) else " ".join(
            b.get("text", "") for b in content if isinstance(b, dict))
        if not err and '"result": "leg reached' in txt and x is not None and r.get("again", 0) < 3:
            r["again"] = r.get("again", 0) + 1  # paused at the edge of seen floor: the same waypoint again = next leg
            t.queue.insert(0, {"x": x, "y": y})
            return
        r["again"] = 0
        if err:
            r["skipped"].append({"x": x, "y": y, "why": re.sub(r"\s+", " ", txt)[:140]})
        else:
            r["done"] += 1

    async def _unexplored(self, k: int = 4) -> list | None:
        """The biggest reachable openings into never-seen space (frontiers); None when the map cannot say."""
        p = self.pose()
        try:
            cloud = await self.hub.get_json("/map/cloud?max=80000", 10.0)
            fr = await asyncio.to_thread(lambda: locate.frontiers(
                cloud, (p["x"], p["y"], p["yaw"]), locate.occupancy(cloud, self.hub.grid, h_lo=locate.WALL_LO)))
        except Exception:
            log.warning("unexplored: frontiers failed", exc_info=True)
            return None
        if not fr:
            return None
        fs = [f for f in fr.get("frontiers") or [] if (f.get("size_m") or 0) >= 0.6]
        return [{"x": f["x"], "y": f["y"], "size_m": f.get("size_m"), "walk_m": f.get("walk_m")}
                for f in sorted(fs, key=lambda f: -(f.get("size_m") or 0))[:k]]

    def _route_end(self, t: Task) -> None:
        r, t.route = t.route, None
        if r is None:
            return
        self._spawn(t, self._route_end_note(t, r))

    async def _route_end_note(self, t: Task, r: dict) -> None:
        p = self.pose()
        txt = (f"ROUTE ENDED: {r['done']} of {r['n']} waypoints reached; the dog is at ({p['x']:.1f}, {p['y']:.1f})."
               + (" Skipped: " + json.dumps(r["skipped"]) + "." if r["skipped"] else "")
               + " The hub stored a photo every second on the way: frames_at() shows what the dog passed, "
                 "frames_at(near={x, y}) what it saw around a point.")
        un = await self._unexplored()
        if un:  # 12-17 pass: the survey stayed in the back yard; the hammer's side yard was reached with 3 min left
            txt += (" UNEXPLORED openings on the map (frontiers, biggest first): " + json.dumps(un) + ". The survey "
                    "is not over while a real one is left (a side yard, a passage, the far end of one): route there next.")
        elif un is not None:
            txt += " No unexplored opening left on the map: the survey is complete; go to the close looks."
        if self.task is not t or self.runner is None or self.runner.done():
            return
        t.notes.append([{"type": "text", "text": txt}])
        log.info("%s", txt[:260])
        t.wake.set()

    async def _route_next(self, t: Task, gen: int) -> None:
        """Send the next queued waypoint(s). Runs outside the model loop: every step re-checks that the model has
        not moved the dog itself meanwhile (route_gen), and the goal is issued under go_lock."""
        try:
            while t.queue and t.route is not None and gen == t.route_gen and self.task is t and \
                    self.runner is not None and not self.runner.done():
                async with t.go_lock:
                    if not (t.queue and t.route is not None and gen == t.route_gen):
                        return
                    q = t.queue.pop(0)
                    res = await self._go_to(t, q["x"], q["y"], accept_route=True, _gen=gen)
                if gen != t.route_gen or t.route is None:
                    return
                c, err = self._res(res)
                if not err and t.drive is not None:
                    return  # driving: the drive monitor's end (_drive_done) carries on
                self._route_leg(t, q["x"], q["y"], c, err)
            if t.route is not None and gen == t.route_gen and not t.queue and t.drive is None:
                self._route_end(t)
        except (Cancelled, asyncio.CancelledError):
            pass
        except Exception:
            log.exception("route runner")
            self._route_clear(t)

    # ---- photo log + the "searched" check -------------------------------------------------------------------
    def _shot(self, t: Task, fid, lens) -> None:
        """A deliberate photo (rider_photo / camera_frames): where the lens was and which way it looked."""
        p = self.pose()
        if not p:
            return
        t.shots.append({"x": p["x"] + detector.CAM_FWD * math.cos(p["yaw"]),
                        "y": p["y"] + detector.CAM_FWD * math.sin(p["yaw"]), "yaw": p["yaw"], "fid": fid,
                        "tilt": t.tilt_deg, "lens": lens, "t": time.time()})

    @staticmethod
    def _side(deg: float) -> str:
        return ("east", "north-east", "north", "north-west", "west", "south-west", "south",
                "south-east")[round((deg % 360) / 45) % 8]

    def _views(self, t: Task, x: float, y: float) -> list[dict]:
        """The deliberate photos that had (x, y) in view from close by: distance and the side they looked from."""
        out = []
        for s in t.shots:
            d = math.hypot(s["x"] - x, s["y"] - y)
            if d > VIEW_FAR_M:
                continue
            off = abs(math.remainder(math.atan2(y - s["y"], x - s["x"]) - s["yaw"], math.tau))
            if d > 0.6 and off > math.radians(60 if s.get("lens") == "ultrawide" else 40):
                continue  # not in that photo
            out.append({"frame": s["fid"], "d": round(d, 2), "nose_down": s["tilt"] >= 10,
                        "from_deg": round(math.degrees(math.atan2(s["y"] - y, s["x"] - x)))})
        return out

    async def _searched_check(self, t: Task, name: str, kind: str, x: float, y: float) -> str | None:
        """None = the photos back "searched"; else why not, and where the next view is. For what the wall ledger
        does not hold (areas, free-standing objects): a view within 2.5 m / close photos from two sides."""
        vs = self._views(t, x, y)
        if kind == "area":
            if vs:
                return None
            return (f"NOT searched yet: none of your photos (rider_photo / camera_frames) looked at ({x}, {y}) from "
                    f"within {VIEW_FAR_M} m. Go there and photograph the ground, then mark it.")
        close = sorted((v for v in vs if v["d"] <= VIEW_NEAR_M), key=lambda v: v["d"])

        def apart(a, b):
            return abs(math.degrees(math.remainder(math.radians(a["from_deg"] - b["from_deg"]), math.tau)))
        if any(apart(a, b) >= VIEW_APART_DEG for a in close for b in close):
            return None
        if not close:
            near = min((v["d"] for v in vs), default=None)
            have = (f"your nearest photo of it was from {near} m" if near is not None else
                    "no photo of yours had it in view from within 2.5 m")
            spots = ""
        else:
            sides = sorted({self._side(v["from_deg"]) for v in close})
            have = f"your close photos are all from one side (from the {' / '.join(sides)}, nearest {close[0]['d']} m)"
            got = await self._local_occ()
            occ = got[0] if got else None
            cand = []
            for d_deg in (180, 110, -110):
                a = math.radians(close[0]["from_deg"] + d_deg)
                px, py = x + 0.9 * math.cos(a), y + 0.9 * math.sin(a)
                if occ is None or not occ.at(px, py):
                    cand.append(f"({px:.1f}, {py:.1f}) [from the {self._side(math.degrees(a))}]")
            spots = (" Spots for the missing view, by the LiDAR: " + " or ".join(cand[:2]) + "." if cand else
                     " The LiDAR shows no free spot on the other sides: check with clearance() / gap_check.")
        return (f"NOT searched yet: '{name}': {have}. An item can be completely hidden on the side you have not "
                f"seen. 'searched' needs photos from within {VIEW_NEAR_M} m from two sides at least "
                f"{VIEW_APART_DEG:.0f} deg apart, one of them nose down at its base." + spots + " Until then keep "
                "it 'seen'. If no other side can be reached, mark it blocked and say why.")

    # ---- things standing at walls: the harness's own list (wallobj.py finds them, ledger.py keeps them) -------
    def _searching(self, t: Task) -> bool:
        return t.profile == "search" and not self.plan_only()

    async def _local_occ(self):
        """(occupancy grid, raw answer) from the hub's obstacle memory around the dog: the last 60 s of LiDAR, so
        no odometry drift in it (the session map of the 12-18 09:15 run had every wall twice). None: not there."""
        r = await self.hub.request("local_grid", "local_grid_result", 2.0)
        if not r or not r.get("ok"):
            return None
        import zlib

        import numpy as np
        n = int(r["n"])
        st = np.frombuffer(zlib.decompress(base64.b64decode(r["b64"])), np.uint8).reshape(n, n)
        return locate.Occ((st == 2).T.copy(), float(r["res"]), float(r["ox"]), float(r["oy"])), r

    async def _wall_scan(self, t: Task, why: str, keep: bool = False) -> None:
        """Look for things standing at walls around the dog and put them in the ledger."""
        if not self._searching(t) or t.walls_off:
            return
        now = time.time()
        if now - t.walls_scan_t < 1.0:
            return
        t.walls_scan_t = now
        got = await self._local_occ()
        if got is None:
            t.walls_miss += 1
            if t.walls_miss >= 2:
                t.walls_off = True  # a hub without the obstacle memory: the notebook rules only
                log.info("wall ledger off: the hub does not answer local_grid")
            return
        t.walls_miss = 0
        occ, raw = got
        p = self.pose()
        try:
            found = await asyncio.to_thread(wallobj.find, occ, p["x"], p["y"], WALL_SCAN_R)
        except Exception:
            log.exception("wall scan")
            return
        new = t.walls.merge(found, now)
        if keep or new:  # the raw grid, for replaying the finder offline
            log.info("wallgrid %s", json.dumps({"why": why, "pose": _r(p), "res": raw["res"], "n": raw["n"],
                                               "ox": raw["ox"], "oy": raw["oy"], "b64": raw["b64"]}))
        log.info("wallscan %s: %d here, %d new, ledger %s", why, len(found), len(new), t.walls.counts())

    @staticmethod
    def _lineups(o: dict) -> str:
        return "; ".join(f"from the {e['from_end']} end go_to({e['go_to'][0]}, {e['go_to'][1]}) "
                         f"face(yaw_deg={e['face_yaw_deg']})" for e in Ledger.line_up(o))

    async def _wall_photo(self, t: Task, fid, lens) -> str:
        """After a deliberate photo: refresh the ledger, count line shots, start the judge. -> text for the tool
        result: whether the photo counted and what the thing in front of the dog still needs."""
        if not self._searching(t) or not t.shots or t.walls_off:
            return ""
        await self._wall_scan(t, "photo", keep=True)
        s = t.shots[-1]
        r = t.walls.on_photo(s["x"], s["y"], s["yaw"], fid, lens, time.time())
        out = []
        for o, e in r["hits"]:
            out.append(f"LINE SHOT counted for {Ledger.label(o)}, from the "
                       f"{self._side(math.degrees(math.atan2(e['ey'], e['ex'])))} end.")
        judge = list(r["completed"])
        near = r["near"]
        if near is not None and near not in judge and near["status"] == "pending" and near["need"] \
                and not Ledger.missing(near):
            judge.append(near)  # the new photo the judge asked for
        for o in judge:
            o["status"] = "judging"
            self._spawn(t, self._wall_verdict(t, o))
            out.append(f"{Ledger.label(o)}: the photo judge is looking at your photos of it now; its verdict "
                       "arrives as a note. Look at them yourself too.")
        if near is not None and near["status"] == "pending":
            if r["why"]:
                out.append(f"This photo is NOT a line shot for {Ledger.label(near)}: {r['why']}.")
            lu = self._lineups(near)
            if lu:
                out.append(f"{Ledger.label(near)} still needs a photo down the wall line {lu}.")
            elif near["need"]:
                out.append(f"{Ledger.label(near)}: the judge asked for: {near['need']}")
        return " ".join(out)

    async def _wall_arrive(self, t: Task) -> None:
        """A drive ended: what stands at a wall right here goes on the list, and the agent is told at once."""
        if not self._searching(t):
            return
        await self._wall_scan(t, "arrive", keep=True)
        if self.task is not t or self.runner is None or self.runner.done():
            return
        p = self.pose()
        t.walls.on_stop(p["x"], p["y"], time.time())
        near = [o for o in t.walls.pending(p["x"], p["y"])
                if math.hypot(o["x"] - p["x"], o["y"] - p["y"]) <= WALL_SCAN_R][:2]
        ids = tuple(o["id"] for o in near)
        if not near or (ids == t.walls_told[0] and time.time() - t.walls_told[1] < 25.0):
            return
        t.walls_told = (ids, time.time())
        rows = "; ".join(f"{Ledger.label(o)}, {math.hypot(o['x'] - p['x'], o['y'] - p['y']):.1f} m away: "
                         + (self._lineups(o) or o["need"] or "a close photo of it") for o in near)
        txt = ("THINGS AT A WALL HERE (the harness sees them in the LiDAR): " + rows + ". The strip between each "
               "and its wall is where items hide; it shows only in a photo taken with the lens against the wall, "
               "looking along it, from each open end. Do them now, nearest first: go_to the spot, face that "
               "heading, set_tight(true), nudge(left_m=+-1.0) sideways to the wall until the brake stops you, "
               "nudge forward until the object is 0.5-1 m ahead, rider_photo(lens=ultrawide). The list comes from "
               "the LiDAR and includes clutter: skip what is clearly nothing (a pipe, a hose, a stone).")
        t.notes.append([{"type": "text", "text": txt}])
        log.info("%s", txt[:300])
        t.wake.set()

    async def _stop_if_leaving(self, t: Task, x: float, y: float) -> str:
        """12-18: a refusal must not let the dog carry on to its next spot."""
        if not (t.route or t.drive is not None):
            return ""
        p = self.pose()
        if math.hypot(p["x"] - x, p["y"] - y) > 2 * LEAVE_R:
            return ""
        self._route_clear(t)
        await self._drop_drive(t)
        t.goal_active = True
        await self._stop_goal()
        return " Your drive was stopped: go back and take it."

    async def _judge_call(self, t: Task, name: str, rows: list, note: str, geo: str):
        """The photo judge (12-18): another model looks at the photos (rows: [(frame id, caption)]) and
        decides whether the ground at the object has been seen. -> (ok, answer dict), or None when there is no
        judge (no client, no photo could be loaded, API error): the caller's geometry rule decides then."""
        client = self.client() if JUDGE_MODEL else None
        if client is None:
            return None
        content = []
        for fid, cap in rows[:JUDGE_MAX_PHOTOS]:
            f = t.frames.get(fid) or {}
            img = f.get("full") or f.get("jpeg")
            if img is None and isinstance(fid, int) and fid > 0:
                img = await self.hub.get_bytes(f"/memory/frame/{fid}.jpg", 4.0)
            if not img:
                continue
            content.append({"type": "text", "text": cap})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.b64encode(img).decode()}})
        if not content:
            return None
        content.append({"type": "text", "text": (
            f"Object: '{name}'. The search agent's claim / note: \"{note or '(none)'}\".\n"
            f"What the LiDAR says: {geo}.\n"
            "You judge one thing: across these photos, has the ground where a small tool (screwdriver, hammer) "
            "could hide at this object been seen clearly: the gap between the object and any wall or fence, "
            "behind its wheels, around its base? An end that the photos show is truly blocked (no room for the "
            "dog: the object touches the wall, another object fills it) needs no photo from there, if the photos "
            "show the ground from the other end well enough. A wheel or a foot of the object hides what lies "
            "behind it: a gap seen from one end only is not seen. Do not accept a front view of a gap that is "
            "only visible from along the wall. If the claim is that nothing stands there (LiDAR noise, bare "
            "wall), accept it when a photo shows that. Reply with JSON only: {\"searched\": true|false, "
            "\"reason\": \"<one sentence: what is seen / what is not>\", \"look_from\": \"<if false: where the "
            "missing view must be taken from, e.g. 'the north-east end, along the house wall'>\", \"item_seen\": "
            "\"<photo id + what, if any tool-like thing is visible, else empty>\"}")})
        try:
            r = await asyncio.wait_for(client.messages.create(
                model=JUDGE_MODEL, max_tokens=4000, messages=[{"role": "user", "content": content}]), JUDGE_TIMEOUT_S)
            u = r.usage
            t.judge_usd += ((u.input_tokens or 0) * 4 + (u.output_tokens or 0) * 20) / 1e6
            t.usage["judge_usd"] = round(t.judge_usd, 4)  # heelbench adds it to the run's cost
            txt = "".join(getattr(b, "text", "") or "" for b in r.content if getattr(b, "type", "") == "text")
            m = re.search(r"\{.*\}", txt, re.S)
            d = json.loads(m.group(0)) if m else {}
            log.info("judge %s (%s): %s", name, r.stop_reason, d)
            if "searched" not in d:
                return None
            return bool(d.get("searched")), d
        except Exception:
            log.exception("judge")
            return None

    async def _judge_searched(self, t: Task, name: str, x: float, y: float, note: str):
        """The judge for a notebook object the wall ledger does not hold."""
        rows, seen = [], set()
        for v in sorted(self._views(t, x, y), key=lambda v: v["d"]):
            if v["frame"] in seen or v["frame"] is None:
                continue
            seen.add(v["frame"])
            rows.append((v["frame"], f"photo {v['frame']}: lens {v['d']} m from the object, looking from the "
                         f"{self._side(v['from_deg'])}{', nose down' if v['nose_down'] else ''}"))
        if not rows:
            return None
        return await self._judge_call(t, name, rows, note, "not listed as standing at a wall; close photos from "
                                      "two sides are the rule")

    async def _wall_judge(self, t: Task, o: dict, claim: str | None):
        """The judge for a thing at a wall, with every photo the agent took of it (line shots first)."""
        line = {e["shot"] for e in o["ends"] if e.get("shot") is not None}
        ids = [f for f in o["photos"] if f in line] + [f for f in reversed(o["photos"]) if f not in line]
        shots = {s["fid"]: s for s in t.shots}
        rows = []
        for fid in ids:
            s = shots.get(fid)
            if s is None:
                continue
            d = math.hypot(s["x"] - o["x"], s["y"] - o["y"])
            frm = self._side(math.degrees(math.atan2(s["y"] - o["y"], s["x"] - o["x"])))
            rows.append((fid, f"photo {fid}: lens {d:.1f} m from the object, looking from the {frm}"
                         f"{', DOWN THE WALL LINE' if fid in line else ''}{', nose down' if s['tilt'] >= 10 else ''}"))
        if not rows:
            return False, {"reason": "none of your photos shows it from within 3 m.",
                           "look_from": "close to it, along the wall"}

        def names(es):
            return ", ".join(self._side(math.degrees(math.atan2(e["ey"], e["ex"]))) for e in es) or "none"
        open_, miss = Ledger.open_ends(o), Ledger.missing(o)
        geo = (f"it stands {o['gap']} m off a wall{' in a corner' if o.get('corner') else ''}, {o['len']} m long; "
               f"ends that look open: {names(open_)}; line shots taken from: {names([e for e in open_ if e not in miss])}; "
               f"not taken from: {names(miss)}")
        return await self._judge_call(t, Ledger.label(o), rows, claim if claim is not None else
                                      "(the harness asks: every end that looks open has a line shot)", geo)

    async def _wall_verdict(self, t: Task, o: dict) -> None:
        """Background: the judge's look at a thing whose line shots are complete. The verdict is a note."""
        res = await self._wall_judge(t, o, None)
        if self.task is not t or self.runner is None or self.runner.done():
            return
        label = Ledger.label(o)
        if res is None:
            o["status"], o["how"] = "done", "line shots (no judge)"
            txt = f"WALL THING DONE: {label}: every open end has its line shot."
        else:
            ok, d = res
            seen = (f" The judge also saw: {d['item_seen']}: verify it now (a candidate), it may be the item."
                    if d.get("item_seen") else "")
            if ok:
                o["status"], o["how"] = "done", str(d.get("reason", ""))[:200]
                txt = f"WALL THING DONE: {label}: the photo judge confirms: {d.get('reason', '')}{seen}"
            else:
                o["judged"] += 1
                if o["judged"] >= JUDGE_MAX_ROUNDS:
                    o["status"] = "unfinished"
                    txt = (f"WALL THING LEFT UNFINISHED: {label}: after {o['judged']} looks the photo judge still "
                           f"says: {d.get('reason', '')} It no longer holds the dog; name it as unchecked in the "
                           f"report.{seen}")
                else:
                    o["status"] = "pending"
                    o["need"] = str(d.get("look_from") or d.get("reason") or "")[:240]
                    stopped = await self._stop_if_leaving(t, o["x"], o["y"])
                    txt = (f"PHOTO JUDGE: {label} is NOT clear yet: {d.get('reason', '')} Missing view: "
                           f"{d.get('look_from') or 'see the reason'}. Take that photo now (a new close photo of it "
                           f"restarts the judge).{seen}{stopped}")
        t.notes.append([{"type": "text", "text": txt}])
        log.info("%s", txt[:300])
        t.wake.set()

    async def tool_map_note(self, t: Task, name: str, status: str, kind: str = "object", x: float | None = None,
                            y: float | None = None, note: str = "", frame: int | None = None, px=None):
        name = str(name).strip()[:60]
        if not name:
            return "name is empty", True
        if px is not None and (x is None or y is None):
            pt, why = await self._point(t, frame, px)
            if pt is None:
                return why, True
            x, y = pt["x"], pt["y"]
        if status not in ("seen", "searched", "candidate", "not_it", "found", "blocked"):
            return "status must be seen, searched, candidate, not_it, found or blocked", True
        kind = "area" if str(kind).strip().lower() == "area" else "object"
        old = next((n for n in t.notebook if n["name"].lower() == name.lower()), None)
        p = self.pose()
        if x is None or y is None:
            if old:
                x, y = old["x"], old["y"]
            elif status == "searched" and kind == "object":
                return ("x, y needed: the object's own position (locate on a dog camera frame), not left out: "
                        "'searched' is checked against the photos you took around that point"), True
            else:
                x, y = p["x"], p["y"]
        x, y = round(float(x), 2), round(float(y), 2)
        partial = False
        judged = None
        search = self._searching(t)
        wobj = None
        if kind == "object" and search:
            await self._wall_scan(t, "note")
            wobj = t.walls.match(x, y, 1.0)
            if wobj is not None and not wobj["name"]:
                wobj["name"] = name
        claim = status in ("searched", "blocked") and kind == "object" and search

        def keep_seen():
            if old is None:  # keep it on the list as still to do
                t.notebook.append({"name": name, "kind": kind, "status": "seen", "x": x, "y": y,
                                   "note": str(note)[:200], "frame": frame,
                                   "min": round((time.time() - t.t0) / 60.0, 1)})
        if claim and wobj is not None and wobj["status"] in ("pending", "judging", "unfinished"):
            # a thing at a wall: the judge weighs the claim against the photos; without a judge the line shots decide
            judged = await self._wall_judge(t, wobj, f"{status}: {note}")
            if judged is None and status == "searched" and Ledger.missing(wobj):
                judged = (False, {"reason": "not every open end has a photo down the wall line.", "look_from": ""})
            if judged is None or judged[0]:
                wobj["status"] = "blocked" if status == "blocked" else "done"
                wobj["how"] = str((judged[1] if judged else {}).get("reason", "") or "agent's claim, no judge")[:200]
            else:
                d = judged[1]
                wobj["judged"] += 1
                keep_seen()
                seen_item = f" It also says: {d['item_seen']}." if d.get("item_seen") else ""
                if wobj["judged"] >= JUDGE_MAX_ROUNDS + 1:
                    wobj["status"] = "unfinished"
                    return (f"NOT {status}: the photo judge, {wobj['judged']} times now: {d.get('reason', '')} "
                            f"'{name}' stays unfinished; it no longer holds the dog, but name it as unchecked in "
                            f"the report.{seen_item}"), True
                wobj["status"] = "pending"
                wobj["need"] = str(d.get("look_from") or d.get("reason") or "")[:240]
                lu = self._lineups(wobj)
                stopped = await self._stop_if_leaving(t, x, y)
                return (f"NOT {status} yet: the photo judge looked at your photos of '{name}': "
                        f"{d.get('reason', '')} Missing view: {d.get('look_from') or 'see the reason'}"
                        f"{'; line-up: ' + lu if lu else ''}.{seen_item}{stopped} Take that photo now (lens against "
                        "the wall, looking along it, ultrawide), then claim again. If that view truly cannot be "
                        "taken, say exactly why in the note: the judge weighs it against the photos."), True
        elif status == "searched" and kind == "object" and search:
            judged = await self._judge_searched(t, name, x, y, str(note))
            if judged is not None and not judged[0]:
                d = judged[1]
                keep_seen()
                seen_item = f" It also says: {d['item_seen']}." if d.get("item_seen") else ""
                stopped = await self._stop_if_leaving(t, x, y)
                return (f"NOT searched yet: the photo judge looked at your photos of '{name}': "
                        f"{d.get('reason', '')} Missing view: {d.get('look_from') or 'see the reason'}."
                        f"{seen_item}{stopped} Take that photo now, then map_note searched again."), True
        if judged is not None and judged[0]:
            note = (str(note) + f" [judge: {judged[1].get('reason', '')}]")[:300]
        if status == "searched" and judged is None and wobj is None:
            why = await self._searched_check(t, name, kind, x, y)
            if why:
                k = t.gate[name.lower()] = t.gate.get(name.lower(), 0) + 1
                if k <= GATE_MAX:
                    keep_seen()
                    return why, True
                partial = True
        rec = {"name": name, "kind": kind, "status": status, "x": x, "y": y, "note": str(note)[:200],
               "frame": frame, "min": round((time.time() - t.t0) / 60.0, 1)}
        if partial:
            rec["partial"] = "marked searched without views from two sides"
        if old:
            old.update(rec)
        else:
            t.notebook.append(rec)
        out = {"saved": rec, "notebook_size": len(t.notebook)}
        if judged is not None and judged[0] and judged[1].get("item_seen"):
            out["judge_saw"] = (f"{judged[1]['item_seen']}: go and verify it (a candidate), it may be the item")
        if wobj is not None and wobj["status"] == "pending" and status in ("seen", "candidate"):
            out["at_a_wall"] = ("the harness lists it as standing at a wall: the strip behind it needs a photo "
                                "down the wall line from each open end")
            out["line_up_missing"] = Ledger.line_up(wobj)
        todo = self._todo(t)
        if todo:
            out["objects_not_searched"] = [n["name"] for n in todo][:8]
        return json.dumps(out)

    def _todo(self, t: Task) -> list:
        """Objects in the notebook that still need their close looks, nearest first."""
        p = self.pose() or {"x": 0.0, "y": 0.0}
        return sorted((n for n in t.notebook if n.get("kind", "object") == "object"
                       and n["status"] in ("seen", "candidate")),
                      key=lambda n: math.hypot(n["x"] - p["x"], n["y"] - p["y"]))

    def _wall_rows(self, t: Task, k: int = 8) -> list:
        """The ledger's open items for the agent, nearest first."""
        p = self.pose()
        rows = []
        for o in t.walls.pending(p["x"], p["y"])[:k]:
            row = {"name": Ledger.label(o), "at": [o["x"], o["y"]],
                   "dist_m": round(math.hypot(o["x"] - p["x"], o["y"] - p["y"]), 1),
                   "started": o["engaged"] is not None, "line_up_missing": Ledger.line_up(o)}
            if o["need"]:
                row["judge_asks"] = o["need"]
            rows.append(row)
        return rows

    async def tool_map_notes(self, t: Task):
        p = self.pose()
        rows = sorted(t.notebook, key=lambda n: math.hypot(n["x"] - p["x"], n["y"] - p["y"]))
        for n in rows:
            n["dist_m"] = round(math.hypot(n["x"] - p["x"], n["y"] - p["y"]), 1)
            if n.get("kind", "object") == "object":
                vs = [v for v in self._views(t, n["x"], n["y"]) if v["d"] <= VIEW_NEAR_M]
                n["close_views_from"] = sorted({self._side(v["from_deg"]) for v in vs})
        by = {}
        for n in rows:
            by.setdefault(n["status"], []).append(n["name"])
        out = {"elapsed_min": round((time.time() - t.t0) / 60.0, 1), "limit_min": t.limit_min,
               "by_status": by, "next_close_looks": [n["name"] for n in self._todo(t)][:10],
               "unexplored_openings": await self._unexplored(), "notes": rows}
        if self._searching(t) and not t.walls_off:
            await self._wall_scan(t, "notes")
            out["things_at_walls"] = {
                "counts": t.walls.counts(), "to_do": self._wall_rows(t),
                "read": "kept by the harness from the LiDAR, not from your notes: every thing it has seen standing "
                        "at a wall near the dog's path. to_do = no photo down the wall line yet from the ends "
                        "listed (lens against the wall at go_to, facing face_yaw_deg). The list grows as you move."}
        return json.dumps(out)

    # ---- stored frames by place (12-17: "scrub through frames at different spots") ---------------------
    async def tool_frames_at(self, t: Task, near: dict | None = None, n: int = 6, camera: str = "rider-back"):
        n = max(1, min(8, int(n or 6)))
        src = "dog" if str(camera or "").strip() == "dog" else "rider-back"
        recs = [r for r in await self._frames_list(since=t.t0 - 2.0, src=src, limit=1000)
                if r.get("x") is not None and r.get("frame") is not None and r.get("pose_frame") == "odom"]
        if not recs:
            return "no stored frames from this task yet (the hub stores one per second while the dog moves)", True
        recs.sort(key=lambda r: float(r.get("t") or 0))
        if isinstance(near, dict) and "x" in near and "y" in near:
            px, py = float(near["x"]), float(near["y"])
            rr = max(0.5, min(6.0, float(near.get("r", 3.0))))
            best = {}
            for r in recs:
                d = math.hypot(r["x"] - px, r["y"] - py)
                if d > rr:
                    continue
                off = abs(math.remainder(math.atan2(py - r["y"], px - r["x"]) - float(r.get("yaw") or 0.0), math.tau))
                if d > 0.8 and off > math.radians(45):
                    continue  # the point was not in view
                frm = math.degrees(math.atan2(r["y"] - py, r["x"] - px))
                k = (round(frm / 45) % 8, 0 if d <= VIEW_NEAR_M else 1)
                if k not in best or d < best[k][0]:
                    best[k] = (d, frm, r)
            if not best:
                return (f"no stored {src} frame looked at ({px:.1f}, {py:.1f}) from within {rr:.0f} m: the dog has not "
                        "passed there facing it"), True
            picked = [(r, f"{d:.1f} m from the point, seen from the {self._side(frm)}")
                      for d, frm, r in sorted(best.values(), key=lambda v: v[0])[:n]]
            head = f"Stored {src} frames that had ({px:.1f}, {py:.1f}) in view, nearest first."
        else:
            new = [r for r in recs if float(r["t"]) > t.frames_cursor]
            if not new:
                return json.dumps({"result": "nothing new: no frame stored since your last frames_at() (the hub "
                                             "stores one per second only while the dog moves)"})
            dist = sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(new, new[1:]))
            step, keep, last = max(0.8, dist / n), [], None
            for r in new:
                if last is None or math.hypot(r["x"] - last["x"], r["y"] - last["y"]) >= step or \
                        abs(math.remainder(float(r["yaw"]) - float(last["yaw"]), math.tau)) >= math.radians(50):
                    keep.append(r)
                    last = r
            if keep[-1] is not new[-1]:
                keep.append(new[-1])
            if len(keep) > n:
                keep = [keep[round(i * (len(keep) - 1) / (n - 1))] for i in range(n)] if n > 1 else keep[-1:]
            t.frames_cursor = float(new[-1]["t"])
            picked = [(r, "") for r in keep]
            head = (f"Stored {src} frames along the last {dist:.0f} m the dog drove ({len(new)} stored since your "
                    "last look), oldest first.")

        async def load(r):
            j = await self.hub.get_bytes(f"/memory/frame/{int(r['frame'])}.jpg", 4.0)
            return resize_jpeg(j, 768, quality=85) if j else None
        jpgs = await asyncio.gather(*(load(r) for r, _ in picked))
        content = [{"type": "text", "text": head + " These are MEMORY frames (1280 px stream frames, not 4K stills): "
                    "camera_zoom works on them by frame id; confirm anything item-like with a live rider_photo."}]
        for (r, extra), j in zip(picked, jpgs):
            if not j:
                continue
            fid = int(r["frame"])
            pose = {"x": float(r["x"]), "y": float(r["y"]), "yaw": float(r.get("yaw") or 0.0)}
            await self._shown(t, j, pose, live=False, src="memory", fid=fid, taken=float(r["t"]))
            if src == "rider-back":
                m = r.get("mount") if isinstance(r.get("mount"), dict) else {}
                t.frames[fid].update(rider_lens=m.get("lens") if m.get("lens") in RIDER_HFOV else "wide",
                                     rider_zoom=m.get("zoom") if isinstance(m.get("zoom"), (int, float)) else 1.0)
            content.append({"type": "text", "text": self._frame_note(t, fid) + f", taken from ({pose['x']:.1f}, "
                            f"{pose['y']:.1f}) facing {math.degrees(pose['yaw']):.0f} deg" + (f"; {extra}" if extra else "")})
            content.append(img_block(j))
        return content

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
        await self._drop_drive(t)
        t.goal_active = True
        await self._stop_goal()
        return "goal cancelled; the dog stops"

    # go2harness (12-12 runs): tight mode, gaps, perimeter sweeps, turning to a heading, the timeline -------------
    async def tool_set_tight(self, t: Task, on: bool):
        if self.plan_only():
            return "plan only mode: Tight is a driving setting; nothing to change", True
        r = await self._set_tight(t, bool(on))
        if r is None:
            return "no answer from the hub (an older hub without agent_tight: ask the user to switch Tight in the app)", True
        if not r.get("ok"):
            return f"tight refused: {r.get('reason')}", True
        return json.dumps({"tight": r.get("tight"), "note": (
            "Tight ON: hub brake 3 cm side / 0.15 m front, DimOS plans for a 0.36 m body (passes gaps >= ~0.40 m), "
            "the dog's own obstacle avoidance off. Go slowly: short go_to legs and nudge. It goes off when this task "
            "ends; set_tight(false) once you are through.") if r.get("tight") else "Tight OFF: normal clearances."})

    async def tool_gap_check(self, t: Task, x, y):
        x, y = float(x), float(y)
        g = await self._gap(x, y)
        if g is None:
            return "no map (or the target is within 0.35 m)", True
        tight = bool(self.hub.state.get("tight"))
        if g.get("width_m", 0) <= 0 and g.get("blocked_at_m") is not None and "center" not in g:
            g["meaning"] = (f"the straight line hits an obstacle {g['blocked_at_m']} m out right away: no gap on this "
                            "line; pick a target point in the opening you see (camera / map_image) and check again")
        elif g.get("open"):
            g["meaning"] = "no narrow passage on the straight line (>= 1.2 m everywhere): plain go_to"
        elif g["fits_normal"]:
            g["meaning"] = f"narrowest {g['width_m']} m: the planner takes it normally"
        elif g["fits_tight"]:
            g["meaning"] = (f"narrowest {g['width_m']} m (+-0.05): too narrow for the normal planner (0.50 m), fits in "
                            "Tight mode (0.40 m)" + ("" if tight else ": set_tight(true), then go_to"))
        elif g["fits_body"]:
            g["meaning"] = (f"narrowest {g['width_m']} m (+-0.05): the planner refuses it even in Tight mode, but the "
                            f"body ({locate.GO2_BODY_W} m) fits: set_tight(true), go_to approach (sure true), "
                            "face(yaw_deg=heading_deg), then nudge(forward_m=0.3) steps through to exit")
        else:
            g["meaning"] = (f"narrowest {g['width_m']} m (+-0.05): narrower than the body ({locate.GO2_BODY_W} m + "
                            "3 cm per side): it does not fit; find another way or work from this side")
        if g.get("blocked_at_m") is not None and "center" in g:
            g["warning"] = (f"the straight line runs into an obstacle {g['blocked_at_m']} m out: the gap measured is "
                            "before it; aim x, y at the middle of the opening")
        g["tight_now"] = tight
        return json.dumps(g)

    async def tool_perimeter(self, t: Task, see_m: float = 3.0, area: dict | None = None):
        cloud = await self.hub.get_json("/map/cloud?max=80000", 10.0)
        p = self.pose()
        occ = await asyncio.to_thread(locate.occupancy, cloud, self.hub.grid, locate.WALL_LO)
        see = max(1.5, min(5.0, float(see_m or 3.0)))
        try:
            r = await asyncio.to_thread(locate.perimeter_viewpoints, cloud, (p["x"], p["y"]), occ, 24, None, see)
        except Exception as e:
            log.exception("perimeter")
            return f"perimeter failed: {type(e).__name__}: {e}", True
        if not r:
            return "no known floor in the map yet: map_image, then look_around and go_to the edge you can see", True
        if isinstance(area, dict) and all(k in area for k in ("x0", "y0", "x1", "y1")):
            x0, x1 = sorted((float(area["x0"]), float(area["x1"])))
            y0, y1 = sorted((float(area["y0"]), float(area["y1"])))
            r["viewpoints"] = [v for v in r["viewpoints"] if x0 <= v["x"] <= x1 and y0 <= v["y"] <= y1]
            for n, v in enumerate(r["viewpoints"], 1):
                v["n"] = n
            r["area"] = [x0, y0, x1, y1]
        t.planned = [{"x": v["x"], "y": v["y"]} for v in r["viewpoints"][:10]]
        await self.event("viewpoints", viewpoints=_vps(t))
        r["how"] = ("walk them in order: go_to(x, y, plan=<the rest>), face(yaw_deg=face_deg), camera_frames + "
                    "rider_photo (camera_zoom on anything small), then the next. Turn +-60 deg (face) where a stretch "
                    "is wide. A viewpoint with no path: skip it and say so. After the perimeter, the interior.")
        return json.dumps(r)

    async def tool_face(self, t: Task, yaw_deg: float | None = None, x: float | None = None, y: float | None = None,
                        frame=None, px=None):
        if self.plan_only():
            return "plan only mode: the dog does not turn", True
        if px is not None:
            pt, why = await self._point(t, frame, px)
            if pt is None:
                return why, True
            x, y = pt["x"], pt["y"]
        p = self.pose()
        if x is not None and y is not None:
            want = math.atan2(float(y) - p["y"], float(x) - p["x"])
        elif yaw_deg is not None:
            want = math.radians(float(yaw_deg))
        else:
            return "give yaw_deg (map heading, 0 = +x/east, 90 = +y/north) or x, y to face", True
        if t.posed:
            why = await self._restand(t)
            if why:
                return f"could not stand up before turning: {why}", True
        for _ in range(4):
            self.check()
            err = math.remainder(want - self.pose()["yaw"], 2 * math.pi)
            if abs(err) < math.radians(6):
                break
            step = max(-math.radians(90), min(math.radians(90), err))
            r = await self.hub.request("agent_nudge", "agent_nudge_result", 15.0, dx=0.0, dy=0.0, dyaw=step)
            self.check()
            if not r or not r.get("ok"):
                why = (r or {}).get("reason") or "no answer from the hub"
                return json.dumps({"ok": False, "reason": why, "pose": _r(self.pose()),
                                   "next": "too close to something to turn here: nudge(forward_m=-0.3) then face "
                                           "again (clearance() shows where there is room)"}), True
        q = self.pose()
        return json.dumps({"ok": True, "facing_deg": round(math.degrees(q["yaw"])),
                           "asked_deg": round(math.degrees(want)), "pose": _r(q)})

    async def _frames_list(self, since=None, until=None, src=None, limit=400, labelled=False) -> list:
        q = f"/memory/frames?limit={limit}" + (f"&since={since:.0f}" if since else "") + \
            (f"&until={until:.0f}" if until else "") + (f"&src={src}" if src else "") + ("&labelled=1" if labelled else "")
        d = await self.hub.get_json(q, 8.0)
        return (d or {}).get("frames") or [] if isinstance(d, dict) else []

    async def _cam_view_estimate(self, t: Task, cam_id: str, hours: float = 12.0):
        """Where an uncalibrated fixed camera looks: the dog's own pose at the times that camera saw a dog (its
        events labelled dog / robot) = a point in its view. None when it never saw the dog."""
        cache = t.__dict__.setdefault("_camview", {})
        if cam_id in cache:
            return cache[cam_id]
        since = time.time() - hours * 3600
        evs = [r for r in await self._frames_list(since=since, src=f"watch:{cam_id}", limit=300)
               # the detector is not trained on robot dogs: it labels the Go2 dog / cat / bear / cow / horse / sheep
               # (12-13 side yard: 6 sightings, 1 "dog"); a real animal far from the dog falls out of the median
               if any(w in f"{r.get('label') or ''} {r.get('desc') or ''}".lower()
                      for w in ("dog", "robot", "cat", "bear", "cow", "horse", "sheep"))]
        pts = []
        for e in evs[:12]:
            ts = float(e.get("t") or 0)
            near = [f for f in await self._frames_list(since=ts - 4, until=ts + 4, src="dog", limit=20)
                    if f.get("x") is not None and f.get("pose_frame") == "odom"]
            if near:
                f = min(near, key=lambda f: abs(float(f.get("t") or 0) - ts))
                pts.append((float(f["x"]), float(f["y"])))
        out = None
        if pts:
            xs, ys = sorted(p[0] for p in pts), sorted(p[1] for p in pts)
            out = {"x": round(xs[len(xs) // 2], 1), "y": round(ys[len(ys) // 2], 1), "n": len(pts),
                   "spread_m": round(max(xs[-1] - xs[0], ys[-1] - ys[0]), 1),
                   "how": "median dog pose when this camera saw the dog: a spot inside its view"}
            # kept by the hub in the map frame across restarts (go2escape 12-13: a restart wiped memory and the
            # agent "did not know" where the Back yard camera looks)
            await self.hub.http_json("POST", "/memory/camviews", {"camera": cam_id, **out})
        else:
            d = await self.hub.get_json("/memory/camviews", 4.0)
            v = ((d or {}).get("views") or {}).get(cam_id) if isinstance(d, dict) else None
            if isinstance(v, dict) and v.get("x") is not None:
                out = {"x": round(float(v["x"]), 1), "y": round(float(v["y"]), 1), "n": v.get("n"),
                       "spread_m": v.get("spread_m"),
                       "how": f"remembered from {v.get('n')} earlier sightings ({_ago(float(v.get('age_s') or 0))} "
                              "old, kept across hub restarts; if the dog itself was rebooted since, check it against "
                              "the camera image)"}
        cache[cam_id] = out
        return out

    async def tool_timeline(self, t: Task, text: str | None = None, camera: str | None = None,
                            since_min: float = 120, until_min: float = 0, near: dict | None = None):
        now = time.time()
        since = now - 60.0 * max(1.0, min(7 * 1440.0, float(since_min or 120)))
        until = now - 60.0 * max(0.0, float(until_min or 0))
        text = (text or "").strip()
        src = None
        cam = (camera or "").strip()
        if cam in ("dog",):
            src = "dog"
        elif cam in ("rider", "rider-back", "rider-front"):
            src = cam
        elif cam.startswith("rider-") and cam.endswith(("-back", "-front")):
            src = "rider-" + cam.rsplit("-", 1)[1]
        elif cam:
            src = cam if cam.startswith("watch:") else f"watch:{cam}"
        rows = []
        if text:
            r = await self.hub.request("memory_query", "memory_result", 10.0, text=text[:200], k=24, since=since,
                                       until=until, **({"src": src} if src else {}))
            hits = [h for h in ((r or {}).get("hits") or []) if isinstance(h, dict) and not h.get("place")]
            hits = [h for h in hits if since <= float(h.get("t") or 0) <= until]
            if hits:  # keep the clearly matching ones (CLIP scores are relative)
                top = max(float(h.get("score") or 0) for h in hits)
                hits = [h for h in hits if float(h.get("score") or 0) >= top - 0.03]
            rows += hits
            words = {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2}
            # labelled frames: Watch events + the dog / rider cameras' person cues (go2hub/personcues.py)
            for e in await self._frames_list(since=since, until=until, src=src, labelled=True):
                blob = f"{e.get('label') or ''} {e.get('desc') or ''}".lower()
                if words & set(re.findall(r"[a-z]+", blob)) and not any(e.get("frame") == h.get("frame") for h in rows):
                    rows.append(e)
        else:
            rows = await self._frames_list(since=since, until=until, src=src, labelled=not src, limit=60)
        if isinstance(near, dict) and "x" in near and "y" in near:
            nx, ny, nr = float(near["x"]), float(near["y"]), float(near.get("r", 3.0))

            def where(h):
                g = h.get("ground") if isinstance(h.get("ground"), dict) and h["ground"].get("frame") == "odom" else None
                return (g["x"], g["y"]) if g else ((h["x"], h["y"]) if h.get("x") is not None and not h.get("fixed") else None)
            rows = [h for h in rows if (w := where(h)) is None or math.hypot(w[0] - nx, w[1] - ny) <= nr]
        rows.sort(key=lambda h: float(h.get("t") or 0))
        rows = rows[-30:]
        if not rows:
            return (f"nothing in memory or camera events between {_clock(since)} and {_clock(until)}"
                    + (f" for '{text}'" if text else "") + (f" on {camera}" if camera else "") +
                    ". Memory holds frames only while the dog moved and Watch events only when a rule/detector fired.")
        out, content, cams = [], [], {}
        names = {c["id"]: c.get("name") for c in (self.hub.state.get("cameras") or []) if isinstance(c, dict)}
        for h in rows:
            ts = float(h.get("t") or 0)
            s_ = h.get("src") or "dog"
            row = {"at": _clock(ts), "ago": _ago(now - ts), "frame": h.get("frame"), "camera": s_}
            if h.get("label") or h.get("desc"):
                row["what"] = " / ".join(str(v) for v in (h.get("label"), h.get("desc")) if v)
            if h.get("fixed"):
                cid = s_.split(":", 1)[1] if ":" in s_ else s_
                row["camera"] = f"{names.get(cid) or h.get('camera') or cid} (fixed {cid})"
                g = h.get("ground") if isinstance(h.get("ground"), dict) else None
                if g and g.get("frame") == "odom":
                    row["thing_at"] = {"x": g["x"], "y": g["y"]}
                else:
                    if cid not in cams:
                        cams[cid] = await self._cam_view_estimate(t, cid)
                    if cams[cid]:
                        row["camera_view_near"] = {"x": cams[cid]["x"], "y": cams[cid]["y"]}
            elif h.get("x") is not None:
                row["dog_at"] = {"x": h["x"], "y": h["y"], "facing_deg": round(math.degrees(float(h.get("yaw") or 0)))}
            if h.get("score") is not None:
                row["score"] = h["score"]
            out.append(row)
        # images: the newest 4 (memory frames, labelled MEMORY)
        for h in [h for h in rows if h.get("frame") is not None][-4:]:
            j = await self.hub.get_bytes(f"/memory/frame/{h['frame']}.jpg", 4.0)
            if not j:
                continue
            j = resize_jpeg(j, 768, quality=85)
            pose = None
            if not h.get("fixed") and h.get("x") is not None and h.get("pose_frame") == "odom":
                pose = {"x": float(h["x"]), "y": float(h["y"]), "yaw": float(h.get("yaw") or 0.0)}
            await self._shown(t, j, pose, live=False, src="memory", fid=int(h["frame"]), taken=float(h.get("t") or 0))
            content += [{"type": "text", "text": self._frame_note(t, int(h["frame"])) + f" ({h.get('src') or 'dog'})"},
                        img_block(j)]
        head = {"window": [_clock(since), _clock(until)], "query": text or None, "camera": camera or None,
                "n": len(out), "sightings_oldest_first": out,
                "read": "MEMORY, not now. dog_at = where the dog (its camera) was; thing_at = a calibrated camera's "
                        "ground point; camera_view_near = a spot inside an uncalibrated camera's view (from when it "
                        "saw the dog). A gap in time = nobody looked, not proof nothing happened."}
        if cams:
            head["camera_views"] = {k: v for k, v in cams.items()}
        return [{"type": "text", "text": json.dumps(head, default=str)}] + content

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
        rider = f.get("rider_lens")  # a rider phone frame: lens known, taken from the dog's pose
        if f["kind"] == EXT_KIND and not (rider and f.get("pose")):
            return None, (f"frame {fid} is from the fixed camera '{f.get('name')}', not the dog: locate needs a dog "
                          f"frame. Use the camera event's ground point (camera_events), or send the dog and locate in "
                          f"its own frame")
        if f["kind"] not in ("camera", EXT_KIND):
            return None, f"frame {fid} is the map image, not a photo: cite the camera frame the object is visible in"
        if f.get("pose") is None:
            return None, f"frame {fid} has no usable pose (taken in an earlier hub run, map not relocalized)"
        try:
            u, v = float(px[0]), float(px[1]) if len(px) > 1 and px[1] is not None else None
        except (TypeError, ValueError, IndexError, KeyError):
            return None, "px must be [u, v]: pixel column and row in that frame (u from the left, v from the top)"
        if not (0 <= u <= f["w"]) or (v is not None and not (0 <= v <= f["h"])):
            return None, f"px {px} is outside the {f['w']}x{f['h']} frame"
        hfov = None
        if rider:  # lens model UNVERIFIED (wide 69 deg, ultrawide 106 deg on the long side): bearing + LiDAR hit only
            z = max(1.0, float(f.get("rider_zoom") or 1.0))
            hfov = 2 * math.atan(math.tan(math.radians(RIDER_HFOV.get(rider, 69.0)) / 2) / z)
        res = locate.locate(f["pose"], u, v, f["w"], f["h"], await self._occ(), rough=rough, hfov=hfov)
        if res is None and rider:
            return None, ("no position: nothing in the LiDAR map along that bearing within 8 m. A rider frame gives "
                          "the position of things the LiDAR sees (bins, pots, furniture, walls); for something low on "
                          "the ground use a dog camera frame (camera_frames), or the dog's own position")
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

    async def _save_evidence(self, t: Task, photos) -> list:
        """report(photos=[...]): the frames that prove the answer, saved as JPEGs under <memory>/evidence/<task id>/
        (heelbench copies them into the run folder for the human judge)."""
        out = []
        if not photos:
            return out
        base = Path(os.environ.get("GO2HUB_MEMORY") or Path(__file__).resolve().parent.parent / "go2hub" / "memory")
        d = base / "evidence" / str(t.id)
        for i, p in enumerate(list(photos)[:8]):
            try:
                f = t.frames.get(int(p))
            except (TypeError, ValueError):
                f = None
            if f is None:
                continue
            jpg = f.get("full") or f.get("jpeg")
            if not jpg and int(p) >= 0:  # zoom crops / memory frames live in the hub memory, not in the task
                jpg = await self.hub.get_bytes(f"/memory/frame/{_app_fid(int(p))}.jpg", 5.0)
            if not jpg:
                log.warning("evidence frame %s has no image", p)
                continue
            try:
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{i + 1:02d}-frame{int(p)}-{f.get('camera') or f.get('kind')}.jpg").write_bytes(jpg)
                out.append(int(p))
            except OSError:
                log.warning("evidence not saved", exc_info=True)
        return out

    async def tool_report(self, t: Task, text: str, found=None, frame=None, photos=None):
        text = str(text).strip()
        todo = self._todo(t)
        left = None if not t.limit_min else t.limit_min * 60.0 - (time.time() - t.t0)
        missing = not t.tagged or re.search(r"not found|n't find|could not find|couldn't find|missing|no sign of", text, re.I)
        want = _items_wanted(t.text)
        if want:  # "find these two items": an item is missing until that many are tagged, whatever the wording
            missing = len({str(n).lower() for n in t.tagged}) < want
        if WALL_LEASH and missing and self._searching(t) and not t.walls_off and (left is None or left > LEAVE_LAST_S):
            p = self.pose()
            pend = t.walls.pending(p["x"], p["y"]) + [o for o in t.walls.objs if o["status"] == "unfinished"]
            if pend:  # every time, not once: an item still missing is most likely behind one of these
                o = pend[0]
                lu = self._lineups(o)
                return (f"not reported yet: an item is still missing and {len(pend)} thing(s) at a wall have no "
                        f"photo down the wall line from every open end ({', '.join(Ledger.label(q) for q in pend[:6])})"
                        + (f"; {left / 60.0:.1f} min are left" if left is not None else "")
                        + f". Nearest: {Ledger.label(o)}" + (f": {lu}" if lu else (f": {o['need']}" if o["need"] else ""))
                        + ". Lens against the wall, looking along it, ultrawide; or map_note it blocked with the "
                          "reason and the photo judge decides. map_notes lists them all."), True
        if todo and missing and (left is None or left > 90) and not t.__dict__.get("_todo_nag") and not self.plan_only():
            t.__dict__["_todo_nag"] = True  # once: 12-17 runs reported "not found" with the bins never looked behind
            return (f"not reported yet: {len(todo)} object(s) in your notebook still have no close look from two "
                    f"sides ({', '.join(n['name'] for n in todo[:6])})"
                    + (f" and {left / 60.0:.1f} min are left" if left is not None else "")
                    + ". If an item is still missing, it is behind or beside one of them: go and do those close "
                      "looks, nearest first. If every item is found and tagged, call report again."), True
        saved = await self._save_evidence(t, photos)
        s = t.stuck
        if s is not None and not (s["look"] and s["move"]) and not s["nagged"] and not self.plan_only():
            s["nagged"] = True
            return ("not reported yet: the last drive ended stuck (no path / timeout) and you have not tried to get "
                    "out. Escape first: set_tight(true); look_around (full 360, read the clearance per bearing); "
                    "face the widest opening toward where you need to go; nudge 0.15-0.3 m, clearance(), repeat; "
                    "after 0.5-1 m of progress go_to again; set_tight(false) in open floor. Report stuck only after "
                    "several rounds made no progress (report again now only if escaping is impossible)."), True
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
            root = t.frames.get(f.get("parent")) if f is not None and f["kind"] == "zoom" else f
            if root is not None and root.get("kind") == EXT_KIND and not root.get("rider_lens"):
                return await self._ext_found(t, text, fid, f, found)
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
            kw = {"frame": _app_fid(int(frame)), "live": bool(f["live"]), "taken": f["t"], "camera": f.get("camera")}
        if saved:
            kw["photos"] = [_app_fid(p) for p in saved]
        await self._finish("done", text, **kw)
        return "reported", False, True

    # external fixed cameras + Watch rules (PROTOCOL.md "Watch rules + agent camera access (contract v1.1)") ---------------
    async def _ext_shown(self, t: Task, full: bytes, cam: dict, *, src: str, taken: float | None = None,
                         live: bool = True, event=None) -> tuple[int, bytes]:
        """A fixed-camera image Claude is about to see: stored in the hub memory as kind "extcam" (served at
        /memory/frame/<id>.jpg for the app's cards; never embedded or searched), so it gets an id from the same
        counter as dog frames (no collisions) and the same per-hub-run `sess` rule. -> (frame id, view jpeg)."""
        view = await asyncio.to_thread(resize_jpeg, full, VIEW_W, 85)
        fid = await self._store(full, self.pose(), kind=EXT_KIND)
        if fid is None:
            t.local_id -= 1
            fid = t.local_id
        w, h = self._size(view)
        t.frames[fid] = {"kind": EXT_KIND, "live": live, "t": taken if taken is not None else time.time(),
                         "pose": None, "w": w, "h": h, "src": src, "jpeg": view, "full": full, "task": t.id,
                         "sess": self._mem_session(), "camera": cam.get("id"), "name": cam.get("name") or cam.get("id"),
                         "event": event}
        t.tool_frames.append(fid)
        return fid, view

    async def _cameras(self) -> list:
        b = await self.hub.get_json("/bench", 3.0)
        no_fixed = isinstance(b, dict) and isinstance(b.get("bench"), dict) and b["bench"].get("watch") == "off"
        d = await self.hub.get_json("/cameras", 5.0)
        cams = (d or {}).get("cameras") if isinstance(d, dict) else None
        if cams is None:
            cams = self.hub.state.get("cameras")
        # heelbench run with Watch off: the fixed (Watch) cameras are hidden; the dog's own rider cameras stay
        return [c for c in (cams or []) if isinstance(c, dict) and c.get("id")
                and not (no_fixed and (str(c["id"]).startswith("watch-") or c.get("kind") in ("usb", "rtsp", "ip")))]

    def _T(self):
        T = (self.hub.state.get("map") or {}).get("T_M_odom")
        return T if isinstance(T, dict) else None

    def _to_odom(self, g) -> dict | None:
        """A camera ground point {x, y, frame:"M"|"odom"} -> odom {x, y} (None: not placeable now)."""
        return extcams.to_odom(g, self._T())

    def _placed(self, cams: list) -> list:
        return [extcams.placed(c, self._T()) for c in cams]

    async def tool_cameras(self, t: Task):
        cams = await self._cameras()
        if not cams:
            return "no external cameras on this hub", True
        out = self._placed(cams)
        for c in out:
            le = c.get("last_event")
            if le and isinstance(le.get("ts"), (int, float)):
                le["ago"] = _ago(time.time() - float(le.pop("ts")))
            if not c.get("calibrated") and c.get("kind") != "phone":
                est = await self._cam_view_estimate(t, c["id"])
                if est:
                    c["view_near_estimate"] = est
        return json.dumps({"cameras": out, "frame": "odom (same as map_image); heading 0 = +x, CCW; N = +y"})

    async def tool_camera_view(self, t: Task, camera_id: str | None = None):
        cams = await self._cameras()
        if not cams:
            return "no external cameras on this hub", True
        if camera_id is None:
            cam = next((c for c in cams if c.get("live")), cams[0])
        else:
            cam = next((c for c in cams if c["id"] == str(camera_id)), None)
            if cam is None:
                return f"no camera {camera_id!r}; cameras: {[c['id'] for c in cams]}", True
        full = await self.hub.get_bytes(f"/cameras/{cam['id']}/snapshot.jpg", 5.0)
        if not full:
            return f"camera {cam['id']} has no frame now (live {cam.get('live')})", True
        fid, view = await self._ext_shown(t, full, cam, src="camera_view", live=bool(cam.get("live")))
        info = {"frame_id": fid, "camera": cam["id"], **{k: v for k, v in extcams.placed(cam, self._T()).items()
                                                          if k not in ("id", "w", "h")}}
        le = info.get("last_event")
        if le and isinstance(le.get("ts"), (int, float)):
            le["ago"] = _ago(time.time() - float(le.pop("ts")))
        if len(cams) > 1:
            info["other_cameras"] = [{"id": c["id"], "name": c.get("name"), "live": c.get("live")}
                                     for c in cams if c is not cam]
        return [img_block(view), {"type": "text", "text": self._frame_note(t, fid) + " " + json.dumps(info)}]

    async def tool_camera_events(self, t: Task, camera_id: str | None = None, since_min: float = 60):
        since = time.time() - 60.0 * max(0.0, min(1440.0, float(since_min)))
        q = f"/watch/events?since={since:.0f}&limit={EXT_EVENTS_MAX}" + (f"&camera={camera_id}" if camera_id else "")
        st, d = await self.hub.http_json("GET", q, timeout=8.0)
        if st == 200:
            evs = d.get("events") if isinstance(d, dict) else d
        else:  # no Watch API (yet): each camera's last event from /cameras
            cams = await self._cameras()
            if not cams:
                return "no external cameras on this hub", True
            evs = [dict(c["last_event"], camera=c["last_event"].get("camera") or c["id"]) for c in cams
                   if isinstance(c.get("last_event"), dict)]
        evs = [e for e in (evs or []) if isinstance(e, dict) and e.get("id")
               and (not camera_id or e.get("camera") == camera_id) and float(e.get("ts") or 0) >= since]
        evs.sort(key=lambda e: -float(e.get("ts") or 0))
        evs = evs[:EXT_EVENTS_MAX]
        if not evs:
            return f"no camera events in the last {since_min:g} min" + ("" if st == 200 else " (only each camera's last event is known: Watch events API not reachable)")
        names = {c["id"]: c.get("name") for c in (self.hub.state.get("cameras") or []) if isinstance(c, dict)}
        rows, content = [], []
        for k, e in enumerate(evs):
            cam = {"id": e.get("camera"), "name": names.get(e.get("camera")) or e.get("camera")}
            ts = float(e.get("ts") or time.time())
            row = {"event": e.get("id"), "camera": cam["id"], "at": _clock(ts), "ago": _ago(time.time() - ts),
                   "label": e.get("label"), "description": e.get("description")}
            g = self._to_odom(e.get("ground"))
            if g:
                row["ground_odom"] = g
                t.ext_grounds.append({**g, "camera": cam["id"], "event": e.get("id")})
            elif e.get("ground"):
                row["ground_odom"] = None  # given in M but the map is not aligned now
            if isinstance(e.get("rule"), dict):
                row["rule"] = {k2: e["rule"].get(k2) for k2 in ("id", "text", "verdict")}
            if k < EXT_EVENT_IMGS and isinstance(e.get("snapshot"), str) and e["snapshot"].startswith("/"):
                j = await self.hub.get_bytes(e["snapshot"], 5.0)
                if j:
                    fid, view = await self._ext_shown(t, j, cam, src="camera_events", taken=ts,
                                                      live=time.time() - ts < LIVE_MAX_S, event=e.get("id"))
                    row["frame_id"] = fid
                    content += [{"type": "text", "text": self._frame_note(t, fid) + f" event {e.get('id')}"},
                                img_block(view)]
            rows.append(row)
        return [{"type": "text", "text": "Camera events, newest first: " + json.dumps(rows)}] + content

    async def _watch(self, method: str, path: str, body=None):
        st, d = await self.hub.http_json(method, "/watch" + path, body)
        # as built (ws/watch-hub 6c972fbeb): 404 {"error":"no Watch"} = no Watch registered; 502 = Watch down;
        # 403 = pairing code missing / wrong; DELETE of an unknown rule = 404 with another error
        if st == 404 and (not isinstance(d, dict) or str(d.get("error", "")).lower() == "no watch"):
            return None, "Watch is not connected to the hub (no camera rules available)"
        if st == 404 and method == "DELETE":
            return {"ok": False}, None
        if st == 502:
            return None, "Watch is not running right now (the hub could not reach it)"
        if st == 0:
            return None, f"hub not reachable: {d}"
        if st in (401, 403):
            return None, "the hub refused: the agent is not paired for camera rules (pairing code)"
        if st >= 400:
            return None, f"Watch refused ({st}): {d if isinstance(d, str) else json.dumps(d)[:300]}"
        return d, None

    async def tool_say(self, t: Task, text: str):
        text = " ".join(str(text or "").split())[:200]
        if not text:
            return "empty text", True
        if t.source == "watch":
            # trespass warning (SYSTEM section 6): at most twice per job; never a false police claim
            n = t.__dict__.get("_said", 0)
            if n >= 2:
                return "not said: two lines already on this job; keep 2-3 m away and keep photographing", True
            if re.search(r"\b(police|cops?|911|sheriff)\b", text, re.I) and not re.search(r"\bpolice\b", t.text, re.I):
                return ("not said: do not mention police unless the rule text itself says police were called; "
                        "use the plain warning"), True
            t.__dict__["_said"] = n + 1
        st, d = await self.hub.http_json("POST", "/rider/say", {"text": text, "from": "agent"})
        if st == 0:
            return f"hub not reachable: {d}", True
        if st in (401, 403):
            return "the hub refused: the agent is not paired (pairing code)", True
        if st == 404:
            return "no rider phone (this hub has no rider support)"
        if not isinstance(d, dict) or not d.get("riders"):
            return "no rider phone"
        return f"said on {d['riders']} rider phone(s): {text!r}"

    async def tool_rider_photo(self, t: Task, lens: str | None = None):
        body = {"lens": lens} if lens else {}
        st, d = await self.hub.http_json("POST", "/rider/photo", body, timeout=25.0)
        if st == 0:
            return f"hub not reachable: {d}", True
        if st == 404:
            return "no rider phone (this hub has no rider support)"
        if st >= 400 or not isinstance(d, dict):
            return f"hub refused ({st}): {d}", True
        if not d.get("ok"):
            err = str(d.get("error") or "no photo")
            if "lens" in err:  # 12-12: "this phone has no tele lens" twice; the call was wasted both times
                return err + ". Use rider_photo() (default lens) and camera_zoom on the 4K still for far detail.", True
            c = await self.tool_camera_frames(t)  # the phone is not answering: do not lose the look
            if isinstance(c, list):
                return [{"type": "text", "text": f"rider phone: {err} (it drops off Wi-Fi at times and comes back by "
                         "itself). The dog's own camera instead, same view, less sharp:"}] + c
            return err, True
        full = await self.hub.get_bytes(d["url"], 15.0)
        if not full:
            return "the photo was taken but could not be fetched from the hub", True
        cams = [c for c in await self._cameras() if c.get("kind") == "phone"]
        pos = "front" if d.get("lens") == "front" else "back"
        cam = next((c for c in cams if c["id"].endswith("-" + pos) or c["id"].endswith("-" + str(d.get("lens")))),
                   cams[0] if cams else
                   {"id": "rider", "name": "rider phone"})
        fid, view = await self._ext_shown(t, full, cam, src="rider_photo")
        info = {"frame_id": fid, "camera": cam.get("id"), "lens": d.get("lens"), "w": d.get("w"), "h": d.get("h")}
        wall = ""
        if pos == "back":
            self._shot(t, fid, d.get("lens"))
            if d.get("lens") in RIDER_HFOV:  # locate works on it: bearing from the lens model, range from the LiDAR
                t.frames[fid].update(pose=self.pose(), rider_lens=d.get("lens"))
            wall = await self._wall_photo(t, fid, d.get("lens"))
        if d.get("depth_m") is not None:
            info["depth_center_m"] = d["depth_m"]
        return [img_block(view), {"type": "text", "text": self._frame_note(t, fid) + " rider phone 4K still "
                                  + json.dumps(info) + " (camera_zoom crops the full resolution)"
                                  + (" " + wall if wall else "")}]

    async def tool_rider_stream(self, t: Task, resolution: str, lens: str | None = None):
        body = {"resolution": resolution}
        if lens:
            body["lens"] = lens
        st, d = await self.hub.http_json("POST", "/rider/stream", body)
        if st == 0:
            return f"hub not reachable: {d}", True
        if st == 404:
            return "no rider phone (this hub has no rider support)"
        if st >= 400 or not isinstance(d, dict):
            return f"hub refused ({st}): {d}", True
        if not d.get("riders"):
            return "no rider phone"
        return f"rider stream top step set to {resolution}" + (f", lens {lens}" if lens else "") + \
            " (it steps down by itself on weak WiFi)"

    async def tool_rider_lens(self, t: Task, lens: str):
        st, d = await self.hub.http_json("POST", "/rider/lens", {"lens": lens})
        if st == 0:
            return f"hub not reachable: {d}", True
        if st == 404:
            return "no rider phone (this hub has no rider support)"
        if st >= 400 or not isinstance(d, dict):
            return f"hub refused ({st}): {d}", True
        if not d.get("riders"):
            return "no rider phone"
        return f"rider forward lens set to {lens} (takes ~1 s)"

    async def tool_rider_zoom(self, t: Task, factor: float, x: float | None = None, y: float | None = None):
        body = {"factor": factor}
        if x is not None and y is not None:
            body.update(x=x, y=y)
        st, d = await self.hub.http_json("POST", "/rider/zoom", body)
        if st == 0:
            return f"hub not reachable: {d}", True
        if st == 404:
            return "no rider phone (this hub has no rider support)"
        if st >= 400 or not isinstance(d, dict):
            return f"hub refused ({st}): {d}", True
        if not d.get("riders"):
            return "no rider phone"
        return f"rider forward camera zooming to {factor:g}x" + (f" centred on ({x:.2f}, {y:.2f})" if x is not None and y is not None else "") + " (camera_view in ~1 s to see it)"

    async def tool_rider_light(self, t: Task, on: bool, level: float | None = None):
        body = {"on": bool(on)}
        if on and level is not None:
            body["level"] = level
        st, d = await self.hub.http_json("POST", "/rider/torch", body)
        if st == 0:
            return f"hub not reachable: {d}", True
        if st == 404:
            return "no rider phone (this hub has no rider support)"
        if st >= 400 or not isinstance(d, dict):
            return f"hub refused ({st}): {d}", True
        if not d.get("riders"):
            return "no rider phone"
        return "rider light " + (f"on ({body.get('level', 1)})" if on else "off")

    async def tool_heard(self, t: Task, since_s: float = 60):
        since = max(1.0, min(float(since_s), 3600.0))
        st, d = await self.hub.http_json("GET", f"/rider/heard?since_s={since:.0f}")
        if st == 0:
            return f"hub not reachable: {d}", True
        if st == 404 or not isinstance(d, dict):
            return "no rider phone (this hub has no rider support)"
        if st >= 400:
            return f"hub refused ({st})", True
        now = time.time()
        lines = [f"{now - h['ts']:.0f} s ago ({h.get('rider')}): {h.get('text')}" for h in d.get("heard") or []]
        if not lines:
            return "no rider phone" if not d.get("riders") else f"nothing heard in the last {since:.0f} s"
        return "\n".join(lines[-20:])

    @staticmethod
    def _rule_out(r: dict) -> dict:
        return {k: r.get(k) for k in ("id", "text", "summary", "labels", "cameras", "action", "active_from",
                                      "active_until", "zones", "cooldown_s", "active", "fires", "last_fired")
                if r.get(k) is not None}

    async def tool_watch_rule(self, t: Task, text: str, action: str, until: str | None = None):
        if action not in ("notify", "dispatch"):
            return "action must be notify or dispatch", True
        body = {"text": str(text).strip()[:500], "action": action, "created_by": "agent"}
        if until:
            body["active_until"] = str(until)
        d, err = await self._watch("POST", "/rules", body)
        if err:
            return err, True
        r = d.get("rule", d) if isinstance(d, dict) else None
        if not isinstance(r, dict) or not r.get("id"):
            return f"Watch answered without a rule: {json.dumps(d)[:300]}", True
        return ("Rule created: " + json.dumps(self._rule_out(r)) + "\nConfirm it to the user in ONE line: what it "
                "looks for (labels), which cameras, until when, notify or send the dog. Then report.")

    async def tool_watch_rules(self, t: Task):
        d, err = await self._watch("GET", "/rules")
        if err:
            return err, True
        rules = d.get("rules", d) if isinstance(d, dict) else d
        rules = [self._rule_out(r) for r in (rules or []) if isinstance(r, dict)]
        return json.dumps({"rules": rules}) if rules else "no watch rules"

    async def tool_watch_rule_delete(self, t: Task, id: str):
        d, err = await self._watch("DELETE", f"/rules/{id}")
        if err:
            return err, True
        if isinstance(d, dict) and d.get("ok") is False:
            return f"no rule {id!r} (watch_rules lists them)", True
        return f"rule {id} deleted"

    async def _ext_found(self, t: Task, text: str, fid: int, f: dict, found: dict):
        """report(found) citing a fixed-camera frame (or a zoom of one): no dog pose to measure from, so the position
        must be a camera event ground point seen in this task (found.x, y within EXT_GROUND_M of it)."""
        if time.time() - f["t"] > LIVE_MAX_S:
            return (f"frame {fid} is {_ago(time.time() - f['t'])} old: take camera_view now (or send the dog) and cite "
                    f"the fresh frame, or report without found."), True
        if not isinstance(found.get("x"), (int, float)) or not isinstance(found.get("y"), (int, float)):
            return ("found on a fixed-camera frame needs x, y = a camera event's ground point (camera_events). No "
                    "ground point: send the dog and report found with its own frame, or report frame=<id> without "
                    "found."), True
        x, y = float(found["x"]), float(found["y"])
        g = min(t.ext_grounds, key=lambda p: math.hypot(p["x"] - x, p["y"] - y), default=None)
        if g is None or math.hypot(g["x"] - x, g["y"] - y) > EXT_GROUND_M:
            return (f"({x}, {y}) is not a camera event ground point from this task "
                    f"({[(p['x'], p['y']) for p in t.ext_grounds][-6:] or 'none seen'}): use one, or send the dog and "
                    f"locate in its own frame."), True
        pose = self.pose()
        dist = round(math.hypot(g["x"] - pose["x"], g["y"] - pose["y"]), 2)
        t.found = {"x": g["x"], "y": g["y"], "frame": _app_fid(fid), "src": "camera", "camera": f.get("camera"),
                   "event": g.get("event"), "dist_m": dist, "px": found.get("px"), "taken": f["t"], "here": dist <= HERE_M}
        root = f if f.get("kind") == EXT_KIND else t.frames.get(f.get("parent"), f)
        await self.event("found", text, found=t.found, frame=_app_fid(fid), camera=f.get("camera"),
                         thumb=thumb(root["jpeg"]) if root.get("jpeg") else None, live=True, taken=f["t"])
        await self._finish("done", text, found=t.found, frame=_app_fid(fid), camera=f.get("camera"))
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


def _append(res, text: str):
    """Add a line to a tool result (str, (str, err) or content list)."""
    if isinstance(res, tuple):
        return (_append(res[0], text), *res[1:])
    if isinstance(res, list):
        return res + [{"type": "text", "text": text}]
    return res + "\n" + text


def _deadline_min(text: str) -> float | None:
    m = re.search(r"you have (\d+(?:\.\d+)?) min", text or "", re.I)
    return float(m.group(1)) if m else None


def _mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def _app_fid(fid):
    """Frame id for the app: memory ids only (local negative ids have no /memory/frame URL)."""
    return fid if isinstance(fid, int) and fid > 0 else None


def _from_watch(tid, text: str, chat) -> bool:
    """A task sent by a Watch camera (hub role "watch"): id "w-<event>", chat "watch-<event>", text "Watch rule/camera"."""
    return (str(tid or "").startswith("w-") or str(chat or "").startswith("watch-")
            or str(text or "").lstrip().startswith(("Watch rule", "Watch camera")))


def _cam_name(cams, cid) -> str:
    for c in cams or []:
        if isinstance(c, dict) and c.get("id") == cid:
            return c.get("name") or cid
    return cid


def _cams_block(cams, T) -> str:
    """Task-message lines: one per external camera (odom), or "none"."""
    cams = [c for c in (cams or []) if isinstance(c, dict) and c.get("id")]
    if not cams:
        return "External cameras: none (the camera and watch_* tools will say so)."
    T = T if isinstance(T, dict) else None
    now = time.time()
    return "External cameras (odom; N = +y):\n" + "\n".join("- " + extcams.line(extcams.placed(c, T), now) for c in cams)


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


def _strip_thinking(messages: list, keep_last: bool = True) -> int:
    """Remove thinking / redacted_thinking blocks from every assistant turn but (keep_last) the last one when the last
    message is a tool_result reply (that turn's thinking may have to stay). -> blocks removed (0: nothing left to
    drop, then the caller tries keep_last False, then gives up)."""
    n = 0
    last_tool_turn = None
    if keep_last and messages and messages[-1].get("role") == "user" and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in messages[-1].get("content") or []):
        last_tool_turn = len(messages) - 2
    for k, m in enumerate(messages):
        if m.get("role") != "assistant" or k == last_tool_turn or not isinstance(m.get("content"), list):
            continue
        keep = [b for b in m["content"] if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))]
        n += len(m["content"]) - len(keep)
        m["content"] = keep or [{"type": "text", "text": "(thinking omitted)"}]
    return n


def _route_out(rc: dict) -> dict:
    """route_check for Claude: the numbers and the leg ends, not the resampled path."""
    return {k: rc[k] for k in ("path_m", "straight_m", "detour", "unknown_frac", "straight_blocked", "suspect")} | \
        {"legs": [{"x": g["x"], "y": g["y"], "why": g["why"]} for g in rc["legs"][:8]]}


GET_CLOSE = ("The planner stays ~1 m off obstacles and will not drive into a gap next to a bin or wall. To get closer "
             "or behind it: set_tight(true), line up PARALLEL to the wall (~0.5 m out, wall beside the dog, facing "
             "along the wall straight at the object, object centered), then close in with short forward nudges "
             "(left_m only to re-centre), a rider_photo after each; the LiDAR brake stops the dog safely. Don't just "
             "take the photo from here and leave.")


_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def _items_wanted(text: str) -> int | None:
    """How many items the task names ("find these two items ..."), None when it does not say."""
    m = re.search(r"\b(one|two|three|four|five|six|\d+)\s+(?:items|things|objects|tools)\b", str(text or ""), re.I)
    if not m:
        return None
    w = m.group(1).lower()
    return _NUM.get(w) or (int(w) if w.isdigit() else None)


def _cost(u: dict, model: str | None = None) -> float:
    p = PRICES.get(model or "", PRICE)
    return sum(p[k] * (u.get(k) or 0) for k in p) / 1e6


WIDE_RE = re.compile(r"at most ([0-9.]+) m wide")


def _planner_width(reason) -> float | None:
    m = WIDE_RE.search(str(reason or ""))
    try:
        return float(m.group(1)) if m else None
    except ValueError:
        return None


def _plen(path) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))


def _r(p: dict) -> dict:
    return {"x": round(p["x"], 2), "y": round(p["y"], 2), "yaw_deg": round(math.degrees(p["yaw"]))}


def _args(a: dict) -> str:
    s = ", ".join(f"{k}={v}" for k, v in a.items() if k != "plan")
    return s[:120]
