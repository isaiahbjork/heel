"""go2agent relay in the hub (PROTOCOL.md "Memory + agent", Agent part). The Claude agent is a separate process that talks to
the hub WS as role "agent" (paired with the code, at most one). The hub:

- relays a pilot's `{"t":"agent_task", text, id}` and `{"t":"agent_cancel"}` to the agent (no agent: the sender gets
  `agent_event kind:"failed"` "agent is off");
- fans the agent's `agent_event` out to every client (stamped with `ts`), keeps its `agent_status` as `state.agent`
  (`{status:"off"}` when no agent is connected);
- ends the agent's task (`agent_cancel` to the agent, with `reason`) on a pilot stick touch / take_control, Stop, Kill;
  the agent itself also watches `state` for stop / estop / fallen;
- passes the agent's `goal` through the one goal path (`Hub._submit_goal`: Plan only = no motion) and answers it
  with `goal_result`; `cancel_goal` as for any client;
- runs `look_around` turns itself (`{"t":"agent_turn", dyaw, id}` -> `{"t":"agent_turn_result", id, ok, reason, yaw}`):
  the hub takes FREE control for the agent, turns in place at AGENT_TURN_WZ with the normal Move / lease / caps /
  brake until the yaw is reached, then StopMove and control -> none. Refused in Plan only mode, when anyone holds
  control, with Stop / Kill / fall latched, or with no dog link. A pilot's stick takes control back at once (R1).
- stores every image the agent shows Claude (camera frames, seen/found photos, and its map image with
  `kind:"map"`) in the camera memory (`{"t":"agent_frame", jpeg (b64), x, y, yaw, kind?, req}` ->
  `{"t":"agent_frame_result", req, frame}`), so its events carry real memory frame ids. `kind:"map"` images are
  stored and served only: no embedding, no coverage, never a memory_query hit;
- runs the agent's `{"t":"agent_nudge", dx, dy, dyaw, id}` (<= 0.4 m at 0.2 m/s, then <= 90 deg) like a turn ->
  `{"t":"agent_nudge_result", id, ok, reason, moved:[fwd, left], turned, brake}`;
- answers the agent's `{"t":"clearance", req}` with `{"t":"clearance_result", req, ...}` (go2hub/clearance.py:
  distances from the brake's obstacle memory, read-only);
- pushes the agent live person cues from the dog-mounted cameras while its task is armed (`agent_cue`,
  go2hub/personcues.py); a Watch `agent_task` with `update: true` is only ever live news for Watch's own running job
  (no job: failed "no running Watch job for this update", never a new task);
- drops every other message from the agent (no move, action, take_control, settings, clear_estop). Memory messages
  (`memory_query`, `tag_place`, ...) fall through to the memory handlers.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import math
import os
import time
import zlib
from pathlib import Path

log = logging.getLogger("go2hub.agent")

AGENT_TURN_WZ = float(os.environ.get("GO2HUB_AGENT_TURN_WZ", "0.6"))  # rad/s; above the turn deadband (GO2DIMOS_MIN_WZ 0.5)
AGENT_TURN_MAX = math.radians(120)  # one turn step at most
AGENT_TURN_TOL = math.radians(5)
TILT_SETTLE_S = 1.5  # BalanceStand -> first Euler (measured recipe, 12-18)
TILT_RESEND_S = 0.5  # Euler holds ~1 s on the Go2 (measured 12-18), so it is resent while tilted
AGENT_ACTIONS = ("stand", "rise_sit", "lie_down", "sit_down", "euler")  # the agent's pose / tilt tools, nothing else
DRAIN_S = 90.0  # POST /agent/drain: refuse new agent tasks this long (a restart is coming)
AGENT_TILT_MAX = math.radians(20)
NUDGE_MAX_M = 1.0  # agent_nudge: moves without a DimOS goal. 0.4 until 12-18: a person slides 0.2-1 m to a wall in one go; the brake stops it
NUDGE_MAX_YAW = math.radians(90)
NUDGE_V = 0.2  # m/s forward/back
NUDGE_VY = float(os.environ.get("GO2HUB_NUDGE_VY", "0.3"))  # m/s sideways: the Go2 strafe has a deadband / slow start
NUDGE_STALL_S = 1.5  # no progress this long after it started moving (the brake stopped it) = done, not ok
def _brake_stopped(hub) -> bool:
    bk = getattr(hub, "brake", None)
    bi = getattr(bk, "info", None) if bk is not None else None
    return bool(bi is not None and bi.stopped)


NUDGE_YAW_K = 1.5  # rad/s per rad: hold the starting heading while a nudge translates (12-17: straight 0.35 m nudges
NUDGE_WZ_MAX = 0.3  # along a wall came out turned 2-5 deg each, toward the wall). UNVERIFIED on the dog: small yaw
# rates may fall under its turn deadband, in which case this does nothing.
NUDGE_START_S = 4.0  # 12-17: a strafe needs a held command before the dog moves (operator: "had to hold it down"); the
# old 1.5 s stall check gave up before it started and blamed the brake (brake was not active)
PASS = ("hello", "ping", "memory_query", "tag_place", "untag_place")  # handled by the normal / memory handlers
# Role "watch" (an external task source such as a Watch camera, github.com/isaiahbjork/watch; PROTOCOL.md "External cameras"): paired
# like a pilot, but it can only start agent tasks and cancel its OWN task. Everything else it sends is dropped: no
# move, goal, action, control, stop/estop, settings, map or memory writes.
WATCH_ALLOWED = ("hello", "ping", "agent_task", "agent_cancel", "agent_chats", "agent_chat_get")


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class AgentHook:
    def __init__(self, hub):
        self.hub = hub
        self.cid: str | None = None
        self.status: dict | None = None  # latest agent_status body
        self.turn: asyncio.Task | None = None
        self.proc = None  # go2hub.agentproc.AgentProc, set by __main__
        # Armed = a pilot's agent_task is live. Disarmed by any cancel (pilot Cancel, stick, Stop, Kill, fall, another
        # client's cancel_goal) and by the agent's done/failed/cancelled event. Agent goals and turns are refused while
        # disarmed, so nothing the agent sends after a cancel (in flight, or a hung process) can move the dog.
        self.armed = False
        self.goal_id: int | None = None  # the hub goal id of the agent's latest goal
        self.tight_by_agent = False  # the agent turned Tight mode on in this task: off again at the task end
        self.task_id = None  # id of the armed task
        self.task_src = None  # cid that started the armed task (role watch may cancel only its own)
        self.task_chat: str | None = None  # its chat: a pilot's agent_task in THIS chat while armed = a follow-up
        # ids of follow-up messages forwarded while armed: if the task ends before Claude reads one, the agent starts
        # it as the next task in the chat (agent_status working with that id) and the hook re-arms for it. Any cancel
        # clears this (a message never outlives a Cancel / stick / Stop / Kill / fall).
        self.followups: set = set()
        self.armed_at = 0.0
        self.posed: str | None = None  # the agent's held body pose ("lie_down", "sit_down", "euler"), None = standing
        self.drain_until = 0.0  # monotonic: new agent tasks are refused until then (a hub restart is coming)

    # state -----------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        if self.cid is None or self.status is None:
            st = {"status": "off"}
            if self.proc is not None and self.proc.mode != "off":
                st["proc"] = self.proc.state  # starting / restarting / failed while it is not connected
            return st
        return self.status

    def working(self) -> bool:
        return bool(self.cid and self.status and self.status.get("status") == "working")

    def draining(self) -> bool:
        return time.monotonic() < self.drain_until

    def drain(self, seconds: float = DRAIN_S) -> dict:
        """A restart is coming (deploy): refuse new agent tasks for `seconds` (0 = stop refusing) and say, in the same
        event-loop step, whether a task is live. A deploy script once saw the agent idle, then killed the hub
        60 ms after the user's next task arrived ("the agent disconnected"). Check + refuse in one step closes that gap:
        restart only when this returns busy false."""
        self.drain_until = time.monotonic() + max(0.0, min(float(seconds), 600.0)) if seconds > 0 else 0.0
        busy = bool(self.armed or self.working() or self.turn is not None and not self.turn.done())
        ctl = self.hub.safety.controller
        log.info("agent drain %.0f s (busy %s, controller %s)", seconds, busy, self.hub._name(ctl) if ctl else None)
        return {"draining": self.draining(), "busy": busy, "controller": self.hub._name(ctl) if ctl else None,
                "drain_s": round(max(0.0, self.drain_until - time.monotonic()), 1)}

    # messages -------------------------------------------------------------------------------------------
    def on_hello(self, cid: str, role: str) -> None:
        if role == "agent":
            self.cid, self.status = cid, {"status": "idle"}
            log.info("agent connected")
        elif cid == self.cid:
            self.gone(cid)

    def gone(self, cid: str) -> None:
        if cid != self.cid:
            return
        self._stop_turn("agent gone")
        self._disarm("agent gone", None)
        self.cid, self.status = None, None
        log.info("agent gone")
        self.hub._broadcast({"t": "agent_event", "id": None, "kind": "failed", "text": "agent disconnected",
                             "ts": time.time()})

    def cancel(self, cid, reason: str) -> None:
        """End the agent's task (pilot takeover, Stop, Kill, fall, an explicit agent_cancel): stop a hub turn, drop
        the agent's active goal, refuse anything the agent sends until the next agent_task, tell the agent."""
        self._stop_turn(reason, level=reason not in ("stop", "estop", "fall"))  # Stop/Kill/fall: no motion at all
        was = self.armed or self.working()
        self._disarm(reason, cid)
        if self.cid and was:
            log.info("agent task cancelled (%s, by %s)", reason, self.hub._name(cid))
            self.hub._push(self.cid, {"t": "agent_cancel", "reason": reason, "from": self.hub._name(cid)})

    def _disarm(self, reason: str, cid, keep_followups: bool = False) -> None:
        """No agent task any more; if the agent's goal is the active one and DimOS drives it, cancel it here (the
        agent also sends cancel_goal, but a hung agent must not leave DimOS driving)."""
        self.armed = False
        if not keep_followups:
            self.followups.clear()
        hub = self.hub
        if getattr(self, "tight_by_agent", False):
            self.tight_by_agent = False
            if hub.tight:
                self._apply_tight(False, f"agent task end ({reason})")
        if self.goal_id is not None and self.goal_id == hub.goal_id and hub.safety.controller == hub.planner \
                and hub.planner is not None:
            hub._relay_cancel(cid, f"agent {reason}")
        self.goal_id = None

    def _agent_tight(self, cid, m) -> None:
        """`{"t":"agent_tight", on, id}` (go2harness 12-12: the dog stopped at a 0.40 m gap until the user switched Tight
        mode on by hand). Same effect as a pilot's Tight switch (hub brake 3 cm side / 0.15 m front, DimOS plans for a
        0.36 m body, the dog's own avoidance off) but only during an armed agent task and never while a pilot holds
        control. The hub turns it off again when the task ends if the agent turned it on.
        -> agent_tight_result {id, ok, reason, tight}"""
        hub, s = self.hub, self.hub.safety
        rid, on = m.get("id"), bool(m.get("on"))

        def res(ok, reason=None):
            hub._push(cid, {"t": "agent_tight_result", "id": rid, "ok": ok, "reason": reason, "tight": hub.tight})
        why = self._refuse()
        if why is None and s.controller not in (None, cid, hub.planner):
            why = f"{s.controller_name()} holds control"
        if why:
            return res(False, why)
        if on != hub.tight:
            self._apply_tight(on, "agent")
            self.tight_by_agent = on
        res(True)

    def _apply_tight(self, on: bool, by: str) -> None:
        hub = self.hub
        from . import brake as _brake
        hub.tight = on
        _brake.set_tight(on)
        if hub.safety.link:
            hub.safety.send("AvoidSwitch", {"enable": not on})  # as a pilot's Tight switch: the dog's avoidance off
        log.info("tight mode %s by %s", "on" if on else "off", by)

    def _refuse(self) -> str | None:
        s = self.hub.safety
        if not self.armed:
            return "no agent task (ended or cancelled)"
        if s.estop or s.stopped or s.fallen:
            return "stop/kill/fall latched"
        return None

    def handle(self, cid: str, t, m: dict) -> bool:
        """True = handled here. Called first in Hub.handle for every message."""
        hub, s = self.hub, self.hub.safety
        if cid == self.cid:
            if t in PASS:
                return False
            if t == "agent_event":
                m["ts"] = time.time()
                if m.get("kind") in ("done", "failed", "cancelled") and m.get("id") == self.task_id:
                    self._disarm(m.get("kind"), cid, keep_followups=m.get("kind") != "cancelled")
                hub._broadcast(m)
                rep = getattr(hub, "reports", None)
                if rep is not None:
                    rep.on_agent_event(m)
            elif t == "agent_status":
                self.status = {k: m.get(k) for k in ("status", "model", "effort", "task", "step", "calls", "viewpoints",
                                                     "id", "reason", "chat", "queued", "cost_usd", "elapsed_s",
                                                     "cap")}
                if m.get("status") == "working" and m.get("id") in self.followups:
                    # a follow-up the task did not get to: the agent runs it as the next task in the same chat
                    self.followups.discard(m.get("id"))
                    self.armed, self.task_id, self.armed_at = True, m.get("id"), time.monotonic()
                    log.info("agent follow-up %s runs as a new task", m.get("id"))
                elif self.armed and m.get("status") != "working" and time.monotonic() - self.armed_at > 3.0:
                    self._disarm("agent idle", cid, keep_followups=True)  # a task that ended without its event never stays armed
            elif t == "goal":
                x, y = m.get("x"), m.get("y")
                from .server import _finite
                why = self._refuse() or ("stand up first (pose stand): the body is " + self.posed if self.posed else None)
                if why:
                    log.info("agent goal refused: %s", why)
                    ok, reason, gid = False, why, None
                else:
                    ok, reason, gid = hub._submit_goal(cid, _finite(x), _finite(y))
                    if ok:
                        self.goal_id = gid
                hub._push(cid, {"t": "goal_result", "ok": ok, "x": x, "y": y, "id": gid, "reason": reason,
                                "req": m.get("req")})
            elif t == "cancel_goal":
                hub._relay_cancel(cid, "agent")
            elif t == "agent_turn":
                self._start_turn(cid, m)
            elif t == "agent_nudge":
                self._start_nudge(cid, m)
            elif t == "agent_frame":
                self._store_frame(cid, m)
            elif t == "agent_action":
                self._agent_action(cid, m)
            elif t == "agent_tight":
                self._agent_tight(cid, m)
            elif t == "clearance":
                hub._push(cid, {"t": "clearance_result", "req": m.get("req"), **self.clearance()})
            elif t == "local_grid":
                hub._push(cid, {"t": "local_grid_result", "req": m.get("req"), **self.local_grid()})
            return True  # everything else from the agent is dropped
        role = s.role_of(cid)
        if role == "watch" and t not in WATCH_ALLOWED:
            return True  # dropped
        if t in ("agent_chats", "agent_chat_get"):
            self._chats_reply(cid, t, m)
            return True
        if t == "agent_task":
            from go2agent.chats import safe_id
            chat = safe_id(m.get("chat")) or safe_id(f"task-{m.get('id')}")
            text = str(m.get("text") or "").strip()[:2000]
            if role not in ("pilot", "watch"):
                hub._push(cid, {"t": "agent_event", "id": m.get("id"), "kind": "failed", "chat": chat, "ts": time.time(),
                                "text": "pair this phone as pilot first" if s.code_required else "pilots only"})
            elif role == "watch" and (getattr(hub, "bench", None) or {}).get("watch") == "off":
                # heelbench run with Watch off: the dog works alone (go2hub/bench.py)
                hub._push(cid, {"t": "agent_event", "id": m.get("id"), "kind": "failed", "chat": chat, "ts": time.time(),
                                "text": "benchmark run: Watch dispatch is off"})
            elif role == "watch" and self.armed and self.task_src == cid and self.cid:
                # Watch's own job is running and a camera saw them again (they moved to another camera): live news
                # for that task, never a second task
                log.info("watch update %s for task %s: %s", m.get("id"), self.task_id, text[:120])
                hub._push(self.cid, {"t": "agent_task", "text": text, "id": m.get("id"), "chat": chat,
                                     "from": hub._name(cid), "role": role, "watch_update": True})
            elif role == "watch" and m.get("update"):
                # live news for a Watch job that is no longer running (go2live): never a new task
                hub._push(cid, {"t": "agent_event", "id": m.get("id"), "kind": "failed", "chat": chat, "ts": time.time(),
                                "text": "no running Watch job for this update"})
            elif role == "watch" and self.armed:
                # a camera never queues into or interrupts a person's running task
                hub._push(cid, {"t": "agent_event", "id": m.get("id"), "kind": "failed", "chat": chat, "ts": time.time(),
                                "text": "busy with another task"})
            elif not self.cid:
                hub._push(cid, {"t": "agent_event", "id": m.get("id"), "kind": "failed", "chat": chat, "ts": time.time(),
                                "text": "agent is off (start the hub with --agent on)"})
            elif not text:
                hub._push(cid, {"t": "agent_event", "id": m.get("id"), "kind": "failed", "chat": chat, "ts": time.time(),
                                "text": "empty task"})
            elif self.draining() and not (self.armed and chat == self.task_chat):
                log.info("agent_task %s refused: hub restarting", m.get("id"))
                hub._push(cid, {"t": "agent_event", "id": m.get("id"), "kind": "failed", "chat": chat, "ts": time.time(),
                                "text": "the hub is restarting for an update: send it again in a minute"})
            elif self.armed and chat == self.task_chat:
                # same chat while working: a follow-up message, delivered to Claude at the next tool boundary (the
                # agent echoes it as agent_event kind "user", queued true)
                log.info("agent follow-up %s from %s: %s", m.get("id"), hub._name(cid), text[:120])
                self.followups.add(m.get("id"))
                hub._push(self.cid, {"t": "agent_task", "text": text, "id": m.get("id"), "chat": chat,
                                     "from": hub._name(cid), "role": role, "followup": True})
            elif self.armed:
                hub._push(cid, {"t": "agent_event", "id": m.get("id"), "kind": "failed", "chat": chat, "ts": time.time(),
                                "text": "busy with another task in another chat: cancel it first"})
            else:
                log.info("agent_task %s from %s: %s", m.get("id"), hub._name(cid), text[:120])
                self.armed, self.task_id, self.armed_at = True, m.get("id"), time.monotonic()
                self.task_chat = chat
                self.task_src = cid
                cues = getattr(hub, "cues", None)
                if cues is not None:
                    cues.task_started()  # scan the recent dog / rider frames for people (go2hub/personcues.py)
                fwd = {"t": "agent_task", "text": text, "id": m.get("id"), "chat": chat, "from": hub._name(cid),
                       "role": role}  # role "watch" = a camera asked
                if role == "pilot":  # heelbench 12-17: the run picks the model and effort (Fable vs Opus)
                    fwd.update({k: m[k] for k in ("model", "effort", "profile") if isinstance(m.get(k), str)})
                hub._push(self.cid, fwd)
            return True
        if t == "agent_cancel":
            if role == "watch" and not (self.armed and self.task_src == cid):
                hub._push(cid, {"t": "agent_event", "id": m.get("id"), "kind": "failed", "ts": time.time(),
                                "text": "a camera can only cancel its own task"})
                return True
            self._stop_turn("cancel")
            self._disarm("cancel", cid)
            if self.cid:
                hub._push(self.cid, {"t": "agent_cancel", "reason": "cancel", "from": hub._name(cid)})
            return True
        # side effects of other clients' messages; the message continues to the normal handlers
        if t in ("stop", "estop"):
            self.cancel(cid, t)
        elif t in ("move", "take_control") and role == "pilot":
            if s.controller == self.cid and self.cid is not None:  # R1: a stick touch takes the hub turn back
                self._stop_turn("pilot")
                s.take_control(cid)
            if self.working() or self.armed:
                self.cancel(cid, "pilot")
        elif t == "cancel_goal" and (self.working() or self.armed):
            self.cancel(cid, "cancel_goal")
        return False

    def _chats_reply(self, cid, t, m) -> None:
        """Chat history for the app, read from the agent's chat store on disk (works with the agent off)."""
        hub = self.hub
        from go2agent import chats as cs
        from .memory import MEM_DIR
        root = Path(os.environ.get("GO2AGENT_CHATS") or Path(MEM_DIR) / "chats")

        async def go():
            if t == "agent_chats":
                rows = await asyncio.to_thread(cs.list_chats, root)
                hub._push(cid, {"t": "agent_chats", "chats": rows})
            else:
                ev = await asyncio.to_thread(cs.chat_events, root, m.get("chat"))
                hub._push(cid, {"t": "agent_chat", "chat": m.get("chat"), "events": ev})
        task = asyncio.get_running_loop().create_task(go())
        hub._bg_tasks.add(task)
        task.add_done_callback(hub._bg_tasks.discard)

    def _store_frame(self, cid, m) -> None:
        """The agent's seen/found photo into the camera memory (go2mem `Memory.add_frame`), so events can carry a
        frame id the app loads from /memory/frame/<id>.jpg. -> agent_frame_result {req, frame} (frame null: no memory)."""
        hub = self.hub

        async def go():
            fid = None
            mem = getattr(hub, "memory", None)
            try:
                import base64
                jpeg = base64.b64decode(m.get("jpeg") or "")
                pose = None
                if all(isinstance(m.get(k), (int, float)) for k in ("x", "y", "yaw")):
                    pose = {"x": float(m["x"]), "y": float(m["y"]), "yaw": float(m["yaw"])}
                kind = m.get("kind") if m.get("kind") in ("map", "zoom") else "camera"
                if mem is not None and jpeg:
                    fid = await mem.add_frame(jpeg, pose, source="agent", kind=kind)
            except Exception:
                log.warning("agent frame not stored", exc_info=True)
            hub._push(cid, {"t": "agent_frame_result", "req": m.get("req"), "frame": fid})
        task = asyncio.get_running_loop().create_task(go())
        hub._bg_tasks.add(task)
        task.add_done_callback(hub._bg_tasks.discard)

    def local_grid(self) -> dict:
        """The brake's obstacle memory around the dog for the agent's wall-object finder (go2agent/wallobj.py): the
        8 m window, 5 cm cells, 0 unknown / 1 free / 2 occupied, rows = x. Drift-free: built from the last 60 s
        of LiDAR frames only, unlike the session map."""
        hub = self.hub
        br = getattr(hub, "brake", None)
        g = getattr(br, "grid", None)
        if g is None or g.ox is None:
            return {"ok": False, "reason": "no obstacle memory yet (no LiDAR frames)"}
        hub._brake_update()
        pose, fresh = hub.current_pose()
        st = g.state(time.monotonic())
        return {"ok": True, "res": g.res, "n": g.n, "ox": g.ox, "oy": g.oy, "fresh": bool(fresh),
                "pose": {"x": pose["x"], "y": pose["y"], "yaw": pose["yaw"]},
                "b64": base64.b64encode(zlib.compress(st.tobytes(), 1)).decode()}

    def clearance(self) -> dict:
        """Read-only distances from the brake's obstacle memory (go2hub/clearance.py) for the agent's clearance tool."""
        hub = self.hub
        if hub.brake is None:
            return {"ok": False, "reason": "brake off: no obstacle memory"}
        from . import clearance
        hub._brake_update()
        pose, fresh = hub.current_pose()
        return clearance.compute(hub.brake.grid, pose, tight=bool(getattr(hub, "tight", False)),
                                 fresh=bool(hub.brake.fresh))

    # look_around turns ----------------------------------------------------------------------------------
    def turn_check(self, cid) -> str | None:
        hub, s = self.hub, self.hub.safety
        if not hub.planner_can_drive():
            return "plan only mode (or no DimOS in drive): the dog does not move"
        if not hub.link_ok():
            return "no dog link"
        if s.estop or s.stopped or s.fallen:
            return "stop/kill/fall latched"
        if s.controller not in (None, cid):
            return f"{s.controller_name()} holds control"
        if self.turn is not None and not self.turn.done():
            return "a turn is running"
        return None

    def _start_turn(self, cid, m) -> None:
        rid = m.get("id")
        try:
            dyaw = float(m.get("dyaw"))
            if not math.isfinite(dyaw):
                raise ValueError
        except (TypeError, ValueError):
            self.hub._push(cid, {"t": "agent_turn_result", "id": rid, "ok": False, "reason": "bad dyaw"})
            return
        dyaw = max(-AGENT_TURN_MAX, min(AGENT_TURN_MAX, dyaw))
        why = self._refuse() or self.turn_check(cid)
        if why or not self.hub.safety.grant_agent(cid, "look_around"):
            self.hub._push(cid, {"t": "agent_turn_result", "id": rid, "ok": False, "reason": why or "no control"})
            return
        self.turn = asyncio.create_task(self._turn(cid, rid, dyaw))

    def _start_nudge(self, cid, m) -> None:
        """`{"t":"agent_nudge", dx, dy, dyaw, id}`: body-frame move (dx forward, dy left, <= 0.4 m, 0.2 m/s) then turn
        (<= 90 deg), as hub moves under the normal lease / caps / brake (reverse keeps its rear check). Same checks
        and abort paths as a look_around turn (it runs as self.turn). -> agent_nudge_result {id, ok, reason, moved,
        turned, brake}."""
        rid = m.get("id")
        try:
            dx, dy, dyaw = (float(m.get(k) or 0.0) for k in ("dx", "dy", "dyaw"))
            if not all(math.isfinite(v) for v in (dx, dy, dyaw)):
                raise ValueError
        except (TypeError, ValueError):
            self.hub._push(cid, {"t": "agent_nudge_result", "id": rid, "ok": False, "reason": "bad dx/dy/dyaw"})
            return
        d = math.hypot(dx, dy)
        if d > NUDGE_MAX_M:
            dx, dy = dx * NUDGE_MAX_M / d, dy * NUDGE_MAX_M / d
        dyaw = max(-NUDGE_MAX_YAW, min(NUDGE_MAX_YAW, dyaw))
        if math.hypot(dx, dy) < 0.02 and abs(dyaw) < math.radians(2):
            self.hub._push(cid, {"t": "agent_nudge_result", "id": rid, "ok": False, "reason": "nothing to do"})
            return
        why = self._refuse() or (("stand up first (pose stand): the body is " + self.posed) if self.posed else None) \
            or self.turn_check(cid)
        if why or not self.hub.safety.grant_agent(cid, "nudge"):
            self.hub._push(cid, {"t": "agent_nudge_result", "id": rid, "ok": False, "reason": why or "no control"})
            return
        self.turn = asyncio.create_task(self._nudge(cid, rid, dx, dy, dyaw))

    async def _nudge(self, cid, rid, dx, dy, dyaw) -> None:
        hub, s = self.hub, self.hub.safety
        p0, _ = hub.current_pose()
        ok, reason, moved, turned = True, None, 0.0, 0.0
        log.info("agent nudge dx %.2f dy %.2f dyaw %.0f deg", dx, dy, math.degrees(dyaw))
        try:
            d = math.hypot(dx, dy)
            if d >= 0.02:
                ux, uy = dx / d, dy / d
                c, sn = math.cos(p0["yaw"]), math.sin(p0["yaw"])
                v = NUDGE_V if abs(ux) >= abs(uy) else NUDGE_VY
                t_start = time.monotonic()
                deadline = t_start + d / v * 2.5 + NUDGE_START_S
                best, best_t = 0.0, t_start
                while True:
                    if s.controller != cid:
                        ok, reason = False, "control taken"
                        break
                    p, _ = hub.current_pose()
                    ex, ey = p["x"] - p0["x"], p["y"] - p0["y"]
                    moved = (c * ex + sn * ey) * ux + (-sn * ex + c * ey) * uy  # progress along the asked direction
                    if moved >= d - 0.02:
                        break
                    now = time.monotonic()
                    if moved > best + 0.01:
                        best, best_t = moved, now
                    elif best < 0.02 and now - t_start < NUDGE_START_S and not _brake_stopped(hub):
                        pass  # not moving yet and nothing blocking: keep commanding (start-up)
                    elif now - best_t > NUDGE_STALL_S:
                        bk = getattr(hub, "brake", None)
                        bi = getattr(bk, "info", None) if bk is not None else None
                        braking = bool(bi.stopped or bi.active) if bi is not None else True
                        ok, reason = False, ("stopped short: the brake (obstacle in the way)" if braking or best >= 0.02
                                             else "did not start moving")
                        break
                    if now > deadline:
                        ok, reason = False, "timeout"
                        break
                    hold = max(-NUDGE_WZ_MAX, min(NUDGE_WZ_MAX, NUDGE_YAW_K * _wrap(p0["yaw"] - p["yaw"])))
                    if not s.move(cid, ux * v, uy * v, hold):
                        ok, reason = False, "move refused"
                        break
                    await asyncio.sleep(0.05)
                s.move(cid, 0.0, 0.0, 0.0)
            if ok and abs(dyaw) >= math.radians(2):
                p1, _ = hub.current_pose()
                target = _wrap(p1["yaw"] + dyaw)
                wz = math.copysign(AGENT_TURN_WZ, dyaw)
                deadline = time.monotonic() + abs(dyaw) / AGENT_TURN_WZ * 2.5 + 2.0
                ok, reason = False, "timeout"
                while time.monotonic() < deadline:
                    if s.controller != cid:
                        reason = "control taken"
                        break
                    p, _ = hub.current_pose()
                    err = _wrap(target - p["yaw"])
                    if abs(err) < AGENT_TURN_TOL or (err * dyaw < 0 and abs(err) < math.pi / 2):
                        ok, reason = True, None
                        break
                    if not s.move(cid, 0.0, 0.0, wz):
                        reason = "move refused"
                        break
                    await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            ok, reason = False, "cancelled"
        finally:
            s.release_agent("nudge done" if ok else f"nudge {reason}")
            p, _ = hub.current_pose()
            ex, ey = p["x"] - p0["x"], p["y"] - p0["y"]
            c, sn = math.cos(p0["yaw"]), math.sin(p0["yaw"])
            brake = hub.brake.info.as_dict() if getattr(hub, "brake", None) is not None else None
            hub._push(cid, {"t": "agent_nudge_result", "id": rid, "ok": ok, "reason": reason,
                            "moved": [round(c * ex + sn * ey, 3), round(-sn * ex + c * ey, 3)],
                            "turned": round(_wrap(p["yaw"] - p0["yaw"]), 4), "brake": brake})

    def _stop_turn(self, why: str, level: bool = True) -> None:
        if self.turn is not None and not self.turn.done():
            self.turn.cancel()
        s = self.hub.safety
        if level and self.posed == "euler" and not (s.estop or s.stopped or s.fallen) and s.controller == self.cid \
                and self.cid is not None:
            # level the body before handing back (never a stand-up or any motion after Stop / Kill / fall)
            self.hub.actions.handle(self.cid, {"name": "euler", "params": {"roll": 0.0, "pitch": 0.0, "yaw": 0.0}},
                                    agent=True)
        self.posed = None
        s.release_agent(why)

    def _agent_action(self, cid, m) -> None:
        """The agent's pose / tilt: stand, lie_down, sit_down, euler (pitch only, +-20 deg). Same checks as a turn
        (armed task, Drive mode, link, no latch, free control); the agent then HOLDS control (nobody else drives
        while the body is down or tilted) until it stands, a turn/goal of its own, or any cancel (Stop ends it).
        -> agent_action_result {id, ok, reason}; the action itself is published as action_result like any action."""
        rid, name = m.get("id"), m.get("name")
        hub, s = self.hub, self.hub.safety

        def res(ok, reason=None):
            hub._push(cid, {"t": "agent_action_result", "id": rid, "ok": ok, "reason": reason, "name": name})
        if name not in AGENT_ACTIONS:
            return res(False, "not an agent action")
        params = None
        if name == "euler":
            try:
                pitch = float((m.get("params") or {}).get("pitch", 0.0))
            except (TypeError, ValueError):
                return res(False, "bad pitch")
            if not math.isfinite(pitch):
                return res(False, "bad pitch")
            params = {"roll": 0.0, "pitch": max(-AGENT_TILT_MAX, min(AGENT_TILT_MAX, pitch)), "yaw": 0.0}
        if name == "stand" and self.posed == "sit_down":
            name = "rise_sit"  # Sit 1009 is left with RiseSit 1010, not StandUp (Unitree sport API)
        why = self._refuse() or self.turn_check(cid)
        if why or not s.grant_agent(cid, f"pose {name}"):
            return res(False, why or "no control")
        tilt = name == "euler" and abs(params["pitch"]) >= 1e-3
        if tilt and self.posed != "euler":
            # 12-18 on the dog: after walking an Euler is answered OK and ignored (pitch 2.2 -> 2.2 deg). The recipe
            # that held 14.5 deg: BalanceStand, 1.5 s, then the Euler resent every 0.5 s. BalanceStand and the Euler
            # in the same instant (first version, 09:15 run) did not pitch at all in 20 s of resends: the dog
            # needs the pause. So: BalanceStand now, the Euler stream starts TILT_SETTLE_S later.
            hub.actions.handle(cid, {"name": "balance", "params": None, "id": f"{rid}-balance"}, agent=True)
            last = hub.actions.last.get("balance")
            if last is None or last.status not in ("sent", "running", "done"):
                s.release_agent("pose euler refused")
                return res(False, getattr(last, "reason", None) or "balance stand refused")
            self.posed = "euler"
            self._tilt_hold(cid, dict(params), first_s=TILT_SETTLE_S)
            return res(True)
        hub.actions.handle(cid, {"name": name, "params": params, "id": rid}, agent=True)
        last = hub.actions.last.get(name)
        ok = last is not None and last.status in ("sent", "running", "done")
        if not ok:
            s.release_agent(f"pose {name} refused")
            return res(False, getattr(last, "reason", None) or "refused")
        if name in ("stand", "rise_sit") or (name == "euler" and abs(params["pitch"]) < 1e-3):
            self.posed = None

            async def later():  # let StandUp / RiseSit / the level Euler finish before StopMove / ApiControl off
                await asyncio.sleep(1.5)
                # 12-17 heelbench: after Euler back to 0 the dog ignored every Move (goals "driving" with the dog
                # still, nudges timing out) until the run ended. BalanceStand unlocks walking again (Unitree:
                # needed after StandUp / pose changes before walking).
                if s.controller == cid and self.posed is None:
                    hub.actions.handle(cid, {"name": "balance", "params": None, "id": f"{rid}-balance"}, agent=True)
                await asyncio.sleep(1.5)
                if s.controller == cid and self.posed is None and (self.turn is None or self.turn.done()):
                    s.release_agent(f"pose {name} done")
            tk = asyncio.get_running_loop().create_task(later())
            hub._bg_tasks.add(tk)
            tk.add_done_callback(hub._bg_tasks.discard)
        else:
            self.posed = name
            if tilt:
                self._tilt_hold(cid, dict(params))
        res(True)

    def _tilt_hold(self, cid, params: dict, first_s: float | None = None) -> None:
        """Resend the agent's Euler every TILT_RESEND_S while it stays tilted and holds control (see above).
        first_s: wait this long before the first one (after BalanceStand)."""
        old = getattr(self, "_tilt_task", None)
        if old is not None and not old.done():
            old.cancel()
        hub, s = self.hub, self.hub.safety

        async def hold():
            wait = TILT_RESEND_S if first_s is None else first_s
            while True:
                await asyncio.sleep(wait)
                wait = TILT_RESEND_S
                if self.posed != "euler" or s.controller != cid or s.estop or s.stopped or s.fallen:
                    return
                hub.actions.handle(cid, {"name": "euler", "params": params, "id": "tilt-hold"}, agent=True)
        tk = asyncio.get_running_loop().create_task(hold())
        self._tilt_task = tk
        hub._bg_tasks.add(tk)
        tk.add_done_callback(hub._bg_tasks.discard)

    async def _turn(self, cid, rid, dyaw) -> None:
        hub, s = self.hub, self.hub.safety
        pose, _ = hub.current_pose()
        start = pose["yaw"]
        target = _wrap(start + dyaw)
        wz = math.copysign(AGENT_TURN_WZ, dyaw)
        deadline = time.monotonic() + abs(dyaw) / AGENT_TURN_WZ * 2.5 + 2.0
        ok, reason = False, "timeout"
        log.info("agent turn %.0f deg", math.degrees(dyaw))
        try:
            while time.monotonic() < deadline:
                if s.controller != cid:
                    reason = "control taken"
                    break
                pose, _ = hub.current_pose()
                err = _wrap(target - pose["yaw"])
                if abs(err) < AGENT_TURN_TOL or (err * dyaw < 0 and abs(err) < math.pi / 2):  # reached or overshot
                    ok, reason = True, None
                    break
                if not s.move(cid, 0.0, 0.0, wz):
                    reason = "move refused"
                    break
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            reason = "cancelled"
        finally:
            s.release_agent("turn done" if ok else f"turn {reason}")
            pose, _ = hub.current_pose()
            hub._push(cid, {"t": "agent_turn_result", "id": rid, "ok": ok, "reason": reason,
                            "yaw": round(pose["yaw"], 4), "turned": round(_wrap(pose["yaw"] - start), 4)})
