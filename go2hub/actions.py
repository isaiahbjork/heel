"""Sport-command catalog, allow-list and routing for `{"t":"action"}`.

Contract: docs/PROTOCOL.md, "Actions catalog". Every Go2 sport command in
unitree_webrtc_connect 2.4.1 `SPORT_CMD` (49) and `SPORT_CMD_MCF` (43) is
either a catalog entry here or listed in INTERNAL / QUERIES with the reason.

Sources for ids and parameters (2026-12-10):
- ids: unitree_webrtc_connect 2.4.1 constants.py SPORT_CMD / SPORT_CMD_MCF;
  unitree_sdk2_python unitree_sdk2py/go2/sport/sport_api.py (= the MCF table,
  2050 is WALKUPRIGHT there, BackStand in the library).
- params: unitree_sdk2_python go2/sport/sport_client.py ({"data": x} for
  SpeedLevel, Pose, SwitchJoystick, FreeBound/FreeJump/FreeAvoid/WalkUpright/
  CrossStep/HandStand/ClassicWalk/AutoRecoverySet; {"x","y","z"} for Euler;
  {} for the tricks); the library's examples/go2/data_channel/sportmode_mcf
  sends {"data": True} for FrontFlip / LeftFlip / BackFlip / Pose, which we
  follow for the flips; sportmode example: StandOut {"data": True|False} =
  handstand mode on/off.
- BodyHeight / FootRaiseHeight / SwitchGait ranges: Unitree Go2 sport docs v1
  (relative body height -0.18..0.03 m, foot raise -0.06..0.03 m, gait 0-4).
  UNVERIFIED on this firmware (normal table only).
- Reply codes: unitree_sdk2py/rpc/internal.py (3203 = API not implemented
  on the dog, 3204 = bad parameter, 3205 = refused, ...).

Which table this firmware wants is UNVERIFIED. The hub asks the dog
(motion_switcher CheckMode 1001, read-only) when the link comes up; mode
"mcf" -> MCF ids, "normal"/"ai"/other names -> normal ids; no answer ->
GO2HUB_ACTION_TABLE (default mcf: the library says firmware >= 1.1.7 uses
MCF ids, and Unitree's own SDK2 only knows those). A command missing from the
active table goes out with the other table's id (no id is shared with a
different meaning, checked in tests); the dog's reply code (3203) then marks it
unsupported so the apps grey it out.

Everything that hits the dog still goes through the link (`--allow-motion`
off = nothing sent, status "blocked").
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import ACTIONS as LEGACY_ACTIONS

log = logging.getLogger("go2hub.actions")

SPORT_TOPIC = "rt/api/sport/request"
SWITCHER_TOPIC = "rt/api/motion_switcher/request"
REPLY_TIMEOUT_S = 5.0
STORE = Path(os.environ.get("GO2HUB_ACTIONS_STORE", str(Path.home() / ".go2hub_actions.json")))

CATEGORIES = ("basic", "social", "dance", "pose", "gait", "setting", "acrobatic")
RISKS = ("safe", "caution", "danger")

# unitree_sdk2py/rpc/internal.py
CODES = {
    0: "ok", 3001: "unknown error", 3102: "send failed", 3103: "api not registered", 3104: "timeout",
    3105: "reply mismatch", 3106: "bad reply data", 3107: "lease invalid", 3201: "dog send failed",
    3202: "dog internal error", 3203: "not supported on this dog", 3204: "bad parameter",
    3205: "refused by the dog", 3206: "lease missing", 3207: "lease taken",
}
UNSUPPORTED = {3203}  # code that greys a command out
# Allowed while Stop is latched: how you reposition the dog safely (design decision 2026-12-10).
STOP_OK = {"stand", "rise_sit", "lie_down", "sit_down", "sit"}
TOGGLE_SUSPEND_MAX_S = 30.0  # a handstand left "on" stops suspending the fall check after this


@dataclass(frozen=True)
class Param:
    key: str
    kind: str  # "bool" | "enum" | "float"
    default: object
    min: float | None = None
    max: float | None = None
    options: tuple = ()  # enum: ((value, label), ...)
    label: str = ""

    def check(self, v):
        """Value or raise ValueError."""
        if self.kind == "bool":
            if isinstance(v, bool):
                return v
            raise ValueError(f"{self.key} must be true/false")
        if self.kind == "enum":
            vals = [o[0] for o in self.options]
            if v in vals and not isinstance(v, bool):
                return v
            raise ValueError(f"{self.key} must be one of {vals}")
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{self.key} must be a number")
        if not (self.min <= f <= self.max):
            raise ValueError(f"{self.key} must be in [{self.min}, {self.max}]")
        return round(f, 3)

    def as_dict(self):
        d = {"key": self.key, "kind": self.kind, "default": self.default, "label": self.label or self.key}
        if self.kind == "float":
            d.update(min=self.min, max=self.max)
        if self.kind == "enum":
            d["options"] = [{"value": v, "label": lab} for v, lab in self.options]
        return d


ON = (Param("on", "bool", True, label="On"),)


TRICK_GRACE_S = 10.0
NO_TRICK_GRACE = ("basic", "setting")


@dataclass(frozen=True)
class Cmd:
    name: str  # contract name
    label: str
    category: str
    risk: str
    normal: str | None  # SPORT_CMD key
    mcf: str | None  # SPORT_CMD_MCF key
    icon: str  # SF Symbol for the apps
    params: tuple = ()
    wire: str = "none"  # "none" -> no parameter; "data" -> {"data": <first param>}; "euler"; "flag" -> {"data": True}
    toggle: bool = False  # a mode with on/off (bool param "on"): the hub remembers the last state
    legacy: str | None = None  # route through Safety.action(<legacy name>) (stand/sit/recovery/balance)
    fall_grace_s: float = 0.0  # fall check suspended this long after the command (toggle on: until off + this)

    @property
    def grace_s(self) -> float:
        """Effective fall grace: every trick (anything not basic / setting) gets at least TRICK_GRACE_S; the Heart
        trick rears onto the hind legs (~100 deg true tilt) and was damped mid-trick on 2026-12-11 with 0 s grace."""
        if self.category in NO_TRICK_GRACE:
            return self.fall_grace_s
        return max(self.fall_grace_s, TRICK_GRACE_S)
    ui: bool = True
    note: str = ""

    def build(self, params: dict | None):
        """Client params -> wire parameter (None = no parameter). Raises ValueError."""
        params = params or {}
        if not isinstance(params, dict):
            raise ValueError("params must be an object")
        vals = {}
        for p in self.params:
            vals[p.key] = p.check(params[p.key]) if p.key in params else p.default
        unknown = set(params) - {p.key for p in self.params}
        if unknown:
            raise ValueError(f"unknown params {sorted(unknown)}")
        if self.wire == "none":
            return None, vals
        if self.wire == "flag":
            return {"data": True}, vals
        if self.wire == "data":
            return {"data": vals[self.params[0].key]}, vals
        if self.wire == "euler":
            return {"x": vals["roll"], "y": vals["pitch"], "z": vals["yaw"]}, vals
        raise AssertionError(self.wire)

    def as_dict(self):
        return {"name": self.name, "label": self.label, "category": self.category, "risk": self.risk,
                "icon": self.icon, "params": [p.as_dict() for p in self.params], "toggle": self.toggle,
                "ui": self.ui, "names": {"normal": self.normal, "mcf": self.mcf}, "note": self.note}


SPEED = (Param("level", "enum", 0, options=((-1, "Slow"), (0, "Normal"), (1, "Fast")), label="Speed"),)
HEIGHT = (Param("height", "float", 0.0, -0.18, 0.03, label="Body height (m, relative)"),)
FOOT = (Param("height", "float", 0.0, -0.06, 0.03, label="Foot raise (m, relative)"),)
GAIT = (Param("gait", "enum", 1, options=((0, "Idle"), (1, "Trot"), (2, "Run"), (3, "Stairs up"), (4, "Stairs down")),
              label="Gait"),)
EULER = (Param("roll", "float", 0.0, -0.75, 0.75, label="Roll (rad)"),
         Param("pitch", "float", 0.0, -0.75, 0.75, label="Pitch (rad)"),
         Param("yaw", "float", 0.0, -0.6, 0.6, label="Yaw (rad)"))

C = Cmd
CATALOG: tuple[Cmd, ...] = (
    # basic: the three pinned chips first (Stand, Lie down, Sit)
    C("stand", "Stand", "basic", "safe", "StandUp", "StandUp", "figure.stand", legacy="stand", fall_grace_s=6),
    C("lie_down", "Lie down", "basic", "safe", "StandDown", "StandDown", "arrow.down.to.line", legacy="sit",
      fall_grace_s=5, note="StandDown 1005; same command as the legacy action name `sit`"),
    C("sit_down", "Sit", "basic", "safe", "Sit", "Sit", "chair.fill", fall_grace_s=5, note="Sit 1009 (the dog sits on its haunches)"),
    C("balance", "Balance", "basic", "safe", "BalanceStand", "BalanceStand", "figure.stand.line.dotted.figure.stand",
      legacy="balance", note="unlocks the joints after Stand; needed before walking or tricks"),
    C("recovery", "Recover", "basic", "safe", "RecoveryStand", "RecoveryStand", "arrow.uturn.up", legacy="recovery",
      fall_grace_s=6),
    C("rise_sit", "Rise from sit", "basic", "safe", "RiseSit", "RiseSit", "arrow.up.to.line", fall_grace_s=4),
    # social
    C("hello", "Hello", "social", "safe", "Hello", "Hello", "hand.wave.fill", note="waves a front paw (Unitree app: shake hand)"),
    C("stretch", "Stretch", "social", "safe", "Stretch", "Stretch", "figure.flexibility", fall_grace_s=8),
    C("heart", "Heart", "social", "safe", "FingerHeart", "Heart", "heart.fill"),
    C("content", "Happy", "social", "safe", "Content", "Content", "face.smiling"),
    C("scrape", "Scrape", "social", "safe", "Scrape", "Scrape", "pawprint.fill", fall_grace_s=6),
    C("wallow", "Roll over", "social", "caution", "Wallow", None, "arrow.triangle.2.circlepath", fall_grace_s=12,
      note="rolls on its back; normal table only"),
    # dance
    C("dance1", "Dance 1", "dance", "safe", "Dance1", "Dance1", "music.note", fall_grace_s=6),
    C("dance2", "Dance 2", "dance", "safe", "Dance2", "Dance2", "music.note.list", fall_grace_s=6),
    C("wiggle_hips", "Wiggle hips", "dance", "safe", "WiggleHips", None, "waveform.path", fall_grace_s=6),
    C("moonwalk", "Moonwalk", "dance", "caution", "MoonWalk", None, "moon.stars.fill", note="travels; normal table only"),
    # pose
    C("pose", "Pose", "pose", "safe", "Pose", "Pose", "figure.cooldown", params=ON, wire="data", toggle=True,
      fall_grace_s=3, note="pose mode on/off; off is also StopMove in Unitree's example"),
    C("euler", "Tilt body", "pose", "safe", "Euler", "Euler", "rotate.3d", params=EULER, wire="euler",
      note="body roll/pitch/yaw while standing (rad); limits are ours, UNVERIFIED"),
    # gait
    C("static_walk", "Static walk", "gait", "caution", None, "StaticWalk", "figure.walk"),
    C("trot_run", "Trot run", "gait", "caution", None, "TrotRun", "figure.run"),
    C("economic_gait", "Economy gait", "gait", "caution", "EconomicGait", "EconomicGait", "leaf.fill"),
    C("free_walk", "Free walk", "gait", "caution", "FreeWalk", "FreeWalk", "figure.walk.motion",
      note="normal id 1045 is shared with LeadFollow in the library table"),
    C("classic_walk", "Classic walk", "gait", "caution", None, "ClassicWalk", "figure.walk.circle", params=ON,
      wire="data", toggle=True),
    C("cross_step", "Cross step", "gait", "caution", "CrossStep", "CrossStep", "shuffle", params=ON, wire="data",
      toggle=True),
    C("continuous_gait", "Continuous gait", "gait", "caution", "ContinuousGait", "ContinuousGait", "repeat",
      params=ON, wire="data", toggle=True),
    C("switch_gait", "Gait", "gait", "caution", "SwitchGait", None, "figure.step.training", params=GAIT, wire="data",
      note="normal table only"),
    C("free_bound", "Bound", "gait", "caution", "Bound", "FreeBound", "hare.fill", params=ON, wire="data", toggle=True),
    C("free_jump", "Jump gait", "gait", "caution", None, "FreeJump", "arrow.up.and.down", params=ON, wire="data",
      toggle=True, fall_grace_s=4),
    C("free_avoid", "Avoid gait", "gait", "caution", None, "FreeAvoid", "point.topleft.down.to.point.bottomright.curvepath",
      params=ON, wire="data", toggle=True),
    C("onesided_step", "One-sided step", "gait", "caution", "OnesidedStep", None, "figure.step.training"),
    C("cross_walk", "Cross walk", "gait", "caution", "CrossWalk", None, "arrow.left.arrow.right"),
    C("lead_follow", "Lead follow", "gait", "caution", "LeadFollow", "LeadFollow", "figure.2.arms.open",
      note="normal id 1045 is shared with FreeWalk in the library table"),
    # setting
    C("speed_level", "Speed", "setting", "safe", "SpeedLevel", "SpeedLevel", "speedometer", params=SPEED, wire="data"),
    C("body_height", "Body height", "setting", "safe", "BodyHeight", None, "arrow.up.and.down.square", params=HEIGHT,
      wire="data", note="normal table only"),
    C("foot_raise", "Foot raise", "setting", "safe", "FootRaiseHeight", None, "shoeprints.fill", params=FOOT,
      wire="data", note="normal table only"),
    C("joystick", "Remote sticks", "setting", "safe", "SwitchJoystick", "SwitchJoystick", "gamecontroller.fill",
      params=ON, wire="data", toggle=True),
    C("auto_recovery", "Auto recover", "setting", "safe", None, "SetAutoRecovery", "arrow.counterclockwise.circle",
      params=ON, wire="data", toggle=True),
    C("avoid_mode", "Avoid mode", "setting", "caution", None, "SwitchAvoidMode", "sensor.fill"),
    # acrobatic
    C("front_jump", "Front jump", "acrobatic", "caution", "FrontJump", "FrontJump", "arrow.up.forward", fall_grace_s=6),
    C("front_pounce", "Pounce", "acrobatic", "caution", "FrontPounce", "FrontPounce", "bolt.fill", fall_grace_s=6),
    C("front_flip", "Front flip", "acrobatic", "danger", "FrontFlip", "FrontFlip", "arrow.clockwise", wire="flag",
      fall_grace_s=10),
    C("back_flip", "Back flip", "acrobatic", "danger", "BackFlip", "BackFlip", "arrow.counterclockwise", wire="flag",
      fall_grace_s=10),
    C("left_flip", "Left flip", "acrobatic", "danger", "LeftFlip", "LeftFlip", "arrow.turn.up.left", wire="flag",
      fall_grace_s=10),
    C("right_flip", "Right flip", "acrobatic", "danger", "RightFlip", None, "arrow.turn.up.right", wire="flag",
      fall_grace_s=10, note="normal table only"),
    C("handstand", "Handstand", "acrobatic", "danger", "Handstand", "HandStand", "figure.gymnastics", params=ON,
      wire="data", toggle=True, fall_grace_s=6),
    C("back_stand", "Back stand", "acrobatic", "danger", None, "BackStand", "figure.arms.open", params=ON, wire="data",
      toggle=True, fall_grace_s=6, note="MCF 2050 = WalkUpright in Unitree's SDK2 (stands on its hind legs)"),
    C("stand_out", "Handstand (alt)", "acrobatic", "danger", "StandOut", None, "figure.gymnastics", params=ON,
      wire="data", toggle=True, fall_grace_s=6, note="normal 1039; the library example calls it handstand mode"),
    C("standup_1050", "Upright (1050)", "acrobatic", "danger", "Standup", None, "figure.stand", fall_grace_s=8,
      note="normal 1050 `Standup`: meaning UNVERIFIED (maybe the hind-leg stand)"),
    C("trigger", "Trigger", "setting", "caution", "Trigger", None, "questionmark.circle", ui=False,
      note="normal 1012: meaning unknown; hidden from the apps"),
)
BY_NAME = {c.name: c for c in CATALOG}

# Table names the hub sends elsewhere or never as an action (coverage is tested).
INTERNAL = {"Damp": "kill (estop)", "StopMove": "stop / lease expiry", "Move": "sticks",
            "TrajectoryFollow": "needs a path; DimOS drives with Move instead"}
QUERIES = {"GetBodyHeight", "GetFootRaiseHeight", "GetSpeedLevel", "GetState", "GetAutoRecovery"}


def tables():
    from unitree_webrtc_connect.constants import SPORT_CMD, SPORT_CMD_MCF

    return {"normal": dict(SPORT_CMD), "mcf": dict(SPORT_CMD_MCF)}


def table_from_mode(name) -> str | None:
    """motion_switcher CheckMode name -> table. UNVERIFIED mapping."""
    if not isinstance(name, str) or not name:
        return None
    return "mcf" if name.lower() == "mcf" else "normal"


@dataclass
class Result:
    name: str
    status: str  # running | done | rejected | timeout | blocked | refused | sent
    code: int | None = None
    reason: str | None = None
    api_id: int | None = None
    table: str | None = None
    ts: float = field(default_factory=time.time)

    def as_dict(self):
        return {"name": self.name, "status": self.status, "code": self.code, "reason": self.reason,
                "api_id": self.api_id, "table": self.table, "ts": self.ts}


class Actions:
    """Owned by the Hub. `handle(cid, msg)` is the whole WS hook."""

    def __init__(self, hub, *, persist: bool | None = None):
        self.hub = hub
        self.tables = tables()
        self.default_table = os.environ.get("GO2HUB_ACTION_TABLE", "mcf")
        if self.default_table not in self.tables:
            raise ValueError("GO2HUB_ACTION_TABLE must be normal or mcf")
        self.mode_name = None  # motion_switcher answer
        self.mode_src = None  # "motion_switcher" | None
        self.last: dict[str, Result] = {}
        self.toggles: dict[str, bool] = {}
        self.toggle_t: dict[str, float] = {}  # monotonic time each toggle was last accepted
        self.supported: dict[str, dict[str, bool]] = {"normal": {}, "mcf": {}}  # per table: name -> bool
        self.grace_until = 0.0  # monotonic: fall check off until then
        self._tasks: set[asyncio.Task] = set()
        self._mode_asked = False
        self.persist = (hub.mode == "real") if persist is None else persist
        if self.persist:
            self._load()

    # table -----------------------------------------------------------------
    @property
    def table(self) -> str:
        return table_from_mode(self.mode_name) or self.default_table

    def route(self, cmd: Cmd) -> tuple[int, str] | None:
        """(api_id, table it came from): active table first, else the other one."""
        order = (self.table, "normal" if self.table == "mcf" else "mcf")
        for t in order:
            key = cmd.normal if t == "normal" else cmd.mcf
            if key and key in self.tables[t]:
                return self.tables[t][key], t
        return None

    def on_link_up(self) -> None:
        """Read-only motion_switcher CheckMode once per link (real dog only)."""
        req = getattr(self.hub.link, "request", None)
        if self._mode_asked or req is None or self.hub.mode != "real":
            return
        self._mode_asked = True
        self._spawn(self._ask_mode(req))

    def on_link_down(self) -> None:
        self._mode_asked = False

    async def _ask_mode(self, req):
        try:
            ans = await req(SWITCHER_TOPIC, 1001, timeout=3.0)
            data = (ans or {}).get("data") or {}
            body = data.get("data")
            body = json.loads(body) if isinstance(body, str) else body
            self.mode_name = (body or {}).get("name")
            self.mode_src = "motion_switcher"
            log.info("motion_switcher mode %r -> sport table %s", self.mode_name, self.table)
        except Exception as e:  # keep the default table
            log.warning("motion_switcher CheckMode failed: %s", type(e).__name__)

    # fall-check interface (for the hub's fall auto-kill) --------------------------
    def fall_check_suspended(self, now: float | None = None) -> bool:
        """True while a commanded trick is expected to tilt / drop the body.
        Handstand / back stand / pose toggled on keep it suspended until off."""
        now = time.monotonic() if now is None else now
        if now < self.grace_until:
            return True
        return any(self.toggles.get(n) and now - self.toggle_t.get(n, 0.0) < TOGGLE_SUSPEND_MAX_S
                   for n in ("handstand", "back_stand", "stand_out"))

    # WS hook -----------------------------------------------------------------
    def handle(self, cid: str, m: dict, agent: bool = False) -> None:
        """agent=True: the go2agent hook's own call (agenthook.AGENT_ACTIONS only, the agent holding control)."""
        name = m.get("name")
        if not isinstance(name, str):
            return
        if name in LEGACY_ACTIONS and name not in BY_NAME:  # "sit" (= lie_down)
            name = "lie_down" if name == "sit" else name
        cmd = BY_NAME.get(name)
        req_id = m.get("id")
        if cmd is None:
            return self._publish(Result(name, "refused", reason="unknown action"), cid, req_id)
        why = self._refuse(cid, cmd, m, agent)
        if why:
            log.info("action %s refused: %s", name, why)
            return self._publish(Result(name, "refused", reason=why), cid, req_id)
        try:
            wire, vals = cmd.build(m.get("params"))
        except ValueError as e:
            return self._publish(Result(name, "refused", reason=str(e)), cid, req_id)
        s = self.hub.safety
        if cmd.grace_s:
            self.grace_until = max(self.grace_until, time.monotonic() + cmd.grace_s)
        if cmd.legacy:
            # stand / lie down / recovery / balance: the hub's own action path (fire and forget)
            ok = s.action(cid, cmd.legacy)
            r = self.route(cmd)
            return self._publish(Result(name, "sent" if ok else "refused", reason=None if ok else "hub refused",
                                        api_id=r[0] if r else None, table=r[1] if r else None), cid, req_id)
        r = self.route(cmd)
        if r is None:
            return self._publish(Result(name, "refused", reason="no api id"), cid, req_id)
        if s.moving:
            s._stop("action")
        api_id, table = r
        res = Result(name, "running", api_id=api_id, table=table)
        self._publish(res, cid, req_id)
        log.info("action %s -> api %d (%s) %s by %s", name, api_id, table, wire, s.clients[cid].name)
        self._spawn(self._run(cmd, api_id, table, wire, vals, cid, req_id))

    def _refuse(self, cid: str, cmd: Cmd, m: dict, agent: bool = False) -> str | None:
        s, hub = self.hub.safety, self.hub
        c = s.clients.get(cid)
        if c is None or cid != s.controller:
            return "not in control"
        if c.role != "pilot" and not (agent and c.role == "agent"):
            return "pilot only"
        if not s.link:
            return "no link"
        if s.estop:
            return "kill is latched"
        if getattr(s, "stopped", False) and cmd.name not in STOP_OK:
            return "stop is latched"
        fallen = getattr(s, "fallen", False) or getattr(hub, "fallen", False)
        if fallen and cmd.name != "recovery":
            return "fallen: tap Recover first"
        turning_off = cmd.toggle and isinstance(m.get("params"), dict) and m["params"].get("on") is False
        if cmd.risk == "danger" and m.get("confirm") is not True and not turning_off:
            return "confirm required"
        return None

    async def _run(self, cmd, api_id, table, wire, vals, cid, req_id):
        link = self.hub.link
        sender = getattr(link, "sport_request", None)
        if sender is None:
            return self._publish(Result(cmd.name, "refused", reason="link cannot send actions"), cid, req_id)
        try:
            out = await sender(api_id, wire, timeout=REPLY_TIMEOUT_S)
        except Exception as e:
            out = {"status": "error", "reason": type(e).__name__}
        status, code = out.get("status"), out.get("code")
        if status == "reply":
            if code == 0:
                status = "done"
                if cmd.toggle:
                    self.toggles[cmd.name] = bool(vals.get("on"))
                    self.toggle_t[cmd.name] = time.monotonic()
            else:
                status = "rejected"
            if code in UNSUPPORTED:
                self.supported[table][cmd.name] = False
            elif code == 0:
                self.supported[table][cmd.name] = True
            if self.persist:
                self._save()
        reason = out.get("reason") or (CODES.get(code, f"code {code}") if code not in (None, 0) else None)
        self._publish(Result(cmd.name, status, code=code, reason=reason, api_id=api_id, table=table), cid, req_id)

    # outputs -----------------------------------------------------------------
    def _publish(self, r: Result, cid: str, req_id) -> None:
        self.last[r.name] = r
        msg = {"t": "action_result", **r.as_dict(), "by": self.hub.safety.clients[cid].name
               if cid in self.hub.safety.clients else None}
        if req_id is not None:
            msg["id"] = req_id
        text = json.dumps(msg)
        for c in list(self.hub.ws_clients.values()):
            c.push(text)

    def listing(self) -> dict:
        items = []
        for c in CATALOG:
            r = self.route(c)
            d = c.as_dict()
            d["api_id"], d["table"] = (r if r else (None, None))
            d["supported"] = self.supported[d["table"]].get(c.name) if d["table"] else False
            d["state"] = self.toggles.get(c.name) if c.toggle else None
            d["last"] = self.last[c.name].as_dict() if c.name in self.last else None
            items.append(d)
        return {"table": self.table, "table_src": self.mode_src or "default", "mode_name": self.mode_name,
                "categories": list(CATEGORIES), "pinned": ["stand", "lie_down", "sit_down"],
                "fall_check_suspended": self.fall_check_suspended(), "items": items}

    def _spawn(self, coro):
        t = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    # persistence (real dog only) --------------------------------------------------
    def _load(self):
        try:
            d = json.loads(STORE.read_text())
            for t in ("normal", "mcf"):
                self.supported[t].update({k: bool(v) for k, v in (d.get("supported", {}).get(t) or {}).items()
                                          if k in BY_NAME})
        except (OSError, ValueError, AttributeError):
            pass

    def _save(self):
        try:
            STORE.write_text(json.dumps({"supported": self.supported, "ts": time.time()}))
        except OSError:
            log.warning("could not write %s", STORE)
