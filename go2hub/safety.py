"""Hub-side safety: one controller, 300 ms move lease, speed caps, latched
e-stop, link-loss stop. Pure logic with an injected clock and command sink so
it runs the same against the real dog and the replay fake.

`send(name, params)` gets sport command names (Move, StopMove, Damp, ...);
the link maps them to api_ids.
"""
import hmac
import logging
import math
from dataclasses import dataclass
from typing import Callable

from .config import ACTIONS, Caps

log = logging.getLogger("go2hub.safety")

LEASE_S = 0.3
PAIR_FAIL_MAX = 5  # wrong codes within PAIR_LOCK_S ...
PAIR_LOCK_S = 60.0  # ... lock pilot pairing for this long


@dataclass
class Client:
    cid: str
    name: str = "anon"
    role: str = "viewer"  # "pilot" | "viewer" | "planner" (DimOS; PROTOCOL.md "DimOS planner") | "agent" (go2agent) | "watch" (external task source, e.g. a Watch camera: agent_task / agent_cancel only) | "rider" (phone on the dog: frames, mic, speaker)


def _clamp(v, cap: float) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(-cap, min(cap, v))


class Safety:
    def __init__(self, send: Callable[[str, dict | None], None], clock: Callable[[], float],
                 caps: Caps | None = None, lease_s: float = LEASE_S, pair_code: str | None = None,
                 limiter=None, resend_s: float | None = None):
        self.send = send
        self.clock = clock
        self.caps = caps or Caps()
        self.lease_s = lease_s
        self.clients: dict[str, Client] = {}
        self.controller: str | None = None
        self.estop = False
        self.link = False
        self.moving = False
        self.lease_until = 0.0
        self.events: list[str] = []  # short log for /health debugging and tests
        # Pairing: when set, a client gets the pilot role only if its hello
        # carries this code, and only pilots can hold control.
        self.pair_code = pair_code
        # limiter(vx, vy, wz) -> (vx, vy, wz): the LiDAR brake, applied after the caps.
        # resend_s: while the lease holds, re-send the (re-braked) command this often.
        self.limiter = limiter
        self.resend_s = resend_s
        self.cmd = (0.0, 0.0, 0.0)
        self.last_send = 0.0
        self._fails: list[float] = []
        self.locked_until = 0.0
        self.stopped = False  # Stop (tap): StopMove, dog stays standing, latched until clear_estop
        self.fallen = False  # set by the hub's fall detector: StopMove + Damp, latched until recovery
        self.fall: dict | None = None

    # clients -------------------------------------------------------------
    def connect(self, cid: str) -> None:
        self.clients.setdefault(cid, Client(cid))

    @property
    def code_required(self) -> bool:
        return self.pair_code is not None

    def hello(self, cid: str, name, role, code=None) -> dict:
        """Returns the hello_ack body: {role, code_ok, code_required}."""
        c = self.clients.setdefault(cid, Client(cid))
        c.name = str(name or "anon")[:64]
        code_ok = None
        want = role
        if role in ("planner", "agent") and any(o.role == role and o.cid != cid for o in self.clients.values()):
            want = "viewer"  # at most one planner, one agent
        if want not in ("pilot", "planner", "agent", "watch", "rider"):  # watch: task source; rider: phone on the dog (go2hub/rider.py)
            c.role = "viewer"
        elif not self.code_required:
            c.role = want
        else:
            now = self.clock()
            code_ok = now >= self.locked_until and isinstance(code, str) and hmac.compare_digest(
                code.encode(), self.pair_code.encode())
            if not code_ok:
                self._fails = [t for t in self._fails if now - t < PAIR_LOCK_S] + [now]
                if len(self._fails) >= PAIR_FAIL_MAX:
                    self.locked_until = now + PAIR_LOCK_S
                    self._fails.clear()
                    self.events.append("pairing locked: too many wrong codes")
            c.role = want if code_ok else "viewer"
            if not code_ok and self.controller == cid:
                self._stop("lost pilot role")
                self._release()
        return {"role": c.role, "code_ok": code_ok, "code_required": self.code_required}

    def disconnect(self, cid: str) -> None:
        self.clients.pop(cid, None)
        if self.controller == cid:
            self._stop("controller left")
            self._release()

    def release_control(self, cid: str) -> bool:
        """The controller gives control up (the app leaves Drive or goes to background): stop, then no controller."""
        if cid != self.controller:
            return False
        c = self.clients.get(cid)
        self._stop("control released")
        self.events.append(f"control released by {c.name if c else cid}")
        self._release()
        return True

    def _release(self) -> None:
        """No controller: hand velocity control back to the dog's own remote."""
        if self.controller is not None:
            log.info("control %s -> none", self.controller_name())
        self.controller = None
        if self.link:
            self.send("ApiControl", {"on": False})

    def controller_name(self) -> str | None:
        c = self.clients.get(self.controller) if self.controller else None
        return c.name if c else None

    def take_control(self, cid: str) -> bool:
        """Free control goes to anyone; a pilot can always take it; a viewer
        cannot take it from a holder. With pairing on, only paired pilots can
        hold control at all. The planner never takes control itself (PROTOCOL.md
        "Control rules v2" R4): it gets it only from `grant_planner` on a goal."""
        c = self.clients.get(cid)
        if c is None:
            return False
        if c.role in ("planner", "agent"):
            return self.controller == cid
        if self.code_required and c.role != "pilot":
            return False
        if self.controller in (None, cid) or c.role == "pilot":
            self._set_controller(cid)
            return True
        return False

    def grant_planner(self, cid: str, why: str) -> bool:
        """Go here (R2): control moves to the planner in the same step as its goal."""
        c = self.clients.get(cid)
        if c is None or c.role != "planner":
            return False
        self._set_controller(cid, why)
        return True

    def release_planner(self, why: str) -> bool:
        """DimOS's goal ended (R3): StopMove, controller -> none. False when the planner does not hold control."""
        c = self.clients.get(self.controller) if self.controller else None
        if c is None or c.role != "planner":
            return False
        self._stop(why)
        self.events.append(f"control {c.name} -> none ({why})")
        log.info("control %s -> none (%s)", c.name, why)
        self.controller = None
        if self.link:
            self.send("ApiControl", {"on": False})
        return True

    def grant_agent(self, cid: str, why: str) -> bool:
        """go2agent look_around: the hub turns the dog in place for the agent (free control only)."""
        c = self.clients.get(cid)
        if c is None or c.role != "agent" or self.controller not in (None, cid):
            return False
        self._set_controller(cid, why)
        return True

    def release_agent(self, why: str) -> bool:
        """The agent's hub turn ended: StopMove, controller -> none. False when the agent does not hold control."""
        c = self.clients.get(self.controller) if self.controller else None
        if c is None or c.role != "agent":
            return False
        self._stop(why)
        self.events.append(f"control {c.name} -> none ({why})")
        log.info("control %s -> none (%s)", c.name, why)
        self.controller = None
        if self.link:
            self.send("ApiControl", {"on": False})
        return True

    def _set_controller(self, cid: str, why: str | None = None) -> None:
        if self.controller == cid:
            return
        c = self.clients[cid]
        if self.controller is not None:
            self._stop("control handed over")
            self.events.append(f"control {self.controller_name()} -> {c.name}")
        fresh = self.controller is None
        log.info("control %s -> %s%s", self.controller_name(), c.name, f" ({why})" if why else "")
        self.controller = cid
        if fresh and self.link:
            # avoid route: UseRemoteCommandFromApi(true) so API moves are taken (no-op on the sport route)
            self.send("ApiControl", {"on": True})

    def role_of(self, cid: str) -> str | None:
        c = self.clients.get(cid)
        return c.role if c else None

    def set_avoid(self, cid: str, enable) -> bool:
        """Obstacle-avoid switch (a settings change): paired pilot in control only."""
        c = self.clients.get(cid)
        if (not self.code_required or c is None or c.role != "pilot" or cid != self.controller
                or not self.link or not isinstance(enable, bool)):
            return False
        self.send("AvoidSwitch", {"enable": enable})
        self.events.append(f"avoid -> {enable} by {c.name}")
        return True

    # motion --------------------------------------------------------------
    def move(self, cid: str, vx, vy, wz) -> bool:
        if cid != self.controller or self.estop or self.stopped or self.fallen or not self.link:
            why = ("not controller" if cid != self.controller else "kill latched" if self.estop else
                   "stop latched" if self.stopped else "fallen" if self.fallen else "no dog link")
            now = self.clock()
            if now - getattr(self, "_refuse_log_t", -9.0) > 2.0:  # one line per 2 s while refusing
                self._refuse_log_t = now
                c = self.clients.get(cid)
                log.info("move refused from %s: %s (controller %s)", c.name if c else cid, why, self.controller_name())
            return False
        self.cmd = (_clamp(vx, self.caps.vx), _clamp(vy, self.caps.vy), _clamp(wz, self.caps.wz))
        self._send_move()
        self.moving = True
        self.lease_until = self.clock() + self.lease_s
        return True

    def _send_move(self) -> None:
        vx, vy, wz = self.limiter(*self.cmd) if self.limiter else self.cmd
        self.send("Move", {"x": vx, "y": vy, "z": wz})
        self.last_send = self.clock()

    def action(self, cid: str, name) -> bool:
        if cid != self.controller or self.estop or not self.link or name not in ACTIONS:
            return False
        if self.fallen and name != "recovery":
            return False
        if self.fallen:
            self.fallen = False
            self.events.append(f"fall cleared by recovery from {self.clients[cid].name}")
        if self.moving:
            self._stop("action")
        self.send(ACTIONS[name], None)
        return True

    def tick(self) -> None:
        """Call at >= 20 Hz: expires the move lease."""
        if self.moving and self.clock() >= self.lease_until:
            self._stop("lease expired")
        elif self.moving and self.resend_s and self.clock() - self.last_send >= self.resend_s:
            self._send_move()  # keeps the brake live between client messages

    def _stop(self, why: str) -> None:
        if self.moving and self.link:
            self.send("StopMove", None)
        self.moving = False
        self.events.append(f"stop: {why}")

    # e-stop --------------------------------------------------------------
    def do_estop(self, cid: str) -> None:
        """Any client (or the hub itself) can e-stop. Latched."""
        self.estop = True
        self.moving = False
        if self.link:
            self.send("StopMove", None)
            self.send("Damp", None)
        self.events.append(f"estop by {self.clients[cid].name if cid in self.clients else cid}")

    def do_stop(self, cid: str) -> None:
        """Stop (tap) from any client: StopMove only, the dog stays standing. Latched."""
        self.stopped = True
        self.moving = False
        if self.link:
            self.send("StopMove", None)
        self.events.append(f"stop by {self.clients[cid].name if cid in self.clients else cid}")

    def do_fall(self, record: dict) -> None:
        """The hub detected a fall: StopMove + Damp at once, latched until a pilot sends recovery."""
        self.fallen, self.fall = True, record
        self.moving = False
        self.send("StopMove", None)  # even if the state stream just went stale: the dog may still hear us
        self.send("Damp", None)
        self.events.append(f"FALL {record}")

    def clear_estop(self, cid: str) -> bool:
        if cid != self.controller:
            return False
        self.stopped = False
        self.estop = False
        self.events.append("estop cleared")
        return True

    # link ----------------------------------------------------------------
    def set_link(self, up: bool) -> None:
        if up == self.link:
            return
        self.link = up
        if not up:
            # Nothing can be sent; drop the lease so no stale move resumes.
            self.moving = False
            self.events.append("link lost: motion stopped")
        else:
            # First thing on a new link: StopMove (and Damp again if the e-stop
            # latched while the link was down), then wait for fresh moves.
            self.send("StopMove", None)
            if self.estop:
                self.send("Damp", None)
            if self.controller is not None:
                self.send("ApiControl", {"on": True})
            self.events.append("link up: StopMove sent")
