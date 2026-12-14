"""Stuck recovery for DimOS goals: wait and replan, rescan, back up, then a clear failure.

Why (a live run, evidence in go2dimos/tests/data/fail-1640): DimOS's local planner saw a new obstacle on the
path ("Obstacle detected ahead"), replanned once, A* found no path with the 0.45 m robot width, and
GlobalPlanner._plan_path cancels the goal on the first "No path found" (the ReplanLimiter's 6 attempts only apply
to the stuck / veered-off replans). A costmap two minutes later had a path (go2dimos/replay_costmap.py), so the
block was transient: a person or a late LiDAR blob.

Trigger: the planner gives up on an active goal (DimOS goal_reached False: no path, no safe goal, replan limit).
Instead of reporting `failed` the host calls `Recovery.begin()`; the goal stays active with status `blocked` and
the hub keeps DimOS as controller (blocked is an active status, PROTOCOL.md "Control rules v2" R3).

Steps, in order, each followed by a replan of the same goal (a found path ends the recovery, DimOS drives on):
1. wait WAIT_S (2 s, people move), up to WAITS (3) times;
2. rescan: turn in place to +RESCAN_DEG, -RESCAN_DEG, back to the start heading (each turn only if the swept
   footprint is clear on DimOS's costmap AND on the hub's obstacle memory, which also has low things), so
   the LiDAR sees around the dog;
3. back up BACKUP_M (0.3 m) at BACKUP_V (0.15 m/s), only if DimOS's costmap AND the hub brake's rear check say the
   space behind is seen and clear past the brake's reverse stop distance; stops at once if the hub brake engages;
4. fail with the blocking spot and the narrowest width of the way: "blocked at (x, y): ...".

Safety: every move goes through the hub (lease, caps, brake, pairing, controller); motion only while the hub says
DimOS holds control (never in Plan mode, never after a pilot's stick touch, Stop, Kill or fall: the hub cancels the
goal and releases control, the host calls abort()). Every tick re-checks the hub state. The whole recovery is capped
at TOTAL_S (20 s) per episode and MAX_EPISODES (3) per goal. Every step is logged.

Pure Python + numpy (scipy optional, for the gap estimate). The host is HubGO2Connection (DimOS) or
go2dimos.sim_planner (tests): see `Host`.
"""
from __future__ import annotations

import heapq
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

log = logging.getLogger("go2dimos.recovery")


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class RecoveryConfig:
    enabled: bool = field(default_factory=lambda: os.environ.get("GO2DIMOS_RECOVERY", "1") != "0")
    wait_s: float = field(default_factory=lambda: _f("GO2DIMOS_RECOVER_WAIT_S", 2.0))
    waits: int = field(default_factory=lambda: int(_f("GO2DIMOS_RECOVER_WAITS", 3)))
    plan_timeout_s: float = 2.5  # a replan answers in ~20 ms on the real map; this covers a slow costmap tick
    rescan_deg: float = field(default_factory=lambda: _f("GO2DIMOS_RECOVER_RESCAN_DEG", 30.0))
    turn_wz: float = 0.5  # rad/s: the Go2 turn-in-place deadband floor (hub_link.MIN_TURN_WZ)
    yaw_tol_deg: float = 4.0
    backup_m: float = field(default_factory=lambda: _f("GO2DIMOS_RECOVER_BACKUP_M", 0.3))
    backup_v: float = field(default_factory=lambda: _f("GO2DIMOS_RECOVER_BACKUP_V", 0.15))
    settle_s: float = 0.6  # after a motion: a few LiDAR frames reach the costmap before the replan
    total_s: float = field(default_factory=lambda: _f("GO2DIMOS_RECOVER_TOTAL_S", 20.0))
    max_episodes: int = 3
    tick_s: float = 0.1  # motion loop; the hub lease is 300 ms

    def __post_init__(self):  # hard limits (PROTOCOL.md): never more than these, whatever the env says
        self.backup_m = min(self.backup_m, 0.3)
        self.backup_v = min(self.backup_v, 0.15)
        self.total_s = min(self.total_s, 20.0)
        self.rescan_deg = min(self.rescan_deg, 45.0)


class Host(Protocol):
    name: str  # our controller name on the hub ("DimOS")

    def pose(self) -> tuple[float, float, float] | None: ...  # fresh odom (x, y, yaw), None if stale
    def hub_state(self) -> dict | None: ...
    def move(self, vx: float, vy: float, wz: float) -> bool: ...  # through the hub (HubLink.move)
    def replan(self) -> None: ...  # plan the same goal again; the result comes back via plan_result()
    def costmap(self) -> tuple[np.ndarray, tuple[float, float], float] | None: ...  # grid[y, x], origin, res
    def brake_probe(self, vx: float, vy: float, wz: float, timeout: float, pts: bool = False) -> dict | None: ...
    def robot_width(self) -> float: ...
    def goal(self) -> tuple[float, float] | None: ...
    def last_path(self) -> list[list[float]]: ...
    def status(self, status: str, reason: str | None, extra: dict | None) -> None: ...  # dimos status out
    def finish_failed(self, reason: str, extra: dict) -> None: ...  # the goal ends failed


class Aborted(Exception):
    pass


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# --- geometry checks on the planner's costmap (grid[row=y, col=x], 100 = lethal, -1 unknown) -------------------

def _guard():
    from go2dimos.guard import GUARD  # footprint guard (go2dimos/footprint_guard.py), loaded by path
    return GUARD


HALF_LEN, HALF_WID = 0.35, 0.155  # Go2 body footprint (same as the hub brake and the sim)


def rotation_clear_pts(pts: np.ndarray, pose, dyaw: float, margin: float = 0.05,
                       cell: float = 0.05) -> tuple[bool, str]:
    """Turning in place by dyaw swings the body's corners (0.38 m from the centre). Clear only if no obstacle
    point (cell centre, odom xy) comes within `margin` (+ half a cell) of the footprint at any heading on the way.
    Points the footprint (+ margin) already touches at the start block only if the turn brings the body closer to
    them; points inside the bare body are ignored (noise under the dog)."""
    if pose is None:
        return False, "no pose"
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return True, "clear"
    x, y, yaw0 = pose
    px, py = pts[:, 0] - x, pts[:, 1] - y
    m = margin + cell / 2

    def gap(th):  # distance from each point to the body rectangle at heading th (0 inside)
        ct, st = math.cos(th), math.sin(th)
        bx, by = ct * px + st * py, -st * px + ct * py
        return np.hypot(np.maximum(np.abs(bx) - HALF_LEN, 0), np.maximum(np.abs(by) - HALF_WID, 0))

    g0 = gap(yaw0)
    keep = g0 > 0.0  # inside the bare body: ignore
    n = max(2, int(abs(dyaw) / math.radians(2)) + 1)
    for k in range(1, n + 1):
        g = gap(yaw0 + dyaw * k / n)
        hit = keep & (g <= m) & (g < g0 - 1e-3)  # within the margin and closer than at the start
        if hit.any():
            return False, f"obstacle {math.degrees(abs(dyaw) * (k - 1) / n):.0f} deg into the turn"
    return True, "clear"


def rotation_clear(cm, pose, dyaw: float, margin: float = 0.05) -> tuple[bool, str]:
    """rotation_clear_pts on the lethal cells of the planner's costmap near the dog. Unknown cells do not block a
    turn in place."""
    if cm is None or pose is None:
        return False, "no costmap" if cm is None else "no pose"
    grid, (ox, oy), res = cm
    h, w = grid.shape
    x, y, _ = pose
    reach = math.hypot(HALF_LEN, HALF_WID) + margin + res
    c0, r0 = max(0, int((x - reach - ox) / res)), max(0, int((y - reach - oy) / res))
    c1, r1 = max(0, min(w, int((x + reach - ox) / res) + 1)), max(0, min(h, int((y + reach - oy) / res) + 1))
    rr, cc = np.nonzero(grid[r0:r1, c0:c1] >= 100)
    pts = np.column_stack((ox + (cc + c0 + 0.5) * res, oy + (rr + r0 + 0.5) * res))
    return rotation_clear_pts(pts, pose, dyaw, margin, res)


def rear_clear_costmap(cm, pose, dist: float, v: float) -> tuple[bool, str]:
    """Reversing `dist` at `v`: nothing lethal and nothing unobserved behind on the planner's costmap."""
    if cm is None or pose is None:
        return False, "no costmap" if cm is None else "no pose"
    G = _guard()
    grid, (ox, oy), res = cm
    p = G.GuardParams(check_distance=dist + 0.15, reverse_unknown_speed=0.0)
    r = G.check_twist(-v, 0.0, 0.0, pose, grid, (ox, oy), res, p)
    if not math.isinf(r.free_distance):
        return False, f"obstacle {r.free_distance:.2f} m behind (costmap)"
    if r.reason and "unobserved" in r.reason:
        return False, "unseen space behind (costmap)"
    return True, "clear"


def _brake_stopped(b: dict) -> bool:
    """The hub brake holds the motion (not merely slows / caps it). Hubs before go2escape send no `stopped`: then
    active within the reverse stop distance (+5 cm) counts."""
    if "stopped" in b:
        return bool(b["stopped"])
    near = b.get("nearest_m")
    return bool(b.get("active")) and (near is None or near <= 0.50)


def rear_clear_hub(probe: dict | None, dist: float) -> tuple[bool, str]:
    """The hub brake's verdict on a reverse twist (brake_probe_result). Clear only if the brake sees the rear
    (not unknown/stale) and the free length behind exceeds dist + the brake's reverse stop distance."""
    if probe is None:
        return False, "hub brake did not answer"
    if not probe.get("ok"):
        return False, f"hub brake: {probe.get('reason') or 'unavailable'}"
    b = probe.get("brake") or {}
    if b.get("dir") in ("unknown", "stale"):
        return False, f"hub brake: rear {b.get('dir')}"
    if not probe.get("fresh", True):
        return False, "hub brake: LiDAR stale"
    stop = float(probe.get("stop_back_m") or 0.45)
    near = b.get("nearest_m")
    if near is not None and near < dist + stop:
        return False, f"hub brake: {near:.2f} m free behind, needs {dist + stop:.2f}"
    return True, "clear"


def turn_clear_hub(probe: dict | None, pose, dyaw: float) -> tuple[bool, str]:
    """The same swept-footprint check on the hub's own obstacle memory (LiDAR 0.08-0.5 m above the floor: it also
    has low things below DimOS's 0.15 m costmap floor, which the legs would sweep). The hub brake never limits
    turns, so this is the only hub-side check on them. No answer / no brake / stale LiDAR = no turn."""
    if probe is None:
        return False, "hub brake did not answer"
    if not probe.get("ok"):
        return False, f"hub brake: {probe.get('reason') or 'unavailable'}"
    if not probe.get("fresh", True):
        return False, "hub brake: LiDAR stale"
    if "pts" not in probe:
        return False, "hub sent no obstacle points (old hub)"
    ok, why = rotation_clear_pts(np.asarray(probe["pts"], dtype=float), pose, dyaw)
    return ok, why if ok else f"hub: {why}"


def blocked_spot(cm, path: list[list[float]], pose, width: float) -> tuple[float, float] | None:
    """First point of the last path (from the dog on, 3 m) with a lethal cell within the planner's half-width:
    where the way got blocked."""
    if cm is None or not path:
        return None
    grid, (ox, oy), res = cm
    h, w = grid.shape
    r = int(math.ceil(width * 1.1 / 2 / res))
    i0 = 0
    if pose is not None:
        i0 = int(np.argmin([math.hypot(p[0] - pose[0], p[1] - pose[1]) for p in path]))
    walked = 0.0
    for i in range(i0, len(path)):
        if i > i0:
            walked += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        if walked > 3.0:
            break
        cx, cy = int((path[i][0] - ox) / res), int((path[i][1] - oy) / res)
        y0, y1, x0, x1 = max(0, cy - r), min(h, cy + r + 1), max(0, cx - r), min(w, cx + r + 1)
        if y0 >= y1 or x0 >= x1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        if np.any((grid[y0:y1, x0:x1] >= 100) & disc):
            return round(path[i][0], 2), round(path[i][1], 2)
    return None


def way_width(cm, start, goal, clear_r: float = 0.4) -> float | None:
    """Widest body (m) that could get from start to goal on this costmap (unknown counts as free, as in DimOS's
    A*): 2 x the bottleneck distance to the nearest lethal cell on the best route. The start disc (clear_r) is free,
    like DimOS's _clear_robot_footprint. None if it cannot be computed (no scipy, goal off the map)."""
    try:
        from scipy import ndimage
    except ImportError:
        return None
    if cm is None or start is None or goal is None:
        return None
    grid, (ox, oy), res = cm
    h, w = grid.shape
    sx, sy = int((start[0] - ox) / res), int((start[1] - oy) / res)
    gx, gy = int((goal[0] - ox) / res), int((goal[1] - oy) / res)
    if not (0 <= gx < w and 0 <= gy < h and 0 <= sx < w and 0 <= sy < h):
        return None
    d = ndimage.distance_transform_edt(grid < 100) * res
    yy, xx = np.ogrid[:h, :w]
    near_start = (yy - sy) ** 2 + (xx - sx) ** 2 <= (clear_r / res) ** 2
    d = np.where(near_start & (grid < 100), np.inf, d)
    lo, hi = 0.0, float(np.max(np.where(np.isinf(d), 0, d))) + res
    if d[gy, gx] <= 0:
        return 0.0
    for _ in range(14):  # binary search the bottleneck radius
        mid = (lo + hi) / 2
        lab, _n = ndimage.label(d > mid)
        if lab[sy, sx] and lab[sy, sx] == lab[gy, gx]:
            lo = mid
        else:
            hi = mid
    return round(2 * lo, 2)


# --- the recovery state machine -------------------------------------------------------------------------------

class Recovery:
    """One instance per planner. begin() on a give-up; plan_result(ok) when a replan answers; abort() on any
    cancel. Runs the steps on its own thread."""

    def __init__(self, host: Host, cfg: RecoveryConfig | None = None,
                 on_log: Callable[[str, dict], None] | None = None):
        self.host, self.cfg = host, cfg or RecoveryConfig()
        self.on_log = on_log or (lambda msg, kw: log.info("%s %s", msg, kw))
        self._lock = threading.Lock()
        self._abort = threading.Event()
        self._plan_ev = threading.Event()
        self._plan_ok: bool | None = None
        self._thread: threading.Thread | None = None
        self.episodes = 0  # this goal
        self.moving = False  # a recovery motion is running: the host drops the planner's own cmd_vel
        self.step: str | None = None
        self.history: list[str] = []
        self.t0 = 0.0

    # host -> recovery -----------------------------------------------------------------------------------------
    @property
    def active(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def new_goal(self) -> None:
        """A new goal from the hub: abort any recovery, reset the per-goal episode count."""
        self.abort("new goal")
        self.episodes = 0

    def begin(self, why: str) -> bool:
        """The planner gave up. True = recovery runs (the goal stays active); False = fail now."""
        if not self.cfg.enabled:
            return False
        with self._lock:
            if self.active:
                self._plan_ok = False  # a give-up during our own replan = that replan failed
                self._plan_ev.set()
                return True
            if self.episodes >= self.cfg.max_episodes:
                self._log("recovery: episode cap reached", episodes=self.episodes)
                return False
            self.episodes += 1
            self._abort.clear()
            self._plan_ev.clear()
            self.history, self.t0 = [], time.monotonic()
            self._thread = threading.Thread(target=self._run, args=(why,), name="go2dimos-recovery", daemon=True)
            self._thread.start()
        return True

    def plan_result(self, ok: bool) -> None:
        """A replan answered: ok = DimOS published a path; False = it gave up again."""
        if self.active:
            self._plan_ok = ok
            self._plan_ev.set()

    def abort(self, reason: str) -> None:
        if self.active and not self._abort.is_set():
            self._log("recovery: abort", reason=reason, step=self.step)
        self._abort.set()
        self._plan_ev.set()
        # No join: abort() runs on the hub link thread, which also delivers what the recovery thread may be waiting
        # for. The recovery thread sees the flag within one tick (0.1 s) and sends a stop; the hub has already
        # released DimOS's control on any cancel (R3), so a late move is refused there anyway.
        if self.moving:
            self.host.move(0.0, 0.0, 0.0)

    # internals ------------------------------------------------------------------------------------------------
    def _log(self, msg: str, **kw: Any) -> None:
        self.on_log(msg, kw)

    def _elapsed(self) -> float:
        return time.monotonic() - self.t0

    def _check(self) -> None:
        """Abort conditions, every tick. Motion needs DimOS to hold control (implies Drive mode and a paired link)."""
        if self._abort.is_set():
            raise Aborted("cancelled")
        if self._elapsed() > self.cfg.total_s:
            raise Aborted("time cap")

    def _motion_ok(self) -> tuple[bool, str]:
        st = self.host.hub_state() or {}
        if st.get("estop"):
            return False, "kill latched"
        if st.get("stop"):
            return False, "stop latched"
        if st.get("fallen"):
            return False, "fallen"
        if st.get("link") is False:
            return False, "dog link down"
        if st.get("controller") != self.host.name:
            return False, f"{self.host.name} not in control (Plan mode or a pilot drives)"
        proc = st.get("dimos_proc") or {}
        if proc and proc.get("mode") not in (None, "drive"):
            return False, f"hub mode {proc.get('mode')}"
        if self.host.pose() is None:
            return False, "odometry stale"
        return True, "ok"

    def _status(self, step: str, n: int, of: int, text: str) -> None:
        self.step = step
        self.history.append(text)
        self._log("recovery: " + text, step=step, n=n, of=of, t=round(self._elapsed(), 1))
        self.host.status("blocked", f"recovering: {text}",
                         {"recovery": {"step": step, "n": n, "of": of, "elapsed_s": round(self._elapsed(), 1)}})

    def _sleep(self, s: float) -> None:
        end = time.monotonic() + s
        while time.monotonic() < end:
            self._check()
            time.sleep(min(self.cfg.tick_s, max(0.0, end - time.monotonic())))

    def _replan(self) -> bool:
        self._check()
        self._plan_ok = None
        self._plan_ev.clear()
        self.host.replan()
        got = self._plan_ev.wait(self.cfg.plan_timeout_s)
        self._check()
        ok = bool(got and self._plan_ok)
        self._log("recovery: replan", ok=ok, answered=got, t=round(self._elapsed(), 1))
        return ok

    def _stop_motion(self) -> None:
        if self.moving:
            self.host.move(0.0, 0.0, 0.0)
        self.moving = False

    def _turn_to(self, target_yaw: float) -> str:
        """Turn in place to target_yaw (odom). Returns 'ok' or why it stopped."""
        p = self.host.pose()
        if p is None:
            return "odometry stale"
        d = wrap(target_yaw - p[2])
        if abs(d) < math.radians(self.cfg.yaw_tol_deg):
            return "ok"
        ok, why = rotation_clear(self.host.costmap(), p, d)
        if ok:
            ok, why = turn_clear_hub(self.host.brake_probe(0.0, 0.0, 0.0, 1.0, pts=True), p, d)
        if not ok:
            return f"turn {math.degrees(d):+.0f} deg blocked: {why}"
        timeout = abs(d) / self.cfg.turn_wz * 2.0 + 1.5
        end = time.monotonic() + timeout
        self.moving = True
        try:
            while True:
                self._check()
                mok, why = self._motion_ok()
                if not mok:
                    return why
                p = self.host.pose()
                err = wrap(target_yaw - p[2])
                if abs(err) < math.radians(self.cfg.yaw_tol_deg):
                    return "ok"
                if time.monotonic() > end:
                    return f"turn timeout ({math.degrees(err):+.0f} deg left)"
                if not self.host.move(0.0, 0.0, math.copysign(self.cfg.turn_wz, err)):
                    return "move refused by the hub"
                time.sleep(self.cfg.tick_s)
        finally:
            self._stop_motion()

    def _rescan(self) -> str:
        p = self.host.pose()
        if p is None:
            return "odometry stale"
        yaw0, a = p[2], math.radians(self.cfg.rescan_deg)
        notes = []
        for k, tgt in enumerate((a, -a, 0.0)):
            r = self._turn_to(wrap(yaw0 + tgt))
            if r != "ok":
                notes.append(r)
                self._log("recovery: rescan turn", target_deg=round(math.degrees(tgt)), result=r)
                mok, _ = self._motion_ok()
                if not mok or "refused" in r:
                    return r  # lost control / latched: stop moving at all
        return "ok" if not notes else "; ".join(notes)

    def _backup(self) -> str:
        c = self.cfg
        p = self.host.pose()
        ok, why = rear_clear_costmap(self.host.costmap(), p, c.backup_m, c.backup_v)
        if not ok:
            return f"refused: {why}"
        probe = self.host.brake_probe(-c.backup_v, 0.0, 0.0, 1.0)
        ok, why = rear_clear_hub(probe, c.backup_m)
        if not ok:
            return f"refused: {why}"
        x0, y0 = p[0], p[1]
        t_start = time.monotonic()
        end = t_start + c.backup_m / c.backup_v * 2.0 + 1.0
        self.moving = True
        try:
            while True:
                self._check()
                mok, why = self._motion_ok()
                if not mok:
                    return why
                p = self.host.pose()
                moved = math.hypot(p[0] - x0, p[1] - y0)
                if moved >= c.backup_m:
                    return "ok"
                b = (self.host.hub_state() or {}).get("brake") or {}
                if _brake_stopped(b) and time.monotonic() - t_start > 0.3:
                    return f"stopped by the hub brake ({b.get('dir')}, {b.get('nearest_m')} m) after {moved:.2f} m"
                ok, why = rear_clear_costmap(self.host.costmap(), p, max(0.05, c.backup_m - moved), c.backup_v)
                if not ok:
                    return f"stopped after {moved:.2f} m: {why}"
                if time.monotonic() > end:
                    return f"timeout after {moved:.2f} m"
                if not self.host.move(-c.backup_v, 0.0, 0.0):
                    return "move refused by the hub"
                time.sleep(c.tick_s)
        finally:
            self._stop_motion()

    def _run(self, why: str) -> None:
        c = self.cfg
        self._log("recovery: start", why=why, episode=self.episodes, goal=self.host.goal(),
                  pose=self.host.pose(), width=self.host.robot_width())
        try:
            for n in range(1, c.waits + 1):
                self._status("wait", n, c.waits, f"waiting for the way to clear ({n}/{c.waits})")
                self._sleep(c.wait_s)
                if self._replan():
                    return self._done("path found after waiting")
            mok, mwhy = self._motion_ok()
            if not mok:
                self.history.append(f"no rescan/back-up: {mwhy}")
                self._log("recovery: no motion", why=mwhy)
                return self._fail()
            self._status("rescan", 1, 1, f"looking around (turn +-{c.rescan_deg:.0f} deg)")
            r = self._rescan()
            self.history.append(f"rescan: {r}")
            self._sleep(c.settle_s)
            if self._replan():
                return self._done("path found after the rescan")
            mok, mwhy = self._motion_ok()
            if not mok:
                self.history.append(f"no back-up: {mwhy}")
                return self._fail()
            self._status("backup", 1, 1, f"backing up {c.backup_m:.1f} m")
            r = self._backup()
            self.history.append(f"back-up: {r}")
            self._log("recovery: back-up", result=r)
            if r == "ok" or "after" in r:
                self._sleep(c.settle_s)
                if self._replan():
                    return self._done("path found after backing up")
            return self._fail()
        except Aborted as e:
            self._stop_motion()
            if str(e) == "time cap":
                self.history.append(f"time cap {c.total_s:.0f} s")
                self._fail()
            else:
                self._log("recovery: aborted", step=self.step, t=round(self._elapsed(), 1))
        except Exception:
            self._stop_motion()
            log.exception("recovery crashed")
            self.history.append("recovery error")
            self._fail()
        finally:
            self.step = None

    def _done(self, what: str) -> None:
        self._log("recovery: done", result=what, t=round(self._elapsed(), 1), steps=self.history)

    def _fail(self) -> None:
        if self._abort.is_set():
            return
        h = self.host
        cm, pose, goal, width = h.costmap(), h.pose(), h.goal(), h.robot_width()
        spot = blocked_spot(cm, h.last_path(), pose, width) or (None if pose is None else
                                                               (round(pose[0], 2), round(pose[1], 2)))
        need = round(width * 1.1, 2)  # DimOS plans with robot_width x 1.1 (GlobalPlanner._find_wide_path)
        gap = way_width(cm, pose, goal)
        where = f"blocked at ({spot[0]:.1f}, {spot[1]:.1f})" if spot else "blocked"
        if gap is not None and gap < need:
            what = f"the way is at most {gap:.2f} m wide here, the planner needs {need:.2f} m"
            if gap >= 0.36 * 1.1 and width > 0.36:
                what += " (Tight mode plans for 0.40 m)"
        elif gap is not None:
            what = f"no path for a {need:.2f} m wide robot (goal outside the map or behind unknown space?)"
        else:
            what = f"no path for a {need:.2f} m wide robot"
        reason = f"{where}: {what}. Tried: {'; '.join(self.history)}"
        extra = {"blocked_at": {"x": spot[0], "y": spot[1]} if spot else None, "gap_m": gap, "need_m": need,
                 "recovery": {"step": "failed", "steps": list(self.history),
                              "elapsed_s": round(self._elapsed(), 1)}}
        self._log("recovery: failed", reason=reason)
        h.finish_failed(reason, extra)


# --- shared hub host pieces (DimOS connection + sim planner) ---------------------------------------------------

class ProbeWaiter:
    """brake_probe over the hub link: send, wait for brake_probe_result with the same req (thread-safe)."""

    def __init__(self, send: Callable[[dict], None]):
        self._send, self._n, self._lock = send, 0, threading.Lock()
        self._waiting: dict[int, tuple[threading.Event, list]] = {}

    def probe(self, vx: float, vy: float, wz: float, timeout: float, pts: bool = False) -> dict | None:
        with self._lock:
            self._n += 1
            req = self._n
            ev, box = threading.Event(), []
            self._waiting[req] = (ev, box)
        self._send({"t": "brake_probe", "vx": vx, "vy": vy, "wz": wz, "req": req, "pts": pts})
        ev.wait(timeout)
        with self._lock:
            self._waiting.pop(req, None)
        return box[0] if box else None

    def on_result(self, m: dict) -> None:
        with self._lock:
            w = self._waiting.get(m.get("req"))
        if w:
            w[1].append(m)
            w[0].set()


def state_pose(st: dict | None, rx: float, max_age: float = 0.5) -> tuple[float, float, float] | None:
    if not st or time.monotonic() - rx > max_age:
        return None
    p = st.get("pose") or {}
    try:
        return float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))
    except (KeyError, TypeError, ValueError):
        return None


def grid_astar(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
    """8-connected A* over cells < 100 (unknown -1 passable): the sim planner's stand-in for DimOS's A*."""
    h, w = grid.shape
    if not (0 <= goal[0] < w and 0 <= goal[1] < h) or grid[goal[1], goal[0]] >= 100:
        return None
    openq = [(0.0, 0.0, start)]
    g = {start: 0.0}
    parent: dict = {}
    while openq:
        _, gc, cur = heapq.heappop(openq)
        if cur == goal:
            out = [cur]
            while cur in parent:
                cur = parent[cur]
                out.append(cur)
            return out[::-1]
        if gc > g.get(cur, math.inf):
            continue
        cx, cy = cur
        for dx, dy, c in ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.42), (1, -1, 1.42),
                          (-1, 1, 1.42), (-1, -1, 1.42)):
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h) or grid[ny, nx] >= 100:
                continue
            ng = gc + c + (0.5 if grid[ny, nx] < 0 else 0.0)
            if ng < g.get((nx, ny), math.inf):
                g[(nx, ny)] = ng
                parent[(nx, ny)] = cur
                heapq.heappush(openq, (ng + math.hypot(goal[0] - nx, goal[1] - ny), ng, (nx, ny)))
    return None


def inflate(grid: np.ndarray, radius_m: float, res: float) -> np.ndarray:
    """Binary disc inflation of lethal cells (DimOS simple_inflate), numpy only."""
    r = int(math.ceil(radius_m / res))
    occ = grid >= 100
    out = occ.copy()
    h, w = grid.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r or (dx == 0 and dy == 0):
                continue
            src = occ[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            out[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)] |= src
    g = grid.copy()
    g[out] = 100
    return g
