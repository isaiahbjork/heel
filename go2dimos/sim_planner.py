"""Sim planner for the stuck-recovery tests: DimOS's planner behaviour without DimOS, on the hub's sim dog.

Speaks the planner contract over the same HubLink DimOS uses and runs the same go2dimos.recovery.Recovery. The
planning mirrors DimOS 0.0.14's ReplanningAStarPlanner closely enough for the recovery paths:
- costmap from the hub's LiDAR frames (5 cm; per touched column: occupied if a point sits 0.15-0.7 m above the
  floor, else free; columns never touched stay unknown), like VoxelGridMapper(carve_columns) + CostMapper simple;
- A* on lethal cells inflated by robot_width x 1.1 / 2 with the 0.4 m start disc cleared (GlobalPlanner);
- path following; "obstacle ahead" = a lethal cell within robot_width / 2 of the next 3 m of path -> stop and
  replan once; no path -> give up (goal_reached False in DimOS) -> Recovery.begin().
Tests only (go2dimos/tests/test_recovery_sim.py); never pointed at a real dog's hub.

  .venv-cam/bin/python -m go2dimos.sim_planner --hub http://127.0.0.1:8790 --drive
"""
from __future__ import annotations

import argparse
import logging
import math
import threading
import time

import numpy as np

from go2dimos.hub_link import HubLink
from go2dimos.recovery import ProbeWaiter, Recovery, RecoveryConfig, grid_astar, inflate, state_pose, wrap

log = logging.getLogger("go2dimos.sim_planner")


class SimPlanner:
    def __init__(self, hub_url: str, drive: bool = True, width: float = 0.45, tight_width: float = 0.36,
                 origin=(-4.0, -4.0), size_m=(16.0, 8.0), res: float = 0.05, cfg: RecoveryConfig | None = None):
        self.link = HubLink(hub_url, name="DimOS", dry_run=not drive, video=False, lidar_full=True)
        self.drive = drive
        self.base_width, self.tight_width, self.width = width, tight_width, width
        self.res, self.origin = res, origin
        self.grid = np.full((int(size_m[1] / res), int(size_m[0] / res)), -1, np.int8)
        self.lock = threading.RLock()
        self.st: dict | None = None
        self.st_rx = 0.0
        self.goal: tuple[float, float] | None = None
        self.path: list[list[float]] = []
        self.status_s, self.reason, self.extra = "idle", None, {}
        self.events: list[tuple[float, str, str | None]] = []  # (t, status, reason) for tests
        self.recovery_log: list[tuple[str, dict]] = []
        self._probe = ProbeWaiter(self.link.send)
        self.recovery = Recovery(_SimHost(self), cfg, on_log=self._rlog)
        self._run = threading.Event()
        self._beat = 0.0
        self.link.on_state = self._on_state
        self.link.on_lidar = self._on_lidar
        self.link.on_msg = self._on_msg

    def _rlog(self, msg, kw):
        self.recovery_log.append((msg, kw))
        log.info("%s %s", msg, kw)

    # lifecycle --------------------------------------------------------------------------------------------------
    def start(self):
        self.link.start()
        self._run.set()
        threading.Thread(target=self._drive_loop, name="sim-planner", daemon=True).start()

    def stop(self):
        self._run.clear()
        self.recovery.abort("stopped")
        self.link.stop()

    # hub -> planner ---------------------------------------------------------------------------------------------
    def _on_state(self, st):
        self.st, self.st_rx = st, time.monotonic()
        w = self.tight_width if st.get("tight") else self.base_width
        if w != self.width:
            self.width = w
        if time.monotonic() - self._beat > 1.0:
            self._send_status()

    def _on_lidar(self, ts, pts):
        st = self.st or {}
        p = st.get("pose") or {}
        gz = float(p.get("z", 0.0)) - float(st.get("body_height") or 0.31)
        cx = np.floor((pts[:, 0] - self.origin[0]) / self.res).astype(int)
        cy = np.floor((pts[:, 1] - self.origin[1]) / self.res).astype(int)
        h, w = self.grid.shape
        ok = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
        cx, cy, z = cx[ok], cy[ok], pts[ok, 2] - gz
        obst = (z > 0.15) & (z < 0.7)
        with self.lock:
            self.grid[cy, cx] = 0
            self.grid[cy[obst], cx[obst]] = 100

    def _on_msg(self, m):
        t = m.get("t")
        if t == "goal":
            self.recovery.new_goal()
            with self.lock:
                self.goal, self.path = (float(m["x"]), float(m["y"])), []
            self._set("planning", None)
            threading.Thread(target=self._plan_and_go, daemon=True).start()
        elif t == "cancel_goal":
            self.recovery.abort(m.get("reason") or "cancelled")
            with self.lock:
                had = self.goal is not None
                self.goal, self.path = None, []
            if had:
                self._set("idle", m.get("reason") or "cancelled")
        elif t == "brake_probe_result":
            self._probe.on_result(m)
        elif t == "hello_ack":
            self._send_status()

    # status -----------------------------------------------------------------------------------------------------
    def _set(self, status, reason, extra=None):
        self.status_s, self.reason, self.extra = status, reason, extra or {}
        self.events.append((time.monotonic(), status, reason))
        log.info("status %s (%s)", status, reason)
        self._send_status()

    def _send_status(self):
        self._beat = time.monotonic()
        g = self.goal
        self.link.send({"t": "dimos", "status": self.status_s, "goal": {"x": g[0], "y": g[1]} if g else None,
                        "path": self.path[::2], "dry_run": not self.drive, "guard": True, "reason": self.reason,
                        "map_age_s": 0.1, "robot_width": self.width, "ts": time.time(), **self.extra})

    # planning ---------------------------------------------------------------------------------------------------
    def pose(self):
        return state_pose(self.st, self.st_rx)

    def costmap(self):
        with self.lock:
            return self.grid.copy(), self.origin, self.res

    def plan(self) -> list[list[float]] | None:
        p, g = self.pose(), self.goal
        if p is None or g is None:
            return None
        grid, (ox, oy), res = self.costmap()
        infl = inflate(grid, self.width * 1.1 / 2, res)
        h, w = grid.shape
        sx, sy = int((p[0] - ox) / res), int((p[1] - oy) / res)
        gx, gy = int((g[0] - ox) / res), int((g[1] - oy) / res)
        r = int(0.4 / res)
        yy, xx = np.ogrid[:h, :w]
        disc = ((yy - sy) ** 2 + (xx - sx) ** 2 <= r * r) & (grid < 100)
        infl[disc] = np.where(infl[disc] >= 100, 99, infl[disc])
        cells = grid_astar(infl, (sx, sy), (gx, gy))
        if not cells:
            return None
        return [[round(ox + (cx + 0.5) * res, 3), round(oy + (cy + 0.5) * res, 3)] for cx, cy in cells[::2]] + [list(g)]

    def _plan_and_go(self):
        path = self.plan()
        with self.lock:
            if self.goal is None:
                return
            self.path = path or []
        if path:
            self.recovery.plan_result(True)
            self._set("driving", None)
        else:
            self._give_up("no path")

    def _give_up(self, why):
        log.info("planner gave up: %s", why)
        if self.recovery.begin("planner gave up"):
            return
        with self.lock:
            self.goal, self.path = None, []
        self._set("failed", "planner gave up")

    def finish_failed(self, reason, extra):
        with self.lock:
            if self.goal is None:
                return
            self.goal = None
        self._set("failed", reason, extra)
        with self.lock:
            self.path = []

    def _obstacle_ahead(self, path, i0) -> bool:
        grid, (ox, oy), res = self.costmap()
        h, w = grid.shape
        r = int(math.ceil(self.width / 2 / res))
        walked = 0.0
        for i in range(i0, len(path)):
            if i > i0:
                walked += math.dist(path[i], path[i - 1])
            if walked > 3.0:
                break
            cx, cy = int((path[i][0] - ox) / res), int((path[i][1] - oy) / res)
            sub = grid[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
            if np.any(sub >= 100):
                return True
        return False

    def _drive_loop(self):
        while self._run.is_set():
            time.sleep(0.1)
            with self.lock:
                path, goal = list(self.path), self.goal
            if not path or goal is None or self.recovery.active:
                continue
            p = self.pose()
            if p is None:
                continue
            if math.hypot(goal[0] - p[0], goal[1] - p[1]) < 0.25:
                self.link.move(0.0, 0.0, 0.0)
                with self.lock:
                    self.goal, self.path = None, []
                self._set("arrived", None)
                continue
            d = [math.hypot(q[0] - p[0], q[1] - p[1]) for q in path]
            i = int(np.argmin(d))
            if self._obstacle_ahead(path, i):
                self.link.move(0.0, 0.0, 0.0)
                log.info("obstacle ahead, replanning")
                with self.lock:
                    self.path = []
                self._plan_and_go()
                continue
            j = next((k for k in range(i, len(path)) if d[k] >= 0.5), len(path) - 1)
            err = wrap(math.atan2(path[j][1] - p[1], path[j][0] - p[0]) - p[2])
            if abs(err) > 0.7:
                self.link.move(0.0, 0.0, math.copysign(0.6, err))
            else:
                self.link.move(0.4, 0.0, max(-0.8, min(0.8, 1.5 * err)))


class _SimHost:
    name = "DimOS"

    def __init__(self, s: SimPlanner):
        self.s = s

    def pose(self):
        return self.s.pose()

    def hub_state(self):
        return self.s.st

    def move(self, vx, vy, wz):
        return self.s.link.move(vx, vy, wz)

    def replan(self):
        threading.Thread(target=self.s._plan_and_go, daemon=True).start()

    def costmap(self):
        return self.s.costmap()

    def brake_probe(self, vx, vy, wz, timeout, pts=False):
        return self.s._probe.probe(vx, vy, wz, timeout, pts)

    def robot_width(self):
        return self.s.width

    def goal(self):
        return self.s.goal

    def last_path(self):
        return list(self.s.path)

    def status(self, status, reason, extra):
        self.s._set(status, reason, extra)

    def finish_failed(self, reason, extra):
        self.s.finish_failed(reason, extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", default="http://127.0.0.1:8790")
    ap.add_argument("--drive", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    sp = SimPlanner(a.hub, drive=a.drive)
    sp.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        sp.stop()


if __name__ == "__main__":
    main()
