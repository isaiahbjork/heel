"""DimOS side of the hub link (DimOS 0.0.14 API; imports dimos).

Seam: `GO2Connection` (dimos/robot/unitree/go2/connection.py) talks to the dog only through
`self.connection: Go2ConnectionProtocol` (lidar_stream, odom_stream, video_stream, lowstate_stream, move, standup,
...). `make_connection()` picks WebRTC / replay / mujoco from GlobalConfig. We subclass `GO2Connection` and put a
`HubConnection` there instead: the same output ports (lidar, odom, color_image, camera_info, tf) feed the stock
VoxelGridMapper -> CostMapper -> ReplanningAStarPlanner -> MovementManager chain, and `cmd_vel` goes back through
the hub as controller "DimOS". No DimOS file is patched; DimOS never opens a WebRTC link.

`HubGO2Connection` also carries the planner side of the protocol (it owns the only hub session, and DimOS modules
live in separate worker processes):
  hub goal        -> clicked_point (ReplanningAStarPlanner + MovementManager)
  hub cancel_goal -> stop_movement True
  hub tele        -> footprint guard on global_costmap + odom -> tele_out (go2dimos/footprint_guard.py)
  path / goal_reached / global_costmap -> {"t":"dimos"} status + path to the hub, costmap PNG snapshots

Safety: standup / liedown / balance_stand / obstacle-avoidance toggles are no-ops here (stock GO2Connection.start()
stands the dog up; through the hub it must not). Moves are dropped when dry_run is true.
"""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from reactivex import empty
from reactivex.disposable import Disposable
from reactivex.observable import Observable
from reactivex.subject import Subject

from dimos.core.core import rpc
from dimos.core.module import Module
from dimos.core.stream import In, Out
from dimos.msgs.geometry_msgs.PointStamped import PointStamped
from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
from dimos.msgs.geometry_msgs.Quaternion import Quaternion
from dimos.msgs.geometry_msgs.Twist import Twist
from dimos.msgs.geometry_msgs.Vector3 import Vector3
from dimos.msgs.nav_msgs.OccupancyGrid import OccupancyGrid
from dimos.msgs.nav_msgs.Path import Path as NavPath
from dimos.msgs.sensor_msgs.Image import Image, ImageFormat
from dimos.msgs.sensor_msgs.PointCloud2 import PointCloud2
from dimos.robot.unitree.go2.connection import ConnectionConfig, GO2Connection
from dimos.utils.logging_config import setup_logger
from dimos_lcm.std_msgs import Bool, Float64

from go2dimos.hub_link import HubLink
from go2dimos.recovery import ProbeWaiter, Recovery

logger = setup_logger()
ROBOT_WIDTH_M = float(os.environ.get("GO2DIMOS_ROBOT_WIDTH_M", 0.45))  # same env as blueprint.py
TIGHT_WIDTH_M = float(os.environ.get("GO2DIMOS_TIGHT_WIDTH_M", 0.36))
HERE = Path(__file__).resolve().parent


from go2dimos.guard import GUARD  # noqa: E402  (footprint guard, loaded by path)


class HubConnection:
    """Go2ConnectionProtocol over go2hub. Streams are hot Subjects fed by the HubLink thread."""

    def __init__(self, link: HubLink):
        self.link = link
        self._lidar: Subject = Subject()
        self._odom: Subject = Subject()
        self._video: Subject = Subject()
        self.ground_z: float | None = None  # odom z of the floor at start; subtracted so floor = 0 for the mapper
        self.last_pose: tuple[float, float, float, float] | None = None  # x, y, z(floor-relative), yaw
        self.last_pose_rx = 0.0

    # feeds from HubLink ---------------------------------------------------
    def feed_state(self, st: dict) -> None:
        p = st.get("pose") or {}
        bh = st.get("body_height")
        if self.ground_z is None and st.get("link") and isinstance(bh, (int, float)) and 0.05 < bh < 0.6:
            self.ground_z = float(p.get("z", 0.0)) - float(bh)
            logger.info("floor z in odom", ground_z=round(self.ground_z, 3))
        g = self.ground_z or 0.0
        x, y, z, yaw = (float(p.get(k, 0.0)) for k in ("x", "y", "z", "yaw"))
        self.last_pose, self.last_pose_rx = (x, y, z - g, yaw), time.monotonic()
        q = Quaternion.from_euler(Vector3(0.0, 0.0, yaw))
        self._odom.on_next(PoseStamped(ts=time.time(), frame_id="world", position=[x, y, z - g],
                                       orientation=[q.x, q.y, q.z, q.w]))

    def feed_lidar(self, ts: float, pts: np.ndarray) -> None:
        if self.ground_z is None or len(pts) == 0:
            return  # the floor offset is not known yet: a shifted map would put the floor at the wrong height
        pts = pts.astype(np.float64)
        pts[:, 2] -= self.ground_z
        self._lidar.on_next(PointCloud2.from_numpy(pts, frame_id="world", timestamp=time.time()))

    def feed_jpeg(self, jpeg: bytes) -> None:
        import cv2

        arr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            self._video.on_next(Image.from_numpy(arr, format=ImageFormat.BGR, frame_id="camera_optical",
                                                 ts=time.time()))

    # Go2ConnectionProtocol -------------------------------------------------
    def start(self) -> None:
        self.link.start()

    def stop(self) -> None:
        self.link.stop()

    def lidar_stream(self) -> Observable:
        return self._lidar

    def odom_stream(self) -> Observable:
        return self._odom

    def video_stream(self) -> Observable:
        return self._video

    def lowstate_stream(self) -> Observable:
        return empty()

    held_by: Any = None  # a Recovery; while it moves the dog, the planner's own cmd_vel is dropped

    def move(self, twist: Twist, duration: float = 0.0) -> bool:
        if self.held_by is not None and self.held_by.moving:
            return False
        ok = self.link.move(twist.linear.x, twist.linear.y, twist.angular.z)
        self._log_move(ok)
        return ok

    _move_log_t = 0.0
    _move_logged_zero = True

    def _log_move(self, ok: bool) -> None:
        """cmd_vel evidence in dimos.log: once a second while moving, and the first stop after."""
        lm, ln = self.link.last_move, self.link
        if lm is None:
            return
        cmd, out = lm
        zero = not any(cmd)
        now = time.monotonic()
        if zero and self._move_logged_zero:
            return
        if not zero and now - self._move_log_t < 1.0:
            return
        self._move_log_t, self._move_logged_zero = now, zero
        st = ln.state or {}
        vel, br, pose = st.get("vel") or {}, st.get("brake") or {}, st.get("pose") or {}
        # brake / vel / pose: what the hub and the dog did with the command (fail-1640: commanded 0.5 m/s, the dog
        # made ~0.11 m/s and nothing logged why)
        logger.info("cmd_vel", cmd=[round(v, 3) for v in cmd], out=[round(v, 3) for v in out], ok=ok,
                    controller=st.get("controller"), sent=ln.sent_moves, refused=ln.refused_moves,
                    dry=ln.dropped_moves, boosted=ln.boosted_moves,
                    vel=[round(float(vel.get(k) or 0.0), 2) for k in ("vx", "vy", "wz")],
                    brake=[br.get("active"), br.get("dir"), br.get("nearest_m")] if br else None,
                    avoid=st.get("avoid"), tight=st.get("tight"),
                    pose=[round(float(pose.get(k) or 0.0), 2) for k in ("x", "y", "yaw")] if pose else None)

    def stop_movement(self) -> None:
        pass  # the hub's 300 ms lease stops the dog when moves stop

    def _noop(self, what: str) -> bool:
        logger.info("ignored through the hub", call=what)
        return True

    def standup(self) -> bool:
        return self._noop("standup")

    def liedown(self) -> bool:
        return self._noop("liedown")

    def balance_stand(self) -> bool:
        return self._noop("balance_stand")

    def sport_command(self, api_id: int) -> bool:
        return self._noop(f"sport_command {api_id}")

    def set_obstacle_avoidance(self, enabled: bool = True) -> bool:
        return self._noop("set_obstacle_avoidance")

    def set_rage_mode(self, enable: bool) -> bool:
        return self._noop("set_rage_mode")

    def set_light(self, level: int) -> bool:
        return self._noop("set_light")

    def switch_joystick(self, enable: bool = True) -> bool:
        return self._noop("switch_joystick")

    def publish_request(self, topic: str, data: dict) -> dict:
        self._noop(f"publish_request {topic}")
        return {"status": "refused", "message": "go2hub owns the dog link"}


class HubConnectionConfig(ConnectionConfig):
    hub_url: str = os.environ.get("GO2DIMOS_HUB", "http://127.0.0.1:8766")
    hub_code: str | None = os.environ.get("GO2DIMOS_CODE")  # pairing code, needed only for motion
    dry_run: bool = os.environ.get("GO2DIMOS_DRY_RUN", "1") != "0"
    costmap_png_dir: str | None = os.environ.get("GO2DIMOS_COSTMAP_DIR")
    costmap_png_every_s: float = 2.0
    # teleop guard footprint (Go2 body) and reverse cap; see go2dimos/footprint_guard.py
    guard_length: float = 0.70
    guard_width: float = 0.31
    guard_margin: float = 0.05
    guard_reverse_unknown_speed: float = 0.10
    status_hz: float = 1.0


class HubGO2Connection(GO2Connection):
    """GO2Connection whose dog link is go2hub, plus the planner contract (goal/cancel/tele/status)."""

    config: HubConnectionConfig

    global_costmap: In[OccupancyGrid]
    path: In[NavPath]
    goal_reached: In[Bool]
    clicked_point: Out[PointStamped]
    stop_movement: Out[Bool]
    nav_robot_width: Out[Float64]  # -> HubAStarPlanner (blueprint.py): planner width follows the hub's Tight mode

    def __init__(self, **kwargs: Any) -> None:
        Module.__init__(self, **kwargs)  # skip GO2Connection.__init__: it would call make_connection (WebRTC)
        self.link = HubLink(self.config.hub_url, name="DimOS", code=self.config.hub_code,
                            dry_run=self.config.dry_run, video=self.config.camera)
        self.connection = HubConnection(self.link)
        self._lock = threading.Lock()
        self._costmap: OccupancyGrid | None = None
        self._costmap_rx = 0.0
        self._png_t = 0.0
        self._status = "idle"
        self._reason: str | None = None
        self._goal: tuple[float, float] | None = None
        self._path: list[list[float]] = []
        self._sent: tuple | None = None
        self._extra: dict = {}
        self._last_beat = 0.0
        self._tight: bool | None = None
        self._width = ROBOT_WIDTH_M
        self._probe = ProbeWaiter(self.link.send)
        self.recovery = Recovery(_ConnHost(self), on_log=lambda msg, kw: logger.info(msg, **kw))
        self.connection.held_by = self.recovery
        c = self.config
        self._guard_params = GUARD.GuardParams(length=c.guard_length, width=c.guard_width, margin=c.guard_margin,
                                               reverse_unknown_speed=c.guard_reverse_unknown_speed)
        self.link.on_state = self._on_state
        self.link.on_lidar = self.connection.feed_lidar
        self.link.on_jpeg = self.connection.feed_jpeg if c.camera else None
        self.link.on_msg = self._on_hub_msg

    @rpc
    def start(self) -> None:
        super().start()  # wires lidar/odom/video/cmd_vel; standup()/balance_stand() are no-ops on HubConnection
        self.register_disposable(Disposable(self.global_costmap.subscribe(self._on_costmap)))
        self.register_disposable(Disposable(self.path.subscribe(self._on_path)))
        self.register_disposable(Disposable(self.goal_reached.subscribe(self._on_goal_reached)))
        logger.info("HubGO2Connection up", hub=self.config.hub_url, dry_run=self.config.dry_run)

    # hub -> DimOS ------------------------------------------------------------
    def _on_state(self, st: dict) -> None:
        self.connection.feed_state(st)
        tight = bool(st.get("tight"))
        if tight != self._tight:
            self._tight = tight
            self._width = TIGHT_WIDTH_M if tight else ROBOT_WIDTH_M
            logger.info("planner width", tight=tight, robot_width=self._width)
            try:
                self.nav_robot_width.publish(Float64(data=self._width))  # applies from the next plan / replan
            except Exception:
                logger.warning("planner width publish failed", exc_info=True)
        now = time.monotonic()
        if now - self._last_beat >= 1.0 / self.config.status_hz:
            self._send_status(force=True)

    def _on_hub_msg(self, m: dict) -> None:
        t = m.get("t")
        if t == "hello_ack":
            logger.info("hub hello_ack", role=m.get("role"))
            self._send_status(force=True)
        elif t == "goal":
            x, y = float(m["x"]), float(m["y"])
            self.recovery.new_goal()
            with self._lock:
                self._goal, self._path = (x, y), []
            self._set("planning", None)
            self.clicked_point.publish(PointStamped(ts=time.time(), frame_id="world", x=x, y=y, z=0.0))
            # no take_control: in Drive the hub gives DimOS control with the goal (PROTOCOL.md "Control rules v2" R2)
        elif t == "cancel_goal":
            self._cancel(m.get("reason") or "cancelled")
        elif t == "brake_probe_result":
            self._probe.on_result(m)
        elif t == "tele":
            self._on_tele(m)

    def _cancel(self, reason: str) -> None:
        self.recovery.abort(reason)  # stick touch, Stop, Kill, fall, mode switch, cancel: no recovery motion after
        self.stop_movement.publish(Bool(data=True))
        with self._lock:
            had_goal = self._goal is not None
            self._goal, self._path = None, []
        if had_goal or self._status != "idle":
            self._set("idle", reason)

    def _on_tele(self, m: dict) -> None:
        vx, vy, wz = (float(m.get(k, 0.0)) for k in ("vx", "vy", "wz"))
        if self._goal is not None and (vx or vy or wz):
            self._cancel("pilot")  # like MovementManager: teleop cancels navigation
        r = self.guard(vx, vy, wz)
        if r.reason != getattr(self, "_guard_reason", None):
            self._guard_reason = r.reason
            logger.info("teleop guard", cmd=(round(vx, 2), round(vy, 2), round(wz, 2)), scale=round(r.scale, 2),
                        free=round(r.free_distance, 2) if r.free_distance != float("inf") else None, reason=r.reason)
        self.link.send({"t": "tele_out", "seq": m.get("seq"), "vx": r.vx, "vy": r.vy, "wz": r.wz,
                        "scale": round(r.scale, 3), "reason": r.reason})

    def guard(self, vx: float, vy: float, wz: float):
        with self._lock:
            cm = self._costmap
        pose, rx = self.connection.last_pose, self.connection.last_pose_rx
        if cm is None:
            return GUARD.GuardResult(0.0, 0.0, 0.0, 0.0, 0.0, "no costmap yet")
        if pose is None or time.monotonic() - rx > 0.5:
            return GUARD.GuardResult(0.0, 0.0, 0.0, 0.0, 0.0, "odometry stale")
        o = cm.origin.position
        return GUARD.check_twist(vx, vy, wz, (pose[0], pose[1], pose[3]), cm.grid, (o.x, o.y), cm.resolution,
                                 self._guard_params)

    # DimOS -> hub ------------------------------------------------------------
    def _on_costmap(self, cm: OccupancyGrid) -> None:
        with self._lock:
            self._costmap, self._costmap_rx = cm, time.monotonic()
        d = self.config.costmap_png_dir
        if d and time.monotonic() - self._png_t >= self.config.costmap_png_every_s:
            self._png_t = time.monotonic()
            try:
                write_costmap_png(cm, Path(d) / "costmap_latest.png", self.connection.last_pose, self._goal,
                                  self._path)
            except Exception:
                logger.warning("costmap png failed", exc_info=True)

    def _on_path(self, p: NavPath) -> None:
        pts = [[round(ps.position.x, 3), round(ps.position.y, 3)] for ps in p.poses]
        if len(pts) > 200:
            idx = np.linspace(0, len(pts) - 1, 200).astype(int)
            pts = [pts[i] for i in idx]
        with self._lock:
            active = self._goal is not None
            self._path = pts if active else []
        if not active:
            return
        if pts:
            self._path_t = time.monotonic()
            self.recovery.plan_result(True)
            self._set("driving", None)
        elif self._status in ("driving", "planning"):
            # The planner clears the path for a few ms on every replan: report "blocked" only if no new
            # path follows within 0.5 s, so clients do not flicker.
            t_empty = time.monotonic()

            def later():
                if self._goal is not None and getattr(self, "_path_t", 0.0) < t_empty and not self.recovery.active:
                    self._set("blocked", "replanning")
            threading.Timer(0.5, later).start()
        if pts and self.config.costmap_png_dir and self._costmap is not None:
            write_costmap_png(self._costmap, Path(self.config.costmap_png_dir) / "plan_latest.png",
                              self.connection.last_pose, self._goal, pts)

    def _on_goal_reached(self, msg: Bool) -> None:
        with self._lock:
            if self._goal is None:
                return
        if msg.data:
            self.recovery.abort("arrived")
        else:
            self._snapshot("giveup")
            if self.recovery.begin("planner gave up"):
                return  # the goal stays active (status blocked) while the recovery waits / rescans / backs up
        with self._lock:
            self._goal, self._path = None, []
        self._set("arrived" if msg.data else "failed", None if msg.data else "planner gave up")

    def _finish_failed(self, reason: str, extra: dict) -> None:
        with self._lock:
            if self._goal is None:
                return
            self._goal = None  # keep _path: the app can draw where it was going
        self._snapshot("failed")
        self._set("failed", reason, extra)
        with self._lock:
            self._path = []

    def _snapshot(self, tag: str) -> None:
        """Costmap PNG at a give-up / failure (fail-1640 lost the map the planner saw: costmap_latest is
        overwritten every 2 s). Keeps the newest 20."""
        d, cm = self.config.costmap_png_dir, self._costmap
        if not d or cm is None:
            return
        try:
            out = Path(d) / "events" / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}.png"
            write_costmap_png(cm, out, self.connection.last_pose, self._goal, self._path)
            old = sorted(out.parent.glob("*.png"))[:-20]
            for f in old:
                f.unlink(missing_ok=True)
            logger.info("costmap snapshot", file=str(out))
        except Exception:
            logger.warning("costmap snapshot failed", exc_info=True)

    def _set(self, status: str, reason: str | None, extra: dict | None = None) -> None:
        self._status, self._reason, self._extra = status, reason, extra or {}
        logger.info("dimos status", status=status, reason=reason)
        self._send_status(force=True)

    def _send_status(self, force: bool = False) -> None:
        with self._lock:
            goal, path, rx, cm = self._goal, list(self._path), self._costmap_rx, self._costmap
        pose_fresh = self.connection.last_pose is not None and time.monotonic() - self.connection.last_pose_rx < 0.5
        msg = {"t": "dimos", "status": self._status, "goal": {"x": goal[0], "y": goal[1]} if goal else None,
               "path": path, "dry_run": self.config.dry_run, "guard": cm is not None and pose_fresh,
               "reason": self._reason, "map_age_s": round(time.monotonic() - rx, 2) if rx else None,
               "robot_width": self._width, "ts": time.time(), **self._extra}
        key = (msg["status"], msg["reason"], str(goal), len(path), msg["guard"])
        if force or key != self._sent:
            self._sent, self._last_beat = key, time.monotonic()
            self.link.send(msg)

    @rpc
    def stop(self) -> None:
        self._cancel("dimos stopped")
        super().stop()


class _ConnHost:
    """recovery.Host on HubGO2Connection: moves via the hub link, replans by re-sending the goal to the planner."""

    name = "DimOS"

    def __init__(self, c: "HubGO2Connection"):
        self.c = c

    def pose(self):
        lp, rx = self.c.connection.last_pose, self.c.connection.last_pose_rx
        if lp is None or time.monotonic() - rx > 0.5:
            return None
        return lp[0], lp[1], lp[3]

    def hub_state(self):
        return self.c.link.state

    def move(self, vx, vy, wz):
        return self.c.link.move(vx, vy, wz)

    def replan(self):
        g = self.c._goal
        if g is not None:
            self.c.clicked_point.publish(PointStamped(ts=time.time(), frame_id="world", x=g[0], y=g[1], z=0.0))

    def costmap(self):
        cm = self.c._costmap
        if cm is None:
            return None
        o = cm.origin.position
        return cm.grid, (o.x, o.y), cm.resolution

    def brake_probe(self, vx, vy, wz, timeout, pts=False):
        return self.c._probe.probe(vx, vy, wz, timeout, pts)

    def robot_width(self):
        return self.c._width

    def goal(self):
        return self.c._goal

    def last_path(self):
        return list(self.c._path)

    def status(self, status, reason, extra):
        self.c._set(status, reason, extra)

    def finish_failed(self, reason, extra):
        self.c._finish_failed(reason, extra)


def write_costmap_png(cm: OccupancyGrid, out: Path, pose, goal, path, scale: int = 4) -> Path:
    """Costmap snapshot: free dark grey, unknown black, cost ramp to lethal red; robot, goal and path drawn."""
    import cv2

    g = cm.grid
    img = np.zeros((*g.shape, 3), np.uint8)
    img[g == 0] = (60, 60, 60)
    cost = (g > 0) & (g < 100)
    img[cost] = np.stack([np.zeros(cost.sum()), (g[cost] * 1.5).astype(np.uint8), np.full(cost.sum(), 200)], 1)
    img[g >= 100] = (40, 40, 230)
    img = cv2.resize(img[::-1], (g.shape[1] * scale, g.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    o, res, h = cm.origin.position, cm.resolution, g.shape[0]

    def px(x, y):
        return int((x - o.x) / res * scale), int((h - (y - o.y) / res) * scale)
    if path:
        cv2.polylines(img, [np.array([px(*p) for p in path], np.int32)], False, (255, 255, 255), 2)
    if goal:
        cv2.circle(img, px(*goal), 8, (80, 220, 80), 2)
    if pose:
        x, y, _, yaw = pose
        cv2.circle(img, px(x, y), 6, (255, 200, 0), -1)
        cv2.line(img, px(x, y), px(x + 0.5 * math.cos(yaw), y + 0.5 * math.sin(yaw)), (255, 200, 0), 2)
    cv2.putText(img, f"{g.shape[1]}x{h} @ {res:.2f} m  occ {int((g >= 100).sum())}  {time.strftime('%H:%M:%S')}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out
