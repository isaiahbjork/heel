"""go2hub server: holds the one dog link, shares it over HTTP / WebSocket.

Contract: docs/PROTOCOL.md ("Contract"). Endpoints:
  GET /health        {link, dog_ip, clients, controller, estop, fps_video, ...}
  GET /video.mjpeg   multipart JPEG, at most 15 fps
  GET /snapshot.jpg  latest JPEG
  WS  /ws            state JSON 10 Hz, binary LiDAR ~5 Hz, control messages in
  GET /map/cloud     merged site map for the phone's 3D view (go2view3d) and the cockpit; ?saved=<name> previews
  GET /dimos         the supervised DimOS process (go2view3d, go2hub/dimosproc.py)
  /cameras/...       external fixed cameras (go2hub/cameras.py, PROTOCOL.md "External cameras (contract v1)")
"""
import base64
import asyncio
import copy
from pathlib import Path
import json
import logging
import math
import threading
import time
import uuid

import numpy as np

from aiohttp import WSMsgType, web

from . import config, lidar
from .actions import Actions
from .agenthook import AgentHook
from .brake import Brake
from .fall import FallDetector
from .link import read_joints
from .memory import Memory
from .phonescan import PhoneScan, come_to_me_goal
from .sitemap import NAME_RE as SAVED_NAME_RE, SiteMap, compose, inverse
from .safety import Safety

log = logging.getLogger("go2hub")

STATE_HZ = 10.0
GRID_HZ = 2.0
LIDAR_HZ = 5.0
TICK_S = 0.02
STALE_S = 1.0
JOINTS_STALE_S = 3.0  # state.joints goes null when the last lowstate with motor_state is older than this
TELE_WAIT_S = 0.10  # planner teleop guard: answer within this, else the brake
GUARD_HOLD_S = 0.30  # a DimOS-guarded twist bypasses the brake this long (covers lease resends)
MAP_CHECK_S = 0.5  # merged-map frame to the planner: on change, at most 2 Hz
MAP_REFRESH_S = 10.0  # and a refresh
CLOUD_TTL_S = 3.0  # GET /map/cloud answer reused this long while the map version is unchanged (live layer grows)
CLOUD_SAVED_TTL_S = 30.0
PRIOR_DOG_CLEAR_M = 0.8  # no map points this close to the dog (the phone scanned the dog itself)
PLANNER_IDLE_RELEASE_S = 3.0  # DimOS holds control with no active goal this long after a goal -> released (R3)
ACTIVE = ("planning", "driving", "blocked")


def _yaw_from_quat(q):
    x, y, z, w = (float(q.get(k, 0.0)) for k in ("x", "y", "z", "w"))
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _finite(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def guard_ok(inp, out) -> bool:
    """The planner may only shrink a move: |out| <= |in| per axis, same sign (or zero)."""
    for a, b in zip(inp, out):
        if b is None or abs(b) > abs(a) + 1e-6 or (b != 0 and a * b < 0):
            return False
    return True


class RateMeter:
    def __init__(self, window=2.0):
        self.window, self.t, self.n, self.rate = window, time.monotonic(), 0, 0.0

    def current(self) -> float:
        """Rate, or 0 when nothing arrived for two windows (link dropped)."""
        return 0.0 if time.monotonic() - self.t > 2 * self.window else self.rate

    def hit(self, k=1):
        self.n += k
        now = time.monotonic()
        if now - self.t >= self.window:
            self.rate = self.n / (now - self.t)
            self.t, self.n = now, 0


class WsClient:
    def __init__(self, ws):
        self.ws = ws
        self.cid = uuid.uuid4().hex[:8]
        self.q: asyncio.Queue = asyncio.Queue(maxsize=16)
        self.dropped = 0
        self.lidar_full = False  # planner asked for uncapped LiDAR frames
        self.lite = False  # hello lite:true (phone scan socket): no binary LiDAR, no grid

    def push(self, item):
        if self.q.full():
            try:
                self.q.get_nowait()
                self.dropped += 1
            except asyncio.QueueEmpty:
                pass
        self.q.put_nowait(item)


class Hub:
    """Sink for a link + the HTTP/WS app. `link` is set after construction."""

    def __init__(self, mode="real", pair_code=None, brake=True, prior=True):
        self.mode = mode
        self.link = None
        self.brake = Brake() if brake else None
        self.safety = Safety(self._send, time.monotonic, pair_code=pair_code,
                             limiter=self._limit if brake else None, resend_s=0.05)
        self.pts = None  # latest decoded cloud, odom frame (full, not capped)
        self.pts_t = 0.0  # monotonic time it arrived
        self.ws_clients: dict[str, WsClient] = {}
        self.sport = None
        self.sport_t = 0.0
        self.pose_msg = None
        self.pose_t = 0.0
        self.battery = None
        self.joints, self.joints_t = None, None  # 12 rad, LowState motor order; monotonic time of last good read
        self.transport_up = False
        self.jpeg = None
        self.jpeg_seq = 0
        self.jpeg_cond = asyncio.Condition()
        self.lidar_latest = None  # (ts, meta, raw)
        self.lidar_sent_ts = None
        self.lidar_points = 0
        self.m_video = RateMeter()
        self.m_lidar_in = RateMeter()
        self.m_lidar_out = RateMeter()
        self.m_state = RateMeter()
        self.fall_det = FallDetector()
        self.stance: dict | None = None
        self._stance_pending = True
        # DimOS planner (PROTOCOL.md "DimOS planner")
        self.planner: str | None = None
        self.dimos_last: dict | None = None
        self.goal_id = 0
        self.goal_granted_at = 0.0  # monotonic time control last went to the planner on a goal (R2)
        self.planner_dropped = 0  # planner moves dropped at the hub in Plan mode
        self.tele_seq = 0
        self.tight = False
        self.tele_pending: dict[int, tuple[str, tuple, float]] = {}
        self.guard_src: str | None = None
        self.guard_until = 0.0
        self._tasks = []
        self._streams: set[asyncio.Task] = set()  # open /video.mjpeg and /ws handlers, cancelled on shutdown
        self.actions = Actions(self)  # sport-command catalog + {"t":"action"} (go2hub/actions.py)
        # phone scan / alignment / phone goals (PROTOCOL.md "Phone scan, alignment, go-to"; go2hub/phonescan.py)
        self.phone = PhoneScan()
        self._bg_tasks: set = set()
        self._scan_lock = asyncio.Lock()
        self.phone_cids: set[str] = set()
        self._phone_sent_version = 0
        self._icp_task: asyncio.Task | None = None
        # merged site map (PROTOCOL.md "Merged site map"): phone base + dog live, live wins every frame
        self.prior_on = prior  # feed the planner the merged map
        self.map = SiteMap()
        self.map_lock = threading.Lock()
        self._cloud_lock = asyncio.Lock()
        self._cloud_cache: dict = {}  # key -> (map version, monotonic time, JSON body); see h_map_cloud
        self._map_sent = (-1, 0.0)  # (version sent to the planner, time)
        self._planner_fresh = False
        self._base_phone_version = -1  # phone alignment version whose scan is already in base
        self._map_status_version = -1
        self._map_task: asyncio.Task | None = None
        # supervised DimOS process (PROTOCOL.md "DimOS lifecycle"; go2hub/dimosproc.py), set by __main__
        self.dimos_proc = None
        # camera memory: frame store + embeddings, coverage grid, tagged places (go2hub/memory.py)
        self.memory = Memory(self)
        from .camviews import CamViews
        from .memory import MEM_DIR
        self.camviews = CamViews(self, MEM_DIR)  # learned fixed-camera view points, kept across restarts (go2escape)
        # Claude agent relay (PROTOCOL.md "Memory + agent"; go2hub/agenthook.py); agent.proc set by __main__
        self.agent = AgentHook(self)
        from .personcues import PersonCues
        self.cues = PersonCues(self)  # person detector on the dog-mounted cameras while a task runs (go2live)
        from .cameras import Cameras
        from .reports import Reports
        self.reports = Reports(self)  # per-task report bundles (go2hub/reports.py)
        self.cameras = Cameras(self)  # external fixed cameras (PROTOCOL.md "External cameras (contract v1)")
        from .rider import Rider
        self.rider = Rider(self)  # phone on the dog's back: camera, mic, speaker (PROTOCOL.md "Rider phone (v1)")
        from .dogaudio import DogAudio
        self.audio = DogAudio(self)  # two-way dog audio: listen / talk (PROTOCOL.md "Dog audio (v1)")
        self.watch_proc = None  # go2hub.watchproc.WatchProc (set by __main__ with --watch on)

    # sink --------------------------------------------------------------------
    def on_topic(self, ts, topic, data):
        if topic == "rt/lf/sportmodestate":
            self.sport, self.sport_t = data, time.monotonic()
            self._check_fall(data)
            self.m_state.hit()
        elif topic == "rt/utlidar/robot_pose":
            self.pose_msg, self.pose_t = data, time.monotonic()
        elif topic == "rt/lowstate":  # full-rate LowState: not subscribed by default (config.TOPICS_STATE); joints only
            q = read_joints(data)
            if q is not None:
                self.joints, self.joints_t = q, time.monotonic()
        elif topic == "rt/lf/lowstate":
            try:
                self.battery = data["bms_state"]["soc"]
            except (KeyError, TypeError):
                pass
            q = read_joints(data)
            if q is not None:
                self.joints, self.joints_t = q, time.monotonic()

    def on_lidar(self, ts, meta, raw):
        self.lidar_latest = (ts, meta, raw)
        self.lidar_rx_mono = time.monotonic()
        self.m_lidar_in.hit()

    def on_video(self, ts, jpeg):
        self.jpeg = jpeg
        self.jpeg_seq += 1
        self.m_video.hit()
        self.memory.on_video(jpeg)
        self.cues.feed("dog", jpeg, name="dog camera")
        asyncio.get_running_loop().create_task(self._notify_video())

    async def _notify_video(self):
        async with self.jpeg_cond:
            self.jpeg_cond.notify_all()

    def on_link(self, up):
        if up and not self.transport_up:
            self._stance_pending = True
        self.transport_up = up
        if not up:
            self.safety.set_link(False)
        self.actions.on_link_up() if up else self.actions.on_link_down()

    def _send(self, name, params):
        self.fall_det.commanded(name, time.monotonic())
        if self.link is not None:
            try:
                self.link.send(name, params)
            except Exception:
                log.warning("send %s failed", name, exc_info=True)

    def _check_fall(self, data) -> None:
        """Every sportmodestate, with or without clients (PROTOCOL.md "fall auto-kill")."""
        if self._stance_pending:
            self._stance_pending = False
            self.stance = self.fall_det.stance_report(data)
            log.info("stance at link-up: %s", self.stance)
            if self.stance.get("warning"):
                log.warning("stance: %s", self.stance["warning"])
        if self.actions.fall_check_suspended():
            # A commanded trick (flip, handstand, roll over, sit...) tilts the body on purpose (PROTOCOL.md "Actions catalog").
            self.fall_det.tilt_since = None
            return
        rec = self.fall_det.update(data, time.monotonic())
        if rec is None or self.safety.fallen:
            return
        rec["ts"] = time.time()
        log.warning("FALL detected (%s): tilt %s deg (%s, on_back %s), roll %.1f deg, pitch %.1f deg, quat wxyz %s, "
                    "body_height %s, mode %s -> StopMove + Damp", rec["reason"], rec["tilt_deg"], rec["tilt_src"],
                    rec["on_back"], rec["roll_deg"], rec["pitch_deg"], rec["quat"], rec["body_height"], rec["mode"])
        self.safety.do_fall(rec)
        self._relay_cancel(None, "fall")
        self.agent.cancel(None, "fall")  # ends the agent's task; its later goals/turns are refused

    # derived state -----------------------------------------------------------
    def link_ok(self) -> bool:
        return self.transport_up and self.sport is not None and time.monotonic() - self.sport_t < STALE_S

    def current_pose(self):
        """(pose dict, fresh) in odom: robot_pose if fresh, else sportmodestate."""
        s = self.sport or {}
        p = (self.pose_msg or {}).get("pose") if isinstance(self.pose_msg, dict) else None
        if p and time.monotonic() - self.pose_t < 0.5:
            pos = p.get("position", {})
            return {"x": float(pos.get("x", 0)), "y": float(pos.get("y", 0)), "z": float(pos.get("z", 0)),
                    "yaw": _yaw_from_quat(p.get("orientation", {}))}, True
        if s:
            pos = s.get("position") or [0, 0, 0]
            rpy = (s.get("imu_state") or {}).get("rpy") or [0, 0, 0]
            return {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]), "yaw": float(rpy[2])}, \
                time.monotonic() - self.sport_t < 0.5
        return {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}, False

    def _ground_z(self, pose) -> float:
        bh = (self.sport or {}).get("body_height")
        bh = float(bh) if isinstance(bh, (int, float)) and 0.05 < bh < 0.6 else 0.31
        return pose["z"] - bh

    def _brake_update(self):
        pose, fresh = self.current_pose()
        self.brake.update(self.pts, self.pts_t, pose if fresh else None, self._ground_z(pose), time.monotonic())

    def _limit(self, vx, vy, wz):
        if self.guard_src == "dimos" and time.monotonic() < self.guard_until:
            return vx, vy, wz  # DimOS's teleop guard already clamped this twist against its costmap
        self._brake_update()
        if self.safety.controller != self.planner:
            self.guard_src = "brake"
        return self.brake.limit(vx, vy, wz)

    def state_msg(self) -> dict:
        self.audio.tick()
        s = self.sport or {}
        pose, _ = self.current_pose()
        if self.brake is not None and not self.safety.moving:
            self._brake_update()
            self.brake.limit(0.0, 0.0, 0.0)  # idle: show the nearest obstacle, active false
        v = s.get("velocity") or [0, 0, 0]
        rpy = (s.get("imu_state") or {}).get("rpy")
        rpy = [round(float(a), 4) for a in rpy] if isinstance(rpy, list) and len(rpy) == 3 and all(
            isinstance(a, (int, float)) and math.isfinite(a) for a in rpy) else None
        jage = None if self.joints_t is None else time.monotonic() - self.joints_t
        return {
            "t": "state",
            "pose": pose,
            "rpy": rpy,
            "joints": self.joints if jage is not None and jage < JOINTS_STALE_S else None,
            "joints_age": None if jage is None else round(jage, 2),
            "vel": {"vx": float(v[0]), "vy": float(v[1]), "wz": float(s.get("yaw_speed", 0.0) or 0.0)},
            "mode": s.get("mode"),
            "body_height": s.get("body_height"),
            "battery_pct": self.battery,
            "temps": getattr(self.link, "temps", None),
            "link": self.link_ok(),
            "controller": self.safety.controller_name(),
            "estop": self.safety.estop,
            "dog_link": self.link.link_stats() if self.link is not None else None,
            "avoid": getattr(self.link, "avoid", None),
            "brake": self.brake.info.as_dict() if self.brake is not None else None,
            "dimos": self.dimos_summary(),
            "guard_src": self.guard_src,
            "tight": self.tight,
            "stop": self.safety.stopped,
            "fallen": self.safety.fallen,
            "fall": self.safety.fall if self.safety.fallen else None,
            "stance": self.stance,
            "phone": self.phone.summary(),
            "map": self.map.summary(),
            "memory": self.memory.summary(),
            "cues": self.cues.summary(),
            "dimos_proc": self.dimos_info(),
            "agent": self.agent.summary(),
            "cameras": self.cameras.summary(),
            "riders": self.rider.summary(),
            "audio_sources": self.audio.summary_sources(),
            "audio_sinks": self.audio.summary_sinks(),
            "watch": self.watch_summary(),
            "ts": time.time(),
        }

    def watch_summary(self) -> dict | None:
        """The supervised Watch process (go2hub/watchproc.py); None when the hub does not run it (not installed or
        --watch off), so clients show nothing."""
        w = self.watch_proc
        if w is None:
            return None
        return {"state": w.state, "running": w.state == "running", "last_error": w.last_error,
                "restarts": w.restarts, "url": f"http://127.0.0.1:{w.watch_port}/",
                "cameras": sum(1 for c in self.cameras.cams.values() if c.id.startswith("watch-"))}

    def rider_battery_pct(self):
        """The rider phone's battery (first rider with a reading), 0..100, None without a phone."""
        for r in self.rider.summary():
            b = (r.get("status") or {}).get("battery")
            if isinstance(b, (int, float)) and b >= 0:
                return round(b * 100)
        return None

    def health(self) -> dict:
        return {
            "rider_battery_pct": self.rider_battery_pct(),
            "watch": self.watch_summary(),
            "link": self.link_ok(),
            "dog_ip": getattr(self.link, "ip", None),
            "dog_ip_source": getattr(self.link, "ip_source", None),
            "clients": len(self.ws_clients),
            "controller": self.safety.controller_name(),
            "estop": self.safety.estop,
            "fps_video": round(self.m_video.current(), 1),
            # extras (not in the contract; additive)
            "mode": self.mode,
            "read_only": not getattr(self.link, "allow_motion", True) if self.mode == "real" else False,
            "fps_video_in": round(getattr(self.link, "fps_in", 0.0), 1),
            "state_hz": round(self.m_state.current(), 1),
            "lidar_hz_in": round(self.m_lidar_in.current(), 1),
            "lidar_hz_out": round(self.m_lidar_out.current(), 1),
            "lidar_points": self.lidar_points,
            "battery_pct": self.battery,
            "temps": getattr(self.link, "temps", None),
            "blocked_cmds": getattr(self.link, "blocked", 0),
            "code_required": self.safety.code_required,
            "avoid": getattr(self.link, "avoid", None),
            "move_via": getattr(self.link, "move_via", None),
            "dimos": self.dimos_summary(),
            "stop": self.safety.stopped,
            "fallen": self.safety.fallen,
            "dimos_proc": self.dimos_info(),
        }

    def dimos_info(self) -> dict | None:
        if self.dimos_proc is None:
            return None
        return {**self.dimos_proc.info(), "dropped_moves": self.planner_dropped}

    def dimos_summary(self) -> dict | None:
        d = self.dimos_last
        if not self.planner or d is None:
            return None
        return {"running": True, "status": d.get("status"), "dry_run": d.get("dry_run"), "guard": d.get("guard")}

    # loops -------------------------------------------------------------------
    async def _tick_loop(self):
        while True:
            self.safety.set_link(self.link_ok())
            self.safety.tick()
            self._planner_control_check()
            await asyncio.sleep(TICK_S)

    async def _state_loop(self):
        n = 0
        while True:
            if self.ws_clients:
                msg = json.dumps(self.state_msg())
                for c in list(self.ws_clients.values()):
                    c.push(msg)
                n += 1
                if n % int(STATE_HZ) == 0:  # 1 Hz alignment to the phone's sockets (live residual moves)
                    self._phone_align_push(only_phone=True)
            await asyncio.sleep(1.0 / STATE_HZ)

    def grid_msg(self) -> dict | None:
        """Obstacle memory for the cockpit / phone (contract: `{"t":"grid"}`)."""
        if self.brake is None or self.brake.grid.ox is None:
            return None
        import base64

        g = self.brake.grid
        st = g.state(time.monotonic())
        # rows = y (j), columns = x (i): row 0 is the lowest y, so a viewer draws it bottom-up
        return {"t": "grid", "res": g.res, "origin": [round(g.ox, 3), round(g.oy, 3)], "w": g.n, "h": g.n,
                "enc": "u8-b64", "data": base64.b64encode(np.ascontiguousarray(st.T).tobytes()).decode(),
                "ts": time.time()}

    async def _grid_loop(self):
        while True:
            await asyncio.sleep(1.0 / GRID_HZ)
            if not self.ws_clients:
                continue
            m = self.grid_msg()
            if m is None:
                continue
            msg = json.dumps(m)
            for c in list(self.ws_clients.values()):
                if not c.lite:
                    c.push(msg)

    async def _lidar_loop(self):
        """Decode every new voxel map (the brake wants the freshest cloud);
        broadcast to WS clients at most LIDAR_HZ."""
        credit, last_t = 1.0, time.monotonic()
        while True:
            await asyncio.sleep(0.03)
            latest = self.lidar_latest
            if latest is None or latest[0] == self.lidar_sent_ts or not (self.ws_clients or self.brake):
                continue
            ts, meta, raw = latest
            rx = self.lidar_rx_mono
            self.lidar_sent_ts = ts
            now = time.monotonic()
            credit = min(2.0, credit + (now - last_t) * LIDAR_HZ)  # token bucket: averages LIDAR_HZ on a 7.7 Hz input
            last_t = now
            send = bool(self.ws_clients) and credit >= 1.0
            if not self.brake and not send:
                continue
            try:
                pts = await asyncio.to_thread(lidar.decode_voxels, raw, meta)
            except Exception:
                log.warning("voxel decode failed", exc_info=True)
                continue
            self.pts, self.pts_t = pts, rx
            await asyncio.to_thread(self._map_live, pts)  # every frame into the merged map (live layer)
            if self.brake is not None:
                # every frame goes into the obstacle memory; off the event loop (tens of ms)
                pose, fresh = self.current_pose()
                await asyncio.to_thread(self.brake.update, pts, rx, pose if fresh else None,
                                        self._ground_z(pose), time.monotonic())
            if not send:
                continue
            credit -= 1.0
            frame = lidar.pack_frame(pts, ts)
            full = lidar.pack_frame(pts, ts, None) if len(pts) > lidar.MAX_POINTS and any(
                c.lidar_full for c in self.ws_clients.values()) else frame
            self.lidar_points = min(len(pts), lidar.MAX_POINTS)
            self.m_lidar_out.hit()
            for c in list(self.ws_clients.values()):
                if not c.lite:
                    c.push(full if c.lidar_full else frame)

    def _map_live(self, pts) -> None:
        with self.map_lock:
            self.map.add_live(np.asarray(pts, dtype=np.float64))

    def map_frame(self, full=False) -> bytes | None:
        """Merged map in odom for the planner: minus this session's seen columns (DimOS has those from the live
        frames) unless `full` (planner just connected), minus the dog's surroundings."""
        pose, _ = self.current_pose()
        with self.map_lock:
            o = self.map.prior_for_planner((pose["x"], pose["y"]), PRIOR_DOG_CLEAR_M, exclude_live=not full)
        self.phone.prior_points = 0 if o is None else len(o)
        if o is None:
            return None
        return lidar.pack_frame(o.astype(np.float32), time.time(), None)

    async def _map_loop(self):
        while True:
            await asyncio.sleep(MAP_CHECK_S)
            self._map_status_push()
            if not (self.prior_on and self.planner and self.planner in self.ws_clients):
                continue
            v, t = self._map_sent
            fresh = self._planner_fresh
            if not fresh and v == self.map.version and time.monotonic() - t < MAP_REFRESH_S:
                continue
            self._map_sent = (self.map.version, time.monotonic())
            self._planner_fresh = False
            try:
                frame = await asyncio.to_thread(self.map_frame, fresh)
            except Exception:
                log.warning("map frame failed", exc_info=True)
                continue
            if frame is not None and self.planner in self.ws_clients:
                self.ws_clients[self.planner].push(frame)

    # merged map: phone scan -> base, relocalization, save / load ----------------------------------------
    def _m_from_phone(self):
        """T_M_P now: M <- odom <- P, or None."""
        if self.map.m_from_odom is None or self.phone.align is None:
            return None
        return compose(self.map.m_from_odom, self.phone.align)

    def _phone_to_base(self, only_new=True) -> None:
        mp = self._m_from_phone()
        if mp is None:
            return
        if only_new and self._base_phone_version == self.phone.version:
            pts = self.phone.last_new
        else:  # a new alignment: the whole phone scan goes in (dedupe by voxel)
            pts = self.phone.scan_cloud()
            self._base_phone_version = self.phone.version
        if pts is None or not len(pts):
            return
        with self.map_lock:
            self.map.add_base(mp.p_to_odom(np.asarray(pts, dtype=np.float64)))

    def _try_tag_relocalize(self, force=False) -> bool:
        """Tag path: the phone runs on the map's saved AR world (T_M_P stored) and sees the tag (T_odom_P)."""
        m, ph = self.map, self.phone
        if ph.align is None or m.m_from_phone_saved is None or not m.phone_in_map:
            if force:
                m.reason = ("phone is not in this map's saved AR world (load the map on the phone)"
                            if not m.phone_in_map or m.m_from_phone_saved is None else "tag not aligned yet")
                m.version += 1
            return False
        if m.m_from_odom is not None and m.method not in (None, "new") and not force:
            return False
        with self.map_lock:
            m.set_localized(compose(m.m_from_phone_saved, inverse(ph.align)), "tag", ph.residual_m)
        self._start_map_icp(refine=True)
        return True

    def _start_map_icp(self, refine=False) -> None:
        if self._map_task is not None and not self._map_task.done():
            return
        self._map_task = asyncio.get_running_loop().create_task(self._run_map_icp(refine))

    async def _run_map_icp(self, refine: bool) -> None:
        pose, _ = self.current_pose()
        dog = self.pts
        if dog is None or not len(dog):
            self.map.reason, self.map.version = "no dog LiDAR frame yet", self.map.version + 1
            return
        prior = self.map.m_from_odom if refine else None
        with self.map_lock:
            snapshot = SiteMap(self.map.name)
            snapshot.base, snapshot.past, snapshot.live, snapshot.live_cols = (
                self.map.base, self.map.past, self.map.live, self.map.live_cols)
        if refine:  # refine against the map without this session's live layer (it is the same data as dst)
            snapshot.live, snapshot.live_cols = np.zeros(0, np.int64), np.zeros(0, np.int64)
        try:
            r = await asyncio.to_thread(snapshot.relocalize_icp, np.asarray(dog, np.float64), self._ground_z(pose), prior)
        except Exception as e:
            log.warning("map icp failed", exc_info=True)
            r = {"ok": False, "reason": f"icp error: {e}"}
        icp = {k: r.get(k) for k in ("rms_m", "inlier_frac", "cover", "ambiguity")} if "rms_m" in r else None
        with self.map_lock:
            if r.get("ok"):
                new = r["m_from_odom"]
                old = self.map.m_from_odom
                if refine and old is not None and (math.hypot(new.x - old.x, new.y - old.y) > 0.3 or
                                                   abs(math.remainder(new.yaw - old.yaw, 2 * math.pi)) > math.radians(5)):
                    self.map.icp, self.map.reason = icp, "ICP disagrees with the tag by > 0.3 m / 5 deg: kept the tag"
                    self.map.version += 1
                else:
                    self.map.set_localized(new, "tag+icp" if refine else "icp", r["rms_m"], icp)
            else:
                self.map.icp, self.map.reason = icp, r.get("reason")
                self.map.version += 1
                log.info("map icp refused: %s", r.get("reason"))
        self._map_status_push(force=True)

    def _map_status_push(self, force=False) -> None:
        changed = self.map.version != self._map_status_version
        if not (changed or force) and not self.phone_cids:
            return
        self._map_status_version = self.map.version
        msg = json.dumps(self.map.status())
        for cid, c in list(self.ws_clients.items()):
            if changed or force or cid in self.phone_cids:
                c.push(msg)

    def _handle_map(self, cid, t, m) -> bool:
        def result(op, ok, reason=None):
            self._push(cid, {"t": "map_result", "op": op, "ok": ok, "name": self.map.name, "reason": reason})
        if t == "map_new":
            with self.map_lock:
                self.map = SiteMap(m.get("name") if isinstance(m.get("name"), str) else None)
            self._base_phone_version = -1
            self._phone_to_base(only_new=False)
            self.memory.on_map_new()
            result("new", True)
        elif t == "map_save":
            name = m.get("name") or self.map.name
            try:
                with self.map_lock:
                    mp = self._m_from_phone()
                    self.map.save(str(name), mp)
                    self.map.version += 1
                self.memory.on_map_saved(str(name))
                self.camviews.on_map_saved(str(name))
                result("save", True)
            except (ValueError, OSError) as e:
                result("save", False, str(e))
        elif t == "map_load":
            try:
                new = SiteMap.load(str(m.get("name")))
            except (ValueError, OSError, KeyError) as e:
                result("load", False, f"cannot load: {e}")
                return True
            with self.map_lock:
                self.map = new
            self._base_phone_version = -1
            self._planner_fresh = True
            self.memory.on_map_loaded(new.name)
            result("load", True)
            self._try_tag_relocalize()
        elif t == "map_list":
            self._push(cid, {"t": "map_list", "maps": SiteMap.listing()})
        elif t == "relocalize":
            if m.get("method") == "icp":
                self._start_map_icp(refine=False)
            else:
                self._try_tag_relocalize(force=True)
        elif t == "phone_world":
            self.phone_cids.add(cid)
            self.map.phone_in_map = bool(m.get("relocalized")) and m.get("map") == self.map.name
            self.map.version += 1
            self._try_tag_relocalize()
        else:
            return False
        self._map_status_push(force=True)
        return True

    def start_loops(self):
        for f in (self._tick_loop, self._state_loop, self._lidar_loop, self._grid_loop, self._map_loop):
            self._tasks.append(asyncio.create_task(f()))

    async def close_streams(self):
        """Cancel long-lived HTTP/WS handlers so shutdown does not wait on clients."""
        for c in list(self.ws_clients.values()):
            try:
                await asyncio.wait_for(c.ws.close(), 0.5)
            except Exception:
                pass
        for t in list(self._streams):
            t.cancel()
        if self._streams:
            await asyncio.wait(list(self._streams), timeout=1.0)

    async def stop_loops(self):
        await self.cameras.close()
        await self.cues.close()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    # HTTP / WS ----------------------------------------------------------------
    async def h_health(self, req):
        return web.json_response(self.health())

    async def h_maps(self, req):
        return web.json_response({"maps": SiteMap.listing()})

    async def h_map_cloud(self, req):
        """Merged map for the phone's 3D view and the Mac cockpit: points in M (z up) as base64 float16 xyz + a
        uint8 layer per point (0 phone scan, 1 dog LiDAR earlier sessions, 2 dog LiDAR this session), thinned to
        `max` points. `?saved=<name>`: a saved map read from disk for preview (not loaded, T_M_odom null).
        Answers are cached per (map, version, max) for CLOUD_TTL_S, so the phone and the cockpit polling the
        growing live layer share one build; the build runs off the event loop on a snapshot (map_lock held only
        to copy array references)."""
        try:
            n = max(1000, min(200000, int(req.query.get("max", 80000))))
        except ValueError:
            n = 80000
        saved = req.query.get("saved")
        if saved is not None and not SAVED_NAME_RE.match(saved):
            return web.json_response({"error": "bad map name"}, status=400)
        key = ("saved", saved, n) if saved is not None else ("live", self.map.name, n)
        async with self._cloud_lock:  # one build at a time; waiters reuse its answer
            now = time.monotonic()
            hit = self._cloud_cache.get(key)
            ver = self.map.version if saved is None else None
            if hit and hit[0] == ver and now - hit[1] < (CLOUD_SAVED_TTL_S if saved is not None else CLOUD_TTL_S):
                return web.Response(body=hit[2], content_type="application/json", headers={"Cache-Control": "no-store"})

            if saved is not None:
                def build():
                    m = SiteMap.load(saved)
                    pts, lay, res = m.cloud(n)
                    return pts, lay, res, m.summary()
                try:
                    pts, lay, res, summ = await asyncio.to_thread(build)
                except (OSError, KeyError, ValueError):
                    return web.json_response({"error": "no such map"}, status=404)
                ground = None
            else:
                with self.map_lock:
                    snap = copy.copy(self.map)  # arrays are replaced on change, never edited in place
                    summ = snap.summary()
                pts, lay, res = await asyncio.to_thread(snap.cloud, n)
                ground = None
                a = snap.m_from_odom
                if a is not None and self.link_ok():
                    pose, _ = self.current_pose()
                    ground = round(self._ground_z(pose) + a.z, 3)

            def encode():
                return json.dumps({
                    "name": summ["name"], "version": summ["version"], "localized": summ["localized"],
                    "saved_preview": saved is not None,
                    "T_M_odom": summ["T_M_odom"], "res": round(res, 3), "count": int(len(pts)),
                    "total": summ["points"],
                    "layers": {"base": int((lay == 0).sum()), "past": int((lay == 1).sum()), "live": int((lay == 2).sum())},
                    "ground_z": ground, "enc": "f16-b64",
                    "data": base64.b64encode(pts.astype("<f2").tobytes()).decode(),
                    "layer": base64.b64encode(lay.astype(np.uint8).tobytes()).decode()}).encode()
            body = await asyncio.to_thread(encode)
            if len(self._cloud_cache) > 8:
                self._cloud_cache.clear()
            self._cloud_cache[key] = (summ["version"] if saved is None else None, time.monotonic(), body)
        return web.Response(body=body, content_type="application/json", headers={"Cache-Control": "no-store"})

    async def h_dimos(self, req):
        return web.json_response(self.dimos_info())

    async def h_actions(self, req):
        return web.json_response(self.actions.listing())

    async def h_snapshot(self, req):
        if self.jpeg is None:
            return web.Response(status=503, text="no video yet")
        body = self.jpeg
        try:
            max_w = int(req.query.get("max_w", 0))
        except ValueError:
            max_w = 0
        if 64 <= max_w < 4096:  # cockpit thumbnails: scaled once per frame, shared by every viewer
            hit = getattr(self, "_snap_scaled", None)
            if hit and hit[0] is body and hit[1] == max_w:
                body = hit[2]
            else:
                from .cameras import scale_jpeg
                small = await asyncio.to_thread(scale_jpeg, body, max_w)
                self._snap_scaled = (body, max_w, small)
                body = small
        return web.Response(body=body, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def h_mjpeg(self, req):
        resp = web.StreamResponse(headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=go2frame",
            "Cache-Control": "no-store", "Pragma": "no-cache"})
        await resp.prepare(req)
        me = asyncio.current_task()
        self._streams.add(me)
        seq = -1
        try:
            while True:
                async with self.jpeg_cond:
                    await self.jpeg_cond.wait_for(lambda: self.jpeg is not None and self.jpeg_seq != seq)
                seq, jpeg = self.jpeg_seq, self.jpeg
                await resp.write(b"--go2frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
        except (ConnectionError, asyncio.CancelledError):
            pass  # client went away
        finally:
            self._streams.discard(me)
        return resp

    async def h_ws(self, req):
        ws = web.WebSocketResponse(heartbeat=5.0, max_msg_size=1 << 23)  # 8 MB: the agent sends full-res frames
        await ws.prepare(req)
        me = asyncio.current_task()
        self._streams.add(me)
        c = WsClient(ws)
        self.ws_clients[c.cid] = c
        self.safety.connect(c.cid)
        sender = asyncio.create_task(self._ws_sender(c))
        try:
            async for m in ws:
                if m.type == WSMsgType.TEXT:
                    self.handle(c.cid, m.data)
                elif m.type == WSMsgType.BINARY:
                    self.on_binary(c.cid, m.data)  # rider frames, dog audio
                elif m.type == WSMsgType.ERROR:
                    break
        finally:
            self._streams.discard(me)
            sender.cancel()
            self.ws_clients.pop(c.cid, None)
            self.phone_cids.discard(c.cid)
            self.safety.disconnect(c.cid)
            if c.cid == self.planner:
                self._planner_gone()
            self.agent.gone(c.cid)
            self.rider.gone(c.cid)
            self.audio.gone(c.cid)
        return ws

    def on_binary(self, cid: str, data: bytes) -> None:
        """Client -> hub binary: `[n][tag][body]`. Tags "ai" / "ao" = dog audio, else rider frames / stills."""
        if len(data) < 2:
            return
        n = data[0]
        tag = bytes(data[1:1 + n]).decode("ascii", "replace")
        if self.audio.on_binary(cid, tag, bytes(data[1 + n:])):
            return
        self.rider.on_binary(cid, data)

    async def _ws_sender(self, c: WsClient):
        try:
            while True:
                item = await c.q.get()
                if isinstance(item, bytes):
                    await c.ws.send_bytes(item)
                else:
                    await c.ws.send_str(item)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        except Exception:
            log.debug("ws send failed", exc_info=True)

    def handle(self, cid: str, text: str) -> None:
        try:
            m = json.loads(text)
            t = m.get("t")
        except (ValueError, AttributeError):
            return
        s = self.safety
        if self.rider.handle(cid, t, m) or self.audio.handle(cid, t, m):
            return
        if self.agent.handle(cid, t, m):
            return
        if cid != self.planner and (self._handle_phone(cid, t, m) or self._handle_map(cid, t, m)
                                    or self.memory.handle(cid, t, m)):
            return
        if self._handle_planner(cid, t, m):
            return
        if t == "ping":
            c = self.ws_clients.get(cid)
            if c is not None:
                c.push(json.dumps({"t": "pong", "id": m.get("id")}))
        elif t == "hello":
            ack = s.hello(cid, m.get("name"), m.get("role"), m.get("code"))
            c = self.ws_clients.get(cid)
            if ack["role"] == "planner":
                self.planner = cid
                self._planner_fresh = True
                if c is not None:
                    c.lidar_full = m.get("lidar") == "full"
                log.info("planner %s connected (lidar %s)", m.get("name"),
                         "full" if c is not None and c.lidar_full else "capped")
            elif cid == self.planner:
                self._planner_gone()
            self.agent.on_hello(cid, ack["role"])
            if c is not None:
                c.lite = m.get("lite") is True
                c.push(json.dumps({"t": "hello_ack", **ack}))
                if self.dimos_last is not None and self.planner and cid != self.planner:
                    c.push(json.dumps(self.dimos_last))
            self.rider.on_hello(cid, ack["role"], m)
        elif t == "take_control":
            s.take_control(cid)
        elif t == "release_control":
            s.release_control(cid)
        elif t == "move":
            if s.controller is None and s.role_of(cid) == "pilot":
                s.take_control(cid)  # R1: a stick touch takes free control
            s.move(cid, m.get("vx", 0), m.get("vy", 0), m.get("wz", 0))
        elif t == "action":
            self.actions.handle(cid, m)
        elif t == "set_avoid":
            s.set_avoid(cid, m.get("enable"))
        elif t == "tight":
            self.set_tight(cid, bool(m.get("on")))
        elif t == "estop":
            s.do_estop(cid)
        elif t == "stop":
            s.do_stop(cid)
        elif t == "clear_estop":
            s.clear_estop(cid)
        elif t == "dimos_mode":
            self._dimos_mode(cid, m)

    # DimOS lifecycle (PROTOCOL.md "DimOS lifecycle") -------------------------------------------------------
    def dimos_mode_check(self, cid, mode, confirm) -> str | None:
        """Why this client may not switch DimOS to `mode` now, or None."""
        s = self.safety
        if self.dimos_proc is None:
            return "this hub does not run DimOS (old hub or tests)"
        if mode not in ("off", "dry", "drive"):
            return "mode is off, dry or drive"
        if s.role_of(cid) != "pilot":
            return "pair this phone as pilot first" if s.code_required else "pilots only"
        if mode == "drive":
            if not self.dimos_proc.can_drive:
                return "the hub has no pairing code: start it with --allow-motion"
            if confirm is not True:
                return "drive needs confirm"
        return None

    def _dimos_mode(self, cid, m) -> None:
        mode, confirm = m.get("mode"), m.get("confirm")
        why = self.dimos_mode_check(cid, mode, confirm)

        def reply(ok, reason=None):
            self._push(cid, {"t": "dimos_mode_result", "ok": ok, "mode": mode, "reason": reason,
                             "proc": self.dimos_info()})
        if why:
            log.info("dimos_mode %s from %s refused: %s", mode, self._name(cid), why)
            reply(False, why)
            return
        log.info("dimos_mode %s from %s", mode, self._name(cid))
        try:  # remembered across hub restarts (a restart used to drop the operator back to Plan only)
            config.mode_file().write_text(mode)
        except OSError:
            pass
        if self.planner and (mode != self.dimos_proc.mode or self.safety.controller == self.planner):
            self._relay_cancel(cid, "mode")

        async def go():
            ok, reason = await self.dimos_proc.set_mode(mode)
            reply(ok, reason)
            d = self.dimos_last
            if ok and d is not None and self.planner:  # the gate flipped: tell every client now, not at DimOS's 1 Hz
                d["dry_run"] = not self.drive_gate() or d.get("planner_dry_run") is not False
                self._broadcast(d)
        t = asyncio.create_task(go())
        self._tasks.append(t)
        t.add_done_callback(lambda x: self._tasks.remove(x) if x in self._tasks else None)

    # DimOS planner ---------------------------------------------------------
    def _push(self, cid, obj) -> None:
        c = self.ws_clients.get(cid)
        if c is not None:
            c.push(json.dumps(obj))

    def _broadcast(self, obj) -> None:
        msg = json.dumps(obj)
        for c in list(self.ws_clients.values()):
            c.push(msg)

    def _name(self, cid) -> str:
        if cid is None:
            return "hub"
        c = self.safety.clients.get(cid)
        return c.name if c else str(cid)

    def _relay_cancel(self, cid, reason=None) -> None:
        self.safety.release_planner(f"cancel: {reason or 'cancel_goal'}")  # R3
        if self.planner:
            msg = {"t": "cancel_goal", "from": self._name(cid)}
            if reason:
                msg["reason"] = reason
            self._push(self.planner, msg)

    def _planner_gone(self) -> None:
        self.planner, self.dimos_last, self.tele_pending = None, None, {}
        self.guard_src, self.guard_until = None, 0.0
        log.info("planner gone")
        self._broadcast({"t": "dimos", "status": "offline", "goal": None, "path": []})

    def drive_gate(self) -> bool:
        """Plan/Drive gate (PROTOCOL.md "Control rules v2"): the supervised DimOS drives only in mode drive. A hub without
        the supervisor (DimOS started by hand) has no gate: DimOS's own dry_run decides."""
        return self.dimos_proc is None or self.dimos_proc.mode == "drive"

    def planner_can_drive(self) -> bool:
        d = self.dimos_last or {}
        return self.drive_gate() and d.get("planner_dry_run", d.get("dry_run")) is False

    def _planner_control_check(self) -> None:
        """R3 fallback: DimOS holds control but no goal is active PLANNER_IDLE_RELEASE_S after the grant."""
        s = self.safety
        if not self.planner or s.controller != self.planner:
            return
        if not self.drive_gate():
            s.release_planner("plan mode")
            return
        st = (self.dimos_last or {}).get("status")
        if st not in ACTIVE and time.monotonic() - self.goal_granted_at > PLANNER_IDLE_RELEASE_S:
            s.release_planner(f"no active goal ({st})")

    def _handle_planner(self, cid, t, m) -> bool:
        """Planner relay (PROTOCOL.md "DimOS planner" + "Control rules v2"). True = message fully handled here."""
        s = self.safety
        if cid == self.planner:
            if t == "dimos":
                m["ts"] = m.get("ts") or time.time()
                prev = (self.dimos_last or {}).get("status")
                st = m.get("status")
                if prev != st:
                    log.info("dimos status %s (%s), path %d pts", st, m.get("reason"), len(m.get("path") or []))
                if self.dimos_proc is not None:  # the hub's gate is what the dog does: Plan = dry run
                    m["planner_dry_run"] = m.get("dry_run")
                    m["dry_run"] = not self.drive_gate() or m.get("dry_run") is not False
                self.dimos_last = m
                if s.controller == cid and prev in ACTIVE and st in ("arrived", "failed", "idle"):
                    s.release_planner(f"goal {st}")  # R3
                self._broadcast(m)
                return True
            if t == "tele_out":
                self._on_tele_out(m)
                return True
            if t == "move" and not self.drive_gate():
                self.planner_dropped += 1  # Plan mode: DimOS plans, the hub drops its moves
                return True
            if t == "take_control":
                return True  # R4: the planner gets control only with a goal
            if t == "brake_probe":
                self._push(cid, self.brake_probe(m))
                return True
            return t not in ("hello", "ping", "move", "estop", "stop")  # no actions/settings/clear_estop
        if t == "goal":
            self._submit_goal(cid, _finite(m.get("x")), _finite(m.get("y")))
            return True
        if t == "cancel_goal":
            log.info("cancel_goal from %s", self._name(cid))
            self._relay_cancel(cid)
            return True
        if not self.planner:
            return False
        pilot = s.role_of(cid) == "pilot"
        if t in ("estop", "stop"):
            self._relay_cancel(cid, t)
        elif t == "take_control" and pilot and s.controller == self.planner:
            self._relay_cancel(cid, "pilot")
        elif t == "move" and pilot:
            if s.controller == self.planner:  # R1: a pilot's stick takes control back
                self._relay_cancel(cid, "pilot")
                s.take_control(cid)
            if cid == s.controller and not self.tight and (self.dimos_last or {}).get("guard"):
                self._send_tele(cid, m)
                return True
        return False

    def brake_probe(self, m) -> dict:
        """What the brake would do with this twist right now, without moving (DimOS's stuck recovery asks before it
        backs up). Read-only: the brake's shown state is restored."""
        out = {"t": "brake_probe_result", "req": m.get("req"), "ok": False}
        twist = [_finite(m.get(k)) or 0.0 for k in ("vx", "vy", "wz")]
        if self.brake is None:
            return {**out, "reason": "brake off"}
        pose, fresh = self.current_pose()
        if not fresh:
            return {**out, "reason": "pose stale"}
        from . import brake as _brake
        saved = self.brake.info
        try:
            self._brake_update()
            lim = self.brake.limit(*twist)
            info = self.brake.info.as_dict()
        finally:
            self.brake.info = saved
        res = {**out, "ok": True, "in": twist, "out": [round(v, 4) for v in lim], "brake": info,
               "fresh": self.brake.fresh, "stop_back_m": _brake.STOP_BACK_M, "stop_m": _brake.STOP_M,
               "tight": self.tight}
        if m.get("pts"):  # remembered obstacle cells within 0.7 m (odom xy): the recovery's turn-in-place check
            pts = self.brake.grid.occupied_points(time.monotonic(), pose["x"], pose["y"], 0.7)
            res["pts"] = [[round(float(x), 3), round(float(y), 3)] for x, y in pts[:800]]
        return res

    def _submit_goal(self, cid, x, y) -> tuple[bool, str | None, int | None]:
        """The one goal path (PROTOCOL.md "Control rules v2" R2). Returns (ok, reason, goal id)."""
        s = self.safety
        allowed = cid == s.controller or (s.role_of(cid) in ("pilot", "agent") and s.controller in (None, self.planner))
        if x is None or y is None or not allowed or not self.planner:
            reason = "no planner" if not self.planner else "not allowed" if not allowed else "bad x/y"
            log.info("goal from %s dropped (%s)", self._name(cid), reason)
            return False, reason, None
        self.goal_id += 1
        log.info("goal %d (%.2f, %.2f) from %s -> planner", self.goal_id, x, y, self._name(cid))
        if self.planner_can_drive() and cid != self.planner:
            s.grant_planner(self.planner, f"goal {self.goal_id}")
            self.goal_granted_at = time.monotonic()
            self._push(self.planner, self.state_msg())  # DimOS sees itself as controller before its first move
        self._push(self.planner, {"t": "goal", "x": x, "y": y, "id": self.goal_id, "from": self._name(cid)})
        return True, None, self.goal_id

    # phone scan / alignment / phone goals --------------------------------------
    def _dog_still(self) -> bool:
        s = self.sport or {}
        v = s.get("velocity") or [0, 0, 0]
        try:
            return math.hypot(float(v[0]), float(v[1])) < 0.05 and abs(float(s.get("yaw_speed") or 0.0)) < 0.05
        except (TypeError, ValueError, IndexError):
            return False

    def _after_phone_align(self) -> None:
        self._try_tag_relocalize()  # loaded map + phone in its saved AR world: the dog is now placed in M
        self._phone_to_base(only_new=False)  # the phone scan (now placeable) goes into the base layer

    def _phone_align_push(self, only_phone=False) -> None:
        """phone_align to every client on a change; otherwise (1 Hz) to the sockets that send phone data."""
        changed = self.phone.version != self._phone_sent_version
        if not changed and (not only_phone or not self.phone_cids or self.phone.summary() is None):
            return
        self._phone_sent_version = self.phone.version
        msg = json.dumps(self.phone.align_msg())
        for cid, c in list(self.ws_clients.items()):
            if changed or cid in self.phone_cids:
                c.push(msg)

    def _goal_result(self, cid, ok, x, y, gid, reason) -> None:
        self._push(cid, {"t": "goal_result", "ok": ok, "x": None if x is None else round(x, 3),
                         "y": None if y is None else round(y, 3), "id": gid, "reason": reason})

    async def _phone_scan_job(self, m) -> None:
        async with self._scan_lock:
            def work():
                if self.phone.on_scan(m):
                    return True
                return False
            try:
                if await asyncio.to_thread(work):
                    await asyncio.to_thread(self._phone_to_base)
            except Exception:
                log.exception("phone_scan job failed")

    def _handle_phone(self, cid, t, m) -> bool:
        ph = self.phone
        if t == "phone_pose":
            self.phone_cids.add(cid)
            ph.on_pose(m)
            return True
        if t == "phone_tag":
            self.phone_cids.add(cid)
            pose, fresh = self.current_pose()
            trig = ph.on_tag(m, pose if fresh else None, self._dog_still())
            if trig in ("auto", "refine"):
                if ph.solve_from_tags(require_still=True):
                    self._after_phone_align()
            self._phone_align_push()
            return True
        if t == "phone_scan":
            # Decode + merge off the event loop (a big scan chunk blocked the loop >1 s, the app saw the hub drop).
            # One job at a time keeps chunk order.
            self.phone_cids.add(cid)
            task = asyncio.get_running_loop().create_task(self._phone_scan_job(m))
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)
            return True
        if t == "align":
            self.phone_cids.add(cid)
            if m.get("method") == "icp":
                self._start_icp()
            else:
                if ph.solve_from_tags(require_still=False):
                    self._after_phone_align()
                self._phone_align_push()
            return True
        if t == "align_reset":
            ph.reset()
            log.info("phone alignment reset by %s", self._name(cid))
            self._phone_align_push()
            return True
        if t == "goal" and m.get("frame") == "phone":
            x, y, z = (_finite(m.get(k)) for k in ("x", "y", "z"))
            if ph.align is None or x is None or z is None:  # AR x and z are the horizontal axes
                self._goal_result(cid, False, None, None, None, "not aligned" if ph.align is None else "bad x/z")
                return True
            o = ph.align.ar_to_odom([x, y if y is not None else 0.0, z])
            ok, reason, gid = self._submit_goal(cid, float(o[0]), float(o[1]))
            self._goal_result(cid, ok, float(o[0]), float(o[1]), gid, reason)
            return True
        if t == "come_to_me":
            stop_m = _finite(m.get("stop_m"))
            stop_m = 1.0 if stop_m is None else max(0.5, min(3.0, stop_m))
            if ph.align is None:
                self._goal_result(cid, False, None, None, None, "not aligned")
                return True
            me = ph.phone_odom()
            if me is None:
                self._goal_result(cid, False, None, None, None, "phone pose stale")
                return True
            pose, _ = self.current_pose()
            g = come_to_me_goal(me[:2], (pose["x"], pose["y"]), stop_m)
            if g is None:
                self._goal_result(cid, False, None, None, None, "too close")
                return True
            ok, reason, gid = self._submit_goal(cid, g[0], g[1])
            self._goal_result(cid, ok, g[0], g[1], gid, reason)
            return True
        return False

    def _start_icp(self) -> None:
        if self._icp_task is not None and not self._icp_task.done():
            return
        self._icp_task = asyncio.get_running_loop().create_task(self._run_icp())

    async def _run_icp(self) -> None:
        from .phonescan import solve_icp

        ph = self.phone
        pose, _ = self.current_pose()
        dog = self.pts if self.pts is not None else np.zeros((0, 3), np.float32)
        try:
            r = await asyncio.to_thread(solve_icp, ph.scan_cloud().astype(np.float64), np.asarray(dog, np.float64),
                                        self._ground_z(pose), ph.align)
        except Exception as e:  # never take the hub down for a bad scan
            log.warning("icp failed", exc_info=True)
            r = {"ok": False, "reason": f"icp error: {e}"}
        icp = {k: r.get(k) for k in ("rms_m", "inlier_frac", "cover", "ambiguity")} if "rms_m" in r else None
        if r["ok"]:
            ph.set_align(r["align"], "icp", r["rms_m"], None, r.get("src_n", 0), icp)
            self._after_phone_align()
        else:
            ph.reason, ph.icp = r["reason"], icp
            ph.version += 1
            log.info("phone icp refused: %s", r["reason"])
        self._phone_align_push()

    def set_tight(self, cid, on: bool) -> None:
        """Tight mode (hallways): hub brake clearance 3 cm / stop 0.15 m, DimOS's joystick guard
        bypassed, the dog's own obstacle avoidance off. The hub brake still stops the dog. Controller only."""
        if cid != self.safety.controller or on == self.tight:
            return
        from . import brake as _brake
        self.tight = on
        _brake.set_tight(on)
        self.safety.set_avoid(cid, not on)
        log.info("tight mode %s by %s", "on" if on else "off", self._name(cid))

    def _send_tele(self, cid, m) -> None:
        caps = self.safety.caps
        inp = tuple(max(-cap, min(cap, _finite(m.get(k)) or 0.0))
                    for k, cap in (("vx", caps.vx), ("vy", caps.vy), ("wz", caps.wz)))
        self.tele_seq += 1
        seq = self.tele_seq
        self.tele_pending = {seq: (cid, inp, time.monotonic())}  # newest wins
        self._push(self.planner, {"t": "tele", "seq": seq, "vx": inp[0], "vy": inp[1], "wz": inp[2]})

        def fallback():
            if self.tele_pending.pop(seq, None) is not None:
                self.guard_src, self.guard_until = "brake", 0.0
                self.safety.move(cid, *inp)
        asyncio.get_running_loop().call_later(TELE_WAIT_S, fallback)

    def _on_tele_out(self, m) -> None:
        p = self.tele_pending.pop(m.get("seq"), None)
        if p is None:
            return
        cid, inp, t0 = p
        out = tuple(_finite(m.get(k)) for k in ("vx", "vy", "wz"))
        if time.monotonic() - t0 > TELE_WAIT_S or not guard_ok(inp, out):
            self.guard_src, self.guard_until = "brake", 0.0
            self.safety.move(cid, *inp)
            return
        self.guard_src, self.guard_until = "dimos", time.monotonic() + GUARD_HOLD_S
        # The pilot's turn always passes (same rule as the hub brake): DimOS's footprint guard zeroed turns when the
        # dog stood near an obstacle (seen live: planner gave up next to a wall and the dog could not be turned around).
        # The hub brake still limits linear speed; turning in place cannot drive the body into anything far.
        out = (out[0], out[1], inp[2])
        self.safety.move(cid, *out)

    async def h_audio(self, req):
        """Loopback only: the dog's audiohub (rt/api/audiohub/request). POST {api_id, parameter?} -> the dog's reply.
        1001 = list audio files (a reply means the speaker API answers), 1002 = play one {unique_id}."""
        if req.remote not in ("127.0.0.1", "::1"):
            return web.json_response({"ok": False, "reason": "loopback only"}, status=403)
        if not self.link or not getattr(self.link, "connected", False):
            return web.json_response({"ok": False, "reason": "no dog link"}, status=503)
        body = await req.json()
        try:
            ans = await self.link.request("rt/api/audiohub/request", int(body["api_id"]), body.get("parameter"), timeout=5)
        except Exception as e:  # noqa: BLE001 - debug probe
            return web.json_response({"ok": False, "reason": f"{type(e).__name__}: {e}"}, status=502)
        return web.json_response({"ok": True, "reply": ans}, dumps=lambda o: json.dumps(o, default=str))

    async def h_agent_drain(self, req):
        """Deploy helper (loopback only): POST /agent/drain?s=90 -> refuse new agent tasks for s seconds (s=0 ends it)
        and answer {draining, busy, controller, drain_s} in the same step. Restart the hub only on busy false
        (go2hub/safe_restart.py)."""
        if req.remote not in ("127.0.0.1", "::1"):
            return web.json_response({"ok": False, "reason": "loopback only"}, status=403)
        try:
            sec = float(req.query.get("s", "90"))
        except ValueError:
            return web.json_response({"ok": False, "reason": "bad s"}, status=400)
        if not math.isfinite(sec):
            return web.json_response({"ok": False, "reason": "bad s"}, status=400)
        return web.json_response({"ok": True, **self.agent.drain(sec)})

    def app(self) -> web.Application:
        a = web.Application()
        a.add_routes([web.get("/health", self.h_health), web.get("/snapshot.jpg", self.h_snapshot),
                      web.get("/video.mjpeg", self.h_mjpeg), web.get("/ws", self.h_ws),
                      web.get("/actions", self.h_actions),
                      web.get("/maps", self.h_maps), web.get("/map/cloud", self.h_map_cloud),
                      web.get("/dimos", self.h_dimos), web.post("/agent/drain", self.h_agent_drain), web.post("/audio", self.h_audio)])
        a.add_routes(self.cameras.routes())
        a.add_routes(self.rider.routes())
        a.add_routes(self.audio.routes())
        a.add_routes(self.reports.routes())
        self.memory.routes(a)
        self.camviews.routes(a)
        from . import bench as _bench
        _bench.routes(self, a)
        # Mac cockpit (go2cockpit lane): GET / -> web/index.html, assets under /web/
        from pathlib import Path
        web_dir = Path(__file__).parent / "web"

        async def h_index(req):
            return web.FileResponse(web_dir / "index.html", headers={"Cache-Control": "no-store"})
        a.add_routes([web.get("/", h_index), web.static("/web", web_dir)])

        async def no_cache_web(req, resp):
            # browsers revalidate /web assets every load (a cached old lidar.js once hid a new feature);
            # aiohttp's static handler answers If-Modified-Since with 304, so this costs one tiny round trip
            if req.path.startswith("/web/") and "Cache-Control" not in resp.headers:
                resp.headers["Cache-Control"] = "no-cache"
        a.on_response_prepare.append(no_cache_web)
        if self.mode == "sim":  # sim dog only: inject obstacles, read clearance (PROTOCOL.md "Sim dog")
            async def h_sim_box(req):
                return web.json_response(self.link.add_box(await req.json()))

            async def h_sim_status(req):
                return web.json_response(self.link.status())
            a.add_routes([web.post("/sim/box", h_sim_box), web.get("/sim/status", h_sim_status)])
        return a
