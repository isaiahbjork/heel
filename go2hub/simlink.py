"""Sim dog for tests (PROTOCOL.md "Phone scan, alignment, go-to": sim dog). Never talks to a real dog.

A kinematic Go2: integrates sport Move {x: vx, y: vy, z: wz} (body frame) at 50 Hz with an acceleration limit,
StopMove / Damp zero it, a Move older than 0.5 s stops it (the dog's own command timeout, approximate).
Emits the topics the hub reads (sportmodestate 20 Hz, robot_pose 20 Hz, lowstate 10 Hz with motor_state[].q from
`sim_joints`: stand pose, a trot-like swing while moving) and a LiDAR frame at
7.7 Hz (prepacked GO2LIDR1 points in odom: floor + box faces in a 6.4 m square window, 5 cm, like the dog's voxel map), odom = sim world.
Camera: 5 Hz pinhole render of the world (go2hub/simcam.py); a box may carry "color": [r, g, b].

World JSON: {"start": [x, y, yaw], "odom": [x, y, yaw]?, "boxes": [{"x", "y", "w", "h", "height"?, "at_s"?}]}: axis-aligned boxes
(w along x, h along y) centred at (x, y); `at_s` = appears that many seconds after start (obstacle injected
onto a route mid-run); `until_s` = gone after that many seconds (a person walking off). `add_box()` adds one live (POST /sim/box in sim mode).
`odom` = where the dog's odom frame sits in the world (odom = Rz(yaw) * world + (x, y)): a rebooted dog
(new session) has a different odom; topics and LiDAR are in odom, /sim/status and boxes stay in world.
Tracks the footprint's minimum clearance to every box: `min_clear_m`, `collided`.
"""
from __future__ import annotations

import asyncio
import io
import json
import math
import time

import numpy as np

from . import lidar, simcam

BODY_L, BODY_W = 0.70, 0.31  # footprint, same as the brake
BODY_H = 0.31
# Stand pose matched to BODY_H with the Go2 rig (thigh = calf = 0.213 m, foot r 0.022):
# 2 * 0.213 * cos(t) + 0.022 = 0.31 -> t = 0.83 rad, calf = -2t. Not the dog's real stand angles.
SIM_THIGH, SIM_CALF = 0.83, -1.66


def sim_joints(phase: float, speed: float) -> list:
    """12 joint angles (rad), Unitree motor order FR, FL, RR, RL x (hip, thigh, calf). speed 0 = still stand;
    above ~0.05 m/s (or rad/s) a trot: diagonal pairs FR+RL / FL+RR half a cycle apart, thigh swings
    +-0.25 rad, the calf folds 0.4 rad in swing. phase in radians (caller advances it ~2 Hz while moving)."""
    a = min(1.0, max(0.0, (speed - 0.05) / 0.25))
    q = []
    for off in (0.0, math.pi, math.pi, 0.0):  # FR, FL, RR, RL
        ph = phase + off
        q += [0.0, round(SIM_THIGH + a * 0.25 * math.sin(ph), 4),
              round(SIM_CALF - a * 0.4 * max(0.0, math.cos(ph)), 4)]
    return q
ACC = 1.5  # m/s^2 and rad/s^2
CMD_TIMEOUT_S = 0.5


def rect_pts(cx, cy, l, w, yaw, step=0.02) -> np.ndarray:
    """Perimeter samples of an l x w rectangle centred at (cx, cy), rotated by yaw."""
    out = []
    for (x0, y0), (x1, y1) in zip([(-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2)],
                                  [(l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2), (-l / 2, -w / 2)]):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step))
        t = np.linspace(0, 1, n, endpoint=False)
        out.append(np.c_[x0 + (x1 - x0) * t, y0 + (y1 - y0) * t])
    p = np.concatenate(out)
    c, s = math.cos(yaw), math.sin(yaw)
    return p @ np.array([[c, s], [-s, c]]) + [cx, cy]


def _inside(p: np.ndarray, cx, cy, l, w, yaw) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    d = p - [cx, cy]
    lx, ly = d @ np.array([c, s]), d @ np.array([-s, c])
    return (np.abs(lx) <= l / 2) & (np.abs(ly) <= w / 2)


def clearance(dog, box) -> float:
    """Distance between the dog footprint and a box (0 when they touch or overlap)."""
    a = rect_pts(dog[0], dog[1], BODY_L, BODY_W, dog[2])
    b = rect_pts(box["x"], box["y"], box["w"], box["h"], 0.0)
    if _inside(a, box["x"], box["y"], box["w"], box["h"], 0.0).any() or _inside(b, dog[0], dog[1], BODY_L, BODY_W, dog[2]).any():
        return 0.0
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(d2.min()))


def _jpeg() -> bytes:
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (640, 360), (40, 44, 52))
    ImageDraw.Draw(im).text((20, 20), "go2hub sim dog (no camera)", fill=(200, 200, 200))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=70)
    return b.getvalue()


class SimLink:
    move_via = "sport"
    avoid = None
    allow_motion = True

    def __init__(self, world, sink):
        if isinstance(world, str):
            with open(world) as f:
                world = json.load(f)
        self.world = world
        self.sink = sink
        x, y, yaw = (world.get("start") or [0.0, 0.0, 0.0])
        self.pose = [float(x), float(y), float(yaw)]
        self.vel = [0.0, 0.0, 0.0]  # body frame
        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_t = 0.0
        self.boxes = [dict(b) for b in world.get("boxes", [])]
        ox, oy, oyaw = (world.get("odom") or [0.0, 0.0, 0.0])
        self.odom = (float(ox), float(oy), float(oyaw))
        self.t0 = None
        self.connected = False
        self.sent: list[tuple[float, str, dict | None]] = []
        self.min_clear_m = float("inf")
        self.collided = False
        self.trail: list[tuple[float, float, float, float]] = []  # (t, x, y, yaw) at 10 Hz
        self.fps_in, self.blocked, self.soc = 2.0, 0, 90
        self.ip, self.ip_source = "sim", "override"
        self._jpg = None

    # hub interface -------------------------------------------------------------
    def link_stats(self) -> dict:
        return {"rtt_ms": None, "loss_pct": None, "video_fps": self.fps_in, "rssi_dbm": None, "rtt_src": None}

    def send(self, name, params):
        if not self.connected:
            return
        self.sent.append((time.monotonic(), name, params))
        if name == "Move":
            self.cmd = (float(params["x"]), float(params["y"]), float(params["z"]))
            self.cmd_t = time.monotonic()
        elif name in ("StopMove", "Damp", "StandDown"):
            self.cmd = (0.0, 0.0, 0.0)
            if name == "Damp":
                self.vel = [0.0, 0.0, 0.0]

    async def sport_request(self, api_id: int, parameter, timeout=5.0) -> dict:
        await asyncio.sleep(0.05)
        return {"status": "reply", "code": 0}

    async def disconnect(self):
        self.connected = False

    def active_boxes(self, now=None):
        el = (time.monotonic() if now is None else now) - (self.t0 or time.monotonic())
        return [b for b in self.boxes if el >= float(b.get("at_s", 0.0)) and el < float(b.get("until_s", math.inf))]

    def add_box(self, b: dict) -> dict:
        box = {"x": float(b["x"]), "y": float(b["y"]), "w": float(b.get("w", 0.5)), "h": float(b.get("h", 0.5)),
               "height": float(b.get("height", 0.6)), "at_s": 0.0}
        if isinstance(b.get("color"), list) and len(b["color"]) == 3:
            box["color"] = [int(v) for v in b["color"]]
        self.boxes.append(box)
        return box

    def status(self) -> dict:
        return {"pose": [round(v, 3) for v in self.pose], "vel": [round(v, 3) for v in self.vel],
                "boxes": self.active_boxes(), "min_clear_m": None if math.isinf(self.min_clear_m) else round(self.min_clear_m, 3),
                "collided": self.collided, "moves": sum(1 for s in self.sent if s[1] == "Move")}

    # sim ---------------------------------------------------------------------
    def _step(self, dt):
        now = time.monotonic()
        cmd = self.cmd if now - self.cmd_t < CMD_TIMEOUT_S else (0.0, 0.0, 0.0)
        for i in range(3):
            d = cmd[i] - self.vel[i]
            self.vel[i] += max(-ACC * dt, min(ACC * dt, d))
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        x += (c * self.vel[0] - s * self.vel[1]) * dt
        y += (s * self.vel[0] + c * self.vel[1]) * dt
        yaw = (yaw + self.vel[2] * dt + math.pi) % (2 * math.pi) - math.pi
        self.pose = [x, y, yaw]
        for b in self.active_boxes(now):
            if abs(b["x"] - x) < 3 and abs(b["y"] - y) < 3:
                cl = clearance(self.pose, b)
                self.min_clear_m = min(self.min_clear_m, cl)
                if cl <= 0.0:
                    self.collided = True

    def to_odom(self, p: np.ndarray) -> np.ndarray:
        ox, oy, oyaw = self.odom
        c, s = math.cos(oyaw), math.sin(oyaw)
        q = np.array(p, dtype=np.float64, copy=True)
        q[:, 0], q[:, 1] = c * p[:, 0] - s * p[:, 1] + ox, s * p[:, 0] + c * p[:, 1] + oy
        return q

    def _topics(self):
        x, y, yaw = self.pose
        x, y = self.to_odom(np.array([[x, y, 0.0]]))[0, :2]
        yaw = (yaw + self.odom[2] + math.pi) % (2 * math.pi) - math.pi
        c, s = math.cos(yaw), math.sin(yaw)
        vx_w, vy_w = c * self.vel[0] - s * self.vel[1], s * self.vel[0] + c * self.vel[1]
        now = time.time()
        self.sink.on_topic(now, "rt/lf/sportmodestate", {
            "mode": 1, "body_height": BODY_H, "position": [x, y, BODY_H], "velocity": [vx_w, vy_w, 0.0],
            "yaw_speed": self.vel[2], "imu_state": {"rpy": [0.0, 0.0, yaw]}})
        self.sink.on_topic(now, "rt/utlidar/robot_pose", {"pose": {
            "position": {"x": x, "y": y, "z": BODY_H},
            "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}})

    def cloud(self) -> np.ndarray:
        x, y, _ = self.pose
        parts = []
        # like the dog's voxel map: a 6.4 m square window around the dog, 5 cm cells, floor included
        g = np.mgrid[-3.2:3.2:0.05, -3.2:3.2:0.05].reshape(2, -1).T + 0.025 + [x, y]
        boxes = self.active_boxes()
        for b in boxes:  # no floor return under a box
            g = g[~((np.abs(g[:, 0] - b["x"]) < b["w"] / 2) & (np.abs(g[:, 1] - b["y"]) < b["h"] / 2))]
        parts.append(np.c_[g, np.zeros(len(g))])
        for b in boxes:
            per = rect_pts(b["x"], b["y"], b["w"], b["h"], 0.0, step=0.05)
            per = per[(np.abs(per[:, 0] - x) < 3.2) & (np.abs(per[:, 1] - y) < 3.2)]
            if not len(per):
                continue
            for z in np.arange(0.05, float(b.get("height", 0.6)) + 1e-6, 0.05):
                parts.append(np.c_[per, np.full(len(per), z)])
        return self.to_odom(np.concatenate(parts)).astype(np.float32)

    async def run_forever(self) -> None:
        self.connected = True
        self.t0 = time.monotonic()
        self.sink.on_link(True)
        self._jpg = _jpeg()
        dt, k, phase = 0.02, 0, 0.0
        last = time.monotonic()
        while self.connected:
            await asyncio.sleep(dt)
            now = time.monotonic()
            self._step(min(0.1, now - last))
            last = now
            k += 1
            if k % 2 == 0:
                self._topics()
            if k % 5 == 0:
                self.trail.append((now - self.t0, *self.pose))
            if k % 6 == 0:  # ~8 Hz (dog: 7.7 Hz)
                self.sink.on_lidar(time.time(), {"prepacked": True}, lidar.pack_frame(self.cloud(), time.time(), None))
            if k % 10 == 0:  # 5 Hz camera: pinhole render of the sim world (go2hub/simcam.py)
                try:
                    self._jpg = simcam.render(self.pose, self.active_boxes(now))
                except Exception:  # never let the test camera stop the sim
                    pass
                self.sink.on_video(time.time(), self._jpg)
            spd = max(math.hypot(self.vel[0], self.vel[1]), abs(self.vel[2]) * 0.3)
            phase += 2 * math.pi * 2.0 * dt * (1.0 if spd > 0.05 else 0.0)
            if k % 5 == 0:  # 10 Hz lowstate: battery + joint angles
                self.sink.on_topic(time.time(), "rt/lf/lowstate", {
                    "bms_state": {"soc": self.soc},
                    "motor_state": [{"q": q} for q in sim_joints(phase, spd)]})
        self.sink.on_link(False)
