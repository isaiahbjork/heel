"""Write a synthetic capture (no dog needed): state topics at the measured
rates, a voxel map that rotates slowly, and test-card JPEG video.

  .venv-cam/bin/python -m go2hub.fakecap go2hub/captures/fake.cap --seconds 20

Field names follow unitree_sdk2 SportModeState / PoseStamped / LowState.
Rates: sportmodestate 20 Hz, robot_pose 19 Hz, voxels 7.7 Hz, lowstate 1 Hz (day-1 log 2026-12-10). Video here is 15 fps.
Here lowstate runs at 10 Hz and carries motor_state[].q (a trot, simlink.sim_joints) so the cockpit legs animate.
"""
import argparse
import io
import math

import lz4.block
import numpy as np
from PIL import Image, ImageDraw

from . import capfile
from .simlink import sim_joints

RES = 0.05
NX, NY, NZ = 128, 128, 24  # bit grid, x in bits; 0x10 bytes per row, 0x800 per slice


def voxels(t: float):
    grid = np.zeros((NZ, NY, NX), dtype=bool)
    # floor ring + a rotating wall so the 3D view visibly changes
    yy, xx = np.mgrid[0:NY, 0:NX]
    r = np.hypot(xx - NX / 2, yy - NY / 2)
    grid[0][(r > 40) & (r < 42)] = True
    a = t * 0.5
    for k in range(-30, 31):
        x = int(NX / 2 + k * math.cos(a)); y = int(NY / 2 + k * math.sin(a))
        if 0 <= x < NX and 0 <= y < NY:
            grid[1:12, y, x] = True
    raw = np.packbits(grid.reshape(NZ, NY, NX), axis=2).tobytes()  # MSB first per byte
    meta = {"origin": [-NX * RES / 2, -NY * RES / 2, -0.3], "resolution": RES, "src_size": len(raw),
            "stamp": t, "width": [NX, NY, NZ]}
    return meta, lz4.block.compress(raw, store_size=False)


def frame(i: int, w=640, h=360) -> bytes:
    img = Image.new("RGB", (w, h), (20, 24, 32))
    d = ImageDraw.Draw(img)
    x = (i * 8) % w
    d.rectangle([x, h // 3, x + 60, 2 * h // 3], fill=(230, 120, 40))
    d.text((10, 10), f"go2hub fake dog  frame {i}", fill=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def write(path, seconds=10.0, video=True, t0=1_000_000.0):
    w = capfile.Writer(path)
    events = []
    for rate, kind in ((20, "sport"), (19, "pose"), (10, "low"), (7.7, "lidar"), (15 if video else 0, "video")):
        if rate:
            n = int(seconds * rate)
            events += [(k / rate, kind, k) for k in range(n)]
    events.sort(key=lambda e: e[0])
    for t, kind, k in events:
        ts = t0 + t
        x, y, yaw = 0.3 * math.sin(t * 0.3), 0.3 * math.cos(t * 0.3), t * 0.1
        if kind == "sport":
            w.topic(ts, "rt/lf/sportmodestate", {
                "mode": 1, "body_height": 0.32, "position": [x, y, 0.3], "velocity": [0.1, 0.0, 0.0],
                "yaw_speed": 0.05, "imu_state": {"rpy": [0.0, 0.0, yaw]}})
        elif kind == "pose":
            w.topic(ts, "rt/utlidar/robot_pose", {"header": {"frame_id": "odom"}, "pose": {
                "position": {"x": x, "y": y, "z": 0.3},
                "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}})
        elif kind == "low":
            # fake dog walks the whole time: speed 0.3 m/s trot at 2 Hz
            w.topic(ts, "rt/lf/lowstate", {"bms_state": {"soc": 80},
                                           "motor_state": [{"q": q} for q in sim_joints(t * 2 * math.pi * 2.0, 0.3)]})
        elif kind == "lidar":
            w.lidar(ts, *voxels(t))
        elif kind == "video":
            w.video(ts, frame(k))
    w.close()
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--seconds", type=float, default=20)
    a = p.parse_args()
    write(a.out, a.seconds)
    print("wrote", a.out)
