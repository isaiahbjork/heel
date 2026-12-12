"""Voxel map -> points -> the contract's binary LiDAR frame.

`rt/utlidar/voxel_map_compressed` carries an LZ4 block of an occupancy bit
grid plus metadata {origin, resolution, src_size, ...}. Decoding is the
library's native decoder (bits -> idx * resolution + origin), so points come
out in the odom frame, metres.

Frame (little-endian): b"GO2LIDR1", uint32 count, float64 ts, count x 3 float16.
"""
import struct

import numpy as np
from unitree_webrtc_connect.lidar.lidar_decoder_native import bits_to_points, decompress

MAGIC = b"GO2LIDR1"
HEADER = struct.Struct("<8sId")
MAX_POINTS = 30_000


def decode_voxels(raw: bytes, meta: dict) -> np.ndarray:
    if meta.get("prepacked"):  # a GO2LIDR1 frame from a viewcap recording (already points)
        return unpack_frame(raw)[1].astype(np.float32)
    buf = decompress(raw, meta["src_size"])
    return bits_to_points(buf, meta["origin"], meta["resolution"])


def cap_points(pts: np.ndarray, max_points: int = MAX_POINTS) -> np.ndarray:
    if len(pts) <= max_points:
        return pts
    idx = np.linspace(0, len(pts) - 1, max_points).astype(np.int64)  # even stride, deterministic
    return pts[idx]


def pack_frame(pts: np.ndarray, ts: float, max_points: int | None = MAX_POINTS) -> bytes:
    """max_points None = uncapped (the planner's `lidar:"full"`)."""
    if max_points is not None:
        pts = cap_points(pts, max_points)
    body = np.ascontiguousarray(pts, dtype="<f2").tobytes()
    return HEADER.pack(MAGIC, len(pts), ts) + body


def unpack_frame(frame: bytes) -> tuple[float, np.ndarray]:
    magic, n, ts = HEADER.unpack_from(frame, 0)
    if magic != MAGIC:
        raise ValueError("bad magic")
    pts = np.frombuffer(frame, dtype="<f2", count=n * 3, offset=HEADER.size).reshape(n, 3)
    return ts, pts
