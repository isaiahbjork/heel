"""Capture file: a flat log of records, written by capture.py, read by replay.

File = b"GO2CAP01" then records: <d ts><B kind><I len><payload>.
kind 1 TOPIC: JSON {"topic", "data"} (state topics, data as the dog sent it)
kind 2 LIDAR: <I meta_len> JSON meta, then the LZ4 voxel bytes as received
kind 3 VIDEO: one JPEG frame
kind 4 NOTE : JSON (probe answers, start/stop markers)
kind 5 HUBLIDAR: a hub WS LiDAR frame (GO2LIDR1, float16 odom points), from viewcap.py
Captures hold no key: the AES key only signs the SDP handshake.
"""
import json
import struct

MAGIC = b"GO2CAP01"
REC = struct.Struct("<dBI")
TOPIC, LIDAR, VIDEO, NOTE, HUBLIDAR = 1, 2, 3, 4, 5


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.f.write(MAGIC)
        self.counts = {TOPIC: 0, LIDAR: 0, VIDEO: 0, NOTE: 0, HUBLIDAR: 0}

    def _rec(self, ts: float, kind: int, payload: bytes) -> None:
        self.f.write(REC.pack(ts, kind, len(payload)))
        self.f.write(payload)
        self.counts[kind] += 1

    def topic(self, ts, topic, data):
        self._rec(ts, TOPIC, json.dumps({"topic": topic, "data": data}).encode())

    def lidar(self, ts, meta, raw):
        m = json.dumps(meta).encode()
        self._rec(ts, LIDAR, struct.pack("<I", len(m)) + m + raw)

    def video(self, ts, jpeg):
        self._rec(ts, VIDEO, jpeg)

    def hublidar(self, ts, frame):
        self._rec(ts, HUBLIDAR, frame)

    def note(self, ts, obj):
        self._rec(ts, NOTE, json.dumps(obj).encode())

    def close(self):
        self.f.close()


def read(path):
    """Yield (ts, kind, obj): TOPIC -> dict, LIDAR -> (meta, raw), VIDEO -> bytes, NOTE -> dict."""
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"{path}: not a go2hub capture")
        while True:
            head = f.read(REC.size)
            if len(head) < REC.size:
                return
            ts, kind, n = REC.unpack(head)
            p = f.read(n)
            if len(p) < n:
                return  # truncated tail (capture killed mid-write)
            if kind == TOPIC or kind == NOTE:
                yield ts, kind, json.loads(p)
            elif kind == LIDAR:
                (ml,) = struct.unpack_from("<I", p, 0)
                yield ts, kind, (json.loads(p[4:4 + ml]), p[4 + ml:])
            elif kind in (VIDEO, HUBLIDAR):
                yield ts, kind, p
