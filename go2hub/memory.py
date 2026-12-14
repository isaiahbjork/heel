"""Camera memory (PROTOCOL.md "Memory + agent", lane go2mem): frame store + CLIP embeddings, coverage grid, tagged places.

- Frame store: while the dog moves (or turns > 15 deg), at most ~1 per second, one camera JPEG (640 px wide) with
  the dog's odom pose, its pose in map frame M (when localized) and an image embedding. Disk:
  `go2hub/memory/<map name or "session">/` (gitignored), capped at 5000 frames (oldest dropped; place thumbnails kept).
- Coverage ("seen") grid in M, 10 cm cells (go2hub/coverage.py), updated per stored frame.
- Tagged places {name, x, y, yaw, frame}: in M when localized, persisted next to the saved map
  (`maps/<name>.places.json`); session-only without a saved map.
- memory_query: text embedding -> top-k cosine over the frame embeddings, places whose name matches first.
- Sources (12-12): the dog camera (no `src`), the rider phone's cameras (`src` "rider-back" / "rider-front", same
  sampling per source, pose = the dog's pose at that frame, front yaw + pi, `mount` in the record), and Watch camera
  events (`src` "watch:<camera id>", `fixed` true, the event snapshot with `label` / `desc`; pose = the CAMERA's
  pose (meta pose_M) when calibrated, else none; `ground` = the event's ground point when known; no coverage).
  Hits carry src / camera / fixed / label / desc / ground so the agent can say which camera saw it.

Every disk, image, embedding and ray-cast job runs on ONE worker thread (`self.pool`): the asyncio loop only checks
pose/time, snapshots the pose and submits. The worker owns all mutable store state, so no locks beyond that.

Env: GO2HUB_MEMORY (dir), GO2HUB_EMBED (on|off, default on), GO2HUB_CLIP ("model:pretrained", default
MobileCLIP2-S2:dfndr2b), GO2HUB_EMBED_DEVICE (mps|cpu, default mps when present), GO2HUB_EMBED_THREADS (CPU torch threads, default 2), GO2HUB_MEMORY_CAP (default 5000).
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .coverage import Coverage, known_cells, occupied_cells

log = logging.getLogger("go2hub.memory")

MEM_DIR = Path(os.environ.get("GO2HUB_MEMORY", Path(__file__).with_name("memory")))
CAP = int(os.environ.get("GO2HUB_MEMORY_CAP", 5000))
STORE_EVERY_S = 1.0
TURN_RAD = math.radians(15.0)
MOVE_M = 0.10
MOVING_V = 0.05  # m/s
MOVING_W = 0.15  # rad/s
WIDTH = 640  # /camera/latest.jpg default width
STORE_W = 1280  # memory frames at the source resolution (Go2 front camera 1280x720), q85
STORE_Q = 85
MAX_PENDING = 3  # worker backlog above this: skip frames (never queue up behind a slow embed)
FLUSH_S = 10.0
OCC_REFRESH_S = 2.0
SESSION = "session"
STOP = {"the", "a", "an", "to", "go", "find", "of", "in", "on", "at", "near", "by", "it", "its", "it's", "is",
        "and", "or", "my", "me", "this", "that", "where", "please", "photo", "show", "look", "for"}


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", (s or "").lower()) if w not in STOP}


def place_score(name: str, text: str) -> float:
    """> 0 when a place name matches the query: whole name in the text (or text in the name) beats a word overlap."""
    n, q = (name or "").lower().strip(), (text or "").lower().strip()
    if not n or not q:
        return 0.0
    if n in q or q in n:
        return 1.0
    nw, qw = _words(n), _words(q)
    if not nw or not qw:
        return 0.0
    return 0.5 * len(nw & qw) / len(nw)


def rank(text: str, places: list[dict], ids: list[int], emb: np.ndarray | None, qvec: np.ndarray | None,
         k: int, skip: np.ndarray | None = None) -> list[tuple[str, object, float]]:
    """Ranked hits: ("place", place, 1 + name score) first (best match first), then ("frame", index into ids,
    cosine). emb rows and qvec are L2-normalised. skip: bool per row, True = never a hit (map images)."""
    out = []
    ps = sorted(((place_score(p["name"], text), i) for i, p in enumerate(places)), key=lambda s: -s[0])
    out += [("place", places[i], 1.0 + s) for s, i in ps if s > 0]
    if qvec is not None and emb is not None and len(ids):
        cos = emb.astype(np.float32) @ qvec.astype(np.float32)
        if skip is not None and len(skip) == len(cos):
            cos = np.where(skip, -np.inf, cos)
        top = np.argsort(-cos)[:max(0, k - len(out))] if k > len(out) else []
        top = [i for i in top if np.isfinite(cos[i])]
        out += [("frame", int(i), float(cos[i])) for i in top]
    return out[:k]


def _flt(m) -> dict | None:
    """since / until (epoch s) / src ("dog", "rider", "rider-back", "watch", "watch:<id>") / labelled (only frames
    with a label) from a memory_query message or /memory/frames query; None when none is given."""
    out = {}
    for k in ("since", "until"):
        try:
            v = m.get(k)
            if v is not None and v != "":
                out[k] = float(v)
        except (TypeError, ValueError):
            pass
    if isinstance(m.get("src"), str) and m.get("src"):
        out["src"] = m["src"][:64]
    if m.get("labelled") in (True, 1, "1", "true"):
        out["labelled"] = True  # only frames with a detector / event label (Watch events, dog-camera person cues)
    return out or None


# embedder ------------------------------------------------------------------------------------------------
class Embedder:
    """CLIP-class image/text embeddings (open_clip). Loaded lazily on the memory worker thread, once per process."""

    _shared = None
    _lock = threading.Lock()

    def __init__(self, spec: str):
        name, _, pre = spec.partition(":")
        self.name, self.pretrained = name, pre or None
        self.model = self.preprocess = self.tok = None
        self.error: str | None = None
        self.dim = 0
        self.device = "cpu"

    @classmethod
    def shared(cls) -> "Embedder | None":
        if os.environ.get("GO2HUB_EMBED", "on") == "off":
            return None
        with cls._lock:
            if cls._shared is None:
                cls._shared = cls(os.environ.get("GO2HUB_CLIP", "MobileCLIP2-S2:dfndr2b"))
            return cls._shared

    @property
    def status(self) -> str:
        return "error" if self.error else "ready" if self.model is not None else "loading"

    def load(self) -> bool:
        if self.model is not None or self.error:
            return self.model is not None
        with self._lock:
            if self.model is not None:
                return True
            try:
                t = time.monotonic()
                import open_clip
                import torch

                torch.set_num_threads(int(os.environ.get("GO2HUB_EMBED_THREADS", 2)))
                m, _, pre = open_clip.create_model_and_transforms(self.name, pretrained=self.pretrained)
                m = m.eval()
                try:  # MobileCLIP (FastViT): fold the train-time branches, same outputs, ~1.5x faster
                    from timm.utils.model import reparameterize_model

                    m = reparameterize_model(m)
                except Exception:
                    log.debug("no reparameterize", exc_info=True)
                dev = os.environ.get("GO2HUB_EMBED_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
                self.device = dev
                self.model, self.preprocess = m.to(dev), pre
                self.tok = open_clip.get_tokenizer(self.name)
                with torch.inference_mode():
                    self.dim = int(self.model.encode_text(self.tok(["x"]).to(dev)).shape[-1])
                log.info("embedder %s:%s on %s ready in %.1f s (dim %d)", self.name, self.pretrained, dev,
                         time.monotonic() - t, self.dim)
            except Exception as e:  # missing torch/open_clip or no weights: memory still works without search
                self.error = f"{type(e).__name__}: {e}"
                log.warning("embedder off: %s", self.error)
                return False
        return True

    def image(self, im) -> np.ndarray | None:
        if not self.load():
            return None
        import torch

        with torch.inference_mode():
            f = self.model.encode_image(self.preprocess(im).unsqueeze(0).to(self.device))[0].cpu()
        f = f.numpy().astype(np.float32)
        return f / (np.linalg.norm(f) + 1e-9)

    def text(self, s: str) -> np.ndarray | None:
        if not self.load():
            return None
        import torch

        with torch.inference_mode():
            f = self.model.encode_text(self.tok([s]).to(self.device))[0].cpu()
        f = f.numpy().astype(np.float32)
        return f / (np.linalg.norm(f) + 1e-9)


# store ---------------------------------------------------------------------------------------------------
class Store:
    """Frames + embeddings + places + coverage of one map (or the session) on disk. Worker thread only."""

    def __init__(self, root: Path, name: str, cap: int = CAP):
        self.root, self.name, self.cap = root, name, cap
        self.dir = root / name
        self.recs: list[dict] = []  # oldest first
        self.emb: np.ndarray | None = None  # rows aligned with recs (float16, L2-normalised), None = no embedder
        self.places: list[dict] = []
        self.cov = Coverage()
        self.next_id = 1
        self.dirty = False

    @property
    def frames_dir(self) -> Path:
        return self.dir / "frames"

    def open(self, wipe=False) -> "Store":
        if wipe and self.dir.exists():
            shutil.rmtree(self.dir)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        idx = self.dir / "index.json"
        if idx.exists():
            try:
                d = json.loads(idx.read_text())
                self.recs, self.next_id = d.get("frames", []), int(d.get("next_id", 1))
                e = self.dir / "emb.npy"
                self.emb = np.load(e) if e.exists() else None
                if self.emb is not None and len(self.emb) != len(self.recs):
                    log.warning("memory %s: %d embeddings for %d frames, dropping embeddings", self.name,
                                len(self.emb), len(self.recs))
                    self.emb = None
            except (ValueError, OSError):
                log.warning("memory %s: unreadable index, starting empty", self.name, exc_info=True)
                self.recs = []
        c = self.dir / "coverage.npz"
        if c.exists():
            try:
                self.cov = Coverage.load(c)
            except (ValueError, OSError, KeyError):
                log.warning("memory %s: unreadable coverage", self.name)
        if self.recs:
            self.next_id = max(self.next_id, max(r["id"] for r in self.recs) + 1)
        return self

    def add(self, rec: dict, jpeg: bytes, vec: np.ndarray | None) -> dict:
        rec = dict(rec, id=self.next_id)
        self.next_id += 1
        (self.frames_dir / f"{rec['id']}.jpg").write_bytes(jpeg)
        self.recs.append(rec)
        if vec is not None:
            v = vec.astype(np.float16)[None, :]
            if self.emb is None:
                # frames stored before the embedder came up have no vector: zero rows (cosine 0, never top hits)
                self.emb = np.zeros((len(self.recs) - 1, v.shape[1]), np.float16)
            self.emb = np.concatenate([self.emb, v])
        elif self.emb is not None:
            self.emb = np.concatenate([self.emb, np.zeros((1, self.emb.shape[1]), np.float16)])
        self._cap()
        self.dirty = True
        return rec

    def _cap(self) -> None:
        over = len(self.recs) - self.cap
        if over <= 0:
            return
        pinned = {p.get("frame") for p in self.places}
        drop = [i for i, r in enumerate(self.recs) if r["id"] not in pinned][:over]
        if not drop:
            return
        for i in drop:
            try:
                (self.frames_dir / f"{self.recs[i]['id']}.jpg").unlink()
            except OSError:
                pass
        keep = np.ones(len(self.recs), bool)
        keep[drop] = False
        self.recs = [r for r, k in zip(self.recs, keep) if k]
        if self.emb is not None:
            self.emb = self.emb[keep]

    def by_id(self, fid: int) -> dict | None:
        for r in reversed(self.recs):
            if r["id"] == fid:
                return r
        return None

    def flush(self) -> None:
        if not self.dirty:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / "index.json.tmp"
        tmp.write_text(json.dumps({"name": self.name, "next_id": self.next_id, "frames": self.recs}))
        tmp.replace(self.dir / "index.json")
        if self.emb is not None:
            np.save(self.dir / "emb.npy", self.emb)
        self.cov.save(self.dir / "coverage.npz")
        (self.dir / "places.json").write_text(json.dumps(self.places, indent=1))
        self.dirty = False


def _m_pose(a, x, y, yaw):
    """Odom pose -> M with an Align4 (M = Rz(yaw) * odom + t)."""
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    return (c * x - s * y + a.x, s * x + c * y + a.y, math.remainder(yaw + a.yaw, 2 * math.pi))


def _odom_pose(a, mx, my, myaw):
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    dx, dy = mx - a.x, my - a.y
    return (c * dx + s * dy, -s * dx + c * dy, math.remainder(myaw - a.yaw, 2 * math.pi))


class Memory:
    """The hub's memory. Loop-side methods are cheap; everything else goes to the worker."""

    def __init__(self, hub, root: Path | None = None, cap: int = CAP):
        self.hub = hub
        self.root = Path(root or MEM_DIR)
        self.cap = cap
        self.session = uuid.uuid4().hex[:8]  # odom is valid only inside one hub run
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="go2mem")
        self.embedder = Embedder.shared()
        self.pending = 0
        self._plock = threading.Lock()
        self.skipped = 0
        self.last: tuple[float, float, float, float] | None = None  # (mono t, x, y, yaw) of the last stored frame
        self._last_src: dict[str, tuple] = {}  # the same per extra source (rider-back, rider-front)
        self.store = Store(self.root, SESSION, cap)
        self._submit(lambda: self.store.open(wipe=True))  # an earlier run's session frames: stale odom
        if self.embedder is not None:
            # load the model at hub start (torch import holds the GIL in bursts: up to ~100 ms loop lag once),
            # not on the first stored frame mid-drive
            self._submit(self.embedder.load)
        self._occ = (None, -1e9, None, None)  # (map object, mono t, occupied cells, known cells)
        self.coverage_pct: float | None = None
        self.n_frames = 0
        self.n_places = 0
        self.last_flush = time.monotonic()

    # worker plumbing -----------------------------------------------------------------------------------
    def _submit(self, fn):
        with self._plock:
            self.pending += 1

        def run():
            try:
                return fn()
            except Exception:
                log.warning("memory job failed", exc_info=True)
                raise
            finally:
                with self._plock:
                    self.pending -= 1
        return self.pool.submit(run)

    async def _run(self, fn):
        return await asyncio.wrap_future(self._submit(fn))

    def close(self) -> None:
        try:
            self.pool.submit(self.store.flush).result(timeout=10)
        except Exception:
            log.warning("memory flush on close failed", exc_info=True)
        self.pool.shutdown(wait=False, cancel_futures=True)

    # loop side ---------------------------------------------------------------------------------------
    def summary(self) -> dict:
        e = self.embedder
        return {"frames": self.n_frames, "places": self.n_places, "coverage_pct": self.coverage_pct,
                "store": self.store.name, "embedder": e.status if e else "off", "skipped": self.skipped,
                "session": self.session}  # frame ids restart in each hub run: clients key frames by (session, id)

    def _pose_now(self):
        pose, fresh = self.hub.current_pose()
        if not fresh or not self.hub.link_ok():
            return None
        return pose

    def _moving(self) -> bool:
        s = self.hub.sport or {}
        v = s.get("velocity") or [0, 0, 0]
        try:
            return math.hypot(float(v[0]), float(v[1])) > MOVING_V or abs(float(s.get("yaw_speed") or 0)) > MOVING_W
        except (TypeError, ValueError):
            return False

    def want(self, now: float, pose: dict, moving: bool, last=...) -> bool:
        """Store this frame? At most ~1 Hz; only while moving or after moving/turning since the last frame;
        a turn > 15 deg stores sooner (0.3 s). last: that source's last stored frame (default the dog camera's)."""
        last = self.last if last is ... else last
        if last is None:
            return True
        t, x, y, yaw = last
        dt = now - t
        turned = abs(math.remainder(pose["yaw"] - yaw, 2 * math.pi))
        moved = math.hypot(pose["x"] - x, pose["y"] - y)
        if turned > TURN_RAD and dt >= 0.3:
            return True
        return dt >= STORE_EVERY_S and (moving or moved > MOVE_M or turned > math.radians(5))

    def on_video(self, jpeg: bytes, src: str | None = None, yaw_off: float = 0.0, mount: dict | None = None) -> None:
        """Called on the loop for every camera JPEG of a camera on the dog; stores ~1 Hz per source while the dog
        moves. src None = the dog's own camera; "rider-back" / "rider-front" = the rider phone (yaw_off: the camera
        faces that much off the dog's heading, pi for the backward-looking front camera)."""
        now = time.monotonic()
        last = self.last if src is None else self._last_src.get(src)
        if last is not None and now - last[0] < 0.3:
            return
        pose = self._pose_now()
        if pose is None or not self.want(now, pose, self._moving(), last):
            return
        if self.pending > MAX_PENDING:
            self.skipped += 1
            return
        entry = (now, pose["x"], pose["y"], pose["yaw"])
        if src is None:
            self.last = entry
        else:
            self._last_src[src] = entry
        p = dict(pose, yaw=math.remainder(pose["yaw"] + yaw_off, 2 * math.pi)) if yaw_off else pose
        snap = self._snapshot(p)
        if src:
            snap["src"] = src
        if mount:
            snap["mount"] = mount
        self._submit(lambda: self._store_frame(jpeg, snap))

    async def add_fixed(self, jpeg: bytes, cam: dict, ev: dict) -> int | None:
        """A fixed (Watch) camera event into memory: searchable like any frame. Pose = the camera's own pose
        (meta.pose_M, M frame) when calibrated, else none. ev: the relayed camera_event."""
        meta = cam.get("meta") if isinstance(cam.get("meta"), dict) else {}
        pm = meta.get("pose_M") if isinstance(meta.get("pose_M"), dict) else None
        rec = {"t": round(float(ev.get("ts") or time.time()), 3), "x": None, "y": None, "yaw": None,
               "sess": self.session, "mx": None, "my": None, "myaw": None, "src": f"watch:{cam.get('id')}",
               "camera": cam.get("name") or cam.get("id"), "fixed": True,
               "label": ev.get("label"), "desc": ev.get("description"), "event": ev.get("id"),
               "_ground_m": 0.0, "_map": None}
        try:
            if pm is not None and cam.get("calibrated"):
                rec["mx"], rec["my"], rec["myaw"] = float(pm["x"]), float(pm["y"]), float(pm.get("yaw") or 0.0)
                a = self.hub.map.m_from_odom
                if a is not None:
                    rec["x"], rec["y"], rec["yaw"] = (round(v, 4) for v in _odom_pose(a, rec["mx"], rec["my"], rec["myaw"]))
            g = ev.get("ground")
            if isinstance(g, dict) and g.get("x") is not None:
                rec["ground"] = {"x": float(g["x"]), "y": float(g["y"]), "frame": g.get("frame") or "M"}
        except (TypeError, ValueError, KeyError):
            pass
        if self.pending > MAX_PENDING + 2:
            self.skipped += 1
            return None
        r = await self._run(lambda: self._store_frame(jpeg, rec))
        return None if r is None else r["id"]

    async def add_labelled(self, jpeg: bytes, pose: dict, src: str = "dog", yaw_off: float = 0.0,
                           mount: dict | None = None, label: str = "person", desc: str | None = None) -> int | None:
        """A dog-mounted camera's frame with a detection (go2hub/personcues.py): stored like on_video's frames (pose =
        the dog's at that frame, + yaw_off for the backward camera) plus `label` / `desc`, so timeline and
        memory_search find it. Not sampled: every call stores (the caller rate-limits)."""
        p = dict(pose, yaw=math.remainder(float(pose["yaw"]) + yaw_off, 2 * math.pi)) if yaw_off else dict(pose)
        snap = self._snapshot(p)
        if src and src != "dog":
            snap["src"] = src
        if mount:
            snap["mount"] = mount
        snap["label"] = label
        if desc:
            snap["desc"] = desc
        if self.pending > MAX_PENDING + 2:
            self.skipped += 1
            return None
        r = await self._run(lambda: self._store_frame(jpeg, snap))
        return None if r is None else r["id"]

    # scene backfill (go2hub/personcues.py, worker side) ----------------------------------------------------
    def scan_candidates(self, since: float, limit: int) -> list[dict]:
        """Dog / rider camera frames since `since` with no label and not scanned yet, newest first."""
        out = []
        for r in reversed(self.store.recs):
            if (r.get("t") or 0) < since:
                break
            src = r.get("src") or "dog"
            if r.get("kind", "camera") != "camera" or r.get("fixed") or r.get("label") or r.get("scanned") or \
                    not (src == "dog" or src.startswith("rider-")):
                continue
            here = r.get("sess") == self.session
            out.append({"id": r["id"], "src": src, "t": r.get("t"), "mount": r.get("mount"),
                        "pose": {"x": r["x"], "y": r["y"], "yaw": r["yaw"]} if here and r.get("x") is not None else None})
            if len(out) >= limit:
                break
        return out

    def frame_bytes(self, fid: int) -> bytes | None:
        p = self.store.frames_dir / f"{int(fid)}.jpg"
        return p.read_bytes() if p.exists() else None

    def mark_scanned(self, fid: int, label: str | None = None, desc: str | None = None) -> None:
        r = self.store.by_id(int(fid))
        if r is None:
            return
        r["scanned"] = 1
        if label:
            r["label"], r["desc"] = label, desc
        self.store.dirty = True

    def _snapshot(self, pose) -> dict:
        a = self.hub.map.m_from_odom
        rec = {"t": round(time.time(), 3), "x": round(pose["x"], 3), "y": round(pose["y"], 3),
               "yaw": round(pose["yaw"], 4), "sess": self.session, "mx": None, "my": None, "myaw": None}
        if a is not None:
            rec["mx"], rec["my"], rec["myaw"] = (round(v, 4) for v in _m_pose(a, pose["x"], pose["y"], pose["yaw"]))
        rec["_ground_m"] = self.hub._ground_z(pose) + (a.z if a is not None else 0.0)
        rec["_map"] = self.hub.map
        return rec

    async def add_frame(self, jpeg: bytes, pose: dict | None = None, source: str = "agent",
                        kind: str = "camera") -> int | None:
        """Put a photo (e.g. the agent's seen/found frame) in the same store: embedded, coverage updated, served at
        /memory/frame/<id>.jpg. pose: odom {x, y, yaw}, default the dog's current pose. Returns the frame id, or
        None for an unreadable JPEG.
        kind "camera" (default) = a camera photo. Anything else (the agent's "map" image) is only stored and served:
        no embedding, no coverage, never a memory_query hit; its record carries `kind`."""
        if pose is None:
            pose, _ = self.hub.current_pose()
        snap = dict(self._snapshot({"x": float(pose["x"]), "y": float(pose["y"]), "yaw": float(pose.get("yaw", 0.0)),
                                    "z": float(pose.get("z", self.hub.current_pose()[0]["z"]))}), src=source)
        if kind != "camera":
            snap["kind"] = str(kind)[:16]
        r = await self._run(lambda: self._store_frame(jpeg, snap))
        return None if r is None else r["id"]

    def to_odom(self, r: dict) -> tuple | None:
        """Frame/place pose in the current odom: stored odom inside this hub run, else via M and the current
        localization, else None."""
        if r.get("sess") == self.session and r.get("x") is not None:
            return r["x"], r["y"], r["yaw"]
        a = self.hub.map.m_from_odom
        if a is not None and r.get("mx") is not None:
            return _odom_pose(a, r["mx"], r["my"], r["myaw"])
        return None

    # worker side -------------------------------------------------------------------------------------
    def _map_pts(self, m) -> np.ndarray:
        """Merged map points in M from a snapshot of the layer arrays (the arrays are replaced, never mutated)."""
        from .sitemap import SiteMap, pts_of

        with self.hub.map_lock:
            snap = SiteMap(m.name)
            snap.base, snap.past, snap.live, snap.live_cols = m.base, m.past, m.live, m.live_cols
        return pts_of(snap.merged())

    def _occupancy(self, m, ground):
        mm, t, occ, known = self._occ
        now = time.monotonic()
        if mm is not m or now - t > OCC_REFRESH_S:
            pts = self._map_pts(m)
            occ, known = occupied_cells(pts, ground), known_cells(pts)
            self._occ = (m, now, occ, known)
        return occ, known

    def _store_frame(self, jpeg: bytes, rec: dict) -> dict | None:
        from PIL import Image

        m, ground = rec.pop("_map"), rec.pop("_ground_m")
        try:
            im = Image.open(io.BytesIO(jpeg)).convert("RGB")
        except Exception:
            log.debug("bad jpeg", exc_info=True)
            return None
        cam = rec.get("kind", "camera") == "camera"
        if im.width <= STORE_W and jpeg[:2] == b"\xff\xd8":
            data = jpeg  # already a JPEG at or below the store width: kept as is (no second compression)
        else:
            if im.width > STORE_W:
                im = im.resize((STORE_W, round(im.height * STORE_W / im.width)), Image.BILINEAR)
            b = io.BytesIO()
            im.save(b, "JPEG", quality=STORE_Q)
            data = b.getvalue()
        vec = self.embedder.image(im) if (self.embedder and cam) else None
        st = self.store
        out = st.add(rec, data, vec)
        if cam and rec["mx"] is not None and m is self.hub.map:
            occ, known = self._occupancy(m, ground)
            st.cov.update(rec["mx"], rec["my"], rec["myaw"], occ)
            self.coverage_pct = st.cov.pct(known)
        self.n_frames = len(st.recs)
        if time.monotonic() - self.last_flush > FLUSH_S:
            st.flush()
            self.last_flush = time.monotonic()
        return out

    def _hit(self, kind, obj, score, rec=None) -> dict:
        st = self.store
        if kind == "place":
            r, fid = obj, obj.get("frame")
        else:
            r = rec if rec is not None else st.recs[obj]
            fid = r["id"]
        h = {"frame": fid, **self._xy(r), "score": round(score, 4), "t": r.get("t"), "mx": r.get("mx"),
             "my": r.get("my")}
        if kind == "place":
            h["place"] = r["name"]
        else:  # which camera saw it
            h["src"] = r.get("src") or "dog"
            for k in ("camera", "fixed", "label", "desc", "mount"):
                if r.get(k) is not None:
                    h[k] = r[k]
            g = r.get("ground")
            if isinstance(g, dict):  # a fixed camera's event: where the THING was (M), in odom when aligned
                a = self.hub.map.m_from_odom
                if g.get("frame") == "M" and a is not None:
                    gx, gy, _ = _odom_pose(a, g["x"], g["y"], 0.0)
                    h["ground"] = {"x": round(gx, 3), "y": round(gy, 3), "frame": "odom"}
                else:
                    h["ground"] = g
        return h

    @staticmethod
    def _keep(r: dict, flt: dict | None) -> bool:
        """Time / source filter of memory_query and /memory/frames (go2harness 12-12: the agent's timeline)."""
        if r.get("kind", "camera") != "camera":
            return False
        if not flt:
            return True
        t = r.get("t") or 0.0
        if flt.get("since") is not None and t < flt["since"]:
            return False
        if flt.get("until") is not None and t > flt["until"]:
            return False
        if flt.get("labelled") and not r.get("label"):
            return False
        src = flt.get("src")
        if src:
            rs = r.get("src") or "dog"
            if not (rs == src or rs.startswith(src)):  # "watch" matches every watch:<id>, "rider" both rider cams
                return False
        return True

    def _query(self, text: str, k: int, flt: dict | None = None) -> list[dict]:
        st = self.store
        q = self.embedder.text(text) if (self.embedder and st.emb is not None) else None
        skip = np.array([not self._keep(r, flt) for r in st.recs], bool)
        return [self._hit(*h) for h in rank(text, [] if flt else st.places, [r["id"] for r in st.recs], st.emb, q,
                                            k, skip if skip.any() else None)]

    def frames_out(self, flt: dict | None, limit: int = 200) -> list[dict]:
        """Frame records (newest first) for GET /memory/frames: no image, no embedding."""
        out = []
        for r in reversed(list(self.store.recs)):
            if not self._keep(r, flt):
                continue
            h = self._hit("frame", None, 0.0, rec=r)
            h.pop("score", None)
            out.append(h)
            if len(out) >= limit:
                break
        return out

    def _tag(self, name: str, pose: dict, jpeg: bytes | None, snap: dict) -> dict:
        st = self.store
        fid = None
        if jpeg is not None:
            r = self._store_frame(jpeg, dict(snap))
            fid = r["id"] if r else None
        p = {"name": name, "x": snap["x"], "y": snap["y"], "yaw": snap["yaw"], "sess": snap["sess"],
             "mx": snap["mx"], "my": snap["my"], "myaw": snap["myaw"], "frame": fid, "t": snap["t"]}
        st.places = [q for q in st.places if q["name"].lower() != name.lower()] + [p]
        self.n_places = len(st.places)
        st.dirty = True
        st.flush()
        return p

    def _untag(self, name: str) -> bool:
        st = self.store
        n = len(st.places)
        st.places = [q for q in st.places if q["name"].lower() != name.lower()]
        self.n_places = len(st.places)
        st.dirty = True
        st.flush()
        return len(st.places) < n

    def _xy(self, r: dict) -> dict:
        """x, y, yaw in the current odom; else in M with pose_frame "M" (earlier run, map not relocalized yet);
        else nulls."""
        o = self.to_odom(r)
        if o is not None:
            return {"x": round(o[0], 3), "y": round(o[1], 3), "yaw": round(o[2], 4), "pose_frame": "odom"}
        if r.get("mx") is not None:
            return {"x": r["mx"], "y": r["my"], "yaw": r.get("myaw"), "pose_frame": "M"}
        return {"x": None, "y": None, "yaw": None, "pose_frame": None}

    def places_out(self) -> list[dict]:
        return [{"name": p["name"], **self._xy(p), "frame": p.get("frame"), "mx": p.get("mx"), "my": p.get("my")}
                for p in list(self.store.places)]

    # map lifecycle (worker) --------------------------------------------------------------------------
    def _rebase_m(self, a) -> None:
        """Frames/places of this hub run get M poses from odom with the current localization (save time)."""
        st = self.store
        for r in st.recs + st.places:
            if r.get("sess") == self.session:
                r["mx"], r["my"], r["myaw"] = (round(v, 4) for v in _m_pose(a, r["x"], r["y"], r["yaw"]))
        st.dirty = True

    def _saved(self, name: str, a, maps_dir: Path) -> None:
        st = self.store
        if a is not None:
            self._rebase_m(a)
        st.dirty = True
        st.flush()
        if st.name != name:
            dst = self.root / name
            if dst.exists():
                shutil.rmtree(dst)  # saving over a map name replaces its memory too (same as the map files)
            if st.name == SESSION:
                st.dir.rename(dst)
            else:
                shutil.copytree(st.dir, dst)
            st.name, st.dir = name, dst
        maps_dir.mkdir(parents=True, exist_ok=True)
        (maps_dir / f"{name}.places.json").write_text(json.dumps(st.places, indent=1))
        log.info("memory saved with map %s: %d frames, %d places", name, len(st.recs), len(st.places))

    def _switch(self, name: str | None, maps_dir: Path | None) -> None:
        self.store.flush()
        st = Store(self.root, name or SESSION, self.cap).open(wipe=name is None)
        if name is not None and maps_dir is not None:
            pj = maps_dir / f"{name}.places.json"
            if pj.exists():
                try:
                    st.places = json.loads(pj.read_text())
                except ValueError:
                    log.warning("unreadable %s", pj)
        self.store = st
        self.n_frames, self.n_places = len(st.recs), len(st.places)
        self.coverage_pct = None
        self._occ = (None, -1e9, None, None)
        self.last = None

    # hub hooks (loop) --------------------------------------------------------------------------------
    def on_map_saved(self, name: str) -> None:
        from .sitemap import MAPS_DIR

        a = self.hub.map.m_from_odom
        self._submit(lambda: self._saved(name, a, MAPS_DIR))

    def on_map_loaded(self, name: str) -> None:
        from .sitemap import MAPS_DIR

        self._submit(lambda: self._switch(name, MAPS_DIR))

    def on_map_new(self) -> None:
        self._submit(lambda: self._switch(None, None))

    def handle(self, cid: str, t: str, m: dict) -> bool:
        if t == "memory_query":
            text = str(m.get("text") or "")[:300]
            try:
                k = max(1, min(50, int(m.get("k", 8))))
            except (TypeError, ValueError):
                k = 8
            self._spawn(self._query_task(cid, text, k, m.get("id"), _flt(m)))
        elif t == "tag_place":
            name = str(m.get("name") or "").strip()[:48]
            self._spawn(self._tag_task(cid, name))
        elif t == "untag_place":
            name = str(m.get("name") or "").strip()[:48]
            self._spawn(self._untag_task(cid, name))
        else:
            return False
        return True

    def _spawn(self, coro) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self.hub._bg_tasks.add(task)
        task.add_done_callback(self.hub._bg_tasks.discard)

    async def _query_task(self, cid, text, k, qid, flt=None) -> None:
        reason = None
        try:
            hits = await self._run(lambda: self._query(text, k, flt)) if text else []
            if not text:
                reason = "empty text"
            elif self.store.emb is None or not self.embedder or self.embedder.status != "ready":
                reason = "no image search (embedder %s)" % (self.embedder.status if self.embedder else "off")
        except Exception as e:
            hits, reason = [], f"query failed: {type(e).__name__}"
        self.hub._push(cid, {"t": "memory_result", "id": qid, "text": text, "hits": hits, "reason": reason})

    async def _tag_task(self, cid, name) -> None:
        def res(ok, reason=None, place=None):
            self.hub._push(cid, {"t": "place_result", "op": "tag", "ok": ok, "name": name, "reason": reason,
                                 "place": place})
        if not name:
            return res(False, "name required")
        pose, fresh = self.hub.current_pose()
        if not fresh:
            return res(False, "no fresh dog pose")
        snap = self._snapshot(pose)
        jpeg = self.hub.jpeg
        try:
            p = await self._run(lambda: self._tag(name, pose, jpeg, snap))
        except Exception as e:
            return res(False, f"tag failed: {type(e).__name__}")
        res(True, place={"name": p["name"], "x": p["x"], "y": p["y"], "yaw": p["yaw"], "frame": p["frame"]})
        self.hub._broadcast({"t": "places", "places": self.places_out()})

    async def _untag_task(self, cid, name) -> None:
        ok = await self._run(lambda: self._untag(name))
        self.hub._push(cid, {"t": "place_result", "op": "untag", "ok": ok, "name": name,
                             "reason": None if ok else "no such place"})
        if ok:
            self.hub._broadcast({"t": "places", "places": self.places_out()})

    # HTTP --------------------------------------------------------------------------------------------
    def routes(self, app) -> None:
        from aiohttp import web

        async def h_frame(req):
            try:
                fid = int(req.match_info["fid"])
            except ValueError:
                raise web.HTTPNotFound()
            p = self.store.frames_dir / f"{fid}.jpg"
            data = await asyncio.to_thread(lambda: p.read_bytes() if p.exists() else None)
            if data is None:
                raise web.HTTPNotFound()
            try:
                w = int(req.query["w"]) if "w" in req.query else None
            except ValueError:
                w = None
            if w:  # list thumbnails: ?w= downscale (full resolution without it)
                w = max(64, min(STORE_W, w))

                def scale(d=data):
                    from PIL import Image
                    im = Image.open(io.BytesIO(d))
                    if im.width <= w:
                        return d
                    im = im.convert("RGB").resize((w, round(im.height * w / im.width)), Image.BILINEAR)
                    o = io.BytesIO()
                    im.save(o, "JPEG", quality=80)
                    return o.getvalue()
                data = await asyncio.to_thread(scale)
            return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

        async def h_frames(req):
            try:
                limit = max(1, min(1000, int(req.query.get("limit", 200))))
            except ValueError:
                limit = 200
            flt = _flt(req.query) or {}
            return web.json_response({"frames": await self._run(lambda: self.frames_out(flt, limit))})

        async def h_places(req):
            return web.json_response(self.places_out())

        async def h_coverage(req):
            return web.json_response(await self._run(self.store.cov.as_msg))

        async def h_latest(req):
            jpeg = self.hub.jpeg
            if jpeg is None:
                raise web.HTTPServiceUnavailable(text="no camera frame yet")
            try:
                w = max(64, min(1920, int(req.query.get("w", WIDTH))))
            except ValueError:
                w = WIDTH

            def scale():
                from PIL import Image

                im = Image.open(io.BytesIO(jpeg))
                if im.width <= w:
                    return jpeg
                im = im.convert("RGB").resize((w, round(im.height * w / im.width)), Image.BILINEAR)
                b = io.BytesIO()
                im.save(b, "JPEG", quality=80)
                return b.getvalue()
            data = await asyncio.to_thread(scale)
            return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

        app.add_routes([web.get("/memory/frame/{fid}.jpg", h_frame), web.get("/memory/places", h_places),
                        web.get("/memory/frames", h_frames),
                        web.get("/memory/coverage", h_coverage), web.get("/camera/latest.jpg", h_latest)])
